"""Thin zero-copy Python wrapper and `.sdpxb` binary codec for SDPX.rs.

Compatible with Python 3.6+ and requires only the Python standard library;
when NumPy and SciPy are installed, CSC matrices and vectors pass their raw
C pointers directly into `libsdpx` without disk I/O or text serialization.

Quick start (zero-disk FFI + warm-start):
    import numpy as np
    import scipy.sparse as sp
    import sdpx

    P = sp.csc_matrix((2, 2), dtype=np.float64)
    q = np.array([1.0, 2.0])
    A = sp.csc_matrix([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
    b = np.array([1.0, 1.0, -1.0])
    cones = [sdpx.NonnegativeCone(3)]

    with sdpx.Solver(P, q, A, b, cones, precision_bits=53) as s:
        s.solve()
        res = s.result_f64()
        # 2D angle scan: update q in place + zero-disk warm start
        s.update(np.array([1.05, 1.95]), b)
        s.warm_start_from(s)
        s.solve()

    # Cutting-plane / active-set: append new cones and warm-start in memory
    A2 = sp.vstack([A, sp.csc_matrix([[1.0, 1.0]])], format="csc")
    b2 = np.append(b, 1.5)
    cones2 = [sdpx.NonnegativeCone(3), sdpx.NonnegativeCone(1)]
    with sdpx.Solver(P, q, A2, b2, cones2, presolve=False) as s2:
        s2.warm_start_from(s)
        s2.solve()
"""

import ctypes
import decimal
import fractions
import json
import math
import numbers
import os
import platform
import struct
import sys

try:
    import numpy as _np
except ImportError:
    _np = None

# ---------------------------------------------------------------------------
# Constants matching include/sdpx.h and crates/solver/src/solver/default/binary.rs
# ---------------------------------------------------------------------------

SDPX_ABI_VERSION = 4
SDPX_PREPROCESS_RUIZ = 1
SDPX_PREPROCESS_PRESOLVE = 2
SDPX_PREPROCESS_CHORDAL = 4
SDPX_PREPROCESS_ALL = 7

SDPXB_MAGIC = b"SDPXB\x00\x01\x00"
_SDPXB_FLAG_INDEX_U32 = 1 << 0
_SDPXB_FLAG_SCALAR_WIRE = 1 << 1
_SDPXB_FLAG_HAS_SETTINGS = 1 << 2
_SDPXB_FLAG_HAS_SAMPLED = 1 << 3

_WIRE_MAGIC = 0x53445058
_WIRE_VERSION = 1
_WIRE_TYPE_F64 = 2
_WIRE_TYPE_MP = 3

_MPFR_NAN_KIND = 0
_MPFR_INF_KIND = 1
_MPFR_ZERO_KIND = 2
_MPFR_REGULAR_KIND = 3

STATUS_NAMES = {
    0: "Unsolved",
    1: "Solved",
    2: "PrimalInfeasible",
    3: "DualInfeasible",
    4: "AlmostSolved",
    5: "AlmostPrimalInfeasible",
    6: "AlmostDualInfeasible",
    7: "MaxIterations",
    8: "MaxTime",
    9: "NumericalError",
    10: "InsufficientProgress",
    11: "CallbackTerminated",
    12: "DualFeasible",
}


class SdpxError(RuntimeError):
    """Error raised by the SDPX C ABI or `.sdpxb` codec."""

    def __init__(self, code, message):
        super(SdpxError, self).__init__("[code {}] {}".format(code, message))
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# Cone descriptors
# ---------------------------------------------------------------------------

class Cone(object):
    """Conic constraint descriptor shared by `.sdpxb` and `libsdpx` FFI."""

    __slots__ = ("kind", "dim", "aux", "alpha")

    def __init__(self, kind, dim, aux=0, alpha=()):
        self.kind = int(kind)
        self.dim = int(dim)
        self.aux = int(aux)
        self.alpha = tuple(alpha)

    def __repr__(self):
        return "Cone(kind={}, dim={}, aux={}, alpha={})".format(
            self.kind, self.dim, self.aux, self.alpha
        )


def ZeroCone(dim):
    return Cone(0, dim)


def NonnegativeCone(dim):
    return Cone(1, dim)


def SecondOrderCone(dim):
    return Cone(2, dim)


def PSDTriangleCone(dim):
    return Cone(3, dim)


def ExponentialCone():
    return Cone(4, 3)


def PowerCone(alpha):
    return Cone(5, 3, 0, (alpha,))


def GenPowerCone(alpha, dim2):
    alpha = tuple(alpha)
    return Cone(6, dim2, len(alpha), alpha)


def OpRelEntropyCone(dim):
    return Cone(7, dim)


def OpRelEntropyLimitCone(dim, rank):
    return Cone(8, dim, rank)


class SampledBlock(object):
    """Factor-authoritative sampled PSD block descriptor."""

    __slots__ = ("row_start", "column_start", "dim", "basis_rows", "basis_cols", "basis", "weights")

    def __init__(self, row_start, column_start, dim, basis_rows, basis_cols, basis, weights):
        self.row_start = int(row_start)
        self.column_start = int(column_start)
        self.dim = int(dim)
        self.basis_rows = int(basis_rows)
        self.basis_cols = int(basis_cols)
        self.basis = basis
        self.weights = weights


# ---------------------------------------------------------------------------
# Canonical SDPX binary wire codec (matches crates/arithmetic/src/wire.rs)
# ---------------------------------------------------------------------------

def wire_tag(precision_bits):
    """Return the canonical 64-bit SDPX wire tag for `precision_bits`."""
    precision_bits = int(precision_bits)
    if precision_bits == 53:
        kind = _WIRE_TYPE_F64
    elif precision_bits >= 64 and precision_bits % 64 == 0:
        kind = _WIRE_TYPE_MP
    else:
        raise ValueError("precision_bits must be 53 or a positive multiple of 64")
    return (_WIRE_MAGIC << 32) | (_WIRE_VERSION << 24) | (kind << 20) | (precision_bits & ((1 << 20) - 1))


def wire_size(precision_bits):
    """Return the canonical byte width per scalar for `precision_bits`."""
    precision_bits = int(precision_bits)
    if precision_bits == 53:
        return 8
    if precision_bits >= 64 and precision_bits % 64 == 0:
        return 12 + (precision_bits // 64) * 8
    raise ValueError("precision_bits must be 53 or a positive multiple of 64")


def _round_ratio_to_mp(num, den, precision_bits):
    """Round exact rational `num / den` (> 0) to nearest-even `precision_bits` significand."""
    # Find floor(log2(num / den)) so 2^e <= num/den < 2^(e+1); MPFR exponent is e + 1.
    e = num.bit_length() - den.bit_length()
    if e >= 0:
        if num < (den << e):
            e -= 1
    else:
        if (num << (-e)) < den:
            e -= 1
    # Target integer mantissa m = round( (num / den) * 2^(precision_bits - 1 - e) )
    shift = precision_bits - 1 - e
    if shift >= 0:
        shifted_num = num << shift
        q, r = divmod(shifted_num, den)
        twice_r = r << 1
        if twice_r > den or (twice_r == den and (q & 1)):
            q += 1
    else:
        shifted_den = den << (-shift)
        q, r = divmod(num, shifted_den)
        twice_r = r << 1
        if twice_r > shifted_den or (twice_r == shifted_den and (q & 1)):
            q += 1
    if q == (1 << precision_bits):
        q >>= 1
        e += 1
    return q, e + 1


def _value_to_mp_parts(value, precision_bits):
    """Convert float/int/Fraction/Decimal/mpmath.mpf/str to (kind, exp, mantissa_int)."""
    if isinstance(value, str):
        value = decimal.Decimal(value)
    # Handle mpmath.mpf via its exact internal tuple (sign, man, exp, bc)
    if hasattr(value, "_mpf_"):
        sign, man, exp, _bc = value._mpf_
        if man == 0:
            if exp == 0:
                return (-_MPFR_ZERO_KIND if sign else _MPFR_ZERO_KIND), 0, 0
            # mpmath inf/nan encodings: fpos=(0,0,-456,0) etc.
            f = float(value)
            if math.isnan(f):
                return _MPFR_NAN_KIND, 0, 0
            if math.isinf(f):
                return (-_MPFR_INF_KIND if f < 0 else _MPFR_INF_KIND), 0, 0
            return _MPFR_ZERO_KIND, 0, 0
        # value = (-1)^sign * man * 2^exp
        bc = man.bit_length()
        if bc <= precision_bits:
            q = man << (precision_bits - bc)
            mp_exp = exp + bc
        else:
            drop = bc - precision_bits
            q = man >> drop
            rem = man & ((1 << drop) - 1)
            half = 1 << (drop - 1)
            if rem > half or (rem == half and (q & 1)):
                q += 1
            mp_exp = exp + bc
            if q == (1 << precision_bits):
                q >>= 1
                mp_exp += 1
        return (-_MPFR_REGULAR_KIND if sign else _MPFR_REGULAR_KIND), mp_exp, q

    if isinstance(value, bool):
        value = int(value)
    if isinstance(value, numbers.Integral):
        value = int(value)
        if value == 0:
            return _MPFR_ZERO_KIND, 0, 0
        sign = 1 if value < 0 else 0
        mag = -value if sign else value
        bc = mag.bit_length()
        if bc <= precision_bits:
            q = mag << (precision_bits - bc)
            mp_exp = bc
        else:
            drop = bc - precision_bits
            q = mag >> drop
            rem = mag & ((1 << drop) - 1)
            half = 1 << (drop - 1)
            if rem > half or (rem == half and (q & 1)):
                q += 1
            mp_exp = bc
            if q == (1 << precision_bits):
                q >>= 1
                mp_exp += 1
        return (-_MPFR_REGULAR_KIND if sign else _MPFR_REGULAR_KIND), mp_exp, q

    if isinstance(value, float) or (_np is not None and isinstance(value, _np.floating)):
        fval = float(value)
        if math.isnan(fval):
            return _MPFR_NAN_KIND, 0, 0
        if math.isinf(fval):
            return (-_MPFR_INF_KIND if fval < 0 else _MPFR_INF_KIND), 0, 0
        if fval == 0.0:
            neg = math.copysign(1.0, fval) < 0.0
            return (-_MPFR_ZERO_KIND if neg else _MPFR_ZERO_KIND), 0, 0
        sign = 1 if fval < 0.0 else 0
        m, e = math.frexp(abs(fval))  # abs(fval) = m * 2^e, 0.5 <= m < 1
        man53 = int(math.ldexp(m, 53))
        q = man53 << (precision_bits - 53)
        return (-_MPFR_REGULAR_KIND if sign else _MPFR_REGULAR_KIND), e, q

    if isinstance(value, fractions.Fraction):
        if value == 0:
            return _MPFR_ZERO_KIND, 0, 0
        sign = 1 if value < 0 else 0
        q, mp_exp = _round_ratio_to_mp(abs(value.numerator), value.denominator, precision_bits)
        return (-_MPFR_REGULAR_KIND if sign else _MPFR_REGULAR_KIND), mp_exp, q

    if isinstance(value, decimal.Decimal):
        if value.is_nan():
            return _MPFR_NAN_KIND, 0, 0
        if value.is_infinite():
            return (-_MPFR_INF_KIND if value.is_signed() else _MPFR_INF_KIND), 0, 0
        if value.is_zero():
            return (-_MPFR_ZERO_KIND if value.is_signed() else _MPFR_ZERO_KIND), 0, 0
        sign = 1 if value.is_signed() else 0
        # copy_abs() preserves all significant digits regardless of active Decimal context.
        frac = fractions.Fraction(value.copy_abs())
        q, mp_exp = _round_ratio_to_mp(frac.numerator, frac.denominator, precision_bits)
        return (-_MPFR_REGULAR_KIND if sign else _MPFR_REGULAR_KIND), mp_exp, q

    raise TypeError(
        "unsupported scalar type {!r} for {}-bit lossless MPFR wire encoding".format(
            type(value).__name__, precision_bits
        )
    )


def encode_wire(values, precision_bits):
    """Encode an iterable of numeric scalars into SDPX canonical LE wire bytes.

    Supports `precision_bits=53` (raw IEEE-754 float64) and MPFR multiples of
    64 (128, 256, 512, 1024, ...), accepting `float`, `int`, `Fraction`,
    `Decimal`, `mpmath.mpf`, or decimal `str`.
    """
    precision_bits = int(precision_bits)
    if precision_bits == 53:
        if _np is not None:
            arr = _np.ascontiguousarray(values, dtype="<f8")
            return arr.tobytes()
        vals = list(values)
        return struct.pack("<{}d".format(len(vals)), *vals)

    if precision_bits < 64 or precision_bits % 64 != 0:
        raise ValueError("precision_bits must be 53 or a positive multiple of 64")
    n_limbs = precision_bits // 64
    rec_fmt = struct.Struct("<iq" + "Q" * n_limbs)
    mask64 = (1 << 64) - 1
    out = bytearray()
    for v in values:
        kind, exp, man = _value_to_mp_parts(v, precision_bits)
        limbs = [(man >> (64 * k)) & mask64 for k in range(n_limbs)]
        out.extend(rec_fmt.pack(kind, exp, *limbs))
    return bytes(out)


def decode_wire(buf, precision_bits, as_fraction=False):
    """Decode SDPX canonical LE wire bytes into a list of Python numbers.

    For `precision_bits=53`, returns a NumPy `float64` array (if NumPy is
    installed) or list of `float`. For MPFR precisions, returns exact
    `fractions.Fraction` values when `as_fraction=True`, else `float` values.
    """
    precision_bits = int(precision_bits)
    size = wire_size(precision_bits)
    if len(buf) % size != 0:
        raise ValueError("wire buffer length {} is not a multiple of {}".format(len(buf), size))
    count = len(buf) // size
    if precision_bits == 53:
        if _np is not None:
            return _np.frombuffer(buf, dtype="<f8").copy()
        return list(struct.unpack("<{}d".format(count), buf))

    n_limbs = precision_bits // 64
    rec_fmt = struct.Struct("<iq" + "Q" * n_limbs)
    out = []
    for off in range(0, len(buf), size):
        fields = rec_fmt.unpack_from(buf, off)
        kind, exp = fields[0], fields[1]
        limbs = fields[2:]
        ak = abs(kind)
        if ak == _MPFR_ZERO_KIND:
            out.append(fractions.Fraction(0) if as_fraction else (-0.0 if kind < 0 else 0.0))
        elif ak == _MPFR_INF_KIND:
            if as_fraction:
                raise ValueError("cannot represent infinity as Fraction")
            out.append(float("-inf") if kind < 0 else float("inf"))
        elif ak == _MPFR_NAN_KIND:
            if as_fraction:
                raise ValueError("cannot represent NaN as Fraction")
            out.append(float("nan"))
        elif ak == _MPFR_REGULAR_KIND:
            man = 0
            for k in range(n_limbs - 1, -1, -1):
                man = (man << 64) | limbs[k]
            shift = exp - precision_bits
            if as_fraction:
                val = (
                    fractions.Fraction(man << shift, 1)
                    if shift >= 0
                    else fractions.Fraction(man, 1 << (-shift))
                )
                out.append(-val if kind < 0 else val)
            else:
                # Top 53 bits for clean finite float conversion even at huge exponents
                top53 = man >> (precision_bits - 53)
                try:
                    f = math.ldexp(float(top53), exp - 53)
                except OverflowError:
                    f = float("inf")
                out.append(-f if kind < 0 else f)
        else:
            raise ValueError("invalid MPFR wire kind {}".format(kind))
    return out


# ---------------------------------------------------------------------------
# `.sdpxb` binary conic format reader / writer
# ---------------------------------------------------------------------------

def _extract_csc(mat):
    """Return `(m, n, colptr, rowval, nzval)` from scipy CSC matrix or 5-tuple."""
    if hasattr(mat, "tocsc") and hasattr(mat, "indptr"):
        csc = mat.tocsc()
        csc.sort_indices()
        m, n = csc.shape
        return int(m), int(n), csc.indptr, csc.indices, csc.data
    if isinstance(mat, tuple) and len(mat) == 5:
        m, n, colptr, rowval, nzval = mat
        return int(m), int(n), colptr, rowval, nzval
    raise TypeError("matrix must be a scipy.sparse CSC matrix or (m, n, colptr, rowval, nzval) tuple")


def _pack_indices(arr, use_u32):
    if _np is not None:
        dtype = "<u4" if use_u32 else "<u8"
        return _np.ascontiguousarray(arr, dtype=dtype).tobytes()
    vals = list(arr)
    fmt = "<{}I".format(len(vals)) if use_u32 else "<{}Q".format(len(vals))
    return struct.pack(fmt, *vals)


def _pack_scalars(arr, precision_bits, wire_scalars):
    if wire_scalars:
        return encode_wire(arr, precision_bits)
    return encode_wire(arr, 53)


def write_sdpxb(
    path,
    P,
    q,
    A,
    b,
    cones,
    sampled=None,
    settings=None,
    index_u32=True,
    precision_bits=53,
    wire_scalars=False,
):
    """Write a conic problem to SDPX's compact binary `.sdpxb` format.

    Parameters
    ----------
    path : str or path-like
        Output `.sdpxb` file path.
    P, A : scipy.sparse.csc_matrix or (m, n, colptr, rowval, nzval)
        Quadratic objective (upper triangular, `n x n`) and constraint (`m x n`) matrices.
    q, b : 1D array-like
        Objective and RHS vectors of lengths `n` and `m`.
    cones : sequence of Cone
        Ordered cone descriptors (e.g. `[ZeroCone(2), PSDTriangleCone(10)]`).
    sampled : sequence of SampledBlock, optional
        Factor-authoritative sampled PSD blocks.
    settings : dict, optional
        Optional settings JSON dict (same schema as conic JSON `settings`).
    index_u32 : bool, default True
        Store CSC indices as `u32` when all dimensions/nnz fit in 32 bits.
    precision_bits : int, default 53
        Target wire precision when `wire_scalars=True`.
    wire_scalars : bool, default False
        If False, store raw IEEE-754 `f64` (8 bytes/scalar; loadable into any
        solver precision). If True, store canonical SDPX binary wire scalars
        for exact lossless `precision_bits` MPFR input.
    """
    pm, pn, p_cp, p_ri, p_nz = _extract_csc(P)
    am, an, a_cp, a_ri, a_nz = _extract_csc(A)
    n = len(q)
    m = len(b)
    if pm != n or pn != n or am != m or an != n:
        raise ValueError("inconsistent P/q/A/b dimensions")
    nnz_p = len(p_nz)
    nnz_a = len(a_nz)
    if len(p_cp) != n + 1 or len(p_ri) != nnz_p or len(a_cp) != n + 1 or len(a_ri) != nnz_a:
        raise ValueError("inconsistent CSC array lengths")

    use_u32 = bool(index_u32) and max(n, m, nnz_p, nnz_a) <= 0xFFFFFFFF
    sampled = list(sampled) if sampled else []
    settings_bytes = b""
    if settings is not None:
        settings_bytes = json.dumps(settings).encode("utf-8")

    flags = 0
    if use_u32:
        flags |= _SDPXB_FLAG_INDEX_U32
    if wire_scalars:
        flags |= _SDPXB_FLAG_SCALAR_WIRE
        s_bytes = wire_size(precision_bits)
        s_tag = wire_tag(precision_bits)
    else:
        s_bytes = 8
        s_tag = 0
    if settings_bytes:
        flags |= _SDPXB_FLAG_HAS_SETTINGS
    if sampled:
        flags |= _SDPXB_FLAG_HAS_SAMPLED

    header = struct.pack(
        "<8sIIQQQQQQQQ",
        SDPXB_MAGIC,
        flags,
        s_bytes,
        s_tag,
        n,
        m,
        nnz_p,
        nnz_a,
        len(cones),
        len(sampled),
        len(settings_bytes),
    )

    with open(str(path), "wb") as f:
        f.write(header)
        for c in cones:
            f.write(struct.pack("<IIQ", c.kind, c.aux, c.dim))
            if c.alpha:
                f.write(_pack_scalars(c.alpha, precision_bits, wire_scalars))
        f.write(_pack_indices(p_cp, use_u32))
        f.write(_pack_indices(p_ri, use_u32))
        f.write(_pack_scalars(p_nz, precision_bits, wire_scalars))
        f.write(_pack_scalars(q, precision_bits, wire_scalars))
        f.write(_pack_indices(a_cp, use_u32))
        f.write(_pack_indices(a_ri, use_u32))
        f.write(_pack_scalars(a_nz, precision_bits, wire_scalars))
        f.write(_pack_scalars(b, precision_bits, wire_scalars))
        for blk in sampled:
            f.write(
                struct.pack(
                    "<QQQQQ",
                    blk.row_start,
                    blk.column_start,
                    blk.dim,
                    blk.basis_rows,
                    blk.basis_cols,
                )
            )
            f.write(_pack_scalars(blk.basis, precision_bits, wire_scalars))
            f.write(_pack_scalars(blk.weights, precision_bits, wire_scalars))
        if settings_bytes:
            f.write(settings_bytes)


def read_sdpxb(path, as_fraction=False):
    """Read a `.sdpxb` binary conic file into a Python dict."""
    with open(str(path), "rb") as f:
        data = f.read()
    if len(data) < 80 or data[:8] != SDPXB_MAGIC:
        raise ValueError("not a valid .sdpxb file")
    (
        _magic,
        flags,
        s_bytes,
        s_tag,
        n,
        m,
        nnz_p,
        nnz_a,
        cone_count,
        sampled_count,
        settings_len,
    ) = struct.unpack_from("<8sIIQQQQQQQQ", data, 0)
    use_u32 = bool(flags & _SDPXB_FLAG_INDEX_U32)
    is_wire = bool(flags & _SDPXB_FLAG_SCALAR_WIRE)
    prec = (s_tag & ((1 << 20) - 1)) if is_wire else 53
    pos = [80]

    def take_bytes(nb):
        end = pos[0] + nb
        if end > len(data):
            raise ValueError("truncated .sdpxb file")
        chunk = data[pos[0]:end]
        pos[0] = end
        return chunk

    def take_indices(cnt):
        raw = take_bytes(cnt * (4 if use_u32 else 8))
        if _np is not None:
            return _np.frombuffer(raw, dtype="<u4" if use_u32 else "<u8").copy()
        fmt = "<{}I".format(cnt) if use_u32 else "<{}Q".format(cnt)
        return list(struct.unpack(fmt, raw))

    def take_scalars(cnt):
        raw = take_bytes(cnt * s_bytes)
        return decode_wire(raw, prec, as_fraction=as_fraction)

    cones = []
    for _ in range(cone_count):
        kind, aux, dim = struct.unpack("<IIQ", take_bytes(16))
        if kind == 5:
            alpha = tuple(take_scalars(1))
        elif kind == 6:
            alpha = tuple(take_scalars(aux))
        else:
            alpha = ()
        cones.append(Cone(kind, dim, aux, alpha))

    p_cp = take_indices(n + 1)
    p_ri = take_indices(nnz_p)
    p_nz = take_scalars(nnz_p)
    q = take_scalars(n)
    a_cp = take_indices(n + 1)
    a_ri = take_indices(nnz_a)
    a_nz = take_scalars(nnz_a)
    b = take_scalars(m)

    sampled = []
    for _ in range(sampled_count):
        rs, cs, dim, br, bc = struct.unpack("<QQQQQ", take_bytes(40))
        basis = take_scalars(br * bc)
        weights = take_scalars((dim * (dim + 1) // 2) * bc)
        sampled.append(SampledBlock(rs, cs, dim, br, bc, basis, weights))

    settings = None
    if settings_len > 0:
        settings = json.loads(take_bytes(settings_len).decode("utf-8"))

    if pos[0] != len(data):
        raise ValueError("unexpected trailing bytes in .sdpxb file")

    return {
        "n": n,
        "m": m,
        "precision_bits": prec,
        "wire_scalars": is_wire,
        "P": (n, n, p_cp, p_ri, p_nz),
        "q": q,
        "A": (m, n, a_cp, a_ri, a_nz),
        "b": b,
        "cones": cones,
        "sampled": sampled,
        "settings": settings,
    }


# ---------------------------------------------------------------------------
# ctypes bindings to libsdpx (include/sdpx.h, ABI v4)
# ---------------------------------------------------------------------------

class _SdpxScalars(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("count", ctypes.c_uint64),
        ("f64", ctypes.POINTER(ctypes.c_double)),
        ("decimal", ctypes.POINTER(ctypes.c_char_p)),
    ]


class _SdpxCsc(ctypes.Structure):
    _fields_ = [
        ("rows", ctypes.c_uint64),
        ("cols", ctypes.c_uint64),
        ("nnz", ctypes.c_uint64),
        ("colptr", ctypes.POINTER(ctypes.c_uint64)),
        ("rowval", ctypes.POINTER(ctypes.c_uint64)),
        ("values", _SdpxScalars),
    ]


class _SdpxCone(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("dim", ctypes.c_uint64),
        ("alpha", _SdpxScalars),
    ]


class _SdpxSampledBlock(ctypes.Structure):
    _fields_ = [
        ("row_start", ctypes.c_uint64),
        ("column_start", ctypes.c_uint64),
        ("dim", ctypes.c_uint64),
        ("basis_rows", ctypes.c_uint64),
        ("basis_cols", ctypes.c_uint64),
        ("basis", _SdpxScalars),
        ("weights", _SdpxScalars),
    ]


class _SdpxSettings(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("struct_size", ctypes.c_uint32),
        ("precision_bits", ctypes.c_uint32),
        ("max_iter", ctypes.c_uint32),
        ("verbose", ctypes.c_uint32),
        ("preprocessing_flags", ctypes.c_uint32),
        ("max_threads", ctypes.c_uint32),
        ("kkt_form", ctypes.c_uint32),
        ("reserved_0", ctypes.c_uint32),
        ("time_limit", ctypes.c_double),
        ("tol_gap_abs", ctypes.c_char_p),
        ("tol_gap_rel", ctypes.c_char_p),
        ("tol_feas", ctypes.c_char_p),
        ("tol_infeas_abs", ctypes.c_char_p),
        ("tol_infeas_rel", ctypes.c_char_p),
    ]


class _SdpxInfo(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("struct_size", ctypes.c_uint32),
        ("status", ctypes.c_uint32),
        ("iterations", ctypes.c_uint32),
        ("working_bits", ctypes.c_uint32),
        ("backend_threads", ctypes.c_uint32),
        ("cone_threads", ctypes.c_uint32),
        ("kkt_form", ctypes.c_uint32),
        ("reserved_0", ctypes.c_uint32),
        ("n", ctypes.c_uint64),
        ("m", ctypes.c_uint64),
        ("solve_time", ctypes.c_double),
        ("objective", ctypes.c_double),
        ("dual_objective", ctypes.c_double),
        ("primal_residual", ctypes.c_double),
        ("dual_residual", ctypes.c_double),
        ("gap_abs", ctypes.c_double),
        ("gap_rel", ctypes.c_double),
    ]


_CACHED_LIB = {}


def load_library(lib_path=None):
    """Load and bind `libsdpx` shared library (auto-searching repo/env paths)."""
    key = str(lib_path) if lib_path else ""
    if key in _CACHED_LIB:
        return _CACHED_LIB[key]

    candidates = []
    if lib_path:
        candidates.append(str(lib_path))
    env_path = os.environ.get("SDPX_LIB_PATH")
    if env_path:
        candidates.append(env_path)

    sys_name = platform.system()
    if sys_name == "Darwin":
        lib_names = ["libsdpx.dylib"]
    elif sys_name == "Windows":
        lib_names = ["sdpx.dll", "libsdpx.dll"]
    else:
        lib_names = ["libsdpx.so"]

    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    for base in (
        os.path.join(root, "target", "release"),
        os.path.join(root, "target", "debug"),
        here,
        root,
    ):
        for name in lib_names:
            candidates.append(os.path.join(base, name))

    lib = None
    last_err = None
    for cand in candidates:
        if os.path.exists(cand):
            try:
                lib = ctypes.CDLL(cand)
                break
            except OSError as exc:
                last_err = exc
    if lib is None:
        for name in lib_names:
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError as exc:
                last_err = exc
    if lib is None:
        raise OSError(
            "Could not load libsdpx (set SDPX_LIB_PATH or build `cargo build --release -p sdpx-ffi`): {}".format(
                last_err
            )
        )

    c_void_p = ctypes.c_void_p
    c_void_pp = ctypes.POINTER(ctypes.c_void_p)
    c_i32 = ctypes.c_int32
    c_u32 = ctypes.c_uint32
    c_u64 = ctypes.c_uint64
    c_char_p = ctypes.c_char_p

    lib.sdpx_default_settings_v4.argtypes = [ctypes.POINTER(_SdpxSettings)]
    lib.sdpx_default_settings_v4.restype = c_i32

    lib.sdpx_wire_info.argtypes = [c_u32, ctypes.POINTER(c_u64), ctypes.POINTER(c_u32)]
    lib.sdpx_wire_info.restype = c_i32

    lib.sdpx_prepare.argtypes = [
        ctypes.POINTER(_SdpxCsc),
        ctypes.POINTER(_SdpxScalars),
        ctypes.POINTER(_SdpxCsc),
        ctypes.POINTER(_SdpxScalars),
        ctypes.POINTER(_SdpxCone),
        c_u64,
        ctypes.POINTER(_SdpxSettings),
        c_void_pp,
    ]
    lib.sdpx_prepare.restype = c_i32

    lib.sdpx_prepare_sampled.argtypes = [
        ctypes.POINTER(_SdpxCsc),
        ctypes.POINTER(_SdpxScalars),
        ctypes.POINTER(_SdpxCsc),
        ctypes.POINTER(_SdpxScalars),
        ctypes.POINTER(_SdpxCone),
        c_u64,
        ctypes.POINTER(_SdpxSettings),
        ctypes.POINTER(_SdpxSampledBlock),
        c_u64,
        c_void_pp,
    ]
    lib.sdpx_prepare_sampled.restype = c_i32

    lib.sdpx_prepare_file.argtypes = [c_char_p, ctypes.POINTER(_SdpxSettings), c_void_pp]
    lib.sdpx_prepare_file.restype = c_i32

    lib.sdpx_set_checkpoint.argtypes = [c_void_p, c_char_p, c_u32]
    lib.sdpx_set_checkpoint.restype = c_i32

    lib.sdpx_set_restart.argtypes = [c_void_p, c_char_p]
    lib.sdpx_set_restart.restype = c_i32

    lib.sdpx_warm_start_from.argtypes = [c_void_p, c_void_p]
    lib.sdpx_warm_start_from.restype = c_i32

    lib.sdpx_solve.argtypes = [c_void_p]
    lib.sdpx_solve.restype = c_i32

    lib.sdpx_update.argtypes = [
        c_void_p,
        ctypes.POINTER(_SdpxScalars),
        ctypes.POINTER(_SdpxScalars),
    ]
    lib.sdpx_update.restype = c_i32

    lib.sdpx_get_info.argtypes = [c_void_p, ctypes.POINTER(_SdpxInfo)]
    lib.sdpx_get_info.restype = c_i32

    lib.sdpx_get_solver_name.argtypes = [c_void_p, ctypes.c_char_p, c_u64, ctypes.POINTER(c_u64)]
    lib.sdpx_get_solver_name.restype = c_i32

    lib.sdpx_result_f64.argtypes = [
        c_void_p,
        ctypes.POINTER(ctypes.c_double),
        c_u64,
        ctypes.POINTER(c_u64),
    ]
    lib.sdpx_result_f64.restype = c_i32

    lib.sdpx_result_decimal.argtypes = [c_void_p, ctypes.c_char_p, c_u64, ctypes.POINTER(c_u64)]
    lib.sdpx_result_decimal.restype = c_i32

    lib.sdpx_result_wire.argtypes = [
        c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        c_u64,
        ctypes.POINTER(c_u64),
    ]
    lib.sdpx_result_wire.restype = c_i32

    lib.sdpx_last_error.argtypes = [ctypes.c_char_p, c_u64]
    lib.sdpx_last_error.restype = c_u64

    lib.sdpx_destroy.argtypes = [c_void_p]
    lib.sdpx_destroy.restype = c_i32

    _CACHED_LIB[key] = lib
    return lib


def _check(lib, code):
    if code == 0:
        return
    need = lib.sdpx_last_error(None, 0)
    buf = ctypes.create_string_buffer(max(need, 1))
    lib.sdpx_last_error(buf, len(buf))
    raise SdpxError(code, buf.value.decode("utf-8", errors="replace"))


def _make_scalars(values, precision_bits, keepalive):
    """Build `_SdpxScalars` without unnecessary copies.

    Accepts:
    - `(bytes_or_bytearray, count)` or `bytes`/`bytearray` (canonical wire bytes, kind=2)
    - NumPy float64 array (zero-copy C pointer, kind=0)
    - sequence of `str` (decimal strings, kind=1)
    - sequence of `float`/`int` (kind=0)
    - sequence of `Decimal`/`Fraction`/`mpmath.mpf` (binary wire bytes, kind=2)
    """
    sc = _SdpxScalars()
    if isinstance(values, (bytes, bytearray)):
        wsize = wire_size(precision_bits)
        if len(values) % wsize != 0:
            raise ValueError("wire buffer length does not match precision width")
        count = len(values) // wsize
        buf = (ctypes.c_ubyte * len(values)).from_buffer_copy(values) if isinstance(values, bytes) else (ctypes.c_ubyte * len(values)).from_buffer(values)
        keepalive.append(buf)
        sc.kind = 2
        sc.reserved = wsize
        sc.count = count
        sc.f64 = None
        sc.decimal = ctypes.cast(buf, ctypes.POINTER(ctypes.c_char_p))
        return sc

    if _np is not None and isinstance(values, _np.ndarray):
        kind = values.dtype.kind
        # Keep the zero-copy binary64 path for actual floating-point arrays,
        # for 53-bit solves, and for <=32-bit integer arrays (exact in f64).
        if kind == "f" or (kind in ("i", "u") and (precision_bits == 53 or values.dtype.itemsize <= 4)):
            arr = _np.ascontiguousarray(values, dtype=ctypes.c_double)
            keepalive.append(arr)
            sc.kind = 0
            sc.reserved = 0
            sc.count = arr.size
            sc.f64 = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if arr.size else None
            sc.decimal = None
            return sc
        if kind in ("i", "u") and precision_bits > 53:
            # 64-bit integer arrays can exceed 53 bits of precision; encode losslessly.
            raw = encode_wire(values.ravel().tolist(), precision_bits)
            return _make_scalars(raw, precision_bits, keepalive)

    seq = list(values)
    count = len(seq)
    if count == 0:
        sc.kind = 0
        sc.reserved = 0
        sc.count = 0
        sc.f64 = None
        sc.decimal = None
        return sc

    # Classify the entire sequence so a leading int/float never downgrades
    # later Decimal/Fraction/str/mpf/wide-int entries to binary64.
    if all(isinstance(x, str) for x in seq):
        enc = [s.encode("utf-8") for s in seq]
        arr = (ctypes.c_char_p * count)(*enc)
        keepalive.extend((enc, arr))
        sc.kind = 1
        sc.reserved = 0
        sc.count = count
        sc.f64 = None
        sc.decimal = arr
        return sc

    if precision_bits > 53:
        needs_wire = False
        for x in seq:
            if isinstance(x, (str, decimal.Decimal, fractions.Fraction)) or hasattr(x, "_mpf_"):
                needs_wire = True
                break
            if isinstance(x, numbers.Integral) and not isinstance(x, bool):
                if abs(int(x)) > (1 << 53):
                    needs_wire = True
                    break
            elif isinstance(x, (float, bool)) or (_np is not None and isinstance(x, _np.floating)):
                continue
            else:
                raise TypeError(
                    "unsupported scalar type {!r} for {}-bit SDPX input".format(
                        type(x).__name__, precision_bits
                    )
                )
        if needs_wire:
            raw = encode_wire(seq, precision_bits)
            return _make_scalars(raw, precision_bits, keepalive)

    if _np is not None:
        arr = _np.ascontiguousarray(seq, dtype=ctypes.c_double)
        keepalive.append(arr)
        sc.kind = 0
        sc.reserved = 0
        sc.count = arr.size
        sc.f64 = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        sc.decimal = None
        return sc

    arr = (ctypes.c_double * count)(*[float(x) for x in seq])
    keepalive.append(arr)
    sc.kind = 0
    sc.reserved = 0
    sc.count = count
    sc.f64 = arr
    sc.decimal = None
    return sc


def _make_u64_ptr(arr, keepalive):
    if _np is not None:
        a = _np.ascontiguousarray(arr, dtype=_np.uint64)
        keepalive.append(a)
        return a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if a.size else None
    seq = list(arr)
    if not seq:
        return None
    buf = (ctypes.c_uint64 * len(seq))(*[int(x) for x in seq])
    keepalive.append(buf)
    return buf


def _make_csc(mat, precision_bits, keepalive):
    m, n, colptr, rowval, nzval = _extract_csc(mat)
    csc = _SdpxCsc()
    csc.rows = m
    csc.cols = n
    csc.values = _make_scalars(nzval, precision_bits, keepalive)
    csc.nnz = csc.values.count
    csc.colptr = _make_u64_ptr(colptr, keepalive)
    csc.rowval = _make_u64_ptr(rowval, keepalive)
    return csc


def _build_settings(
    lib,
    precision_bits=53,
    max_iter=200,
    verbose=False,
    ruiz=True,
    presolve=True,
    max_threads=1,
    kkt_form=0,
    time_limit=None,
    tol_gap_abs=None,
    tol_gap_rel=None,
    tol_feas=None,
    tol_infeas_abs=None,
    tol_infeas_rel=None,
    keepalive=None,
):
    s = _SdpxSettings()
    _check(lib, lib.sdpx_default_settings_v4(ctypes.byref(s)))
    s.precision_bits = int(precision_bits)
    s.max_iter = int(max_iter)
    s.verbose = 1 if verbose else 0
    flags = 0
    if ruiz:
        flags |= SDPX_PREPROCESS_RUIZ
    if presolve:
        flags |= SDPX_PREPROCESS_PRESOLVE
    s.preprocessing_flags = flags
    s.max_threads = int(max_threads)
    if isinstance(kkt_form, str):
        kkt_map = {"auto": 0, "augmented": 1, "condensed": 2}
        kkt_form = kkt_map[kkt_form]
    s.kkt_form = int(kkt_form)
    if time_limit is not None:
        s.time_limit = float(time_limit)

    def opt_str(val):
        if val is None:
            return None
        b = str(val).encode("utf-8")
        if keepalive is not None:
            keepalive.append(b)
        return b

    s.tol_gap_abs = opt_str(tol_gap_abs)
    s.tol_gap_rel = opt_str(tol_gap_rel)
    s.tol_feas = opt_str(tol_feas)
    s.tol_infeas_abs = opt_str(tol_infeas_abs)
    s.tol_infeas_rel = opt_str(tol_infeas_rel)
    return s


class Solver(object):
    """High-performance zero-copy SDPX solver handle backed by `libsdpx`."""

    def __init__(
        self,
        P,
        q,
        A,
        b,
        cones,
        sampled=None,
        lib_path=None,
        precision_bits=53,
        max_iter=200,
        verbose=False,
        ruiz=True,
        presolve=True,
        max_threads=1,
        kkt_form=0,
        time_limit=None,
        tol_gap_abs=None,
        tol_gap_rel=None,
        tol_feas=None,
        tol_infeas_abs=None,
        tol_infeas_rel=None,
    ):
        self._lib = load_library(lib_path)
        self._handle = ctypes.c_void_p()
        self._precision_bits = int(precision_bits)
        keepalive = []

        settings = _build_settings(
            self._lib,
            precision_bits=precision_bits,
            max_iter=max_iter,
            verbose=verbose,
            ruiz=ruiz,
            presolve=presolve,
            max_threads=max_threads,
            kkt_form=kkt_form,
            time_limit=time_limit,
            tol_gap_abs=tol_gap_abs,
            tol_gap_rel=tol_gap_rel,
            tol_feas=tol_feas,
            tol_infeas_abs=tol_infeas_abs,
            tol_infeas_rel=tol_infeas_rel,
            keepalive=keepalive,
        )
        c_p = _make_csc(P, precision_bits, keepalive)
        c_q = _make_scalars(q, precision_bits, keepalive)
        c_a = _make_csc(A, precision_bits, keepalive)
        c_b = _make_scalars(b, precision_bits, keepalive)

        cone_list = list(cones)
        c_cones = (_SdpxCone * len(cone_list))()
        for idx, c in enumerate(cone_list):
            c_cones[idx].kind = c.kind
            c_cones[idx].reserved = c.aux if c.kind == 8 else 0
            c_cones[idx].dim = c.dim
            c_cones[idx].alpha = _make_scalars(c.alpha, precision_bits, keepalive)

        if sampled:
            blk_list = list(sampled)
            c_blks = (_SdpxSampledBlock * len(blk_list))()
            for idx, blk in enumerate(blk_list):
                c_blks[idx].row_start = blk.row_start
                c_blks[idx].column_start = blk.column_start
                c_blks[idx].dim = blk.dim
                c_blks[idx].basis_rows = blk.basis_rows
                c_blks[idx].basis_cols = blk.basis_cols
                c_blks[idx].basis = _make_scalars(blk.basis, precision_bits, keepalive)
                c_blks[idx].weights = _make_scalars(blk.weights, precision_bits, keepalive)
            rc = self._lib.sdpx_prepare_sampled(
                ctypes.byref(c_p),
                ctypes.byref(c_q),
                ctypes.byref(c_a),
                ctypes.byref(c_b),
                c_cones,
                len(cone_list),
                ctypes.byref(settings),
                c_blks,
                len(blk_list),
                ctypes.byref(self._handle),
            )
        else:
            rc = self._lib.sdpx_prepare(
                ctypes.byref(c_p),
                ctypes.byref(c_q),
                ctypes.byref(c_a),
                ctypes.byref(c_b),
                c_cones,
                len(cone_list),
                ctypes.byref(settings),
                ctypes.byref(self._handle),
            )
        _check(self._lib, rc)

    @classmethod
    def from_sdpxb(cls, path, lib_path=None, **settings_kwargs):
        """Construct a solver by loading a `.sdpxb` file directly in Rust."""
        obj = cls.__new__(cls)
        obj._lib = load_library(lib_path)
        obj._handle = ctypes.c_void_p()
        obj._precision_bits = int(settings_kwargs.get("precision_bits", 53))
        keepalive = []
        settings = _build_settings(obj._lib, keepalive=keepalive, **settings_kwargs)
        rc = obj._lib.sdpx_prepare_file(
            str(path).encode("utf-8"), ctypes.byref(settings), ctypes.byref(obj._handle)
        )
        _check(obj._lib, rc)
        return obj

    def close(self):
        if getattr(self, "_handle", None) and self._handle.value:
            handle = self._handle
            self._handle = ctypes.c_void_p()
            _check(self._lib, self._lib.sdpx_destroy(handle))

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def solve(self):
        """Run the interior-point solver and return `info()`."""
        _check(self._lib, self._lib.sdpx_solve(self._handle))
        return self.info()

    def update(self, q, b):
        """Update `q` and `b` in place on the prepared solver (requires `presolve=False` to guarantee reuse)."""
        keepalive = []
        c_q = _make_scalars(q, self._precision_bits, keepalive)
        c_b = _make_scalars(b, self._precision_bits, keepalive)
        _check(self._lib, self._lib.sdpx_update(self._handle, ctypes.byref(c_q), ctypes.byref(c_b)))

    def set_checkpoint(self, path, every=10):
        """Write accepted iterates to `path` every `every` iterations and at solve completion."""
        c_path = None if path is None else str(path).encode("utf-8")
        _check(self._lib, self._lib.sdpx_set_checkpoint(self._handle, c_path, int(every)))

    def set_restart(self, path):
        """Configure and validate file-based restart / append-cone warm start (`path=None` clears)."""
        c_path = None if path is None else str(path).encode("utf-8")
        _check(self._lib, self._lib.sdpx_set_restart(self._handle, c_path))

    def warm_start_from(self, src):
        """Zero-disk in-memory warm start from `src`'s last solved iterate.

        Pass `self` after `update(q, b)` for fast 2D angle scans, or pass a
        previous `Solver` handle when appending new cones in active-set loops.
        """
        _check(self._lib, self._lib.sdpx_warm_start_from(self._handle, src._handle))

    def info(self):
        """Return solver status and summary statistics as a dict."""
        raw = _SdpxInfo()
        _check(self._lib, self._lib.sdpx_get_info(self._handle, ctypes.byref(raw)))
        return {
            "status_code": raw.status,
            "status": STATUS_NAMES.get(raw.status, "Unknown({})".format(raw.status)),
            "iterations": raw.iterations,
            "working_bits": raw.working_bits,
            "backend_threads": raw.backend_threads,
            "cone_threads": raw.cone_threads,
            "kkt_form": "condensed" if raw.kkt_form == 2 else "augmented",
            "n": raw.n,
            "m": raw.m,
            "solve_time": raw.solve_time,
            "objective": raw.objective,
            "dual_objective": raw.dual_objective,
            "primal_residual": raw.primal_residual,
            "dual_residual": raw.dual_residual,
            "gap_abs": raw.gap_abs,
            "gap_rel": raw.gap_rel,
        }

    def result_f64(self):
        """Return solved `(x, z, s)` and scalar summary as float64 arrays/floats."""
        info = self.info()
        n, m = info["n"], info["m"]
        req = ctypes.c_uint64()
        _check(self._lib, self._lib.sdpx_result_f64(self._handle, None, 0, ctypes.byref(req)))
        total = req.value
        if _np is not None:
            buf = _np.empty(total, dtype=_np.float64)
            _check(
                self._lib,
                self._lib.sdpx_result_f64(
                    self._handle,
                    buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                    total,
                    ctypes.byref(req),
                ),
            )
            x, z, s = buf[:n].copy(), buf[n:n + m].copy(), buf[n + m:n + 2 * m].copy()
            tail = buf[n + 2 * m:]
        else:
            buf = (ctypes.c_double * total)()
            _check(self._lib, self._lib.sdpx_result_f64(self._handle, buf, total, ctypes.byref(req)))
            vals = list(buf)
            x, z, s = vals[:n], vals[n:n + m], vals[n + m:n + 2 * m]
            tail = vals[n + 2 * m:]
        return {
            "x": x,
            "z": z,
            "s": s,
            "objective": float(tail[0]),
            "dual_objective": float(tail[1]),
            "primal_residual": float(tail[2]),
            "dual_residual": float(tail[3]),
            "gap_abs": float(tail[4]),
            "gap_rel": float(tail[5]),
        }

    def result_wire(self, as_fraction=True):
        """Return lossless binary-wire solution decoded at full working precision.

        For MPFR precisions (`precision_bits > 53`), defaults to `as_fraction=True`
        so finite results are returned as exact `fractions.Fraction` values without
        truncation; pass `as_fraction=False` for a fast top-53-bit `float` view.
        For `precision_bits == 53`, returns `float64` values directly.
        """
        info = self.info()
        n, m = info["n"], info["m"]
        req = ctypes.c_uint64()
        _check(self._lib, self._lib.sdpx_result_wire(self._handle, None, 0, ctypes.byref(req)))
        raw = (ctypes.c_uint8 * req.value)()
        _check(self._lib, self._lib.sdpx_result_wire(self._handle, raw, req.value, ctypes.byref(req)))
        vals = decode_wire(bytes(raw), self._precision_bits, as_fraction=as_fraction)
        return {
            "x": vals[:n],
            "z": vals[n:n + m],
            "s": vals[n + m:n + 2 * m],
            "objective": vals[n + 2 * m],
            "dual_objective": vals[n + 2 * m + 1],
            "primal_residual": vals[n + 2 * m + 2],
            "dual_residual": vals[n + 2 * m + 3],
            "gap_abs": vals[n + 2 * m + 4],
            "gap_rel": vals[n + 2 * m + 5],
        }


def solve_angle_scan(P, q_sequence, A, b, cones, **solver_kwargs):
    """Solve a sequence of problems sharing `(P, A, b, cones)` with varying `q`
    (e.g. a 2D angle scan) using a single solver handle and zero-disk warm starts.

    Automatically sets `presolve=False` so `update(q, b)` is guaranteed reusable.
    Returns a list of `(info, result_f64)` tuples.
    """
    q_list = list(q_sequence)
    if not q_list:
        return []
    kwargs = dict(solver_kwargs)
    kwargs["presolve"] = False
    results = []
    with Solver(P, q_list[0], A, b, cones, **kwargs) as solver:
        info = solver.solve()
        results.append((info, solver.result_f64()))
        for q_next in q_list[1:]:
            solver.update(q_next, b)
            solver.warm_start_from(solver)
            info = solver.solve()
            results.append((info, solver.result_f64()))
    return results
