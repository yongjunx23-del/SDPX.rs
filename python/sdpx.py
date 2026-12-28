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

    with sdpx.Solver(P, q, A, b, cones, precision_bits=53, presolve=False) as s:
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

import collections
import collections.abc
import ctypes
import re
import decimal
import fractions
import json
import math
import numbers
import operator
import os
import platform
import struct
import sys
import tempfile

try:
    import numpy as _np
except ImportError:
    _np = None

# ---------------------------------------------------------------------------
# Constants matching include/sdpx.h and crates/solver/src/solver/default/binary.rs
# ---------------------------------------------------------------------------

SDPX_ABI_VERSION = 5
SDPX_PREPROCESS_RUIZ = 1
SDPX_PREPROCESS_PRESOLVE = 2
SDPX_PREPROCESS_CHORDAL = 4
SDPX_PREPROCESS_ALL = 7

SDPXB_MAGIC = b"SDPXB\x00\x01\x00"
_SDPXB_FLAG_INDEX_U32 = 1 << 0
_SDPXB_FLAG_SCALAR_WIRE = 1 << 1
_SDPXB_FLAG_HAS_SETTINGS = 1 << 2
_SDPXB_FLAG_HAS_SAMPLED = 1 << 3
_SDPXB_FLAG_HAS_SAMPLED_META = 1 << 4
_SDPXB_ALL_FLAGS = (
    _SDPXB_FLAG_INDEX_U32
    | _SDPXB_FLAG_SCALAR_WIRE
    | _SDPXB_FLAG_HAS_SETTINGS
    | _SDPXB_FLAG_HAS_SAMPLED
    | _SDPXB_FLAG_HAS_SAMPLED_META
)
_SDPXB_MAX_JSON_BYTES = 16 * 1024 * 1024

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

    __slots__ = ("kind", "dim", "aux")

    def __init__(self, kind, dim, aux=0):
        self.kind = int(kind)
        if self.kind not in (0, 1, 2, 3, 7, 8):
            raise ValueError("unsupported cone kind {}".format(kind))
        self.dim = int(dim)
        self.aux = int(aux)

    def __repr__(self):
        return "Cone(kind={}, dim={}, aux={})".format(
            self.kind, self.dim, self.aux
        )


def ZeroCone(dim):
    return Cone(0, dim)


def NonnegativeCone(dim):
    return Cone(1, dim)


def SecondOrderCone(dim):
    return Cone(2, dim)


def PSDTriangleCone(dim):
    return Cone(3, dim)


def OpRelEntropyCone(dim):
    return Cone(7, dim)


def OpRelEntropyLimitCone(dim, rank):
    return Cone(8, dim, rank)


class SampledBlock(object):
    """Factor-authoritative sampled PSD block descriptor."""

    __slots__ = ("row_start", "column_start", "dim", "basis_rows", "basis_cols", "basis", "weights")

    def __init__(self, row_start, column_start, dim, basis_rows, basis_cols, basis, weights):
        self.row_start = _exact_int(row_start, "sampled row_start")
        self.column_start = _exact_int(column_start, "sampled column_start")
        self.dim = _exact_int(dim, "sampled dim")
        self.basis_rows = _exact_int(basis_rows, "sampled basis_rows")
        self.basis_cols = _exact_int(basis_cols, "sampled basis_cols")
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

    if _np is not None and isinstance(value, _np.floating) and value.dtype.itemsize > 8:
        raise TypeError(
            "extended-precision NumPy float {!r} ({} bytes) would silently narrow to float64; "
            "pass exact Fraction/Decimal/str or canonical wire bytes instead".format(
                value.dtype, value.dtype.itemsize
            )
        )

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


_STRICT_DECIMAL_RE = re.compile(
    r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$", re.ASCII
)


def _reject_extended_numpy_float(value):
    if _np is None:
        return
    if isinstance(value, _np.ndarray):
        if value.dtype.kind == "f" and value.dtype.itemsize > 8:
            raise TypeError(
                "extended-precision NumPy float array {!r} ({} bytes/element) would silently "
                "narrow to float64; pass exact Fraction/Decimal/str or canonical wire bytes instead".format(
                    value.dtype, value.dtype.itemsize
                )
            )
        if value.dtype == object:
            for x in value.flat:
                _reject_extended_numpy_float(x)
    elif isinstance(value, (collections.abc.Sequence, set, frozenset)) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        for x in value:
            _reject_extended_numpy_float(x)
    elif isinstance(value, _np.floating) and value.dtype.itemsize > 8:
        raise TypeError(
            "extended-precision NumPy float {!r} ({} bytes) would silently narrow to float64; "
            "pass exact Fraction/Decimal/str or canonical wire bytes instead".format(
                value.dtype, value.dtype.itemsize
            )
        )


def _reject_extended_numpy_in_sequence(seq):
    if _np is None:
        return
    for x in seq:
        _reject_extended_numpy_float(x)


def _reject_json_constant(token):
    raise ValueError(f"non-standard JSON constant {token!r} is not permitted")


def _validate_sampled_meta(sampled_meta, m, precision_bits=53, wire_scalars=False):
    if isinstance(sampled_meta, (bytes, bytearray)):
        raw = bytes(sampled_meta)
        try:
            obj = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid sampled_meta UTF-8 JSON: {exc}") from exc
    elif isinstance(sampled_meta, dict):
        obj = sampled_meta
    else:
        raise TypeError("sampled_meta must be a dict or UTF-8 JSON bytes")
    if not isinstance(obj, dict):
        raise ValueError("sampled_meta must be a JSON object")
    oc = obj.get("objective_constant")
    if not isinstance(oc, str) or _STRICT_DECIMAL_RE.fullmatch(oc) is None:
        raise ValueError(
            f"sampled_meta['objective_constant'] must be a strict ASCII decimal string (got {oc!r})"
        )
    try:
        dec = decimal.Decimal(oc)
    except decimal.InvalidOperation as exc:
        raise ValueError(f"sampled_meta['objective_constant'] is not a valid decimal string: {oc!r}") from exc
    if not dec.is_finite():
        raise ValueError("sampled_meta['objective_constant'] must be finite")
    if wire_scalars and int(precision_bits) == 53:
        fval = float(oc)
        if not math.isfinite(fval):
            raise ValueError(f"sampled_meta['objective_constant'] overflows f64: {oc!r}")
        if dec != 0 and fval == 0.0:
            raise ValueError(f"sampled_meta['objective_constant'] underflows f64 to zero: {oc!r}")
    ne = obj.get("num_equalities")
    if isinstance(ne, bool) or not isinstance(ne, int) or ne < 0 or ne > m:
        raise ValueError("sampled_meta['num_equalities'] must be an int in 0..=m")
    grams = obj.get("grams")
    if not isinstance(grams, list):
        raise ValueError("sampled_meta['grams'] must be a list of gram layout objects")
    for g in grams:
        if not isinstance(g, dict):
            raise ValueError("each entry in sampled_meta['grams'] must be an object")
        for key in ("block_index", "parity", "row_start", "side"):
            v = g.get(key)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(f"sampled_meta gram field {key!r} must be a non-negative int")
    meta_bytes = json.dumps(obj, allow_nan=False).encode("utf-8")
    if len(meta_bytes) > _SDPXB_MAX_JSON_BYTES:
        raise ValueError("sampled metadata JSON exceeds 16 MiB .sdpxb limit")
    return meta_bytes


def _normalize_array_input(values, what="array", require_1d=False):
    """Reject masked NumPy arrays and unwrap ndarray subclasses to exact ndarray."""
    if _np is not None:
        if isinstance(values, _np.ma.MaskedArray):
            raise ValueError("masked arrays are not supported for {}".format(what))
        if isinstance(values, _np.ndarray):
            if type(values) is not _np.ndarray:
                values = _np.asarray(values)
            if require_1d and values.ndim != 1:
                raise ValueError(
                    "{} must be 1-dimensional, got shape {}".format(what, values.shape)
                )
    return values


def encode_wire(values, precision_bits):
    """Encode an iterable of numeric scalars into SDPX canonical LE wire bytes.

    Supports `precision_bits=53` (raw IEEE-754 float64) and MPFR multiples of
    64 (128, 256, 512, 1024, ...), accepting `float`, `int`, `Fraction`,
    `Decimal`, `mpmath.mpf`, or decimal `str`.
    """
    precision_bits = int(precision_bits)
    values = _normalize_array_input(values, "scalars", require_1d=True)
    values = _materialize_reusable(values)
    _reject_extended_numpy_float(values)
    if _np is not None and isinstance(values, _np.ndarray) and values.dtype == object:
        _reject_nested_elements(values, "scalars")
    if precision_bits == 53:
        if _np is not None:
            if isinstance(values, _np.ndarray):
                arr = _np.ascontiguousarray(values, dtype="<f8")
                return arr.tobytes()
            vals = list(values)
            _reject_extended_numpy_in_sequence(vals)
            _reject_nested_elements(vals, "scalars")
            arr = _np.ascontiguousarray(vals, dtype="<f8")
            if arr.ndim != 1 or arr.size != len(vals):
                raise ValueError(
                    "scalars must be a 1-dimensional sequence, got shape {}".format(arr.shape)
                )
            return arr.tobytes()
        vals = list(values)
        _reject_nested_elements(vals, "scalars")
        return struct.pack("<{}d".format(len(vals)), *vals)

    if precision_bits < 64 or precision_bits % 64 != 0:
        raise ValueError("precision_bits must be 53 or a positive multiple of 64")
    n_limbs = precision_bits // 64
    rec_fmt = struct.Struct("<iq" + "Q" * n_limbs)
    mask64 = (1 << 64) - 1
    out = bytearray()
    for v in values:
        if (_np is not None and isinstance(v, _np.ndarray)) or (
            isinstance(v, (collections.abc.Sequence, set, frozenset, dict))
            and not isinstance(v, (str, bytes, bytearray))
        ):
            raise ValueError("scalars must be a 1-dimensional sequence")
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


def _exact_int(x, what):
    if isinstance(x, bool):
        raise TypeError("{} must be an integer, not bool".format(what))
    try:
        return operator.index(x)
    except TypeError as exc:
        raise TypeError("{} must be an exact integer, got {!r}".format(what, x)) from exc


def _reject_nested_elements(seq, what="scalars"):
    for elem in seq:
        if (_np is not None and isinstance(elem, _np.ndarray)) or (
            isinstance(elem, (collections.abc.Sequence, set, frozenset, dict))
            and not isinstance(elem, (str, bytes, bytearray))
        ):
            raise ValueError("{} must be a 1-dimensional sequence".format(what))


def _materialize_reusable(values):
    """Ensure single-pass or custom sequence iterables are materialized once before reuse."""
    if type(values) in (list, tuple, bytes, bytearray, range):
        return values
    if type(values) is memoryview and values.ndim == 1:
        return values
    if type(values) is collections.UserList and type(values.data) in (
        list,
        tuple,
        bytes,
        bytearray,
        range,
    ):
        return values.data
    if _np is not None and type(values) is _np.ndarray:
        return values
    return list(values)


_PRIM_MEMVIEW_FORMATS = frozenset(("B", "b", "H", "h", "I", "i", "L", "l", "Q", "q", "f", "d"))


def _is_primitive_1d_sequence(val):
    t = type(val)
    if t in (bytes, bytearray, range):
        return True
    if t is memoryview and val.ndim == 1:
        if val.format in ("g", "G"):
            raise TypeError(
                "extended-precision memoryview format {!r} would silently narrow to float64".format(
                    val.format
                )
            )
        return val.format in _PRIM_MEMVIEW_FORMATS
    return False


def _validate_csc(m, n, colptr, rowval, nzval, name, expected_nnz=None):
    if m < 0 or n < 0:
        raise ValueError("{} dimensions must be non-negative".format(name))
    colptr = _normalize_array_input(colptr, "{} colptr".format(name), require_1d=True)
    rowval = _normalize_array_input(rowval, "{} rowval".format(name), require_1d=True)
    if expected_nnz is None:
        nzval = _normalize_array_input(nzval, "{} nzval".format(name), require_1d=True)
        # Preserve extended-precision float TypeError priority before rejecting
        # nested elements in sequences or object-dtype arrays.
        if not _is_primitive_1d_sequence(nzval):
            _reject_extended_numpy_float(nzval)
            if _np is None or not isinstance(nzval, _np.ndarray):
                _reject_extended_numpy_in_sequence(nzval)
                _reject_nested_elements(nzval, "{} nzval".format(name))
            elif nzval.dtype == object:
                _reject_nested_elements(nzval, "{} nzval".format(name))
        nz_len = len(nzval)
    else:
        nz_len = expected_nnz
    # Fast vectorized C-speed validation when NumPy integer arrays are passed
    # (avoids Python-level loops over tens/hundreds of millions of nonzeros).
    if (
        _np is not None
        and type(colptr) is _np.ndarray
        and type(rowval) is _np.ndarray
        and colptr.dtype.kind in ("i", "u")
        and rowval.dtype.kind in ("i", "u")
        and colptr.ndim == 1
        and rowval.ndim == 1
    ):
        nnz = int(rowval.size)
        if colptr.size != n + 1 or nnz != nz_len:
            raise ValueError("inconsistent {} CSC array lengths".format(name))
        cp0 = int(colptr[0])
        cp_end = int(colptr[-1])
        if cp0 != 0 or cp_end != nnz:
            raise ValueError("{} CSC colptr bounds do not match nnz".format(name))
        if n > 0:
            if not bool(_np.all(colptr[:-1] <= colptr[1:])):
                raise ValueError("{} CSC colptr is not monotonic in [0, nnz]".format(name))
        if nnz > 0:
            rmin = int(rowval.min())
            rmax = int(rowval.max())
            if rmin < 0 or rmax >= m:
                raise ValueError("{} CSC row index out of range [0, {})".format(name, m))
            if nnz > 1:
                non_inc = _np.flatnonzero(rowval[1:] <= rowval[:-1]) + 1
                if non_inc.size > 0:
                    # Every non-increasing index `pos` must be the start of a new column.
                    starts = colptr[1:-1] if n > 1 else _np.empty(0, dtype=colptr.dtype)
                    if starts.size == 0:
                        raise ValueError("{} CSC row indices must be strictly increasing".format(name))
                    idx = _np.searchsorted(starts, non_inc)
                    if bool(_np.any(idx >= starts.size)) or bool(_np.any(starts[idx] != non_inc)):
                        raise ValueError("{} CSC row indices must be strictly increasing".format(name))
        return colptr, rowval
    cp = [_exact_int(x, "{} colptr".format(name)) for x in colptr]
    ri = [_exact_int(x, "{} rowval".format(name)) for x in rowval]
    nnz = len(ri)
    if len(cp) != n + 1 or nnz != nz_len:
        raise ValueError("inconsistent {} CSC array lengths".format(name))
    if cp[0] != 0 or cp[-1] != nnz:
        raise ValueError("{} CSC colptr bounds do not match nnz".format(name))
    for j in range(n):
        if cp[j] > cp[j + 1] or cp[j] < 0 or cp[j + 1] > nnz:
            raise ValueError("{} CSC colptr is not monotonic in [0, nnz] at col {}".format(name, j))
    for j in range(n):
        prev_r = -1
        for k in range(cp[j], cp[j + 1]):
            r = ri[k]
            if r < 0 or r >= m:
                raise ValueError("{} CSC row index {} out of range [0, {})".format(name, r, m))
            if r <= prev_r:
                raise ValueError("{} CSC row indices must be strictly increasing in col {}".format(name, j))
            prev_r = r
    return cp, ri


def _cone_rows(cone):
    if cone.kind in (0, 1, 2):
        if cone.dim < 0:
            raise ValueError("negative cone dimension")
        return cone.dim
    if cone.kind == 3:
        if cone.dim < 0:
            raise ValueError("negative PSD cone dimension")
        return cone.dim * (cone.dim + 1) // 2
    if cone.kind == 7:
        if cone.dim <= 0:
            raise ValueError("ORE cone dimension must be positive")
        return 3 * (cone.dim * (cone.dim + 1) // 2)
    if cone.kind == 8:
        if cone.dim <= 0 or cone.aux < 0 or cone.aux >= cone.dim:
            raise ValueError("invalid ORE-limit cone parameters")
        k = cone.dim - cone.aux
        return cone.dim * (cone.dim + 1) // 2 + cone.aux * k + k * (k + 1)
    raise ValueError("unsupported cone kind {}".format(cone.kind))


def _pack_indices(arr, use_u32):
    limit = 0xFFFFFFFF if use_u32 else 0xFFFFFFFFFFFFFFFF
    if _np is not None and type(arr) is _np.ndarray and arr.dtype.kind in ("i", "u"):
        if arr.size > 0:
            if arr.dtype.kind == "i" and int(arr.min()) < 0:
                raise ValueError("negative CSC index")
            if int(arr.max()) > limit:
                raise ValueError("index out of range for {}".format("u32" if use_u32 else "u64"))
        dtype = "<u4" if use_u32 else "<u8"
        return _np.ascontiguousarray(arr, dtype=dtype).tobytes()
    vals = [_exact_int(x, "CSC index") for x in arr]
    for v in vals:
        if v < 0 or v > limit:
            raise ValueError("index {} out of range for {}".format(v, "u32" if use_u32 else "u64"))
    if _np is not None:
        dtype = "<u4" if use_u32 else "<u8"
        return _np.asarray(vals, dtype=dtype).tobytes()
    fmt = "<{}I".format(len(vals)) if use_u32 else "<{}Q".format(len(vals))
    return struct.pack(fmt, *vals)


def _validate_sampled_block_meta(blk):
    rs = _exact_int(blk.row_start, "sampled row_start")
    cs = _exact_int(blk.column_start, "sampled column_start")
    dim = _exact_int(blk.dim, "sampled dim")
    br = _exact_int(blk.basis_rows, "sampled basis_rows")
    bc = _exact_int(blk.basis_cols, "sampled basis_cols")
    if rs < 0 or cs < 0 or bc < 0 or dim <= 0 or br <= 0:
        raise ValueError("invalid sampled block dimensions or offsets")
    u64_max = 0xFFFFFFFFFFFFFFFF
    if max(rs, cs, dim, br, bc) > u64_max:
        raise ValueError("sampled block field exceeds uint64 range")
    # Match Rust `SampledBlock::expected_lengths` (`checked_triangle(dim)` halves
    # the even factor before multiplying, then multiplies by `basis_cols`).
    if dim + 1 > u64_max:
        raise ValueError("sampled block dim overflows triangle size")
    tri = (dim // 2) * (dim + 1) if (dim % 2 == 0) else dim * ((dim + 1) // 2)
    if tri > u64_max:
        raise ValueError("sampled block dim overflows triangle size")
    exp_basis = br * bc
    exp_weights = tri * bc
    if exp_basis > u64_max or exp_weights > u64_max:
        raise ValueError("sampled block length exceeds uint64 range")
    return rs, cs, dim, br, bc, exp_basis, exp_weights


def _write_checked_scalars(f, arr, expected_count, s_bytes, precision_bits, wire_scalars, label):
    """Stream scalar encoding directly to `f` in bounded chunks and verify length."""
    arr_norm = _materialize_reusable(_normalize_array_input(arr, label, require_1d=True))
    is_bytes_like = type(arr_norm) in (bytes, bytearray)
    if type(arr_norm) is memoryview and arr_norm.ndim != 1:
        raise ValueError("{} must be 1-dimensional, got {}D memoryview".format(label, arr_norm.ndim))
    is_prim_1d = _is_primitive_1d_sequence(arr_norm)
    if not is_prim_1d:
        _reject_extended_numpy_float(arr_norm)

    is_ndarray = _np is not None and type(arr_norm) is _np.ndarray
    if is_ndarray:
        if arr_norm.dtype == object:
            _reject_nested_elements(arr_norm, label)
        total = int(arr_norm.size)
    else:
        if not is_prim_1d:
            _reject_nested_elements(arr_norm, label)
        total = len(arr_norm)

    if total != expected_count:
        raise ValueError("encoded {} length does not match header count".format(label))
    if total == 0:
        return

    chunk_n = 65536
    if not wire_scalars or precision_bits == 53:
        if is_ndarray:
            if arr_norm.dtype == _np.dtype("<f8") and arr_norm.flags.c_contiguous:
                with memoryview(arr_norm).cast("B") as mv:
                    for off in range(0, total, chunk_n):
                        end = min(off + chunk_n, total)
                        f.write(mv[off * 8 : end * 8])
                return
            for off in range(0, total, chunk_n):
                end = min(off + chunk_n, total)
                chunk = _np.ascontiguousarray(arr_norm[off:end], dtype="<f8")
                if chunk.ndim != 1 or int(chunk.size) != (end - off):
                    raise ValueError("encoded {} length does not match header count".format(label))
                with memoryview(chunk).cast("B") as mv:
                    f.write(mv)
            return
        if is_bytes_like:
            with memoryview(arr_norm) as raw_mv:
                for off in range(0, total, chunk_n):
                    end = min(off + chunk_n, total)
                    sub = raw_mv[off:end]
                    if _np is not None:
                        chunk = _np.frombuffer(sub, dtype=_np.uint8).astype("<f8", copy=False)
                        with memoryview(chunk).cast("B") as mv:
                            f.write(mv)
                    else:
                        f.write(struct.pack("<{}d".format(end - off), *sub))
            return
        for off in range(0, total, chunk_n):
            end = min(off + chunk_n, total)
            sub = arr_norm[off:end]
            if _np is not None:
                chunk = _np.ascontiguousarray(sub, dtype="<f8")
                if chunk.ndim != 1 or int(chunk.size) != (end - off):
                    raise ValueError("encoded {} length does not match header count".format(label))
                with memoryview(chunk).cast("B") as mv:
                    f.write(mv)
            else:
                f.write(struct.pack("<{}d".format(end - off), *sub))
        return

    precision_bits = int(precision_bits)
    if precision_bits < 64 or precision_bits % 64 != 0:
        raise ValueError("precision_bits must be 53 or a positive multiple of 64")
    n_limbs = precision_bits // 64
    rec_fmt = struct.Struct("<iq" + "Q" * n_limbs)
    mask64 = (1 << 64) - 1
    buf = bytearray(min(total, chunk_n) * s_bytes)
    with memoryview(buf) as mv:
        for off in range(0, total, chunk_n):
            end = min(off + chunk_n, total)
            sub = arr_norm[off:end]
            pos = 0
            for v in sub:
                kind, exp, man = _value_to_mp_parts(v, precision_bits)
                limbs = [(man >> (64 * k)) & mask64 for k in range(n_limbs)]
                rec_fmt.pack_into(buf, pos, kind, exp, *limbs)
                pos += s_bytes
            f.write(mv[:pos])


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
    sampled_meta=None,
):
    """Write a conic problem to SDPX's compact binary `.sdpxb` (v1.0) format.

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
    sampled_meta : dict or bytes or None, optional
        Optional sampled recovery metadata (JSON-serializable dict or UTF-8
        JSON bytes, e.g. `{"objective_constant": ..., "num_equalities": ..., "grams": ...}`).
    """
    pm, pn, p_cp, p_ri, p_nz = _extract_csc(P)
    am, an, a_cp, a_ri, a_nz = _extract_csc(A)
    p_nz = _materialize_reusable(_normalize_array_input(p_nz, "P nzval", require_1d=True))
    a_nz = _materialize_reusable(_normalize_array_input(a_nz, "A nzval", require_1d=True))
    q = _materialize_reusable(_normalize_array_input(q, "q", require_1d=True))
    b = _materialize_reusable(_normalize_array_input(b, "b", require_1d=True))
    n = len(q)
    m = len(b)
    if pm != n or pn != n or am != m or an != n:
        raise ValueError("inconsistent P/q/A/b dimensions")
    p_cp, p_ri = _validate_csc(pm, pn, p_cp, p_ri, p_nz, "P")
    a_cp, a_ri = _validate_csc(am, an, a_cp, a_ri, a_nz, "A")
    nnz_p = len(p_nz)
    nnz_a = len(a_nz)
    cones = list(cones)
    if sum(_cone_rows(c) for c in cones) != m:
        raise ValueError("cone row dimensions do not sum to m={}".format(m))

    use_u32 = bool(index_u32) and max(n, m, nnz_p, nnz_a) <= 0xFFFFFFFF
    sampled = list(sampled) if sampled else []
    settings_bytes = b""
    if settings is not None:
        settings_bytes = json.dumps(settings, allow_nan=False).encode("utf-8")
        if len(settings_bytes) > _SDPXB_MAX_JSON_BYTES:
            raise ValueError("settings JSON exceeds 16 MiB .sdpxb limit")
    meta_bytes = None
    if sampled_meta is not None:
        meta_bytes = _validate_sampled_meta(
            sampled_meta, m, precision_bits=precision_bits, wire_scalars=wire_scalars
        )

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
    if meta_bytes is not None:
        flags |= _SDPXB_FLAG_HAS_SAMPLED_META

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

    # Stream directly to an atomic sibling temp file so multi-GB problems never
    # buffer the entire `.sdpxb` payload in Python RAM; remove temp file on error.
    dest = str(path)
    parent = os.path.dirname(os.path.abspath(dest)) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".sdpxb.", suffix=".part", dir=parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(header)
            for c in cones:
                f.write(struct.pack("<IIQ", c.kind, c.aux, c.dim))
            f.write(_pack_indices(p_cp, use_u32))
            f.write(_pack_indices(p_ri, use_u32))
            _write_checked_scalars(
                f, p_nz, nnz_p, s_bytes, precision_bits, wire_scalars, "P nzval"
            )
            _write_checked_scalars(
                f, q, n, s_bytes, precision_bits, wire_scalars, "q"
            )
            f.write(_pack_indices(a_cp, use_u32))
            f.write(_pack_indices(a_ri, use_u32))
            _write_checked_scalars(
                f, a_nz, nnz_a, s_bytes, precision_bits, wire_scalars, "A nzval"
            )
            _write_checked_scalars(
                f, b, m, s_bytes, precision_bits, wire_scalars, "b"
            )
            for blk in sampled:
                rs, cs, dim, br, bc, exp_basis, exp_weights = _validate_sampled_block_meta(blk)
                f.write(struct.pack("<QQQQQ", rs, cs, dim, br, bc))
                _write_checked_scalars(
                    f, blk.basis, exp_basis, s_bytes, precision_bits, wire_scalars, "sampled basis"
                )
                _write_checked_scalars(
                    f,
                    blk.weights,
                    exp_weights,
                    s_bytes,
                    precision_bits,
                    wire_scalars,
                    "sampled weights",
                )
            if settings_bytes:
                f.write(settings_bytes)
            if meta_bytes is not None:
                f.write(struct.pack("<Q", len(meta_bytes)))
                f.write(meta_bytes)
        os.replace(tmp_path, dest)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def write_sdpxb_cuts(
    path,
    n,
    A_cuts,
    b_cuts,
    cones_cuts,
    index_u32=True,
    precision_bits=53,
    wire_scalars=None,
):
    """Write a compact delta `.sdpxb` cut file for `sdpx BASE.sdpxb --append-cuts CUTS.sdpxb`.

    The delta file stores zero `P` (`nnz=0`), zero `q` (length `n`), and only the
    newly appended rows `(A_cuts, b_cuts, cones_cuts)`, avoiding rewriting large
    base `.sdpxb` files across cutting-plane rounds. When `wire_scalars` is
    omitted (`None`), canonical wire encoding is enabled automatically whenever
    `precision_bits != 53` so high-precision coefficients are never truncated
    through binary64.
    """
    n = int(n)
    if n < 0:
        raise ValueError("n must be non-negative")
    precision_bits = int(precision_bits)
    if wire_scalars is None:
        wire_scalars = precision_bits != 53
    empty_p = (n, n, [0] * (n + 1), [], [])
    zero_q = [0.0] * n
    write_sdpxb(
        path,
        empty_p,
        zero_q,
        A_cuts,
        b_cuts,
        cones_cuts,
        index_u32=index_u32,
        precision_bits=precision_bits,
        wire_scalars=wire_scalars,
    )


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
    if flags & ~_SDPXB_ALL_FLAGS:
        raise ValueError("unsupported .sdpxb header flags: {:#x}".format(flags))
    use_u32 = bool(flags & _SDPXB_FLAG_INDEX_U32)
    is_wire = bool(flags & _SDPXB_FLAG_SCALAR_WIRE)
    has_settings = bool(flags & _SDPXB_FLAG_HAS_SETTINGS)
    has_sampled = bool(flags & _SDPXB_FLAG_HAS_SAMPLED)
    has_meta = bool(flags & _SDPXB_FLAG_HAS_SAMPLED_META)
    if (settings_len > 0) != has_settings:
        raise ValueError("inconsistent .sdpxb settings flag and length")
    if settings_len > _SDPXB_MAX_JSON_BYTES:
        raise ValueError("settings JSON exceeds 16 MiB .sdpxb limit")
    if (sampled_count > 0) != has_sampled:
        raise ValueError("inconsistent .sdpxb sampled flag and block count")
    if is_wire:
        prec = s_tag & ((1 << 20) - 1)
        try:
            expected_tag = wire_tag(prec)
            expected_bytes = wire_size(prec)
        except ValueError as exc:
            raise ValueError("invalid .sdpxb scalar wire header") from exc
        if s_tag != expected_tag or s_bytes != expected_bytes:
            raise ValueError("inconsistent .sdpxb scalar wire tag or width")
    else:
        if s_bytes != 8 or s_tag != 0:
            raise ValueError("invalid raw f64 scalar header in .sdpxb")
        prec = 53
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
        cones.append(Cone(kind, dim, aux))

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

    sampled_meta = None
    if has_meta:
        (meta_len,) = struct.unpack("<Q", take_bytes(8))
        if meta_len > _SDPXB_MAX_JSON_BYTES:
            raise ValueError("sampled metadata JSON exceeds 16 MiB .sdpxb limit")
        if meta_len > 0:
            sampled_meta = json.loads(take_bytes(meta_len).decode("utf-8"))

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
        "sampled_meta": sampled_meta,
    }


# ---------------------------------------------------------------------------
# ctypes bindings to libsdpx (include/sdpx.h, ABI v5)
# ---------------------------------------------------------------------------

class _SdpxScalars(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("count", ctypes.c_uint64),
        ("f64", ctypes.POINTER(ctypes.c_double)),
        ("wire", ctypes.c_void_p),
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
        os.path.join(root, "target", "fast"),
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

    lib.sdpx_default_settings_v5.argtypes = [ctypes.POINTER(_SdpxSettings)]
    lib.sdpx_default_settings_v5.restype = c_i32

    lib.sdpx_mpi_world_size.argtypes = []
    lib.sdpx_mpi_world_size.restype = c_i32

    lib.sdpx_mpi_finalize.argtypes = []
    lib.sdpx_mpi_finalize.restype = c_i32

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

    lib.sdpx_set_initial_primal.argtypes = [c_void_p, ctypes.POINTER(_SdpxScalars)]
    lib.sdpx_set_initial_primal.restype = c_i32

    lib.sdpx_set_max_correctors.argtypes = [c_void_p, c_u32]
    lib.sdpx_set_max_correctors.restype = c_i32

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

    lib.sdpx_get_solver_name.argtypes = [
        c_void_p,
        ctypes.c_char_p,
        c_u64,
        ctypes.POINTER(c_u64),
    ]
    lib.sdpx_get_solver_name.restype = c_i32

    lib.sdpx_result_f64.argtypes = [
        c_void_p,
        ctypes.POINTER(ctypes.c_double),
        c_u64,
        ctypes.POINTER(c_u64),
    ]
    lib.sdpx_result_f64.restype = c_i32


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
    - sequence of `float`/`int` (kind=0)
    - sequence of `str`/`Decimal`/`Fraction`/`mpmath.mpf` (binary wire bytes, kind=2)
    """
    sc = _SdpxScalars()
    if isinstance(values, (bytes, bytearray)):
        wsize = wire_size(precision_bits)
        # Use exact built-in `bytes` for the zero-copy pointer path; for
        # `bytes` subclasses (which could override `__len__`) or `bytearray`,
        # measure the actual exported buffer length via `memoryview`.
        if type(values) is bytes:
            nbytes = len(values)
            if nbytes % wsize != 0:
                raise ValueError("wire buffer length does not match precision width")
            count = nbytes // wsize
            if count == 0:
                sc.kind = 2
                sc.reserved = wsize
                sc.count = 0
                sc.f64 = None
                sc.wire = None
                return sc
            keepalive.append(values)
            ptr = ctypes.cast(ctypes.c_char_p(values), ctypes.c_void_p)
        else:
            mv = memoryview(values)
            nbytes = mv.nbytes
            if nbytes % wsize != 0:
                mv.release()
                raise ValueError("wire buffer length does not match precision width")
            count = nbytes // wsize
            if count == 0:
                mv.release()
                sc.kind = 2
                sc.reserved = wsize
                sc.count = 0
                sc.f64 = None
                sc.wire = None
                return sc
            if isinstance(values, bytearray) and type(values) is bytearray:
                mv.release()
                buf = (ctypes.c_ubyte * nbytes).from_buffer(values)
            else:
                raw = mv.tobytes()
                mv.release()
                buf = (ctypes.c_ubyte * nbytes).from_buffer_copy(raw)
            keepalive.append(buf)
            ptr = ctypes.cast(buf, ctypes.c_void_p)
        sc.kind = 2
        sc.reserved = wsize
        sc.count = count
        sc.f64 = None
        sc.wire = ptr
        return sc

    if _np is not None and isinstance(values, _np.ndarray):
        values = _normalize_array_input(values, "scalars", require_1d=True)
        _reject_extended_numpy_float(values)
        if values.dtype == object:
            _reject_nested_elements(values, "scalars")
        kind = values.dtype.kind
        # Keep the zero-copy binary64 path for actual <=64-bit floating-point arrays,
        # for 53-bit solves, and for <=32-bit integer arrays (exact in f64).
        if kind == "f" or (kind in ("i", "u") and (precision_bits == 53 or values.dtype.itemsize <= 4)):
            arr = _np.ascontiguousarray(values, dtype=ctypes.c_double)
            keepalive.append(arr)
            sc.kind = 0
            sc.reserved = 0
            sc.count = arr.size
            sc.f64 = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if arr.size else None
            sc.wire = None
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
        sc.wire = None
        return sc

    # Reject extended-precision NumPy floats on ALL precisions (including 53-bit)
    # so callers never silently narrow longdouble/float128 values to float64.
    _reject_extended_numpy_in_sequence(seq)
    _reject_nested_elements(seq, "scalars")

    # Classify the entire sequence so a leading int/float never downgrades
    # later Decimal/Fraction/str/mpf/wide-int entries to binary64.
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
        if arr.ndim != 1 or arr.size != count:
            raise ValueError(
                "scalars must be a 1-dimensional sequence, got shape {}".format(arr.shape)
            )
        keepalive.append(arr)
        sc.kind = 0
        sc.reserved = 0
        sc.count = arr.size
        sc.f64 = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        sc.wire = None
        return sc

    arr = (ctypes.c_double * count)(*[float(x) for x in seq])
    keepalive.append(arr)
    sc.kind = 0
    sc.reserved = 0
    sc.count = count
    sc.f64 = arr
    sc.wire = None
    return sc


def _make_u64_ptr(arr, keepalive):
    arr = _normalize_array_input(arr, "indices", require_1d=True)
    if _np is not None:
        if isinstance(arr, _np.ndarray):
            a = _np.ascontiguousarray(arr, dtype=_np.uint64)
        else:
            seq = list(arr)
            a = _np.ascontiguousarray(seq, dtype=_np.uint64)
            if a.ndim != 1 or a.size != len(seq):
                raise ValueError(
                    "indices must be a 1-dimensional sequence, got shape {}".format(a.shape)
                )
        keepalive.append(a)
        return a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)) if a.size else None
    seq = list(arr)
    if not seq:
        return None
    buf = (ctypes.c_uint64 * len(seq))(*[int(x) for x in seq])
    keepalive.append(buf)
    return buf


def _make_csc(mat, precision_bits, keepalive, name="matrix"):
    m, n, colptr, rowval, nzval = _extract_csc(mat)
    values = _make_scalars(nzval, precision_bits, keepalive)
    colptr, rowval = _validate_csc(
        m, n, colptr, rowval, nzval, name, expected_nnz=values.count
    )
    csc = _SdpxCsc()
    csc.rows = m
    csc.cols = n
    csc.values = values
    csc.nnz = values.count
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
    _check(lib, lib.sdpx_default_settings_v5(ctypes.byref(s)))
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
        c_p = _make_csc(P, precision_bits, keepalive, name="P")
        c_q = _make_scalars(q, precision_bits, keepalive)
        c_a = _make_csc(A, precision_bits, keepalive, name="A")
        c_b = _make_scalars(b, precision_bits, keepalive)

        cone_list = list(cones)
        c_cones = (_SdpxCone * len(cone_list))()
        for idx, c in enumerate(cone_list):
            c_cones[idx].kind = c.kind
            c_cones[idx].reserved = c.aux if c.kind == 8 else 0
            c_cones[idx].dim = c.dim

        if sampled:
            blk_list = list(sampled)
            c_blks = (_SdpxSampledBlock * len(blk_list))()
            for idx, blk in enumerate(blk_list):
                rs, cs, dim, br, bc, exp_basis, exp_weights = _validate_sampled_block_meta(blk)
                basis_sc = _make_scalars(blk.basis, precision_bits, keepalive)
                weights_sc = _make_scalars(blk.weights, precision_bits, keepalive)
                if basis_sc.count != exp_basis:
                    raise ValueError(
                        "sampled block basis length mismatch: expected {}, got {}".format(
                            exp_basis, basis_sc.count
                        )
                    )
                if weights_sc.count != exp_weights:
                    raise ValueError(
                        "sampled block weights length mismatch: expected {}, got {}".format(
                            exp_weights, weights_sc.count
                        )
                    )
                c_blks[idx].row_start = rs
                c_blks[idx].column_start = cs
                c_blks[idx].dim = dim
                c_blks[idx].basis_rows = br
                c_blks[idx].basis_cols = bc
                c_blks[idx].basis = basis_sc
                c_blks[idx].weights = weights_sc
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

    def set_initial_primal(self, x):
        """Set an original-coordinate primal start (LP/SOCP only) in working precision."""
        keepalive = []
        c_x = _make_scalars(x, self._precision_bits, keepalive)
        _check(self._lib, self._lib.sdpx_set_initial_primal(self._handle, ctypes.byref(c_x)))

    def set_max_correctors(self, limit):
        """Set extra Gondzio corrections per step (`0` disables, `None` or `0xFFFFFFFF` restores automatic)."""
        val = 0xFFFFFFFF if limit is None else int(limit)
        if val < 0 or val > 0xFFFFFFFF:
            raise ValueError("max_correctors limit must fit in uint32 (0..=4294967295)")
        _check(self._lib, self._lib.sdpx_set_max_correctors(self._handle, val))

    def solver_name(self):
        """Return the active KKT factorization name (e.g. `qdldl`, `arrow`, `condensed_dense_block`)."""
        req = ctypes.c_uint64()
        _check(self._lib, self._lib.sdpx_get_solver_name(self._handle, None, 0, ctypes.byref(req)))
        buf = ctypes.create_string_buffer(max(req.value, 1))
        _check(self._lib, self._lib.sdpx_get_solver_name(self._handle, buf, len(buf), ctypes.byref(req)))
        return buf.value.decode("utf-8", errors="replace")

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


def mpi_world_size(lib_path=None):
    """Initialize optional MPI and return active world size (`1` in serial).

    Note: calling this may initialize MPI if not already initialized by the host.
    """
    lib = load_library(lib_path)
    rc = lib.sdpx_mpi_world_size()
    if rc < 0:
        _check(lib, rc)
    return int(rc)


def mpi_finalize(lib_path=None):
    """Explicit application-level MPI finalization (no-op if host owns MPI)."""
    lib = load_library(lib_path)
    _check(lib, lib.sdpx_mpi_finalize())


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
