#pragma once
/*
 * Native C++20 `.sdpxb` v1.0 Binary Problem Loader & Scalar Wire Decoder
 *
 * Strictly matches `crates/arithmetic/src/{sdpxb.rs, wire.rs}` and
 * `crates/solver/src/solver/default/binary.rs`:
 *  - Exact 80-byte little-endian header (`SDPXB\0\x01\0`)
 *  - All active cone tags: 0=Zero, 1=NN, 2=SOC, 3=PSDTriangle, 7=ORE, 8=ORELimit, 9=HermitianORE
 *  - SampledPSD blocks (basis + weights, zero dense expansion!)
 *  - Exact decoding for raw FP64, wire FP64, and wire MPFR across ALL 10 precisions:
 *    53, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048 bits
 *  - Exact lossless promotion from raw FP64 to any `MpFloat<L>`
 *  - Strict structural & wire validation (zero silent downgrades!)
 */

#include "mp_float.cuh"
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace sdpxg::binary {

inline constexpr std::array<uint8_t, 8> MAGIC = {'S', 'D', 'P', 'X', 'B', 0, 1, 0};

inline constexpr uint32_t FLAG_INDEX_U32        = 1u << 0;
inline constexpr uint32_t FLAG_SCALAR_WIRE      = 1u << 1;
inline constexpr uint32_t FLAG_HAS_SETTINGS     = 1u << 2;
inline constexpr uint32_t FLAG_HAS_SAMPLED      = 1u << 3;
inline constexpr uint32_t FLAG_HAS_SAMPLED_META = 1u << 4;
inline constexpr uint32_t FLAG_ALL_KNOWN        = 0x1Fu;

inline constexpr size_t HEADER_BYTES   = 80;
inline constexpr size_t MAX_JSON_BYTES = 16u << 20;

inline constexpr uint64_t WIRE_TAG_F64 = (0x53445058ULL << 32) | (1ULL << 24) | (2ULL << 20) | 53ULL;

constexpr uint64_t wire_tag_mp(uint32_t bits) {
    return (0x53445058ULL << 32) | (1ULL << 24) | (3ULL << 20) | static_cast<uint64_t>(bits);
}

enum ConeTag : uint32_t {
    CONE_ZERO          = 0,
    CONE_NN            = 1,
    CONE_SOC           = 2,
    CONE_PSD_TRIANGLE  = 3,
    CONE_ORE           = 7,
    CONE_ORE_LIMIT     = 8,
    CONE_HERMITIAN_ORE = 9
};

struct Header {
    uint32_t flags = 0;
    uint32_t scalar_bytes = 0;
    uint64_t scalar_wire_tag = 0;
    uint64_t n = 0;
    uint64_t m = 0;
    uint64_t nnz_p = 0;
    uint64_t nnz_a = 0;
    uint64_t cone_count = 0;
    uint64_t sampled_count = 0;
    uint64_t settings_len = 0;

    bool is_wire() const { return (flags & FLAG_SCALAR_WIRE) != 0; }
    bool is_index_u32() const { return (flags & FLAG_INDEX_U32) != 0; }

    uint32_t detected_precision_bits() const {
        if (!is_wire()) {
            return (scalar_bytes == 8 && scalar_wire_tag == 0) ? 53u : 0u;
        }
        if (scalar_wire_tag == WIRE_TAG_F64 && scalar_bytes == 8) return 53u;
        uint64_t prefix = scalar_wire_tag >> 20;
        uint64_t expected_mp_prefix = (0x53445058ULL << 12) | (1ULL << 4) | 3ULL;
        if (prefix != expected_mp_prefix) return 0u;
        uint32_t bits = static_cast<uint32_t>(scalar_wire_tag & 0xFFFFFu);
        if (bits == 0 || (bits % 64u) != 0) return 0u;
        if (scalar_bytes != 12u + (bits / 8u)) return 0u;
        return bits;
    }
};

struct ConeRecord {
    uint32_t kind = 0;
    uint32_t aux = 0;
    uint64_t dim = 0;

    uint64_t rows() const {
        switch (kind) {
            case CONE_ZERO:
            case CONE_NN:
            case CONE_SOC:
                return dim;
            case CONE_PSD_TRIANGLE:
                return dim * (dim + 1) / 2;
            case CONE_ORE:
                return 3 * (dim * (dim + 1) / 2);
            case CONE_ORE_LIMIT: {
                uint64_t r = aux;
                if (r >= dim) return 0;
                uint64_t k = dim - r;
                return (dim * (dim + 1) / 2) + r * k + 2 * (k * (k + 1) / 2);
            }
            case CONE_HERMITIAN_ORE:
                return 3 * dim * dim;
            default:
                return 0;
        }
    }
};

template <typename T>
struct HostCsc {
    uint64_t rows = 0;
    uint64_t cols = 0;
    std::vector<uint64_t> colptr;
    std::vector<uint64_t> rowval;
    std::vector<T> values;
};

template <typename T>
struct HostSampledBlock {
    uint64_t row_start = 0;
    uint64_t column_start = 0;
    uint64_t dim = 0;
    uint64_t basis_rows = 0;
    uint64_t basis_cols = 0;
    std::vector<T> basis;   // basis_rows * basis_cols (column-major)
    std::vector<T> weights; // triangle(dim) * basis_cols
};

template <typename T>
struct HostProblem {
    uint64_t n = 0;
    uint64_t m = 0;
    uint32_t precision_bits = Num<T>::PREC_BITS;
    HostCsc<T> P;
    HostCsc<T> A;
    std::vector<T> q;
    std::vector<T> b;
    std::vector<ConeRecord> cones;
    std::vector<HostSampledBlock<T>> sampled;
    std::string settings_json;
    std::string sampled_meta_json;
};

inline uint32_t read_le_u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline int32_t read_le_i32(const uint8_t* p) {
    int32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline uint64_t read_le_u64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}
inline int64_t read_le_i64(const uint8_t* p) {
    int64_t v;
    std::memcpy(&v, p, 8);
    return v;
}
inline double read_le_f64(const uint8_t* p) {
    double v;
    std::memcpy(&v, p, 8);
    return v;
}

inline bool read_header(std::istream& in, Header& hdr, std::string& err) {
    uint8_t buf[HEADER_BYTES];
    if (!in.read(reinterpret_cast<char*>(buf), HEADER_BYTES)) {
        err = "sdpxb: failed to read 80-byte header";
        return false;
    }
    if (std::memcmp(buf, MAGIC.data(), 8) != 0) {
        err = "sdpxb: invalid magic (expected SDPXB\\0\\x01\\0)";
        return false;
    }
    hdr.flags           = read_le_u32(buf + 8);
    hdr.scalar_bytes    = read_le_u32(buf + 12);
    hdr.scalar_wire_tag = read_le_u64(buf + 16);
    hdr.n               = read_le_u64(buf + 24);
    hdr.m               = read_le_u64(buf + 32);
    hdr.nnz_p           = read_le_u64(buf + 40);
    hdr.nnz_a           = read_le_u64(buf + 48);
    hdr.cone_count      = read_le_u64(buf + 56);
    hdr.sampled_count   = read_le_u64(buf + 64);
    hdr.settings_len    = read_le_u64(buf + 72);

    if ((hdr.flags & ~FLAG_ALL_KNOWN) != 0) {
        err = "sdpxb: unknown header flags";
        return false;
    }
    if (hdr.detected_precision_bits() == 0) {
        err = "sdpxb: invalid scalar_bytes / scalar_wire_tag combination";
        return false;
    }
    if (((hdr.flags & FLAG_HAS_SETTINGS) != 0) != (hdr.settings_len > 0)) {
        // Allow HAS_SETTINGS with settings_len > 0; reject settings_len > 0 without flag
        if (hdr.settings_len > 0 && !(hdr.flags & FLAG_HAS_SETTINGS)) {
            err = "sdpxb: settings_len > 0 without HAS_SETTINGS flag";
            return false;
        }
    }
    if (hdr.settings_len > MAX_JSON_BYTES) {
        err = "sdpxb: settings_len exceeds limit";
        return false;
    }
    if (hdr.sampled_count > 0 && !(hdr.flags & FLAG_HAS_SAMPLED)) {
        err = "sdpxb: sampled_count > 0 without HAS_SAMPLED flag";
        return false;
    }
    return true;
}

inline bool probe_file_header(const std::string& path, Header& hdr, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "sdpxb: cannot open file: " + path;
        return false;
    }
    return read_header(in, hdr, err);
}

inline bool read_indices(std::istream& in, bool idx_u32, uint64_t count, std::vector<uint64_t>& out, std::string& err) {
    out.resize(static_cast<size_t>(count));
    if (count == 0) return true;
    if (idx_u32) {
        constexpr size_t CHUNK = 1u << 16;
        std::vector<uint32_t> tmp(std::min<size_t>(CHUNK, static_cast<size_t>(count)));
        uint64_t done = 0;
        while (done < count) {
            size_t take = std::min<size_t>(tmp.size(), static_cast<size_t>(count - done));
            if (!in.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(take * 4))) {
                err = "sdpxb: unexpected EOF reading u32 indices";
                return false;
            }
            for (size_t i = 0; i < take; ++i) out[static_cast<size_t>(done) + i] = tmp[i];
            done += take;
        }
    } else {
        if (!in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(count * 8))) {
            err = "sdpxb: unexpected EOF reading u64 indices";
            return false;
        }
    }
    return true;
}

template <typename T>
inline bool read_scalars(std::istream& in, const Header& hdr, uint64_t count, std::vector<T>& out, std::string& err) {
    out.resize(static_cast<size_t>(count));
    if (count == 0) return true;

    const uint32_t file_bits = hdr.detected_precision_bits();
    const bool raw_f64 = (!hdr.is_wire() && file_bits == 53);
    const bool wire_f64 = (hdr.is_wire() && file_bits == 53);

    if constexpr (!Num<T>::IS_MP) {
        // Target is double: ONLY accept FP64 files (never silently downgrade MPFR!)
        if (file_bits != 53) {
            err = "sdpxb: refusing to silently downgrade multi-precision file to FP64";
            return false;
        }
        if (!in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(count * 8))) {
            err = "sdpxb: unexpected EOF reading FP64 scalars";
            return false;
        }
        return true;
    } else {
        constexpr int L = Num<T>::LIMBS;
        if (raw_f64 || wire_f64) {
            // Exact promotion from FP64 to MpFloat<L> (for raw FP64; reject wire FP64 -> MP unless raw)
            if (wire_f64) {
                err = "sdpxb: wire FP64 file precision mismatch with requested multi-precision";
                return false;
            }
            constexpr size_t CHUNK = 1u << 15;
            std::vector<double> tmp(std::min<size_t>(CHUNK, static_cast<size_t>(count)));
            uint64_t done = 0;
            while (done < count) {
                size_t take = std::min<size_t>(tmp.size(), static_cast<size_t>(count - done));
                if (!in.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(take * 8))) {
                    err = "sdpxb: unexpected EOF reading raw FP64 scalars";
                    return false;
                }
                for (size_t i = 0; i < take; ++i) {
                    out[static_cast<size_t>(done) + i] = T::from_double(tmp[i]);
                }
                done += take;
            }
            return true;
        }
        if (file_bits != static_cast<uint32_t>(Num<T>::PREC_BITS)) {
            err = "sdpxb: wire precision mismatch (file=" + std::to_string(file_bits) +
                  ", target=" + std::to_string(Num<T>::PREC_BITS) + ")";
            return false;
        }
        const size_t sb = hdr.scalar_bytes;
        constexpr size_t CHUNK = 1u << 14;
        std::vector<uint8_t> buf(std::min<size_t>(CHUNK, static_cast<size_t>(count)) * sb);
        uint64_t done = 0;
        while (done < count) {
            size_t take = std::min<size_t>(buf.size() / sb, static_cast<size_t>(count - done));
            if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(take * sb))) {
                err = "sdpxb: unexpected EOF reading MP wire scalars";
                return false;
            }
            for (size_t i = 0; i < take; ++i) {
                const uint8_t* p = buf.data() + i * sb;
                int32_t kind = read_le_i32(p);
                int64_t exp64 = read_le_i64(p + 4);
                T val = T::zero();
                for (int k = 0; k < L; ++k) val.limbs[k] = read_le_u64(p + 12 + 8 * k);
                // Validate canonical MPFR wire invariants
                if (kind == 3 || kind == -3) {
                    if ((val.limbs[L - 1] >> 63) == 0) {
                        err = "sdpxb: denormalized MPFR wire scalar (top bit != 1)";
                        return false;
                    }
                    if (exp64 < std::numeric_limits<int32_t>::min() || exp64 > std::numeric_limits<int32_t>::max()) {
                        err = "sdpxb: MPFR wire exponent out of int32 range";
                        return false;
                    }
                    val.kind = kind;
                    val.exp = static_cast<int32_t>(exp64);
                } else if (kind == 2 || kind == -2 || kind == 1 || kind == -1 || kind == 0) {
                    val.kind = kind;
                    val.exp = 0;
                    for (int k = 0; k < L; ++k) val.limbs[k] = 0;
                } else {
                    err = "sdpxb: invalid MPFR wire kind tag";
                    return false;
                }
                out[static_cast<size_t>(done) + i] = val;
            }
            done += take;
        }
        return true;
    }
}

template <typename T>
inline bool read_csc(
    std::istream& in, const Header& hdr, uint64_t rows, uint64_t cols, uint64_t nnz,
    HostCsc<T>& mat, std::string& err
) {
    mat.rows = rows;
    mat.cols = cols;
    if (!read_indices(in, hdr.is_index_u32(), cols + 1, mat.colptr, err)) return false;
    if (mat.colptr.empty() || mat.colptr[0] != 0 || mat.colptr[static_cast<size_t>(cols)] != nnz) {
        err = "sdpxb: invalid CSC colptr endpoints";
        return false;
    }
    if (!read_indices(in, hdr.is_index_u32(), nnz, mat.rowval, err)) return false;
    for (uint64_t c = 0; c < cols; ++c) {
        uint64_t s = mat.colptr[static_cast<size_t>(c)];
        uint64_t e = mat.colptr[static_cast<size_t>(c + 1)];
        if (e < s || e > nnz) {
            err = "sdpxb: non-monotonic CSC colptr";
            return false;
        }
        uint64_t prev_r = 0;
        for (uint64_t p = s; p < e; ++p) {
            uint64_t r = mat.rowval[static_cast<size_t>(p)];
            if (r >= rows || (p > s && r <= prev_r)) {
                err = "sdpxb: unsorted or out-of-range CSC rowval";
                return false;
            }
            prev_r = r;
        }
    }
    return read_scalars<T>(in, hdr, nnz, mat.values, err);
}

template <typename T>
inline bool load_sdpxb(const std::string& path, HostProblem<T>& prob, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "sdpxb: cannot open file: " + path;
        return false;
    }
    Header hdr{};
    if (!read_header(in, hdr, err)) return false;

    prob = HostProblem<T>{};
    prob.n = hdr.n;
    prob.m = hdr.m;
    prob.precision_bits = Num<T>::PREC_BITS;

    // 1. Cone records (16 bytes each: kind:u32, aux:u32, dim:u64)
    prob.cones.resize(static_cast<size_t>(hdr.cone_count));
    uint64_t total_rows = 0;
    for (uint64_t i = 0; i < hdr.cone_count; ++i) {
        uint8_t cbuf[16];
        if (!in.read(reinterpret_cast<char*>(cbuf), 16)) {
            err = "sdpxb: unexpected EOF reading cone records";
            return false;
        }
        ConeRecord cr{};
        cr.kind = read_le_u32(cbuf);
        cr.aux  = read_le_u32(cbuf + 4);
        cr.dim  = read_le_u64(cbuf + 8);
        if (cr.kind == 4 || cr.kind == 5 || cr.kind == 6 || cr.kind > 9) {
            err = "sdpxb: unsupported or retired cone tag " + std::to_string(cr.kind);
            return false;
        }
        uint64_t r = cr.rows();
        if (cr.dim > 0 && r == 0) {
            err = "sdpxb: invalid cone record dimensions";
            return false;
        }
        total_rows += r;
        prob.cones[static_cast<size_t>(i)] = cr;
    }
    if (total_rows != hdr.m) {
        err = "sdpxb: sum of cone rows (" + std::to_string(total_rows) +
              ") != header m (" + std::to_string(hdr.m) + ")";
        return false;
    }

    // 2. P, q, A, b
    if (!read_csc<T>(in, hdr, hdr.n, hdr.n, hdr.nnz_p, prob.P, err)) return false;
    if (!read_scalars<T>(in, hdr, hdr.n, prob.q, err)) return false;
    if (!read_csc<T>(in, hdr, hdr.m, hdr.n, hdr.nnz_a, prob.A, err)) return false;
    if (!read_scalars<T>(in, hdr, hdr.m, prob.b, err)) return false;

    // 3. Sampled blocks
    prob.sampled.resize(static_cast<size_t>(hdr.sampled_count));
    for (uint64_t i = 0; i < hdr.sampled_count; ++i) {
        uint8_t sbuf[40];
        if (!in.read(reinterpret_cast<char*>(sbuf), 40)) {
            err = "sdpxb: unexpected EOF reading sampled block header";
            return false;
        }
        HostSampledBlock<T> sb{};
        sb.row_start    = read_le_u64(sbuf + 0);
        sb.column_start = read_le_u64(sbuf + 8);
        sb.dim          = read_le_u64(sbuf + 16);
        sb.basis_rows   = read_le_u64(sbuf + 24);
        sb.basis_cols   = read_le_u64(sbuf + 32);
        if (sb.dim == 0 || sb.basis_rows == 0) {
            err = "sdpxb: invalid sampled block dim/basis_rows";
            return false;
        }
        uint64_t basis_len = sb.basis_rows * sb.basis_cols;
        uint64_t weight_len = (sb.dim * (sb.dim + 1) / 2) * sb.basis_cols;
        if (!read_scalars<T>(in, hdr, basis_len, sb.basis, err)) return false;
        if (!read_scalars<T>(in, hdr, weight_len, sb.weights, err)) return false;
        prob.sampled[static_cast<size_t>(i)] = std::move(sb);
    }

    // 4. Optional embedded settings JSON
    if (hdr.settings_len > 0) {
        prob.settings_json.resize(static_cast<size_t>(hdr.settings_len));
        if (!in.read(prob.settings_json.data(), static_cast<std::streamsize>(hdr.settings_len))) {
            err = "sdpxb: unexpected EOF reading embedded settings JSON";
            return false;
        }
    }

    // 5. Optional sampled recovery metadata JSON
    if ((hdr.flags & FLAG_HAS_SAMPLED_META) != 0) {
        uint8_t lbuf[8];
        if (!in.read(reinterpret_cast<char*>(lbuf), 8)) {
            err = "sdpxb: unexpected EOF reading sampled_meta_len";
            return false;
        }
        uint64_t mlen = read_le_u64(lbuf);
        if (mlen > MAX_JSON_BYTES) {
            err = "sdpxb: sampled_meta_len exceeds limit";
            return false;
        }
        prob.sampled_meta_json.resize(static_cast<size_t>(mlen));
        if (mlen > 0 && !in.read(prob.sampled_meta_json.data(), static_cast<std::streamsize>(mlen))) {
            err = "sdpxb: unexpected EOF reading sampled metadata JSON";
            return false;
        }
    }

    // Reject unexpected trailing bytes
    char extra = 0;
    if (in.read(&extra, 1)) {
        err = "sdpxb: unexpected trailing bytes after EOF";
        return false;
    }
    return true;
}

} // namespace sdpxg::binary
