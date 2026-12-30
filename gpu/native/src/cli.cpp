/*
 * Standalone Native GPU Solver CLI (`sdpx-gpu-cli`)
 *
 * Zero Rust/CPU-solver dependency. Directly loads `.sdpxb` v1.0 binary files
 * across ALL 10 precisions (53, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048 bits)
 * and executes the full-GPU INT8 Tensor Core RNS HSD IPM solver.
 *
 * Usage:
 *   sdpx-gpu-cli <input.sdpxb> [--precision 53|128|192|256|384|512|768|1024|1536|2048]
 *                [--max-iter N] [--tol-feas E] [--tol-gap E] [--no-col32]
 *                [--device ID] [--output sol.json] [-v]
 */

#include "sdpx_gpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

static const char* status_name(int32_t s) {
    switch (s) {
        case SDPXG_OK:                return "OK";
        case SDPXG_SOLVED:            return "SOLVED";
        case SDPXG_MAX_ITER:          return "MAX_ITER";
        case SDPXG_NUMERICAL_ERROR:   return "NUMERICAL_ERROR";
        case SDPXG_INVALID_ARG:       return "INVALID_ARG";
        case SDPXG_CUDA_ERROR:        return "CUDA_ERROR";
        case SDPXG_OOM:               return "OOM";
        case SDPXG_PRIMAL_INFEASIBLE: return "PRIMAL_INFEASIBLE";
        case SDPXG_DUAL_INFEASIBLE:   return "DUAL_INFEASIBLE";
        case SDPXG_UNSUPPORTED:       return "UNSUPPORTED";
        case SDPXG_IO_ERROR:          return "IO_ERROR";
        default:                      return "UNKNOWN";
    }
}

static void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s <input.sdpxb> [options]\n"
        "  --precision <bits>   0=auto(from file), 53, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048\n"
        "  --max-iter <N>       Maximum IPM iterations (default 100)\n"
        "  --tol-feas <val>     Primal/dual feasibility tolerance (default: auto from precision)\n"
        "  --tol-gap <val>      Relative/absolute duality gap tolerance (default: auto from precision)\n"
        "  --no-col32           Use native ColMajor TN IMMA instead of fused COL32\n"
        "  --device <ID>        CUDA device ordinal (default 0)\n"
        "  --output <file.json> Write JSON solve summary\n"
        "  -v, --verbose        Print per-iteration log\n",
        prog);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 2;
    }

    std::string input_path;
    std::string output_json;
    sdpxg_settings cfg = sdpxg_default_settings(0);
    bool custom_tol_feas = false, custom_tol_gap = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (std::strcmp(argv[i], "--precision") == 0 && i + 1 < argc) {
            cfg.precision_bits = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        } else if (std::strcmp(argv[i], "--max-iter") == 0 && i + 1 < argc) {
            cfg.max_iter = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        } else if (std::strcmp(argv[i], "--tol-feas") == 0 && i + 1 < argc) {
            cfg.tol_feas = std::strtod(argv[++i], nullptr);
            custom_tol_feas = true;
        } else if (std::strcmp(argv[i], "--tol-gap") == 0 && i + 1 < argc) {
            cfg.tol_gap_abs = cfg.tol_gap_rel = std::strtod(argv[++i], nullptr);
            custom_tol_gap = true;
        } else if (std::strcmp(argv[i], "--no-col32") == 0) {
            cfg.use_col32_imma = 0;
        } else if (std::strcmp(argv[i], "--progressive") == 0 || std::strcmp(argv[i], "--ooc") == 0) {
            std::fprintf(stderr, "Option %s is only supported via the Dual S-Matrix C-ABI (`sdpxg_prepare`), not the general .sdpxb file CLI.\n", argv[i]);
            return 2;
        } else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            cfg.device_id = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
        } else if (std::strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            output_json = argv[++i];
        } else if (std::strcmp(argv[i], "-v") == 0 || std::strcmp(argv[i], "--verbose") == 0) {
            cfg.verbose = 1;
        } else if (argv[i][0] != '-') {
            input_path = argv[i];
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", argv[i]);
            return 2;
        }
    }
    if (input_path.empty()) {
        std::fprintf(stderr, "Missing input .sdpxb file.\n");
        return 2;
    }
    if (cfg.precision_bits > 0) {
        sdpxg_settings d = sdpxg_default_settings(cfg.precision_bits);
        if (!custom_tol_feas) cfg.tol_feas = d.tol_feas;
        if (!custom_tol_gap) { cfg.tol_gap_abs = d.tol_gap_abs; cfg.tol_gap_rel = d.tol_gap_rel; }
    } else {
        /* Auto-precision: keep sentinel 0.0 for unspecified tolerances so sdpxg_prepare_file
         * fills them from the detected file precision (e.g. 1e-44 / 1e-22 for 512-bit). */
        if (!custom_tol_feas) cfg.tol_feas = 0.0;
        if (!custom_tol_gap) { cfg.tol_gap_abs = 0.0; cfg.tol_gap_rel = 0.0; }
    }

    sdpxg_handle* handle = nullptr;
    int32_t rc = sdpxg_prepare_file(input_path.c_str(), &cfg, &handle);
    if (rc != SDPXG_OK || !handle) {
        std::fprintf(stderr, "[sdpx-gpu-cli] prepare_file failed: %s (%d)\n", status_name(rc), rc);
        return 1;
    }

    sdpxg_result res{};
    rc = sdpxg_solve(handle, &res);

    std::printf(
        "status=%s prec=%u-bit iters=%u tier=%u pobj=%.15e dobj=%.15e "
        "rp=%.3e rd=%.3e gap=%.3e time_ms=%.2f imma_ms=%.2f\n",
        status_name(res.status), res.precision_bits, res.iterations, res.active_precond_tier,
        res.obj_primal, res.obj_dual, res.res_primal, res.res_dual, res.gap_rel,
        res.solve_time_ms, res.imma_time_ms);

    if (!output_json.empty()) {
        std::ofstream out(output_json);
        if (out) {
            out << "{\n"
                << "  \"status\": \"" << status_name(res.status) << "\",\n"
                << "  \"precision_bits\": " << res.precision_bits << ",\n"
                << "  \"iterations\": " << res.iterations << ",\n"
                << "  \"active_precond_tier\": " << res.active_precond_tier << ",\n"
                << "  \"obj_primal\": " << res.obj_primal << ",\n"
                << "  \"obj_dual\": " << res.obj_dual << ",\n"
                << "  \"res_primal\": " << res.res_primal << ",\n"
                << "  \"res_dual\": " << res.res_dual << ",\n"
                << "  \"gap_rel\": " << res.gap_rel << ",\n"
                << "  \"solve_time_ms\": " << res.solve_time_ms << ",\n"
                << "  \"imma_time_ms\": " << res.imma_time_ms << "\n"
                << "}\n";
        }
    }

    sdpxg_destroy(handle);
    return (res.status == SDPXG_SOLVED || res.status == SDPXG_PRIMAL_INFEASIBLE || res.status == SDPXG_DUAL_INFEASIBLE) ? 0 : 1;
}
