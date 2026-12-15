#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace sdpx_cuda {

// Minimal portable CUDA Driver / NVRTC / cuBLAS / cuBLASLt ABI definitions
// so we can dynamically load CUDA 12 or CUDA 13 with ZERO link-time .lib/.so dependencies.

using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUevent = void*;
using CUgraph = void*;
using CUgraphExec = void*;
using CUdeviceptr = uint64_t;
constexpr int CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 1;

constexpr CUresult CUDA_SUCCESS = 0;
constexpr int CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16;
constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75;
constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76;
constexpr unsigned int CU_STREAM_NON_BLOCKING = 0x1;
constexpr unsigned int CU_EVENT_DISABLE_TIMING = 0x2;

using nvrtcResult = int;
using nvrtcProgram = void*;
constexpr nvrtcResult NVRTC_SUCCESS = 0;

using cublasStatus_t = int;
using cublasHandle_t = void*;
constexpr cublasStatus_t CUBLAS_STATUS_SUCCESS = 0;

enum cublasOperation_t : int {
    CUBLAS_OP_N = 0,
    CUBLAS_OP_T = 1,
    CUBLAS_OP_C = 2,
};

enum cudaDataType_t : int {
    CUDA_R_16F = 2,
    CUDA_R_32F = 0,
    CUDA_R_64F = 1,
    CUDA_R_8I = 3,
    CUDA_R_32I = 10,
    CUDA_R_8U = 8,
};

enum cublasComputeType_t : int {
    CUBLAS_COMPUTE_32F = 68 - 0, // overridden explicitly below
    CUBLAS_COMPUTE_32I = 70,     // wait: check exact enum values in cuda13/include/cublas_api.h!
};

// Exact verified values from CUDA 12/13 cublas_api.h:
//   CUBLAS_COMPUTE_16F = 64
//   CUBLAS_COMPUTE_32F = 68
//   CUBLAS_COMPUTE_64F = 70
//   CUBLAS_COMPUTE_32I = 72
//   CUBLAS_COMPUTE_32I_PEDANTIC = 73
constexpr int SDPX_CUBLAS_COMPUTE_32F = 68;
constexpr int SDPX_CUBLAS_COMPUTE_64F = 70;
constexpr int SDPX_CUBLAS_COMPUTE_32I = 72;
constexpr int SDPX_CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT = 79;
constexpr int SDPX_CUBLAS_GEMM_DEFAULT = -1;
constexpr int SDPX_CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99;

struct DynLib {
#ifdef _WIN32
    HMODULE handle = nullptr;
    bool open(const char* name) {
        handle = LoadLibraryA(name);
        return handle != nullptr;
    }
    void* sym(const char* name) const {
        return handle ? reinterpret_cast<void*>(GetProcAddress(handle, name)) : nullptr;
    }
    void close() {
        if (handle) {
            FreeLibrary(handle);
            handle = nullptr;
        }
    }
#else
    void* handle = nullptr;
    bool open(const char* name) {
        handle = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
        return handle != nullptr;
    }
    void* sym(const char* name) const {
        return handle ? dlsym(handle, name) : nullptr;
    }
    void close() {
        if (handle) {
            dlclose(handle);
            handle = nullptr;
        }
    }
#endif
};

struct CudaApi {
    DynLib lib_cuda;
    DynLib lib_nvrtc;
    DynLib lib_cublas;

    // Driver API
    CUresult (*cuInit)(unsigned int) = nullptr;
    CUresult (*cuDeviceGetCount)(int*) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
    CUresult (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
    CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice) = nullptr;
    CUresult (*cuDevicePrimaryCtxRelease)(CUdevice) = nullptr;
    CUresult (*cuCtxSetCurrent)(CUcontext) = nullptr;
    CUresult (*cuCtxSynchronize)(void) = nullptr;
    CUresult (*cuMemGetInfo)(size_t*, size_t*) = nullptr;
    CUresult (*cuMemAlloc)(CUdeviceptr*, size_t) = nullptr;
    CUresult (*cuMemFree)(CUdeviceptr) = nullptr;
    CUresult (*cuMemAllocHost)(void**, size_t) = nullptr;
    CUresult (*cuMemFreeHost)(void*) = nullptr;
    CUresult (*cuMemcpyHtoD)(CUdeviceptr, const void*, size_t) = nullptr;
    CUresult (*cuMemcpyDtoH)(void*, CUdeviceptr, size_t) = nullptr;
    CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void*, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyDtoHAsync)(void*, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuMemcpyDtoDAsync)(CUdeviceptr, CUdeviceptr, size_t, CUstream) = nullptr;
    CUresult (*cuMemsetD8Async)(CUdeviceptr, unsigned char, size_t, CUstream) = nullptr;
    CUresult (*cuStreamCreate)(CUstream*, unsigned int) = nullptr;
    CUresult (*cuStreamDestroy)(CUstream) = nullptr;
    CUresult (*cuStreamSynchronize)(CUstream) = nullptr;
    CUresult (*cuStreamWaitEvent)(CUstream, CUevent, unsigned int) = nullptr;
    CUresult (*cuEventCreate)(CUevent*, unsigned int) = nullptr;
    CUresult (*cuEventDestroy)(CUevent) = nullptr;
    CUresult (*cuEventRecord)(CUevent, CUstream) = nullptr;
    CUresult (*cuEventSynchronize)(CUevent) = nullptr;
    CUresult (*cuEventElapsedTime)(float*, CUevent, CUevent) = nullptr;
    CUresult (*cuModuleLoadData)(CUmodule*, const void*) = nullptr;
    CUresult (*cuModuleUnload)(CUmodule) = nullptr;
    CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
    CUresult (*cuModuleGetGlobal)(CUdeviceptr*, size_t*, CUmodule, const char*) = nullptr;
    CUresult (*cuLaunchKernel)(
        CUfunction,
        unsigned int, unsigned int, unsigned int,
        unsigned int, unsigned int, unsigned int,
        unsigned int, CUstream, void**, void**
    ) = nullptr;
    CUresult (*cuGetErrorString)(CUresult, const char**) = nullptr;

    // Optional CUDA Graph API (eliminates WDDM per-launch latency in db_solve!)
    CUresult (*cuStreamBeginCapture)(CUstream, int) = nullptr;
    CUresult (*cuStreamEndCapture)(CUstream, CUgraph*) = nullptr;
    CUresult (*cuGraphInstantiateWithFlags)(CUgraphExec*, CUgraph, uint64_t) = nullptr;
    CUresult (*cuGraphLaunch)(CUgraphExec, CUstream) = nullptr;
    CUresult (*cuGraphDestroy)(CUgraph) = nullptr;
    CUresult (*cuGraphExecDestroy)(CUgraphExec) = nullptr;

    // NVRTC API
    nvrtcResult (*nvrtcCreateProgram)(
        nvrtcProgram*, const char*, const char*, int, const char* const*, const char* const*
    ) = nullptr;
    nvrtcResult (*nvrtcDestroyProgram)(nvrtcProgram*) = nullptr;
    nvrtcResult (*nvrtcCompileProgram)(nvrtcProgram, int, const char* const*) = nullptr;
    nvrtcResult (*nvrtcGetPTXSize)(nvrtcProgram, size_t*) = nullptr;
    nvrtcResult (*nvrtcGetPTX)(nvrtcProgram, char*) = nullptr;
    nvrtcResult (*nvrtcGetProgramLogSize)(nvrtcProgram, size_t*) = nullptr;
    nvrtcResult (*nvrtcGetProgramLog)(nvrtcProgram, char*) = nullptr;

    // cuBLAS API
    cublasStatus_t (*cublasCreate)(cublasHandle_t*) = nullptr;
    cublasStatus_t (*cublasDestroy)(cublasHandle_t) = nullptr;
    cublasStatus_t (*cublasSetStream)(cublasHandle_t, CUstream) = nullptr;
    cublasStatus_t (*cublasGetVersion)(cublasHandle_t, int*) = nullptr;
    cublasStatus_t (*cublasGemmEx)(
        cublasHandle_t, int, int,
        int, int, int,
        const void*,
        const void*, int, int,
        const void*, int, int,
        const void*,
        void*, int, int,
        int, int
    ) = nullptr;
    cublasStatus_t (*cublasGemmStridedBatchedEx)(
        cublasHandle_t, int, int,
        int, int, int,
        const void*,
        const void*, int, int, long long,
        const void*, int, int, long long,
        const void*,
        void*, int, int, long long,
        int, int, int
    ) = nullptr;

    bool loaded = false;

    template <typename Fn>
    static bool load_sym(const DynLib& lib, Fn& out, const char* primary, const char* fallback = nullptr) {
        void* p = lib.sym(primary);
        if (!p && fallback) p = lib.sym(fallback);
        out = reinterpret_cast<Fn>(p);
        return out != nullptr;
    }

    bool load(std::string& err) {
        if (loaded) return true;
#ifdef _WIN32
        const char* cuda_names[] = {"nvcuda.dll", nullptr};
        const char* nvrtc_names[] = {
            "nvrtc64_130_0.dll", "nvrtc64_120_0.dll", "nvrtc64_120_0.alt.dll", nullptr
        };
        const char* cublas_names[] = {"cublas64_13.dll", "cublas64_12.dll", nullptr};
#else
        const char* cuda_names[] = {"libcuda.so.1", "libcuda.so", nullptr};
        const char* nvrtc_names[] = {"libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so", nullptr};
        const char* cublas_names[] = {"libcublas.so.13", "libcublas.so.12", "libcublas.so", nullptr};
#endif
        auto open_any = [](DynLib& lib, const char** names) -> bool {
            for (int i = 0; names[i]; ++i) {
                if (lib.open(names[i])) return true;
            }
            return false;
        };

        if (!open_any(lib_cuda, cuda_names)) {
            err = "failed to load CUDA driver library (nvcuda/libcuda)";
            return false;
        }
        if (!open_any(lib_nvrtc, nvrtc_names)) {
            err = "failed to load NVRTC library (nvrtc64_120_0/libnvrtc)";
            return false;
        }
        if (!open_any(lib_cublas, cublas_names)) {
            err = "failed to load cuBLAS library (cublas64_13/cublas64_12/libcublas)";
            return false;
        }

        bool ok = true;
        ok &= load_sym(lib_cuda, cuInit, "cuInit");
        ok &= load_sym(lib_cuda, cuDeviceGetCount, "cuDeviceGetCount");
        ok &= load_sym(lib_cuda, cuDeviceGet, "cuDeviceGet");
        ok &= load_sym(lib_cuda, cuDeviceGetName, "cuDeviceGetName");
        ok &= load_sym(lib_cuda, cuDeviceGetAttribute, "cuDeviceGetAttribute");
        ok &= load_sym(lib_cuda, cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
        ok &= load_sym(lib_cuda, cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease");
        ok &= load_sym(lib_cuda, cuCtxSetCurrent, "cuCtxSetCurrent");
        ok &= load_sym(lib_cuda, cuCtxSynchronize, "cuCtxSynchronize");
        ok &= load_sym(lib_cuda, cuMemGetInfo, "cuMemGetInfo_v2", "cuMemGetInfo");
        ok &= load_sym(lib_cuda, cuMemAlloc, "cuMemAlloc_v2", "cuMemAlloc");
        ok &= load_sym(lib_cuda, cuMemFree, "cuMemFree_v2", "cuMemFree");
        ok &= load_sym(lib_cuda, cuMemAllocHost, "cuMemAllocHost_v2", "cuMemAllocHost");
        ok &= load_sym(lib_cuda, cuMemFreeHost, "cuMemFreeHost");
        ok &= load_sym(lib_cuda, cuMemcpyHtoD, "cuMemcpyHtoD_v2", "cuMemcpyHtoD");
        ok &= load_sym(lib_cuda, cuMemcpyDtoH, "cuMemcpyDtoH_v2", "cuMemcpyDtoH");
        ok &= load_sym(lib_cuda, cuMemcpyHtoDAsync, "cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync");
        ok &= load_sym(lib_cuda, cuMemcpyDtoHAsync, "cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync");
        ok &= load_sym(lib_cuda, cuMemcpyDtoDAsync, "cuMemcpyDtoDAsync_v2", "cuMemcpyDtoDAsync");
        ok &= load_sym(lib_cuda, cuMemsetD8Async, "cuMemsetD8Async");
        ok &= load_sym(lib_cuda, cuStreamCreate, "cuStreamCreate");
        ok &= load_sym(lib_cuda, cuStreamDestroy, "cuStreamDestroy_v2", "cuStreamDestroy");
        ok &= load_sym(lib_cuda, cuStreamSynchronize, "cuStreamSynchronize");
        ok &= load_sym(lib_cuda, cuStreamWaitEvent, "cuStreamWaitEvent");
        ok &= load_sym(lib_cuda, cuEventCreate, "cuEventCreate");
        ok &= load_sym(lib_cuda, cuEventDestroy, "cuEventDestroy_v2", "cuEventDestroy");
        ok &= load_sym(lib_cuda, cuEventRecord, "cuEventRecord");
        ok &= load_sym(lib_cuda, cuEventSynchronize, "cuEventSynchronize");
        ok &= load_sym(lib_cuda, cuEventElapsedTime, "cuEventElapsedTime");
        ok &= load_sym(lib_cuda, cuModuleLoadData, "cuModuleLoadData");
        ok &= load_sym(lib_cuda, cuModuleUnload, "cuModuleUnload");
        ok &= load_sym(lib_cuda, cuModuleGetFunction, "cuModuleGetFunction");
        ok &= load_sym(lib_cuda, cuModuleGetGlobal, "cuModuleGetGlobal_v2", "cuModuleGetGlobal");
        ok &= load_sym(lib_cuda, cuLaunchKernel, "cuLaunchKernel");
        ok &= load_sym(lib_cuda, cuGetErrorString, "cuGetErrorString");

        // Optional CUDA Graph symbols (non-fatal if unavailable)
        load_sym(lib_cuda, cuStreamBeginCapture, "cuStreamBeginCapture_v2", "cuStreamBeginCapture");
        load_sym(lib_cuda, cuStreamEndCapture, "cuStreamEndCapture");
        load_sym(lib_cuda, cuGraphInstantiateWithFlags, "cuGraphInstantiateWithFlags");
        load_sym(lib_cuda, cuGraphLaunch, "cuGraphLaunch");
        load_sym(lib_cuda, cuGraphDestroy, "cuGraphDestroy");
        load_sym(lib_cuda, cuGraphExecDestroy, "cuGraphExecDestroy");

        ok &= load_sym(lib_nvrtc, nvrtcCreateProgram, "nvrtcCreateProgram");
        ok &= load_sym(lib_nvrtc, nvrtcDestroyProgram, "nvrtcDestroyProgram");
        ok &= load_sym(lib_nvrtc, nvrtcCompileProgram, "nvrtcCompileProgram");
        ok &= load_sym(lib_nvrtc, nvrtcGetPTXSize, "nvrtcGetPTXSize");
        ok &= load_sym(lib_nvrtc, nvrtcGetPTX, "nvrtcGetPTX");
        ok &= load_sym(lib_nvrtc, nvrtcGetProgramLogSize, "nvrtcGetProgramLogSize");
        ok &= load_sym(lib_nvrtc, nvrtcGetProgramLog, "nvrtcGetProgramLog");

        ok &= load_sym(lib_cublas, cublasCreate, "cublasCreate_v2");
        ok &= load_sym(lib_cublas, cublasDestroy, "cublasDestroy_v2");
        ok &= load_sym(lib_cublas, cublasSetStream, "cublasSetStream_v2");
        ok &= load_sym(lib_cublas, cublasGetVersion, "cublasGetVersion_v2");
        ok &= load_sym(lib_cublas, cublasGemmEx, "cublasGemmEx");
        ok &= load_sym(lib_cublas, cublasGemmStridedBatchedEx, "cublasGemmStridedBatchedEx");

        if (!ok) {
            err = "missing required CUDA/NVRTC/cuBLAS symbols";
            return false;
        }
        loaded = true;
        return true;
    }
};

} // namespace sdpx_cuda
