cmake_minimum_required(VERSION 3.22)
project(sdpx_gpu LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Support Turing (T4=75), Ampere (A100=80), Ada (4080=89), Hopper (H100=90)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "75;80;89" CACHE STRING "Target CUDA SMs")
endif()

find_package(CUDAToolkit REQUIRED)

add_library(sdpx_gpu STATIC
    native/src/rns_engine.cu
    native/src/gpu_ipm_solver.cu
)

target_include_directories(sdpx_gpu PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/native/include
    ${CMAKE_CURRENT_SOURCE_DIR}/native/src
)

target_link_libraries(sdpx_gpu PUBLIC
    CUDA::cudart
    CUDA::cublasLt
)

target_compile_options(sdpx_gpu PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo;-Xcompiler=-fPIC>
    $<$<COMPILE_LANGUAGE:CXX>:-O3;-fPIC>
)

# Standalone native GPU CLI (zero Rust dependency!)
add_executable(sdpx-gpu-cli
    native/src/cli.cpp
)
target_link_libraries(sdpx-gpu-cli PRIVATE sdpx_gpu)

# Comprehensive Live GPU Verification & Roofline Benchmark Suite
add_executable(gpu_full_certify
    native/tests/gpu_full_certify.cu
)
target_link_libraries(gpu_full_certify PRIVATE sdpx_gpu)
target_compile_options(gpu_full_certify PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo>
)

# Keep original T4 smoke test target if present
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/native/tests/t4_full_verify.cu")
    add_executable(t4_full_verify
        native/tests/t4_full_verify.cu
    )
    target_link_libraries(t4_full_verify PRIVATE sdpx_gpu CUDA::cublas)
endif()
