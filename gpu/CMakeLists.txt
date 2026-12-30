cmake_minimum_required(VERSION 3.22)
project(sdpx_gpu LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Default to Turing T4 (sm_75) and modern NVIDIA architectures (Ampere/Ada/Hopper).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "75")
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
    CUDA::cublas
    CUDA::cublasLt
)

target_compile_options(sdpx_gpu PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math=false --expt-relaxed-constexpr -Xcompiler=-O3>
)

add_executable(t4_full_verify
    native/tests/t4_full_verify.cu
)
target_link_libraries(t4_full_verify PRIVATE sdpx_gpu)
target_compile_options(t4_full_verify PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr -Xcompiler=-O3>
)
