cmake_minimum_required(VERSION 3.28)
project(udit_04b LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Compile explicitly for Blackwell family-specific target sm_120f (CUDA 13.4).
# Disable CMake's auto-injected -gencode flags so nvcc receives a clean -arch=sm_120f.
set(CMAKE_CUDA_ARCHITECTURES OFF)

find_package(CUDAToolkit 13.0 REQUIRED)

set(UDIT_CUDA_FLAGS
    -arch=sm_120f
    --expt-relaxed-constexpr
    --extended-lambda
    -D__NV_NO_VECTOR_DEPRECATION_DIAG
    -Xcompiler=-fPIC
    -Xcompiler=-Wall
    -Xcompiler=-Wextra
)

set(UDIT_CXX_FLAGS
    -fPIC
    -Wall
    -Wextra
)

set(UDIT_KERNEL_SOURCES
    src/kernels/gemm_sm120f.cu
    src/kernels/norm_adaln_rope.cu
    src/kernels/flash_attn_sm120f.cu
    src/kernels/spatial_convnext.cu
    src/kernels/optim_losses.cu
)

set(UDIT_ENGINE_SOURCES
    src/engine/udit_model.cu
    src/engine/udit_trainer.cu
    src/engine/udit_c_api.cu
)

add_library(udit_sm120f SHARED
    ${UDIT_KERNEL_SOURCES}
    ${UDIT_ENGINE_SOURCES}
)

target_include_directories(udit_sm120f PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src/include
)

target_compile_options(udit_sm120f PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:${UDIT_CUDA_FLAGS}>
    $<$<COMPILE_LANGUAGE:CXX>:${UDIT_CXX_FLAGS}>
)

target_link_libraries(udit_sm120f PUBLIC
    CUDA::cudart
    CUDA::cublasLt
    CUDA::cublas
    CUDA::curand
)

add_library(udit_train_ops SHARED
    src/engine/udit_train_ops.cu
)

target_compile_options(udit_train_ops PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:${UDIT_CUDA_FLAGS}>
    $<$<COMPILE_LANGUAGE:CXX>:${UDIT_CXX_FLAGS}>
)

target_link_libraries(udit_train_ops PUBLIC
    CUDA::cudart
    CUDA::cublasLt
)

# Optional zero-Python-overhead PyTorch C++20 TORCH_LIBRARY extension
set(_UDIT_PYTHON_CANDIDATE "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python")
if(NOT EXISTS "${_UDIT_PYTHON_CANDIDATE}")
    find_program(_UDIT_PYTHON_CANDIDATE NAMES python3 python)
endif()
if(_UDIT_PYTHON_CANDIDATE)
    execute_process(
        COMMAND "${_UDIT_PYTHON_CANDIDATE}" -c
            "import torch.utils.cpp_extension as c; print(';'.join(c.include_paths())); print(c.library_paths()[0])"
        OUTPUT_VARIABLE _TORCH_PATHS_OUT
        RESULT_VARIABLE _TORCH_PATHS_RC
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(_TORCH_PATHS_RC EQUAL 0)
        string(REPLACE "\n" ";" _TORCH_LINES "${_TORCH_PATHS_OUT}")
        list(LENGTH _TORCH_LINES _TORCH_NLINES)
        if(_TORCH_NLINES GREATER_EQUAL 2)
            list(POP_BACK _TORCH_LINES _TORCH_LIB_DIR)
            set(_TORCH_INC_DIRS "${_TORCH_LINES}")
            add_library(udit_train_torch SHARED
                src/engine/udit_train_torch.cpp
            )
            target_include_directories(udit_train_torch PRIVATE
                ${_TORCH_INC_DIRS}
            )
            target_compile_options(udit_train_torch PRIVATE
                ${UDIT_CXX_FLAGS}
                -Wno-unused-parameter
            )
            target_link_directories(udit_train_torch PRIVATE
                ${_TORCH_LIB_DIR}
            )
            target_link_libraries(udit_train_torch PRIVATE
                udit_train_ops
                CUDA::cudart
                torch
                torch_cpu
                torch_cuda
                c10
                c10_cuda
            )
            set_target_properties(udit_train_torch PROPERTIES
                BUILD_RPATH "$ORIGIN;${_TORCH_LIB_DIR}"
            )
            message(STATUS "Configured udit_train_torch C++20 TORCH_LIBRARY extension")
        endif()
    else()
        message(STATUS "PyTorch not found via ${_UDIT_PYTHON_CANDIDATE}; skipping udit_train_torch")
    endif()
endif()

add_executable(udit_train src/cli/udit_train_main.cu)
target_compile_options(udit_train PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:${UDIT_CUDA_FLAGS}>
    $<$<COMPILE_LANGUAGE:CXX>:${UDIT_CXX_FLAGS}>
)
target_link_libraries(udit_train PRIVATE udit_sm120f)

add_executable(udit_infer src/cli/udit_infer_main.cu)
target_compile_options(udit_infer PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:${UDIT_CUDA_FLAGS}>
    $<$<COMPILE_LANGUAGE:CXX>:${UDIT_CXX_FLAGS}>
)
target_link_libraries(udit_infer PRIVATE udit_sm120f)

enable_testing()
add_executable(test_udit_cuda tests/test_udit_cuda.cu)
target_compile_options(test_udit_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:${UDIT_CUDA_FLAGS}>
    $<$<COMPILE_LANGUAGE:CXX>:${UDIT_CXX_FLAGS}>
)
target_link_libraries(test_udit_cuda PRIVATE udit_sm120f)
add_test(NAME test_udit_cuda COMMAND test_udit_cuda)
