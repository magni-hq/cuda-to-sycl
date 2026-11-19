# Builds cu2sycl's translation of llama.cpp's ggml-cuda as a drop-in
# `libggml-cuda.so` for a GGML_BACKEND_DL=ON llama.cpp build.
#
# The host side of llama.cpp (ggml-base, ggml-cpu, llama, tools, tests) is
# built normally with the host compiler; ggml then dlopen()s
# `libggml-cuda.so` from the executable directory or the current directory
# and calls its `ggml_backend_init` (GGML_BACKEND_DL_IMPL in ggml-cuda.cu).
# This project compiles the translated sources with DPC++ into exactly that
# module, so test-backend-ops / llama-bench / llama-completion pick it up as
# the CUDA backend ("CUDA0") with no change to llama.cpp.
#
#   cmake -S bench/ggml/backend -B build -G Ninja -DCMAKE_CXX_COMPILER=clang++ \
#         -DCU2SYCL_OUT=bench/ggml/_work/ggml-sycl-out -DLLAMA_SRC=<llama.cpp> \
#         -DGGML_BASE_LIB=<host build>/bin/libggml-base.so
#   ninja -C build -k 0 ggml-cuda
#
# The source list mirrors ggml/src/ggml-cuda/CMakeLists.txt (top-level *.cu,
# the fattn-tile/fattn-mma/mmq/mmf template instances, and the fattn-vec
# instances selected by GGML_CUDA_FA_QUANTS).
cmake_minimum_required(VERSION 3.20)
project(ggml_cuda_cu2sycl CXX)

set(CU2SYCL_OUT    ""                      CACHE PATH     "cu2sycl output: ggml-cuda/, include/cu2sycl/, ggml-common.h")
set(LLAMA_SRC      ""                      CACHE PATH     "llama.cpp tree (only ggml/include and ggml/src/*.h are used)")
set(GGML_BASE_LIB  ""                      CACHE FILEPATH "libggml-base.so of the host build (Windows: ggml-base.lib)")
set(CU2SYCL_STUBS  ""                      CACHE PATH     "optional stand-in headers (cublas_v2.h, cub/, ...), searched last")
set(SYCL_TARGET    "nvptx64-nvidia-cuda"   CACHE STRING   "-fsycl-targets value")
set(SYCL_ARCH      "sm_89"                 CACHE STRING   "--offload-arch for the SYCL target (empty: compiler default)")
set(SYCL_CUDA_PATH "/usr/local/cuda"       CACHE PATH     "--cuda-path for the NVPTX target (empty: none)")
set(SYCL_EXTRA_FLAGS ""                    CACHE STRING   "extra compile flags (e.g. -ferror-limit=0)")
set(GGML_CUDA_FA_QUANTS "q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3" CACHE STRING
    "FlashAttention vec instances, as in ggml/CMakeLists.txt")
# Compile definitions of the nvcc ggml-cuda target. The Modal pipeline passes
# the ones it reads from the nvcc build's compile_commands.json so both
# backends are configured identically; the default matches
# GGML_BACKEND_DL=ON GGML_CUDA_NO_VMM=ON GGML_CUDA_GRAPHS=OFF GGML_CUDA_NCCL=OFF.
set(GGML_CUDA_DEFINES "" CACHE STRING "compile definitions (empty: computed defaults)")

foreach (v CU2SYCL_OUT LLAMA_SRC GGML_BASE_LIB)
    if (NOT ${v})
        message(FATAL_ERROR "${v} is required")
    endif()
endforeach()

set(CU ${CU2SYCL_OUT}/ggml-cuda)

# ---- sources (same globs as ggml/src/ggml-cuda/CMakeLists.txt, .cu -> .cpp)
file(GLOB SRCS "${CU}/*.cpp")
foreach (pat fattn-tile fattn-mma mmq mmf)
    file(GLOB S "${CU}/template-instances/${pat}*.cpp")
    list(APPEND SRCS ${S})
endforeach()

set(FA_TYPES q4_0 q4_1 q5_0 q5_1 q8_0 bf16 f16 f8_e4m3)
string(TOLOWER "${GGML_CUDA_FA_QUANTS}" FA_QUANTS)
string(REPLACE "," ";" FA_QUANTS "${FA_QUANTS}")
if (FA_QUANTS STREQUAL "all")
    set(FA_COMBINATIONS "")
    foreach (V IN LISTS FA_TYPES)
        foreach (K IN LISTS FA_TYPES)
            list(APPEND FA_COMBINATIONS ${K}-${V})
        endforeach()
    endforeach()
else()
    set(FA_COMBINATIONS f16-f16 ${FA_QUANTS})
endif()
list(REMOVE_DUPLICATES FA_COMBINATIONS)
foreach (C IN LISTS FA_COMBINATIONS)
    list(APPEND SRCS "${CU}/template-instances/fattn-vec-instance-${C}.cpp")
endforeach()
list(LENGTH SRCS n_srcs)
message(STATUS "cu2sycl ggml-cuda: ${n_srcs} translation units")

if (NOT GGML_CUDA_DEFINES)
    set(GGML_CUDA_DEFINES GGML_BACKEND_DL GGML_BACKEND_BUILD GGML_BACKEND_SHARED GGML_SHARED
                          GGML_SCHED_MAX_COPIES=4 GGML_CUDA_NO_VMM)
    string(REPLACE ";" "," FA_Q "${FA_QUANTS}")
    list(APPEND GGML_CUDA_DEFINES "GGML_CUDA_FA_QUANTS=\"${FA_Q}\"")
    foreach (V IN LISTS FA_TYPES)
        foreach (K IN LISTS FA_TYPES)
            string(TOUPPER "GGML_CUDA_FA_${K}_${V}" D)
            if ("${K}-${V}" IN_LIST FA_COMBINATIONS)
                list(APPEND GGML_CUDA_DEFINES ${D}=1)
            else()
                list(APPEND GGML_CUDA_DEFINES ${D}=0)
            endif()
        endforeach()
    endforeach()
endif()

# ---- SYCL flags (compile and link: the device image is linked into the module)
set(SYCL_FLAGS -fsycl -fsycl-targets=${SYCL_TARGET})
if (SYCL_ARCH)
    list(APPEND SYCL_FLAGS -Xsycl-target-backend=${SYCL_TARGET} --offload-arch=${SYCL_ARCH})
endif()
if (SYCL_CUDA_PATH AND SYCL_TARGET MATCHES "nvptx|nvidia")
    list(APPEND SYCL_FLAGS --cuda-path=${SYCL_CUDA_PATH})
endif()
# ggml-cuda is compiled by nvcc without -rdc (no cross-TU device calls), so
# skip SYCL's whole-program device link as well
option(CU2SYCL_SYCL_RDC "link device code of all translation units together (-fsycl-rdc)" OFF)
if (NOT CU2SYCL_SYCL_RDC)
    list(APPEND SYCL_FLAGS -fno-sycl-rdc)
endif()
# CUDA grids can exceed INT_MAX work-items (e.g. pad_reflect_1d in test-backend-ops);
# DPC++ otherwise assumes id/range queries fit in an int and throws at launch.
list(APPEND SYCL_FLAGS -fsycl-id-queries-range=size_t)
# the rest of nvcc -use_fast_math (ggml-cuda's flag): --fmad=true contracts
# a*b+c across statements (device code only).  Its --ftz=true is left out:
# nvcc flushes only float denormals, but clang's -fgpu-flush-denormals-to-zero
# also puts .ftz on NVPTX f16 arithmetic and f16->f32 conversions, which zeroes
# the subnormal fp16 block scales of real K-quant weights (Llama-3.1-8B Q4_K_M:
# 3,064 of 65,536 blocks in one layer; perplexity 1.2e6 instead of 7.3).
# oneAPI's icx/icpx default to -fp-model=fast, which also assumes no NaNs or
# infinities (ggml's -INFINITY masks then fold away: TOP_K_MASK fails) and
# reassociates; nvcc -use_fast_math does neither, so start from IEEE semantics
# and add back only nvcc's fast-math pieces below
if (CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    if (CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        list(APPEND SYCL_FLAGS /fp:precise)
    else()
        list(APPEND SYCL_FLAGS -fp-model=precise)
    endif()
endif()
# CUDA code type-puns freely (ggml top-k-mask: a 'half fill[8]' read as one
# int4).  Under type-based alias analysis the int load does not alias the half
# stores, and Intel's device compiler folds it to undef: the -inf fill is never
# written (TOP_K_MASK fails on an Arc B390).  Device code for non-NVPTX targets
# is compiled without it; the NVPTX build keeps clang's default.
if (SYCL_TARGET MATCHES "nvptx|nvidia")
    set(CU2SYCL_NO_STRICT_ALIASING_DEFAULT OFF)
else()
    set(CU2SYCL_NO_STRICT_ALIASING_DEFAULT ON)
endif()
option(CU2SYCL_NO_STRICT_ALIASING "compile device code with -fno-strict-aliasing" ${CU2SYCL_NO_STRICT_ALIASING_DEFAULT})
if (CU2SYCL_NO_STRICT_ALIASING)
    list(APPEND SYCL_FLAGS "SHELL:-Xsycl-target-frontend -fno-strict-aliasing")
endif()
option(CU2SYCL_FAST_MATH "match nvcc -use_fast_math codegen" ON)
if (CU2SYCL_FAST_MATH)
    list(APPEND SYCL_FLAGS "SHELL:-Xsycl-target-frontend -ffp-contract=fast")
endif()

# nvcc addresses shared memory with 32-bit pointers; LLVM's NVPTX backend uses
# 64-bit generic-width ones unless told otherwise (clang -fcuda-short-ptr),
# which costs 64-bit address arithmetic in shared-memory-heavy kernels
option(CU2SYCL_SHORT_PTR "32-bit shared/const/local pointers in device code" OFF)
if (CU2SYCL_SHORT_PTR)
    list(APPEND SYCL_FLAGS "SHELL:-Xsycl-target-frontend -fcuda-short-ptr")
endif()

# the vendor BLAS for the cuBLAS shim's GEMMs, as ggml-sycl links it
option(CU2SYCL_ONEMKL "run cuBLAS GEMMs through Intel oneMKL" OFF)
if (CU2SYCL_ONEMKL)
    find_package(MKL REQUIRED)
endif()

add_library(ggml-base SHARED IMPORTED)
set_target_properties(ggml-base PROPERTIES IMPORTED_LOCATION ${GGML_BASE_LIB})
if (WIN32)
    # Windows links against the import library (ggml-base.lib) of ggml-base.dll
    set_target_properties(ggml-base PROPERTIES IMPORTED_IMPLIB ${GGML_BASE_LIB})
    # as ggml/CMakeLists.txt does for MSVC-compatible compilers
    set(WIN_DEFINES _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()

function(cu2sycl_ggml_module target)
    add_library(${target} MODULE ${ARGN})
    target_compile_definitions(${target} PRIVATE ${GGML_CUDA_DEFINES} ${WIN_DEFINES})
    separate_arguments(EXTRA UNIX_COMMAND "${SYCL_EXTRA_FLAGS}")
    target_compile_options(${target} PRIVATE ${SYCL_FLAGS} ${EXTRA})
    target_link_options(${target} PRIVATE ${SYCL_FLAGS})
    # translated tree first, so its ggml-common.h shadows the original
    target_include_directories(${target} PRIVATE ${CU} ${CU2SYCL_OUT} ${CU2SYCL_OUT}/include
                               ${LLAMA_SRC}/ggml/src ${LLAMA_SRC}/ggml/include)
    if (CU2SYCL_STUBS)
        target_include_directories(${target} PRIVATE ${CU2SYCL_STUBS})
    endif()
    target_link_libraries(${target} PRIVATE ggml-base)
    if (CU2SYCL_ONEMKL)
        # cuBLAS GEMMs -> oneMKL (cu2sycl/cublas.hpp, CU2SYCL_USE_ONEMKL)
        target_compile_definitions(${target} PRIVATE CU2SYCL_USE_ONEMKL)
        target_link_libraries(${target} PRIVATE MKL::MKL_SYCL::BLAS)
    endif()
    set_target_properties(${target} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
endfunction()

cu2sycl_ggml_module(ggml-cuda ${SRCS})

# Toolchain probe: a ~50-line DPC++ module that ggml loads through
# GGML_BACKEND_PATH. It runs one SYCL kernel at load time, so it checks the
# integration (dlopen of a -fsycl module into gcc-built tools, device image
# registration, SYCL CUDA adapter next to the CUDA runtime) independently of
# whether the translation compiles.
cu2sycl_ggml_module(ggml-cu2sycl-probe ${CMAKE_CURRENT_SOURCE_DIR}/probe.cpp)
