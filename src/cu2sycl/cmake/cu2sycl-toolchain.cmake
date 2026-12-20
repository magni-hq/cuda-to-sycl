# cu2sycl CMake toolchain: build a CUDA project (project(... LANGUAGES CXX CUDA),
# enable_language(CUDA), find_package(CUDAToolkit), CUDA::cudart/cublas/...,
# CUDA_SEPARABLE_COMPILATION) as SYCL, with the project's CMakeLists unchanged.
#
#   cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=$(cu2sycl-cc --cmake-toolchain) \
#         [-DCU2SYCL_TARGET=nvptx64-nvidia-cuda -DCU2SYCL_OFFLOAD_ARCH=sm_89]
#
# The CUDA compiler becomes cu2sycl-cc (nvcc command lines; .cu files are
# translated by cu2sycl and compiled by the SYCL compiler) and the C++ compiler
# cu2sycl-cxx (C++ sources that use CUDA are translated too; links get -fsycl).
# The C compiler is unchanged.  Settings, as cache variables or environment
# variables at configure time (see python -m cu2sycl.cc --help):
#   CU2SYCL_SYCLCXX CU2SYCL_TARGET CU2SYCL_OFFLOAD_ARCH CU2SYCL_CUDA_PATH CU2SYCL_CC
#   CU2SYCL_FLAGS CU2SYCL_SYCLFLAGS CU2SYCL_PYTHON
#   CU2SYCL_ROOT   project translated as one program (default: the top source directory)
#   CU2SYCL_CACHE  translation cache (default: <build>/cu2sycl-cache)
# They are written into two wrapper scripts in <build>/cu2sycl-bin, so later
# builds need no environment.  An environment variable set at build time wins.

if(DEFINED ENV{_CU2SYCL_TC_BIN} AND EXISTS "$ENV{_CU2SYCL_TC_BIN}/nvcc")
  # a try_compile of this configure run: reuse the wrappers
  set(_cu2sycl_bin "$ENV{_CU2SYCL_TC_BIN}")
else()
  get_filename_component(_cu2sycl_pkg "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
  get_filename_component(_cu2sycl_pypath "${_cu2sycl_pkg}/.." ABSOLUTE)
  if(NOT CU2SYCL_PYTHON AND DEFINED ENV{CU2SYCL_PYTHON})
    set(CU2SYCL_PYTHON "$ENV{CU2SYCL_PYTHON}")
  endif()
  if(NOT CU2SYCL_PYTHON)
    find_program(CU2SYCL_PYTHON NAMES python3 python REQUIRED)
  endif()
  set(_cu2sycl_vars "SYCLCXX;TARGET;OFFLOAD_ARCH;CUDA_PATH;CC;FLAGS;SYCLFLAGS;ROOT;CACHE")
  foreach(v IN LISTS _cu2sycl_vars)
    if(NOT DEFINED CU2SYCL_${v} AND DEFINED ENV{CU2SYCL_${v}})
      set(CU2SYCL_${v} "$ENV{CU2SYCL_${v}}")
    endif()
  endforeach()
  if(NOT CU2SYCL_ROOT)
    set(CU2SYCL_ROOT "${CMAKE_SOURCE_DIR}")
  endif()
  if(NOT CU2SYCL_CACHE)
    set(CU2SYCL_CACHE "${CMAKE_BINARY_DIR}/cu2sycl-cache")
  endif()
  if(NOT CU2SYCL_OFFLOAD_ARCH AND CMAKE_CUDA_ARCHITECTURES MATCHES "^([0-9]+)")
    set(CU2SYCL_OFFLOAD_ARCH "sm_${CMAKE_MATCH_1}")
  endif()
  set(_cu2sycl_bin "${CMAKE_BINARY_DIR}/cu2sycl-bin")
  set(_env "")
  foreach(v IN LISTS _cu2sycl_vars)
    if(NOT "${CU2SYCL_${v}}" STREQUAL "")
      string(APPEND _env ": \"\${CU2SYCL_${v}:=${CU2SYCL_${v}}}\"; export CU2SYCL_${v}\n")
    endif()
  endforeach()
  set(_run "PYTHONPATH=\"${_cu2sycl_pypath}\${PYTHONPATH:+:\$PYTHONPATH}\" exec \"${CU2SYCL_PYTHON}\" -m cu2sycl.cc")
  file(WRITE "${_cu2sycl_bin}/nvcc"
       "#!/bin/sh\n# cu2sycl-cc (written by cu2sycl-toolchain.cmake)\n${_env}"
       "CU2SYCL_SELF=\"${_cu2sycl_bin}/nvcc\"; export CU2SYCL_SELF\n${_run} \"\$@\"\n")
  file(WRITE "${_cu2sycl_bin}/c++"
       "#!/bin/sh\n# cu2sycl-cxx (written by cu2sycl-toolchain.cmake)\n${_env}"
       "CU2SYCL_SELF=\"${_cu2sycl_bin}/nvcc\"; export CU2SYCL_SELF\n${_run} --cu2sycl-mode=c++ \"\$@\"\n")
  file(WRITE "${_cu2sycl_bin}/cc"
       "#!/bin/sh\n# cu2sycl-cc for C sources (written by cu2sycl-toolchain.cmake)\n${_env}"
       "CU2SYCL_SELF=\"${_cu2sycl_bin}/nvcc\"; export CU2SYCL_SELF\n${_run} --cu2sycl-mode=c \"\$@\"\n")
  file(CHMOD "${_cu2sycl_bin}/nvcc" "${_cu2sycl_bin}/c++" "${_cu2sycl_bin}/cc"
       PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
  set(ENV{_CU2SYCL_TC_BIN} "${_cu2sycl_bin}")
  unset(_env)
  unset(_run)
endif()

set(CMAKE_CUDA_COMPILER "${_cu2sycl_bin}/nvcc")
set(CMAKE_CXX_COMPILER "${_cu2sycl_bin}/c++")
set(CMAKE_C_COMPILER "${_cu2sycl_bin}/cc")    # C sources that call CUDA are translated
