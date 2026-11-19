# CMake + CUDA language: two .cu files linked with separable compilation (a
# __device__ function and an extern __constant__ used across them), a C++ host
# file calling the CUDA runtime and cuBLAS, a C file.
cmake_minimum_required(VERSION 3.20)
project(bi_cmake LANGUAGES C CXX CUDA)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 89)
endif()
find_package(CUDAToolkit REQUIRED)

add_library(kern STATIC src/scale.cu src/reduce.cu)
target_include_directories(kern PUBLIC include)
set_target_properties(kern PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_compile_options(kern PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=-Wall>)

add_library(csum STATIC src/checksum.c)
target_include_directories(csum PUBLIC include)

add_executable(app src/main.cpp)
target_link_libraries(app PRIVATE kern csum CUDA::cudart CUDA::cublas)

enable_testing()
add_test(NAME app COMMAND app)
