/* cu2sycl: C-compatible stand-in for CUDA's <cuda_runtime.h>, for C sources that use CUDA's types
 * but no CUDA calls (those are translated as C++).  Same layout as cu2sycl's types. */
#ifndef CU2SYCL_C_CUDA_RUNTIME_H
#define CU2SYCL_C_CUDA_RUNTIME_H
#include "cuda_runtime_api.h"
#include "vector_functions.h"
#endif
