// Driver-side stand-in for PyTorch's c10/cuda/CUDAException.h (part of
// libtorch, not header-only).  flash_fwd_launch_template.h only uses the two
// host-side error-check macros below; same contract: abort on a CUDA error.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define C10_CUDA_CHECK(EXPR)                                                                 \
  do {                                                                                       \
    const cudaError_t c10_err_ = (EXPR);                                                     \
    if (c10_err_ != cudaSuccess) {                                                           \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(c10_err_), __FILE__, \
                   __LINE__);                                                                \
      std::abort();                                                                          \
    }                                                                                        \
  } while (0)
#define C10_CUDA_KERNEL_LAUNCH_CHECK() C10_CUDA_CHECK(cudaGetLastError())
