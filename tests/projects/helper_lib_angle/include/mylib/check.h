// error checking in the style of vendored helper headers: angle-bracket
// include through -I, macros that call the runtime, a timer built on events
#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include "timer.h"

#define CHECK_CUDA(call)                                                         \
  do {                                                                           \
    cudaError_t err_ = (call);                                                   \
    if (err_ != cudaSuccess) {                                                   \
      fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_),     \
              __FILE__, __LINE__);                                               \
      exit(1);                                                                   \
    }                                                                            \
  } while (0)

inline int pick_device() {
  int n = 0;
  CHECK_CUDA(cudaGetDeviceCount(&n));
  int best = 0, best_sm = -1;
  for (int d = 0; d < n; ++d) {
    cudaDeviceProp p;
    CHECK_CUDA(cudaGetDeviceProperties(&p, d));
    if (p.multiProcessorCount > best_sm) { best_sm = p.multiProcessorCount; best = d; }
  }
  CHECK_CUDA(cudaSetDevice(best));
  return best;
}
