// Driver-side glue for apex csrc/layer_norm_cuda_kernel.cu without libtorch.
// Not kernel code: the two names the kernels take from the dropped ATen headers.
//  - at::Half / at::BFloat16: ATen re-exports c10::Half / c10::BFloat16; here they
//    come from the vendored PyTorch header-only types (torch/headeronly/util).
//  - WARP_SHFL: ATen/cuda/DeviceUtils.cuh (pytorch@653ca89, lines 49-57, non-ROCm
//    branch).  That header is not in the sparse pytorch clone (torch/headeronly
//    only), so its one-line definition is reproduced verbatim here.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>

#include "torch/headeronly/util/BFloat16.h"
#include "torch/headeronly/util/Half.h"

namespace at {
using c10::BFloat16;
using c10::Half;
}  // namespace at

template <typename T>
__device__ __forceinline__ T WARP_SHFL(T value, int srcLane, int width = warpSize, unsigned int mask = 0xffffffff) {
  return __shfl_sync(mask, value, srcLane, width);
}
