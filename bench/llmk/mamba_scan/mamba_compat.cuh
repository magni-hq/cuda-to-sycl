// Driver-side glue for mamba csrc/selective_scan without libtorch: the dropped
// <c10/util/{Half,BFloat16,complex}.h> come from the vendored PyTorch
// header-only types; at::Half / at::BFloat16 (used by Converter<> in
// selective_scan_common.h) are ATen's re-exports of the c10 types; the two
// launch-check macros of the dropped <c10/cuda/CUDAException.h> keep their
// meaning (C10_CUDA_KERNEL_LAUNCH_CHECK() == C10_CUDA_CHECK(cudaGetLastError())).
#pragma once
#include <cuda_runtime.h>

#include <initializer_list>

#include "common/llmk.cuh"
#include "torch/headeronly/util/BFloat16.h"
#include "torch/headeronly/util/Half.h"
#include "torch/headeronly/util/complex.h"

namespace at {
using c10::BFloat16;
using c10::Half;
}  // namespace at

#define C10_CUDA_CHECK(EXPR) LLMK_CHECK(EXPR)
#define C10_CUDA_KERNEL_LAUNCH_CHECK() C10_CUDA_CHECK(cudaGetLastError())
