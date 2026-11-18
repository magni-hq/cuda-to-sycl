// Driver-side glue for causal-conv1d's csrc/*.cu without libtorch: the dropped
// <c10/util/Half.h>, <c10/util/BFloat16.h> come from the vendored PyTorch
// header-only types, and the two launch-check macros of the dropped
// <c10/cuda/CUDAException.h> are defined with the same meaning
// (C10_CUDA_KERNEL_LAUNCH_CHECK() == C10_CUDA_CHECK(cudaGetLastError())).
#pragma once
#include <cuda_runtime.h>

#include "common/llmk.cuh"
#include "torch/headeronly/util/BFloat16.h"
#include "torch/headeronly/util/Half.h"

#define C10_CUDA_CHECK(EXPR) LLMK_CHECK(EXPR)
#define C10_CUDA_KERNEL_LAUNCH_CHECK() C10_CUDA_CHECK(cudaGetLastError())
