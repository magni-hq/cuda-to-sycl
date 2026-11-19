// found through -Iinclude, included with angle brackets
#pragma once
#include <cuda_runtime.h>

extern __constant__ float c_gain[2];
static __device__ int s_hits;           // every includer has its own copy

__device__ float gain(int i);           // src/kern.cu (-rdc)
