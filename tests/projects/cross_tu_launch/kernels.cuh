// kernels defined in kernels.cu, launched from main.cu (no -rdc needed:
// a launch only calls the host-side stub of the kernel)
#pragma once
#include <cuda_runtime.h>

__global__ void add(float *a, const float *b, int n);
__global__ void block_rev(int *d, int n);            // dynamic shared memory
__global__ void affine(float *a, int n);             // reads __constant__ c_ab of kernels.cu
extern "C" __global__ void cscale(float *a, float s, int n);   // C linkage
template <typename T> __global__ void fill(T *p, T v, int n);
template <typename T, int K> __global__ void stride_set(T *p, int n);

void set_affine(float a, float b);
