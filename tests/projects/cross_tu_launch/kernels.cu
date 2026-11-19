#include "kernels.cuh"

__constant__ float c_ab[2];

__global__ void add(float *a, const float *b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] += b[i];
}

__global__ void block_rev(int *d, int n) {
  extern __shared__ int s[];
  int t = threadIdx.x;
  int base = blockIdx.x * blockDim.x;
  s[t] = d[base + t];
  __syncthreads();
  d[base + t] = s[blockDim.x - 1 - t];
}

__global__ void affine(float *a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] = c_ab[0] * a[i] + c_ab[1];
}

extern "C" __global__ void cscale(float *a, float s, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] *= s;
}

template <typename T> __global__ void fill(T *p, T v, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = v;
}

template <typename T, int K> __global__ void stride_set(T *p, int n) {
  int i = (blockIdx.x * blockDim.x + threadIdx.x) * K;
  if (i < n) p[i] = (T)K;
}

void set_affine(float a, float b) {
  float h[2] = {a, b};
  cudaMemcpyToSymbol(c_ab, h, sizeof(h));
}

// explicit instantiations: the only definitions main.cu can use
template __global__ void fill<int>(int *, int, int);
template __global__ void fill<float>(float *, float, int);
template __global__ void stride_set<int, 3>(int *, int);
