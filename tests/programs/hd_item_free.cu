// __host__ __device__ functions that use thread indices (directly, through a
// device-only branch, or only through a callee) are called from device code
// and from host code, by 1-D and 3-D kernels.  They take no implicit nd_item
// parameter: the device pass queries the item itself.
#include <cuda_runtime.h>
#include <cstdio>

#define HD __host__ __device__ __forceinline__
#define DEV __device__ __forceinline__

// device-only state behind __CUDA_ARCH__; host calls take the other branch
HD int lane_or_minus1() {
#ifdef __CUDA_ARCH__
  return (int)threadIdx.x;
#else
  return -1;
#endif
}

// a plain device helper using the item, called from an HD function: the HD
// function needs the item only through it (propagation)
DEV int flat_tid() { return threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z); }

HD int scaled_tid(int s) {
#ifdef __CUDA_ARCH__
  return s * flat_tid();
#else
  return 0;
#endif
}

// same-named HD overloads: only one uses the item
HD int pick(int a, int b) { return a > b ? a : b; }
HD float pick(float a) {
#ifdef __CUDA_ARCH__
  return a + (float)blockIdx.x;
#else
  return a;
#endif
}

// HD template using a barrier and block indices (device branch)
template <int N>
HD int block_sum(int *buf, int v) {
#ifdef __CUDA_ARCH__
  buf[threadIdx.x + blockDim.x * threadIdx.y] = v;
  __syncthreads();
  int s = 0;
  for (int i = 0; i < N; ++i) s += buf[i];
  __syncthreads();
  return s;
#else
  return v * N;
#endif
}

// constexpr HD template using the item
template <int N>
HD constexpr int cx_lane(int a) {
#ifdef __CUDA_ARCH__
  return a + N * (int)threadIdx.x;
#else
  return a + N;
#endif
}

// a device function calling the HD functions: gets no item from them
DEV int combine(int *buf) {
  return lane_or_minus1() + scaled_tid(2) + pick(1, 2) + (int)pick(0.5f) + block_sum<4>(buf, 1);
}

__global__ void k1(int *o) {   // 1-D
  __shared__ int buf[4];
  o[blockIdx.x * 4 + threadIdx.x] = combine(buf) + cx_lane<10>(0);
}

__global__ void k3(int *o) {   // 3-D
  __shared__ int buf[4];
  int t = threadIdx.x + 2 * threadIdx.y;   // block (2, 2, 1)
  int b = blockIdx.x + 2 * blockIdx.y;     // grid (2, 2, 1)
  o[b * 4 + t] = scaled_tid(3) + (int)pick(0.25f) + block_sum<4>(buf, t);
}

int main() {
  int bad = 0;
  // host calls
  if (lane_or_minus1() != -1) { printf("host lane\n"); bad++; }
  if (scaled_tid(5) != 0) { printf("host scaled\n"); bad++; }
  if (pick(3, 4) != 4 || pick(1.5f) != 1.5f) { printf("host pick\n"); bad++; }
  if (block_sum<4>(nullptr, 2) != 8) { printf("host block_sum\n"); bad++; }
  if (cx_lane<2>(3) != 5) { printf("host cx_lane\n"); bad++; }

  int *o;
  cudaMalloc(&o, 16 * sizeof(int));
  int h[16];
  k1<<<2, 4>>>(o);
  cudaMemcpy(h, o, 8 * sizeof(int), cudaMemcpyDeviceToHost);
  for (int b = 0; b < 2; ++b)
    for (int t = 0; t < 4; ++t) {
      int want = t + 2 * t + 2 + b + 4 + 10 * t;
      if (h[b * 4 + t] != want) { printf("k1 [%d,%d]: %d != %d\n", b, t, h[b * 4 + t], want); bad++; }
    }
  k3<<<dim3(2, 2, 1), dim3(2, 2, 1)>>>(o);
  cudaMemcpy(h, o, 16 * sizeof(int), cudaMemcpyDeviceToHost);
  for (int by = 0; by < 2; ++by)
    for (int bx = 0; bx < 2; ++bx)
      for (int ty = 0; ty < 2; ++ty)
        for (int tx = 0; tx < 2; ++tx) {
          int b = bx + 2 * by, t = tx + 2 * ty;
          int want = 3 * t + bx + 6;   // pick(0.25f) truncates to blockIdx.x; block sum 0+1+2+3
          if (h[b * 4 + t] != want) { printf("k3 [%d,%d]: %d != %d\n", b, t, h[b * 4 + t], want); bad++; }
        }
  cudaFree(o);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
