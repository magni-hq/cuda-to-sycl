// Kernel launch forms: inside if/else without braces, inside a lambda and a
// for loop, namespaced and static-member kernels, extern "C", arguments that
// need hoisting (calls, members), dim3 variables vs scalars,
// __launch_bounds__, __forceinline__ helpers.
#include <cuda_runtime.h>
#include <cstdio>

namespace ops {
__global__ void set(int *a, int v) { a[blockIdx.x * blockDim.x + threadIdx.x] = v; }
}  // namespace ops

struct Kernels {
  static __global__ void add(int *a, int v);
};
__global__ void Kernels::add(int *a, int v) { a[blockIdx.x * blockDim.x + threadIdx.x] += v; }

extern "C" __global__ void c_mul(int *a, int v) { a[blockIdx.x * blockDim.x + threadIdx.x] *= v; }

__forceinline__ __device__ int twice(int x) { return 2 * x; }

__global__ void __launch_bounds__(128) plus_twice(int *a, int v) {
  a[blockIdx.x * blockDim.x + threadIdx.x] += twice(v);
}

__global__ void tag2d(int *a, int w) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  a[y * w + x] = y * 100 + x;
}

struct Params {
  int *ptr;
  int value;
  int get() const { return value + 1; }
};

static int three() { return 3; }

int main() {
  const int n = 256;
  int *d;
  cudaMalloc(&d, n * sizeof(int));
  Params p{d, 4};
  bool flag = true;
  int threads = 64;
  if (flag)
    ops::set<<<n / threads, threads>>>(d, 1);
  else
    ops::set<<<n / threads, threads>>>(d, -1);
  auto launch_add = [&](int v) { Kernels::add<<<n / 64, 64>>>(p.ptr, v); };
  launch_add(2);                                             // 3
  for (int r = 0; r < 2; ++r) c_mul<<<4, 64>>>(d, three());  // 3 * 3 * 3 = 27
  plus_twice<<<dim3(n / 128), dim3(128)>>>(p.ptr, p.get());  // 27 + 2 * 5 = 37
  int h[n];
  cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < n; ++i)
    if (h[i] != 37) { if (bad < 5) printf("a[%d]=%d\n", i, h[i]); bad++; }
  dim3 grid(2, 2), block(8, 8);
  int w = 16;
  tag2d<<<grid, block>>>(d, w);
  cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
  for (int y = 0; y < 16; ++y)
    for (int x = 0; x < 16; ++x)
      if (h[y * w + x] != y * 100 + x) { if (bad < 10) printf("t[%d][%d]=%d\n", y, x, h[y * w + x]); bad++; }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
