// Constant __device__ globals read by device helpers, a local lambda that
// shadows a device function, a '::'-qualified device call, and an attributed
// __shared__ array (patterns from ggml upscale.cu and mmvq.cu).
#include <cstdio>
#include <cuda_runtime.h>

namespace bi {
__device__ const float a = -0.75f;
static __device__ const int tbl[4] = {1, 2, 3, 4};
static __device__ float w(float x) { return (a + 2) * x + tbl[1]; }
}  // namespace bi

__device__ float load(int i) { return (float)(threadIdx.x + i); }

__global__ void k(const float *x, float *y) {
  [[maybe_unused]] __shared__ float tmp[32];
  auto load = [=](int o) -> float { return x[o]; };
  tmp[threadIdx.x] = bi::w(load(threadIdx.x)) + ::load(2);
  __syncthreads();
  y[threadIdx.x] = tmp[31 - threadIdx.x];
}

int main() {
  const int n = 32;
  float hx[n], hy[n];
  for (int i = 0; i < n; ++i) hx[i] = 0.5f * i;
  float *x, *y;
  cudaMalloc(&x, sizeof(hx));
  cudaMalloc(&y, sizeof(hy));
  cudaMemcpy(x, hx, sizeof(hx), cudaMemcpyHostToDevice);
  k<<<1, n>>>(x, y);
  cudaMemcpy(hy, y, sizeof(hy), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < n; ++i) {
    const int j = 31 - i;
    const float want = 1.25f * hx[j] + 2.0f + (float)(j + 2);
    if (hy[i] != want) {
      printf("%d: %g != %g\n", i, hy[i], want);
      ++bad;
    }
  }
  cudaFree(x);
  cudaFree(y);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
