// __launch_bounds__ in its common forms: template-dependent bounds with a
// minimum blocks per SM, a namespace constant, a 2-D block whose size is the
// bound, a block smaller than the bound, and a warp-shuffle kernel.
#include <cuda_runtime.h>
#include <cstdio>

namespace lb {
constexpr int kThreads = 256;

template <int N, int MinB>
struct Traits {
  static constexpr int kN = N;
  static constexpr int kMin = MinB;
};

template <typename T>
__global__ __launch_bounds__(T::kN, T::kMin) void scale(const float *in, float *out, int n, float s) {
  int i = blockIdx.x * T::kN + threadIdx.x;
  if (i < n) out[i] = in[i] * s;
}

__global__ void __launch_bounds__(kThreads) tile2d(int *out, int w) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
  out[y * w + x] = y * 1000 + x;
}
}  // namespace lb

__global__ void __launch_bounds__(128, 4) warp_sum(const int *in, int *out) {
  int v = in[blockIdx.x * blockDim.x + threadIdx.x];
  for (int o = 16; o > 0; o /= 2) v += __shfl_xor_sync(0xffffffff, v, o);
  if ((threadIdx.x & 31) == 0) out[(blockIdx.x * blockDim.x + threadIdx.x) / 32] = v;
}

int main() {
  int bad = 0;
  const int n = 1000;
  float *in, *out;
  cudaMallocManaged(&in, n * sizeof(float));
  cudaMallocManaged(&out, n * sizeof(float));
  for (int i = 0; i < n; ++i) in[i] = (float)i;
  using T = lb::Traits<128, 3>;
  lb::scale<T><<<(n + T::kN - 1) / T::kN, T::kN>>>(in, out, n, 2.0f);
  cudaDeviceSynchronize();
  for (int i = 0; i < n; ++i)
    if (out[i] != 2.0f * i) { if (bad++ < 5) printf("scale %d: %f\n", i, out[i]); }

  const int w = 64, h = 16;
  int *g;
  cudaMallocManaged(&g, w * h * sizeof(int));
  lb::tile2d<<<dim3(w / 32, h / 8), dim3(32, 8)>>>(g, w);       // 256 threads = the bound
  cudaDeviceSynchronize();
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      if (g[y * w + x] != y * 1000 + x) { if (bad++ < 5) printf("tile %d,%d: %d\n", x, y, g[y * w + x]); }
  cudaMemset(g, 0, w * h * sizeof(int));
  lb::tile2d<<<dim3(w / 16, h / 4), dim3(16, 4)>>>(g, w);       // fewer threads than the bound
  cudaDeviceSynchronize();
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      if (g[y * w + x] != y * 1000 + x) { if (bad++ < 5) printf("tile small %d,%d: %d\n", x, y, g[y * w + x]); }

  int *wi, *wo;
  cudaMallocManaged(&wi, 256 * sizeof(int));
  cudaMallocManaged(&wo, 8 * sizeof(int));
  for (int i = 0; i < 256; ++i) wi[i] = i;
  warp_sum<<<2, 128>>>(wi, wo);
  cudaDeviceSynchronize();
  for (int k = 0; k < 8; ++k) {
    int want = 0;
    for (int j = 0; j < 32; ++j) want += k * 32 + j;
    if (wo[k] != want) { if (bad++ < 5) printf("warp %d: %d want %d\n", k, wo[k], want); }
  }
  cudaFree(in); cudaFree(out); cudaFree(g); cudaFree(wi); cudaFree(wo);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
