// Static member functions that read threadIdx, called through an object, a
// typedef and a template parameter (ggml mma.cuh tile<I, J>::get_i pattern).
#include <cstdio>
#include <cuda_runtime.h>

template <int I_> struct tile {
  static constexpr int I = I_;
  static __device__ __forceinline__ int get_i(const int l) { return threadIdx.x % 4 + l * I_; }
  int x[2];
};

template <typename T> __device__ int use(const T &t) {
  typedef tile<8> tile_C;
  return t.get_i(1) + tile_C::get_i(2) + T::get_i(3);
}

__global__ void k(int *y) {
  tile<8> t;
  y[threadIdx.x] = use(t);
}

int main() {
  const int n = 32;
  int *d, h[n];
  cudaMalloc(&d, n * sizeof(int));
  k<<<1, n>>>(d);
  cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < n; ++i) bad += h[i] != 3 * (i % 4) + 8 * (1 + 2 + 3);
  cudaFree(d);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
