// Launches whose template argument list ends in a nested template, written
// with and without a space: 'k<8, Add<5>><<<...>>>' and 'k<8, Add<5> ><<<...>>>'.
#include <cstdio>

template <int N> struct Add {
  __device__ int operator()(int x) const { return x + N; }
};
template <int N> struct Mul {
  __device__ int operator()(int x) const { return x * N; }
};

template <int W, typename Op>
__global__ void apply(int *o, Op op) {
  o[blockIdx.x * blockDim.x + threadIdx.x] = op(W) + (int)threadIdx.x;
}

template <typename A, typename B>
__global__ void apply2(int *o, A a, B b) {
  o[threadIdx.x] = b(a((int)threadIdx.x));
}

int main() {
  int *d;
  cudaMalloc(&d, 4 * 32 * sizeof(int));
  apply<8, Add<5>><<<1, 32>>>(d, Add<5>());
  apply<8, Mul<3> ><<<1, 32>>>(d + 32, Mul<3>());
  apply2<Add<1>, Mul<2>><<<1, 32>>>(d + 64, Add<1>(), Mul<2>());
  apply2<Mul<4>, Add<Mul<2>::operator()(1) == 0 ? 0 : 7>><<<1, 32>>>(d + 96, Mul<4>(), Add<7>());
  int h[128];
  cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
  int fails = 0;
  for (int t = 0; t < 32; ++t) {
    if (h[t] != 13 + t) ++fails;
    if (h[32 + t] != 24 + t) ++fails;
    if (h[64 + t] != (t + 1) * 2) ++fails;
    if (h[96 + t] != t * 4 + 7) ++fails;
  }
  cudaFree(d);
  if (fails) {
    printf("FAIL %d values\n", fails);
    return 1;
  }
  printf("OK\n");
  return 0;
}
