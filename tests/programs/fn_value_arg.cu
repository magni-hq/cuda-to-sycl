// Device functions passed by name to a template that calls them through its
// function parameter (CuTe's explode(Op::fma, ...) idiom), including one that
// needs the thread index.
#include <cuda_runtime.h>
#include <cstdio>

struct Mma {
  __host__ __device__ static void fma(float &d, float a, float b, float c) { d = a * b + c; }
};

namespace helpers {
__device__ int lane_plus(int k) { return (int)threadIdx.x + k; }
}

template <class Fn, class... A>
__host__ __device__ constexpr auto call(Fn fn, A &&...a) { return fn(a...); }

__global__ void fva_kernel(float *o) {
  float d = 0.f;
  call(Mma::fma, d, 2.f, (float)threadIdx.x, 1.f);
  o[threadIdx.x] = d + (float)call(helpers::lane_plus, 100);
}

int main() {
  float *o;
  cudaMalloc(&o, 8 * sizeof(float));
  fva_kernel<<<1, 8>>>(o);
  float h[8];
  cudaMemcpy(h, o, sizeof(h), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < 8; ++i) {
    float want = 2.f * i + 1.f + (float)(i + 100);
    if (h[i] != want) { printf("%d: %f != %f\n", i, h[i], want); bad++; }
  }
  float hd = 0.f;
  call(Mma::fma, hd, 3.f, 4.f, 5.f);   // host call: a plain function pointer
  if (hd != 17.f) { printf("host %f\n", hd); bad++; }
  cudaFree(o);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
