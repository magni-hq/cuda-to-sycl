// Functors whose operator() uses warp shuffles, applied through a generic
// template (op(x) calls), next to unrelated functors and a conversion
// operator: none of them may need the kernel's item as a parameter.
#include <cstdio>

struct WarpSum {
  __device__ float operator()(float v) const {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v;
  }
};
struct Twice {
  __device__ float operator()(float v) const { return 2.f * v; }
};
struct Box {
  float x;
  __device__ operator float() const { return x + 1.f; }
  __device__ bool operator==(const Box &o) const { return x == o.x; }
};

template <class Op>
__device__ float apply(Op op, float v) { return op(v); }

template <class Op>
__global__ void k(const float *in, float *out, Op op) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  Box b{in[i]};
  out[i] = apply(op, float(b)) + ((b == Box{in[i]}) ? 0.f : 100.f);
}

int main() {
  const int n = 64;
  float h[n], r1[n], r2[n];
  for (int i = 0; i < n; ++i) h[i] = (float)(i % 7);
  float *d, *o1, *o2;
  cudaMalloc(&d, sizeof h);
  cudaMalloc(&o1, sizeof h);
  cudaMalloc(&o2, sizeof h);
  cudaMemcpy(d, h, sizeof h, cudaMemcpyHostToDevice);
  k<<<2, 32>>>(d, o1, WarpSum{});
  k<<<2, 32>>>(d, o2, Twice{});
  cudaMemcpy(r1, o1, sizeof h, cudaMemcpyDeviceToHost);
  cudaMemcpy(r2, o2, sizeof h, cudaMemcpyDeviceToHost);
  bool ok = true;
  for (int w = 0; w < 2; ++w) {
    float s = 0;
    for (int l = 0; l < 32; ++l) s += h[w * 32 + l] + 1.f;
    for (int l = 0; l < 32; ++l) ok &= r1[w * 32 + l] == s;
  }
  for (int i = 0; i < n; ++i) ok &= r2[i] == 2.f * (h[i] + 1.f);
  printf("%s\n", ok ? "OK" : "FAIL");
  return ok ? 0 : 1;
}
