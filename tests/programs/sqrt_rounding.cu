// sqrtf, sqrt(float) and __fsqrt_rn are correctly rounded in CUDA: compare
// bit for bit with the host's IEEE sqrt over a spread of inputs (including
// denormals, where a flush-to-zero or approximate square root differs).
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>

__global__ void roots(const float *x, float *a, float *b, float *c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    a[i] = sqrtf(x[i]);
    b[i] = sqrt(x[i]);
    c[i] = __fsqrt_rn(x[i]);
  }
}

int main() {
  const int n = 1 << 20;
  float *h = new float[n], *ra = new float[n], *rb = new float[n], *rc = new float[n];
  unsigned u = 0x00012345u;
  for (int i = 0; i < n; ++i) {
    u = u * 1664525u + 1013904223u;
    unsigned bits = u & 0x7f7fffffu;            // positive, finite (incl. denormals)
    if (i % 64 == 0) bits &= 0x007fffffu;        // force some denormals
    std::memcpy(&h[i], &bits, 4);
  }
  float *x, *a, *b, *c;
  cudaMalloc(&x, n * 4);
  cudaMalloc(&a, n * 4);
  cudaMalloc(&b, n * 4);
  cudaMalloc(&c, n * 4);
  cudaMemcpy(x, h, n * 4, cudaMemcpyHostToDevice);
  roots<<<(n + 255) / 256, 256>>>(x, a, b, c, n);
  cudaMemcpy(ra, a, n * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(rb, b, n * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(rc, c, n * 4, cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < n; ++i) {
    float e = std::sqrt(h[i]);
    if (std::memcmp(&e, &ra[i], 4) || std::memcmp(&e, &rb[i], 4) || std::memcmp(&e, &rc[i], 4)) {
      if (bad < 5) printf("sqrt(%a) = %a %a %a, expected %a\n", h[i], ra[i], rb[i], rc[i], e);
      bad++;
    }
  }
  printf("%d mismatches\n", bad);
  printf(bad ? "FAIL\n" : "OK\n");
  cudaFree(x);
  cudaFree(a);
  cudaFree(b);
  cudaFree(c);
  return bad ? 1 : 0;
}
