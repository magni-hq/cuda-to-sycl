// cuda_fp8.h conversions: round-to-nearest-even, subnormals, saturation, NaN.
#include <cstdio>
#include <cmath>
#include <limits>
#include <cuda_runtime.h>
#include <cuda_fp8.h>

__global__ void cvt(const float *in, unsigned char *e4, unsigned char *e5, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    e4[i] = __nv_cvt_float_to_fp8(in[i], __NV_SATFINITE, __NV_E4M3);
    e5[i] = __nv_cvt_float_to_fp8(in[i], __NV_SATFINITE, __NV_E5M2);
  }
}

int main() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float in[] = {1.0f, -1.0f, 0.5f, 448.f, 464.f, 1e9f, ldexpf(1.f, -9), ldexpf(1.f, -10),
                      ldexpf(3.f, -10), 1.1875f, 57344.f, 61440.f, ldexpf(1.f, -16), nan};
  const unsigned want4[] = {0x38, 0xB8, 0x30, 0x7E, 0x7E, 0x7E, 0x01, 0x00, 0x02, 0x3A, 0x7E, 0x7E, 0x00, 0x7F};
  const unsigned want5[] = {0x3C, 0xBC, 0x38, 0x5F, 0x5F, 0x7B, 0x18, 0x14, 0x1A, 0x3D, 0x7B, 0x7B, 0x01, 0x7F};
  const int n = sizeof(in) / sizeof(in[0]);
  float *d_in;
  unsigned char *d4, *d5;
  cudaMalloc(&d_in, sizeof(in));
  cudaMalloc(&d4, n);
  cudaMalloc(&d5, n);
  cudaMemcpy(d_in, in, sizeof(in), cudaMemcpyHostToDevice);
  cvt<<<1, 32>>>(d_in, d4, d5, n);
  unsigned char h4[n], h5[n];
  cudaMemcpy(h4, d4, n, cudaMemcpyDeviceToHost);
  cudaMemcpy(h5, d5, n, cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < n; ++i) {
    if (h4[i] != want4[i] || h5[i] != want5[i]) {
      printf("%d: x=%g e4m3=0x%02X (want 0x%02X) e5m2=0x%02X (want 0x%02X)\n", i, in[i], h4[i], want4[i], h5[i],
             want5[i]);
      ++bad;
    }
  }
  cudaFree(d_in);
  cudaFree(d4);
  cudaFree(d5);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
