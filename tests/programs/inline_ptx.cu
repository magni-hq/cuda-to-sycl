// Inline PTX in device functions with float ('f') and 16-bit ('h') constraints,
// which the host compilation pass does not know: kept to the device pass.
#include <cstdio>

__device__ float add_rn(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ unsigned short low_half(unsigned v) {
  unsigned short r;
  asm("cvt.u16.u32 %0, %1;" : "=h"(r) : "r"(v));
  return r;
}
__device__ unsigned lane() {
  unsigned l;
  if (true) asm volatile("mov.u32 %0, %%laneid;" : "=r"(l));
  return l;
}
__global__ void k(const float *a, float *o, unsigned *u) {
  int i = threadIdx.x;
  o[i] = add_rn(a[i], 0.5f);
  u[i] = low_half(0x12340000u + i) + 100000u * lane();
}

int main() {
  float h[64], *da, *dof, ho[64];
  unsigned *du, hu[64];
  for (int i = 0; i < 64; ++i) h[i] = i * 0.25f;
  cudaMalloc(&da, sizeof h); cudaMalloc(&dof, sizeof ho); cudaMalloc(&du, sizeof hu);
  cudaMemcpy(da, h, sizeof h, cudaMemcpyHostToDevice);
  k<<<1, 64>>>(da, dof, du);
  cudaMemcpy(ho, dof, sizeof ho, cudaMemcpyDeviceToHost);
  cudaMemcpy(hu, du, sizeof hu, cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < 64; ++i) {
    bad += ho[i] != h[i] + 0.5f;
    bad += hu[i] != (unsigned)i + 100000u * (unsigned)(i % 32);
  }
  printf(bad ? "FAIL (%d)\n" : "OK\n", bad);
  return bad ? 1 : 0;
}
