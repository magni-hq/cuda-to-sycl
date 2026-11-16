// atomicCAS retry loops: float max and float multiply built from CAS on the
// bit pattern; integer CAS spin with atomicExch.
#include <cuda_runtime.h>
#include <cstdio>

__device__ float atomic_max_float(float *addr, float v) {
  int *ia = (int *)addr;
  int old = *ia, assumed;
  do {
    assumed = old;
    if (__int_as_float(assumed) >= v) break;
    old = atomicCAS(ia, assumed, __float_as_int(v));
  } while (assumed != old);
  return __int_as_float(old);
}

__device__ float atomic_mul(float *addr, float f) {
  unsigned int *ua = (unsigned int *)addr;
  unsigned int old = *ua, assumed;
  do {
    assumed = old;
    old = atomicCAS(ua, assumed, __float_as_uint(__uint_as_float(assumed) * f));
  } while (assumed != old);
  return __uint_as_float(old);
}

__global__ void cas_kernel(float *mx, float *prod, int *owner, int *swaps) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  atomic_max_float(mx, (float)((i * 37) % 1000));
  if (i < 10) atomic_mul(prod, 2.0f);
  // the first thread to arrive claims ownership
  if (atomicCAS(owner, -1, i) == -1) atomicAdd(swaps, 1);
  atomicExch(&swaps[1], 5);
}

int main() {
  float *mx, *prod;
  int *owner, *swaps;
  cudaMalloc(&mx, sizeof(float));
  cudaMalloc(&prod, sizeof(float));
  cudaMalloc(&owner, sizeof(int));
  cudaMalloc(&swaps, 2 * sizeof(int));
  float z = -1.0f, one = 1.0f;
  int m1 = -1, zz[2] = {0, 0};
  cudaMemcpy(mx, &z, sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(prod, &one, sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(owner, &m1, sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(swaps, zz, sizeof(zz), cudaMemcpyHostToDevice);
  cas_kernel<<<8, 128>>>(mx, prod, owner, swaps);
  float hmx, hp;
  int ho, hs[2];
  cudaMemcpy(&hmx, mx, sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(&hp, prod, sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(&ho, owner, sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(hs, swaps, sizeof(hs), cudaMemcpyDeviceToHost);
  float want = 0;
  for (int i = 0; i < 1024; ++i) want = want > (float)((i * 37) % 1000) ? want : (float)((i * 37) % 1000);
  int bad = 0;
  if (hmx != want) { printf("max=%f want %f\n", hmx, want); bad++; }
  if (hp != 1024.0f) { printf("prod=%f\n", hp); bad++; }
  if (ho < 0 || ho >= 1024 || hs[0] != 1 || hs[1] != 5) { printf("owner=%d swaps=%d exch=%d\n", ho, hs[0], hs[1]); bad++; }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
