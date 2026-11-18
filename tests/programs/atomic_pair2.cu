// atomicAdd on __half2 and __nv_bfloat162 from many threads.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdio>

__global__ void k(__half2 *h, __nv_bfloat162 *b) {
  atomicAdd(h, __floats2half2_rn(1.0f, 0.5f));
  atomicAdd(b, __floats2bfloat162_rn(2.0f, 0.25f));
}

int main() {
  __half2 *dh, hh;
  __nv_bfloat162 *db, hb;
  cudaMalloc(&dh, sizeof(__half2));
  cudaMalloc(&db, sizeof(__nv_bfloat162));
  cudaMemset(dh, 0, sizeof(__half2));
  cudaMemset(db, 0, sizeof(__nv_bfloat162));
  k<<<4, 64>>>(dh, db);
  cudaMemcpy(&hh, dh, sizeof hh, cudaMemcpyDeviceToHost);
  cudaMemcpy(&hb, db, sizeof hb, cudaMemcpyDeviceToHost);
  const float hx = __low2float(hh), hy = __high2float(hh), bx = __low2float(hb), by = __high2float(hb);
  const int bad = (hx != 256.0f) + (hy != 128.0f) + (bx != 512.0f) + (by != 64.0f);
  if (bad) printf("%g %g %g %g\n", hx, hy, bx, by);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
