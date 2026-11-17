// 16-bit atomics: atomicAdd on __half and __nv_bfloat16 (sm_80+) and
// atomicCAS on unsigned short, with neighbouring 16-bit values in the same
// 32-bit word updated concurrently.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdio>

__global__ void add16(__half *h, __nv_bfloat16 *b, unsigned short *u) {
  const int slot = threadIdx.x & 3;                 // 4 adjacent 16-bit slots
  atomicAdd(&h[slot], __float2half(1.0f));
  atomicAdd(&b[slot], __float2bfloat16(1.0f));
  unsigned short old = u[slot], seen;
  do {
    seen = old;
    old = atomicCAS(&u[slot], seen, (unsigned short)(seen + 3));
  } while (old != seen);
}

int main() {
  __half *h; __nv_bfloat16 *b; unsigned short *u;
  cudaMalloc(&h, 4 * sizeof(__half));
  cudaMalloc(&b, 4 * sizeof(__nv_bfloat16));
  cudaMalloc(&u, 4 * sizeof(unsigned short));
  cudaMemset(h, 0, 4 * sizeof(__half));
  cudaMemset(b, 0, 4 * sizeof(__nv_bfloat16));
  cudaMemset(u, 0, 4 * sizeof(unsigned short));
  add16<<<2, 128>>>(h, b, u);                        // 64 updates per slot
  __half hh[4]; __nv_bfloat16 hb[4]; unsigned short hu[4];
  cudaMemcpy(hh, h, sizeof(hh), cudaMemcpyDeviceToHost);
  cudaMemcpy(hb, b, sizeof(hb), cudaMemcpyDeviceToHost);
  cudaMemcpy(hu, u, sizeof(hu), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < 4; ++i) {
    float fh = __half2float(hh[i]), fb = __bfloat162float(hb[i]);
    if (fh != 64.0f || fb != 64.0f || hu[i] != 192) {
      printf("slot %d: half=%g bf16=%g u16=%u\n", i, fh, fb, (unsigned)hu[i]);
      ++bad;
    }
  }
  cudaFree(h); cudaFree(b); cudaFree(u);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
