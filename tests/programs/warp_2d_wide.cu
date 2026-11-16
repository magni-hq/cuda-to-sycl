// Warp ops in a 2-D block whose x extent is a whole warp (32 x 4): every warp
// is exactly one row, so lane == threadIdx.x.
#include <cuda_runtime.h>
#include <cstdio>

__global__ void rows(int *sum, unsigned *ball) {
  int v = threadIdx.y * 32 + threadIdx.x;
  int s = v;
  for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffff, s, off);
  unsigned b = __ballot_sync(0xffffffff, (threadIdx.x & 7) == threadIdx.y);
  if (threadIdx.x == 0) { sum[threadIdx.y] = s; ball[threadIdx.y] = b; }
}

int main() {
  int *sum;
  unsigned *ball;
  cudaMalloc(&sum, 4 * sizeof(int));
  cudaMalloc(&ball, 4 * sizeof(unsigned));
  rows<<<1, dim3(32, 4)>>>(sum, ball);
  int hs[4];
  unsigned hb[4];
  cudaMemcpy(hs, sum, sizeof(hs), cudaMemcpyDeviceToHost);
  cudaMemcpy(hb, ball, sizeof(hb), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int y = 0; y < 4; ++y) {
    int want = 0;
    for (int x = 0; x < 32; ++x) want += y * 32 + x;
    unsigned wb = 0x01010101u << y;
    if (hs[y] != want) { printf("sum[%d]=%d want %d\n", y, hs[y], want); bad++; }
    if (hb[y] != wb) { printf("ballot[%d]=%08x want %08x\n", y, hb[y], wb); bad++; }
  }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
