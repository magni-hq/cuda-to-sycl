// Lanes are numbered x-fastest across 2-D and 3-D blocks: lane = linear_tid % 32.
#include <cuda_runtime.h>
#include <cstdio>

__global__ void lanes2d(unsigned *ball, int *nb) {
  int lin = threadIdx.y * blockDim.x + threadIdx.x;
  unsigned b = __ballot_sync(0xffffffff, threadIdx.x == 0);
  // value from the thread one row below in the same warp (8 lanes further)
  int v = __shfl_down_sync(0xffffffff, lin, 8);
  if (lin % 32 == 0) ball[lin / 32] = b;
  nb[lin] = v;
}

__global__ void lanes3d(int *src) {
  int lin = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
  src[lin] = __shfl_sync(0xffffffff, lin, 0);  // lane 0 of my warp
}

int main() {
  unsigned *ball;
  int *nb, *src;
  cudaMalloc(&ball, 2 * sizeof(unsigned));
  cudaMalloc(&nb, 64 * sizeof(int));
  cudaMalloc(&src, 64 * sizeof(int));
  dim3 b2(8, 8);
  lanes2d<<<1, b2>>>(ball, nb);
  lanes3d<<<1, dim3(4, 4, 4)>>>(src);
  unsigned hb[2];
  int hn[64], hs[64];
  cudaMemcpy(hb, ball, sizeof(hb), cudaMemcpyDeviceToHost);
  cudaMemcpy(hn, nb, sizeof(hn), cudaMemcpyDeviceToHost);
  cudaMemcpy(hs, src, sizeof(hs), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int w = 0; w < 2; ++w)
    if (hb[w] != 0x01010101u) { printf("ballot[%d]=%08x\n", w, hb[w]); bad++; }
  for (int i = 0; i < 64; ++i) {
    int want = (i % 32) + 8 < 32 ? i + 8 : i;
    if (hn[i] != want) { printf("nb[%d]=%d want %d\n", i, hn[i], want); bad++; }
    if (hs[i] != i - i % 32) { printf("src[%d]=%d\n", i, hs[i]); bad++; }
  }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
