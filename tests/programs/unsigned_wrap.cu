// Built-in indices are 32-bit unsigned: threadIdx.x - 1 wraps for thread 0.
#include <cuda_runtime.h>
#include <cstdio>

__global__ void wrap(int *flags, long long *wide, int *sz) {
  int t = threadIdx.x;
  flags[t] = (threadIdx.x - 1 < 4) ? 1 : 0;  // unsigned compare
  wide[t] = threadIdx.x - 1;                 // unsigned, then widened
  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  long long g2 = blockIdx.x * blockDim.x + threadIdx.x - 2;  // unsigned arithmetic
  if (t == 0) { sz[0] = sizeof(threadIdx.x); sz[1] = (int)(g2 < 0); sz[2] = gid; }
}

int main() {
  int *flags, *sz;
  long long *wide;
  cudaMalloc(&flags, 8 * sizeof(int));
  cudaMalloc(&wide, 8 * sizeof(long long));
  cudaMalloc(&sz, 3 * sizeof(int));
  wrap<<<1, 8>>>(flags, wide, sz);
  int hf[8], hs[3];
  long long hw[8];
  cudaMemcpy(hf, flags, sizeof(hf), cudaMemcpyDeviceToHost);
  cudaMemcpy(hw, wide, sizeof(hw), cudaMemcpyDeviceToHost);
  cudaMemcpy(hs, sz, sizeof(hs), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int t = 0; t < 8; ++t) {
    int want = (t >= 1 && t <= 4);
    if (hf[t] != want) { printf("flag[%d]=%d\n", t, hf[t]); bad++; }
    long long ww = t == 0 ? 4294967295LL : t - 1;
    if (hw[t] != ww) { printf("wide[%d]=%lld\n", t, hw[t]); bad++; }
  }
  if (hs[0] != 4) { printf("sizeof(threadIdx.x)=%d\n", hs[0]); bad++; }
  if (hs[1] != 0) { printf("g2 negative\n"); bad++; }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
