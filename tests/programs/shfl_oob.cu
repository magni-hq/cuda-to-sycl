// __shfl_down/up/idx/xor with out-of-range lanes: CUDA returns the caller's
// own value for down/up shifts that leave the warp; idx wraps modulo 32.
#include <cuda_runtime.h>
#include <cstdio>

#define N 64
__global__ void shuffles(int *down, int *up, int *idx, int *xr) {
  int lane = threadIdx.x % 32;
  int v = threadIdx.x * 10 + 1;
  down[threadIdx.x] = __shfl_down_sync(0xffffffff, v, 5);
  up[threadIdx.x] = __shfl_up_sync(0xffffffff, v, 3);
  idx[threadIdx.x] = __shfl_sync(0xffffffff, v, lane + 7);
  xr[threadIdx.x] = __shfl_xor_sync(0xffffffff, v, 6);
}

int main() {
  int *d;
  cudaMalloc(&d, 4 * N * sizeof(int));
  shuffles<<<1, N>>>(d, d + N, d + 2 * N, d + 3 * N);
  int h[4 * N];
  cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int t = 0; t < N; ++t) {
    int lane = t % 32, base = t - lane, v = t * 10 + 1;
    int e_down = lane + 5 < 32 ? (t + 5) * 10 + 1 : v;
    int e_up = lane >= 3 ? (t - 3) * 10 + 1 : v;
    int e_idx = (base + (lane + 7) % 32) * 10 + 1;
    int e_xor = (base + (lane ^ 6)) * 10 + 1;
    if (h[t] != e_down) { printf("down[%d]=%d want %d\n", t, h[t], e_down); bad++; }
    if (h[N + t] != e_up) { printf("up[%d]=%d want %d\n", t, h[N + t], e_up); bad++; }
    if (h[2 * N + t] != e_idx) { printf("idx[%d]=%d want %d\n", t, h[2 * N + t], e_idx); bad++; }
    if (h[3 * N + t] != e_xor) { printf("xor[%d]=%d want %d\n", t, h[3 * N + t], e_xor); bad++; }
  }
  cudaFree(d);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
