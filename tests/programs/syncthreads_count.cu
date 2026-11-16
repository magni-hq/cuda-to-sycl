// __syncthreads_count / _and / _or are barriers: shared writes made before
// them are visible after them.
#include <cuda_runtime.h>
#include <cstdio>

__global__ void counts(int *out) {
  __shared__ int s[128];
  int t = threadIdx.x;
  s[t] = t * 2;
  int c = __syncthreads_count(t % 5 == 0);
  int mirror = s[127 - t];
  int all = __syncthreads_and(t < 1000);
  int none = __syncthreads_or(t > 1000);
  int some = __syncthreads_or(t == 77);
  if (mirror != (127 - t) * 2) atomicAdd(&out[4], 1);
  if (t == 0) { out[0] = c; out[1] = all; out[2] = none; out[3] = some; }
}

int main() {
  int *d;
  cudaMalloc(&d, 5 * sizeof(int));
  cudaMemset(d, 0, 5 * sizeof(int));
  counts<<<1, 128>>>(d);
  int h[5];
  cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
  int ok = h[0] == 26 && h[1] != 0 && h[2] == 0 && h[3] != 0 && h[4] == 0;
  if (!ok) printf("count=%d and=%d or0=%d or1=%d mismatches=%d\n", h[0], h[1], h[2], h[3], h[4]);
  printf(ok ? "OK\n" : "FAIL\n");
  return ok ? 0 : 1;
}
