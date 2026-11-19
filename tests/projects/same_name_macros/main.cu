#include "common.h"
#include <cstdio>
int main() {
  const int n = 32;
  float h[n], *d;
  cudaMalloc(&d, n * sizeof(float));
  for (int i = 0; i < n; ++i) h[i] = 1.f;
  cudaMemcpy(d, h, sizeof h, cudaMemcpyHostToDevice);
  run_a(d, n);                       // +3 -> 4
  pick_a(2)<<<1, 32>>>(d, n);        // +2 -> 6
  run_b(d, n);                       // *3 -> 18
  pick_b(2)<<<1, 32>>>(d, n);        // *2 -> 36
  cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < n; ++i) bad += h[i] != 36.f;
  cudaFree(d);
  if (bad) { printf("FAIL %d (h[0]=%g)\n", bad, h[0]); return 1; }
  printf("OK\n");
  return 0;
}
