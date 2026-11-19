#include "common.cuh"

int run1(int *out, int n) {
  const int t[4] = {1, 2, 3, 4};
  cudaMemcpyToSymbol(c_tab, t, sizeof(t));
  tab_kernel<<<1, n>>>(out, n);
  int c;
  cudaMemcpyFromSymbol(&c, hdr_count, sizeof(int));
  return c;
}
