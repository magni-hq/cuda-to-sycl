#include "common.cuh"

int run2(int *out, int n) {
  int c0 = 50;
  cudaMemcpyFromSymbol(&c0, hdr_count, sizeof(int));
  if (c0 == 0) {
    const int t[4] = {10, 20, 30, 40};
    cudaMemcpyToSymbol(c_tab, t, sizeof(t));
  }
  tab_kernel<<<1, n>>>(out, n);
  int c;
  cudaMemcpyFromSymbol(&c, hdr_count, sizeof(int));
  return c;
}
