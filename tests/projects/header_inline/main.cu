#include <cstdio>
#include "common.cuh"

static int expect(const int *t, int i) {
  int a = t[i % 4] * t[i % 4], b = 2 * i;
  return (a > b ? a : b) + mix(i, 1);
}

int main() {
  const int n = 16;
  int *d;
  cudaMalloc(&d, n * sizeof(int));
  int h[n], bad = 0;
  const int t1[4] = {1, 2, 3, 4}, t2[4] = {10, 20, 30, 40}, z[4] = {0, 0, 0, 0};
  int c1 = run1(d, n);
  cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; ++i)
    if (h[i] != expect(t1, i)) { printf("tu1[%d]=%d\n", i, h[i]); bad++; break; }
  int c2 = run2(d, n);                      // tu2's copies: zero count, its own table
  cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; ++i)
    if (h[i] != expect(t2, i)) { printf("tu2[%d]=%d\n", i, h[i]); bad++; break; }
  if (c1 != n || c2 != n) { printf("counts %d %d\n", c1, c2); bad++; }
  c2 = run2(d, n);
  if (c2 != 2 * n) { printf("count2 %d\n", c2); bad++; }
  // main's own copy of the header variables was never written
  int c3 = -1;
  cudaMemcpyFromSymbol(&c3, hdr_count, sizeof(int));
  int t3[4] = {9, 9, 9, 9};
  cudaMemcpyFromSymbol(t3, c_tab, sizeof(t3));
  if (c3 != 0 || t3[0] != z[0] || t3[3] != z[3]) { printf("main copy %d %d\n", c3, t3[0]); bad++; }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
