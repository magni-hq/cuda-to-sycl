#include <cstdio>
#include "defs.cuh"

int main() {
  const int n = 32;
  int *d, h[n], bad = 0;
  cudaMalloc(&d, n * sizeof(int));
  int ca = run_a(d, n);
  cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; ++i)
    if (h[i] != i + 1 + 100 + 2 * i) { printf("a[%d]=%d\n", i, h[i]); bad++; break; }
  int cb = run_b(d, n);
  cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; ++i)
    if (h[i] != i + 1 + 200) { printf("b[%d]=%d\n", i, h[i]); bad++; break; }
  int ca2 = run_a(d, n);
  if (ca != n || cb != 3 * n || ca2 != 2 * n) { printf("counts %d %d %d\n", ca, cb, ca2); bad++; }
  int cm = -1;
  cudaMemcpyFromSymbol(&cm, plain_count, sizeof(int));      // main's own copy
  if (cm != 0) { printf("main count %d\n", cm); bad++; }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
