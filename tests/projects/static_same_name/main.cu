// static and anonymous-namespace __device__/__constant__ variables and
// functions with the same names in two TUs stay separate (-rdc=true)
#include <cstdio>
#include "ab.h"

int main() {
  const int n = 32;
  float *d;
  cudaMalloc(&d, n * sizeof(float));
  float h[n];
  int bad = 0;
  run_b(d, n);                                     // b's initializer values
  cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; ++i)
    if (h[i] != -1.0f * i + 7.0f + 200.0f) { printf("b[%d]=%f\n", i, h[i]); bad++; break; }
  kern_a<<<1, n>>>(d, n);                          // a's initializer values, launched here
  cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; ++i)
    if (h[i] != 2.0f * i + 1.0f + 100.0f) { printf("a0[%d]=%f\n", i, h[i]); bad++; break; }
  run_a(d, n);                                     // sets a's k_scale only
  cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; ++i)
    if (h[i] != 3.0f * i + 0.5f + 100.0f) { printf("a[%d]=%f\n", i, h[i]); bad++; break; }
  kern_b<<<1, n>>>(d, n);
  cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; ++i)
    if (h[i] != -1.0f * i + 7.0f + 200.0f) { printf("b2[%d]=%f\n", i, h[i]); bad++; break; }
  if (count_a() != 2 * n) { printf("count_a %d\n", count_a()); bad++; }
  if (count_b() != 1000 + 4 * n) { printf("count_b %d\n", count_b()); bad++; }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
