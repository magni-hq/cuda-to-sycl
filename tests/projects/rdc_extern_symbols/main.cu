// extern __device__ / __constant__ variables defined in globals.cu, used by a
// kernel in kern.cu, copied to/from from main.cu and from globals.cu (-rdc=true)
#include <cstdio>
#include "globals.cuh"

void run_fill(int n);

int main() {
  int bad = 0;
  int c0 = -1;
  cudaMemcpyFromSymbol(&c0, d_counter, sizeof(int));     // initializer from globals.cu
  if (c0 != 5) { printf("initial counter %d\n", c0); bad++; }
  int ten = 10;
  cudaMemcpyToSymbol(d_counter, &ten, sizeof(int));      // from another TU than the definition
  const float coef[4] = {1, 2, 3, 4};
  set_coef(coef);
  run_fill(16);
  cudaDeviceSynchronize();
  int c = 0;
  cudaMemcpyFromSymbol(&c, d_counter, sizeof(int));
  if (c != 26) { printf("counter %d\n", c); bad++; }
  float h[16];
  cudaMemcpyFromSymbol(h, d_buf, sizeof(h));
  for (int i = 0; i < 16; ++i) {
    float e = coef[i % 4] * i + 0.5f;
    if (h[i] != e) { printf("buf[%d]=%f want %f\n", i, h[i], e); bad++; }
  }
  if (read_buf(7) != coef[3] * 7 + 0.5f) { printf("read_buf %f\n", read_buf(7)); bad++; }
  Params p = {8, 1.0f};
  cudaMemcpyToSymbol(c_params, &p, sizeof(p));
  float zero[16] = {};
  cudaMemcpyToSymbol(d_buf, zero, sizeof(zero));
  run_fill(16);
  cudaMemcpyFromSymbol(h, d_buf, sizeof(h));
  for (int i = 0; i < 16; ++i) {
    float e = i < 8 ? coef[i % 4] * i + 1.0f : 0.0f;
    if (h[i] != e) { printf("buf2[%d]=%f want %f\n", i, h[i], e); bad++; }
  }
  void *addr = nullptr;
  cudaGetSymbolAddress(&addr, d_buf);
  float v7 = 0;
  cudaMemcpy(&v7, (float *)addr + 7, sizeof(float), cudaMemcpyDeviceToHost);
  if (v7 != coef[3] * 7 + 1.0f) { printf("symbol address %f\n", v7); bad++; }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
