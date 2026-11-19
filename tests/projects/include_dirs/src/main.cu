// headers from an include directory (-Iinclude); kscale is defined in
// kern.cu and reads kern.cu's copy of the header's static s_hits
#include <cstdio>
#include "vec.cuh"

int main() {
  const int n = 64;
  V2 h[n];
  for (int i = 0; i < n; ++i) h[i] = {(float)i, 1.0f};
  V2 *d;
  cudaMalloc(&d, sizeof(h));
  cudaMemcpy(d, h, sizeof(h), cudaMemcpyHostToDevice);
  kscale<<<n / 32, 32>>>(d, n);
  cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < n; ++i) {
    float g = (i & 1) ? 3.0f : 2.0f;
    if (h[i].x != i * g || h[i].y != g) { printf("v[%d]=%f,%f\n", i, h[i].x, h[i].y); bad++; break; }
  }
  int mine = -1;
  cudaMemcpyFromSymbol(&mine, s_hits, sizeof(int));     // main's copy: untouched
  if (hits_in_kern() != n || mine != 0) { printf("hits %d %d\n", hits_in_kern(), mine); bad++; }
  float g2[2] = {0.5f, 0.25f};
  cudaMemcpyToSymbol(c_gain, g2, sizeof(g2));
  kscale<<<n / 32, 32>>>(d, n);
  cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; ++i) {
    float g = (i & 1) ? 3.0f * 0.25f : 2.0f * 0.5f;
    if (h[i].x != i * g || h[i].y != g) { printf("v2[%d]=%f,%f\n", i, h[i].x, h[i].y); bad++; break; }
  }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
