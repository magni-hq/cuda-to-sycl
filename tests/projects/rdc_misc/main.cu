#include <cstdio>
#include "state.cuh"
#include "work.cuh"

static float expect(int t, int n, const float *w) {
  float s = 0;
  for (int j = 0; j < n; ++j) s += (float)(t + j) * w[j % 3];
  return (s + 0.5f) / (n + 1);
}

int main() {
  const int T = 32;
  float *out, *buf;
  cudaMalloc(&out, T * sizeof(float));
  cudaMalloc(&buf, T * sizeof(float));
  cudaMemcpyToSymbol(d_ptr, &buf, sizeof(float *));     // a device pointer variable of state.cu
  int bad = 0;
  const float w0[3] = {1, 2, 4}, w1[3] = {3, 1, 1};
  work<<<1, T>>>(out);
  cudaDeviceSynchronize();
  float h[T];
  cudaMemcpy(h, out, sizeof(h), cudaMemcpyDeviceToHost);
  for (int t = 0; t < T; ++t)
    if (h[t] != expect(t, 8, w0)) { printf("r0 out[%d]=%f want %f\n", t, h[t], expect(t, 8, w0)); bad++; break; }
  int n = 5;
  cudaMemcpyToSymbol(cfg::c_n, &n, sizeof(int));
  cudaMemcpyToSymbol(cfg::c_w, w1, sizeof(w1));
  work<<<1, T>>>(out);
  cudaDeviceSynchronize();
  cudaMemcpy(h, out, sizeof(h), cudaMemcpyDeviceToHost);
  for (int t = 0; t < T; ++t)
    if (h[t] != expect(t, 5, w1)) { printf("r1 out[%d]=%f want %f\n", t, h[t], expect(t, 5, w1)); bad++; break; }
  cudaMemcpy(h, buf, sizeof(h), cudaMemcpyDeviceToHost);
  for (int t = 0; t < T; ++t)
    if (h[t] != 2.0f * t) { printf("buf[%d]=%f\n", t, h[t]); bad++; break; }
  if (m_total != 2 * (T * (T - 1) / 2)) { printf("m_total %d\n", m_total); bad++; }   // managed, read on the host
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
