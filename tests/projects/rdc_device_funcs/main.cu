#include <cstdio>
#include "mathlib.cuh"

__global__ void apply(const float *in, float *out, int *hits, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float v = i < n ? in[i] : 0.0f;
  float sum = block_sum(v);
  if (i < n) {
    out[i] = scale(v) + twice_scale(1.0f) + clampi(i, 2, 5);
    bump(hits);
  }
  if (threadIdx.x == 0) out[n + blockIdx.x] = sum;
}

int main() {
  const int n = 128, B = 64, G = n / B;
  float h[n], o[n + G];
  for (int i = 0; i < n; ++i) h[i] = (float)(i % 7);
  float *din, *dout;
  int *dh;
  cudaMalloc(&din, n * sizeof(float));
  cudaMalloc(&dout, (n + G) * sizeof(float));
  cudaMalloc(&dh, sizeof(int));
  cudaMemcpy(din, h, sizeof(h), cudaMemcpyHostToDevice);
  cudaMemset(dh, 0, sizeof(int));
  int bad = 0;
  for (int round = 0; round < 2; ++round) {
    float f = round == 0 ? 2.0f : 3.0f;
    if (round == 1) cudaMemcpyToSymbol(c_factor, &f, sizeof(float));   // defined in mathlib.cu
    apply<<<G, B>>>(din, dout, dh, n);
    cudaMemcpy(o, dout, sizeof(o), cudaMemcpyDeviceToHost);
    for (int i = 0; i < n; ++i) {
      float e = h[i] * f + f * f + (i < 2 ? 2 : (i > 5 ? 5 : i));
      if (o[i] != e) { printf("r%d out[%d]=%f want %f\n", round, i, o[i], e); bad++; }
    }
    for (int b = 0; b < G; ++b) {
      float e = 0;
      for (int i = b * B; i < (b + 1) * B; ++i) e += h[i];
      if (o[n + b] != e) { printf("r%d sum[%d]=%f want %f\n", round, b, o[n + b], e); bad++; }
    }
  }
  int hits = 0;
  cudaMemcpy(&hits, dh, sizeof(int), cudaMemcpyDeviceToHost);
  if (hits != 2 * n) { printf("hits %d\n", hits); bad++; }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
