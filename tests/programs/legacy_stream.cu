// CUDA's legacy default stream is ordered against blocking streams in both
// directions: a default-stream copy waits for a long kernel on a
// cudaStreamCreate'd stream, and later stream work waits for default-stream
// work.  Non-blocking streams are not ordered (only checked to complete).
#include <cuda_runtime.h>
#include <cstdio>

__global__ void slow_add(float *x, int n, int iters, float v) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float acc = 0.f;
  for (int k = 0; k < iters; k++) acc = acc * 0.5f + 1.f;   // busy work, acc -> 2
  x[i] += acc > 1.f ? v : 0.f;
}

int main() {
  const int n = 1 << 18;
  float *d;
  cudaMalloc(&d, n * sizeof(float));
  cudaMemset(d, 0, n * sizeof(float));
  cudaStream_t s, nb;
  cudaStreamCreate(&s);
  cudaStreamCreateWithFlags(&nb, cudaStreamNonBlocking);
  int bad = 0;
  for (int round = 0; round < 3; ++round) {
    slow_add<<<n / 256, 256, 0, s>>>(d, n, 1 << 14, 1.f);    // stream s
    cudaMemset(d + n - 1, 0, sizeof(float));                  // default stream: after slow_add
    slow_add<<<1, 1, 0, s>>>(d + n - 1, 1, 4, 5.f);           // stream s: after the memset
    float h[2];
    cudaMemcpy(h, d, sizeof(float), cudaMemcpyDeviceToHost);                 // default: after both
    cudaMemcpy(h + 1, d + n - 1, sizeof(float), cudaMemcpyDeviceToHost);
    if (h[0] != round + 1.f || h[1] != 5.f) { printf("round %d: %f %f\n", round, h[0], h[1]); bad++; }
  }
  slow_add<<<1, 32, 0, nb>>>(d, 32, 4, 1.f);
  cudaStreamSynchronize(nb);
  cudaStreamDestroy(s);
  cudaStreamDestroy(nb);
  cudaFree(d);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
