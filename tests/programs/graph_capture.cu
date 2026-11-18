// CUDA graphs by stream capture: kernels, a memset and async copies captured
// on a stream, instantiated once and replayed several times.
#include <cstdio>

__global__ void scale(float *x, float a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = x[i] * a + 1.0f;
}
__global__ void sum(const float *x, float *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(out, x[i]);
}

int main() {
  const int n = 1000;
  float h[n], *d, *dout, r = 0;
  for (int i = 0; i < n; ++i) h[i] = 1.0f;
  cudaMalloc(&d, sizeof h);
  cudaMalloc(&dout, sizeof(float));
  cudaStream_t s;
  cudaStreamCreate(&s);
  cudaMemcpyAsync(d, h, sizeof h, cudaMemcpyHostToDevice, s);
  cudaStreamSynchronize(s);

  cudaGraph_t g;
  cudaGraphExec_t e;
  cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
  scale<<<(n + 255) / 256, 256, 0, s>>>(d, 2.0f, n);
  cudaMemsetAsync(dout, 0, sizeof(float), s);
  sum<<<(n + 255) / 256, 256, 0, s>>>(d, dout, n);
  cudaMemcpyAsync(&r, dout, sizeof(float), cudaMemcpyDeviceToHost, s);
  cudaStreamEndCapture(s, &g);
  cudaGraphInstantiate(&e, g, 0);

  int bad = 0;
  float x = 1.0f;
  for (int it = 0; it < 3; ++it) {
    cudaGraphLaunch(e, s);
    cudaStreamSynchronize(s);
    x = x * 2.0f + 1.0f;   // every element: x -> 2x + 1, then summed
    if (r != x * n) { printf("replay %d: %g vs %g\n", it, r, x * n); bad++; }
  }
  cudaGraphExecDestroy(e);
  cudaGraphDestroy(g);
  cudaStreamDestroy(s);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
