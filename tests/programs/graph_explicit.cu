// Explicit CUDA graphs: kernel nodes (arguments copied when the node is
// added), edges given at creation and added later in an order that is not
// the creation order, the graph destroyed after instantiation, and the
// executable graph launched several times on a stream.
#include <cstdio>

__global__ void fill(float *x, float v, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = v;
}
__global__ void axpy(float *y, const float *x, float a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] += a * x[i];
}
__global__ void square(float *y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = y[i] * y[i];
}

int main() {
  const int n = 4096;
  float *x, *y;
  cudaMalloc(&x, n * sizeof(float));
  cudaMalloc(&y, n * sizeof(float));
  cudaMemset(y, 0, n * sizeof(float));
  cudaStream_t s;
  cudaStreamCreate(&s);

  cudaGraph_t g;
  cudaGraphCreate(&g, 0);
  cudaGraphNode_t nsq, nfill, naxpy;
  int nn = n;
  float a = 2.f, v = 3.f;
  // the last step first: square(y)
  void *sq_args[] = {&y, &nn};
  cudaKernelNodeParams p = {0};
  p.func = (void *)square;
  p.gridDim = dim3((n + 255) / 256);
  p.blockDim = dim3(256);
  p.sharedMemBytes = 0;
  p.kernelParams = sq_args;
  cudaGraphAddKernelNode(&nsq, g, nullptr, 0, &p);
  // fill(x, 3)
  void *fill_args[] = {&x, &v, &nn};
  p.func = (void *)fill;
  p.kernelParams = fill_args;
  cudaGraphAddKernelNode(&nfill, g, nullptr, 0, &p);
  // y += 2 x, after fill (edge given at creation)
  void *axpy_args[] = {&y, &x, &a, &nn};
  p.func = (void *)axpy;
  p.kernelParams = axpy_args;
  cudaGraphAddKernelNode(&naxpy, g, &nfill, 1, &p);
  v = 100.f;   // the node copied v = 3 when it was added
  a = 100.f;
  cudaGraphAddDependencies(g, &naxpy, &nsq, 1);   // square after axpy

  cudaGraphExec_t e;
  cudaGraphInstantiate(&e, g, nullptr, nullptr, 0);
  cudaGraphDestroy(g);
  float h[n];
  int bad = 0;
  float want = 0.f;
  for (int it = 0; it < 3; ++it) {
    cudaGraphLaunch(e, s);
    cudaStreamSynchronize(s);
    want = (want + 6.f) * (want + 6.f);   // y = (y + 2 * 3)^2
    cudaMemcpy(h, y, sizeof h, cudaMemcpyDeviceToHost);
    for (int i = 0; i < n && bad < 5; ++i)
      if (h[i] != want) { printf("launch %d: y[%d] = %g, want %g\n", it, i, h[i], want); ++bad; }
  }
  cudaGraphExecDestroy(e);
  cudaStreamDestroy(s);
  cudaFree(x);
  cudaFree(y);
  printf(bad ? "FAILED\n" : "OK\n");
  return bad != 0;
}
