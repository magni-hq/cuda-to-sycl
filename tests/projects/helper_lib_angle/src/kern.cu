#include <mylib/kernels.h>
#include <mylib/check.h>
__global__ void scale_k(complexf *d, int n, float s) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { d[i].x *= s; d[i].y *= -s; }
}
Grid grid_for(int n) { Grid g; g.threads = dim3(128); g.blocks = dim3((n + 127) / 128); return g; }
void scale_complex(complexf *d, int n, float s, cudaStream_t stream) {
  Grid g = grid_for(n);
  scale_k<<<g.blocks, g.threads, 0, stream>>>(d, n, s);
  CHECK_CUDA(cudaGetLastError());
}
