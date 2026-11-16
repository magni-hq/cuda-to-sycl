// APIs cu2sycl cannot implement compile and report CUDA's "not supported"
// status at run time (graph capture, cooperative launch, grid sync on an
// unreached path), plus __isnanf and '(void)cudaGetDevice(&id)'.
#include <cmath>
#include <cstdio>
#include <cooperative_groups.h>
#include <cuda_runtime.h>
namespace cg = cooperative_groups;

__global__ void k(float *y, int use_grid) {
  if (__isnanf(y[threadIdx.x])) y[threadIdx.x] = -1.0f;
  if (use_grid) {
    const cg::grid_group g = cg::this_grid();
    g.sync();
  }
}

int main() {
  int id = -1;
  (void)cudaGetDevice(&id);
  int bad = id != 0;
  if (bad) printf("device id %d\n", id);
  int coop = 1;
  cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, 0);
  if (coop != 0) printf("coop %d\n", coop);
  bad += coop != 0;
  cudaStream_t s;
  cudaStreamCreate(&s);
  bad += cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess;
  float h[32];
  for (int i = 0; i < 32; ++i) h[i] = i % 3 ? (float)i : NAN;
  float *d;
  cudaMalloc(&d, sizeof(h));
  cudaMemcpy(d, h, sizeof(h), cudaMemcpyHostToDevice);
  k<<<1, 32, 0, s>>>(d, 0);
  cudaStreamSynchronize(s);  // cu2sycl has no legacy default-stream implicit sync yet
  cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
  for (int i = 0; i < 32; ++i) {
    if (h[i] != (i % 3 ? (float)i : -1.0f)) {
      printf("%d: %g\n", i, h[i]);
      ++bad;
    }
  }
  cudaFree(d);
  cudaStreamDestroy(s);
  printf(bad ? "FAIL (%d)\n" : "OK\n", bad);
  return bad ? 1 : 0;
}
