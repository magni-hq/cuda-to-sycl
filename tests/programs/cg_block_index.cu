// cooperative_groups::thread_block: group_index(), thread_index(), group_dim(),
// thread_rank() and sync() against blockIdx / threadIdx / blockDim, on a 2-D
// and a 1-D launch.
#include <cooperative_groups.h>
#include <cstdio>
namespace cg = cooperative_groups;

__global__ void k2(int *o) {
  cg::thread_block b = cg::this_thread_block();
  const dim3 g = b.group_index(), t = b.thread_index(), d = b.group_dim();
  const int lin = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x * blockDim.y + threadIdx.y * blockDim.x + threadIdx.x;
  int bad = (g.x != blockIdx.x) + (g.y != blockIdx.y) + (t.x != threadIdx.x) + (t.y != threadIdx.y) +
            (d.x != blockDim.x) + (d.y != blockDim.y) + (b.thread_rank() != threadIdx.y * blockDim.x + threadIdx.x);
  b.sync();
  o[lin] = bad;
}

__global__ void k1(int *o) {
  auto b = cg::this_thread_block();
  o[blockIdx.x * blockDim.x + threadIdx.x] = (int)b.group_index().x * 1000 + (int)b.thread_index().x;
}

int main() {
  int *d, h[4 * 3 * 8 * 2];
  const int n = sizeof h / sizeof h[0];
  cudaMalloc(&d, sizeof h);
  k2<<<dim3(4, 3), dim3(8, 2)>>>(d);
  cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < n; ++i) bad += h[i] != 0;
  k1<<<6, 16>>>(d);
  cudaMemcpy(h, d, 96 * sizeof(int), cudaMemcpyDeviceToHost);
  for (int i = 0; i < 96; ++i) bad += h[i] != (i / 16) * 1000 + i % 16;
  cudaFree(d);
  printf(bad ? "FAIL (%d)\n" : "OK\n", bad);
  return bad ? 1 : 0;
}
