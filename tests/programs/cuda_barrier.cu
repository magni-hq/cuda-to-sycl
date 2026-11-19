// libcu++ cuda::barrier (block scope) with cuda::memcpy_async: a double
// buffered tile pipeline (as HeCBench awbarrier), the split arrive()/wait()
// with work in between, many phases of one barrier, and arrive_and_drop.
#include <cooperative_groups.h>
#include <cuda/barrier>
#include <cstdio>

namespace cg = cooperative_groups;
#define TILE 256

__global__ void pipeline(const float *in, float *out, int numTiles) {
  auto block = cg::this_thread_block();
  __shared__ float s[2][TILE];
  __shared__ cuda::barrier<cuda::thread_scope_block> bar[2];
  if (block.thread_rank() == 0) {
    init(&bar[0], block.size());
    init(&bar[1], block.size());
  }
  block.sync();
  int first = blockIdx.x;
  if (first < numTiles) cuda::memcpy_async(block, &s[0][0], &in[first * TILE], sizeof(float) * TILE, bar[0]);
  int buf = 0;
  for (int tile = blockIdx.x; tile < numTiles; tile += gridDim.x) {
    int next = tile + gridDim.x, nbuf = buf ^ 1;
    if (next < numTiles) cuda::memcpy_async(block, &s[nbuf][0], &in[next * TILE], sizeof(float) * TILE, bar[nbuf]);
    bar[buf].arrive_and_wait();
    // a neighbour's element: needs every thread's share of the copy
    out[tile * TILE + threadIdx.x] = s[buf][threadIdx.x] + s[buf][(threadIdx.x + 1) % TILE];
    block.sync();   // s[buf] is the target of the next iteration's copy
    buf = nbuf;
  }
}

// phases: each round every thread writes its slot, arrives, does unrelated
// work, then waits and reads its neighbour's slot of that round
__global__ void phases(int *out, int rounds) {
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;
  __shared__ int slot[2][128];
  if (threadIdx.x == 0) init(&bar, blockDim.x);
  __syncthreads();
  int acc = 0;
  for (int r = 0; r < rounds; ++r) {
    slot[r & 1][threadIdx.x] = r * 1000 + threadIdx.x;
    auto token = bar.arrive();
    int local = 0;
    for (int k = 0; k < 50; ++k) local += (k * threadIdx.x) & 7;   // overlapped work
    bar.wait(std::move(token));
    acc += slot[r & 1][(threadIdx.x + 1) % blockDim.x] + (local & 0);
    bar.arrive_and_wait();   // nobody overwrites slot[r & 1] before all have read it
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

// half the block drops out after the first phase; the rest keep phasing
__global__ void drop(int *out) {
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;
  __shared__ int cnt;
  if (threadIdx.x == 0) { init(&bar, blockDim.x); cnt = 0; }
  __syncthreads();
  atomicAdd(&cnt, 1);
  if (threadIdx.x >= blockDim.x / 2) {
    bar.arrive_and_drop();
    return;
  }
  bar.arrive_and_wait();
  int seen = cnt;   // all blockDim.x increments happened before the phase completed
  for (int r = 0; r < 3; ++r) bar.arrive_and_wait();   // only blockDim.x / 2 participants now
  out[threadIdx.x] = seen;
}

int main() {
  const int numTiles = 1000, n = numTiles * TILE;
  float *h = new float[n], *o = new float[n];
  for (int i = 0; i < n; ++i) h[i] = (float)(i % 977);
  float *din, *dout;
  cudaMalloc(&din, n * sizeof(float));
  cudaMalloc(&dout, n * sizeof(float));
  cudaMemcpy(din, h, n * sizeof(float), cudaMemcpyHostToDevice);
  pipeline<<<120, TILE>>>(din, dout, numTiles);
  cudaMemcpy(o, dout, n * sizeof(float), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int t = 0; t < numTiles && bad < 5; ++t)
    for (int i = 0; i < TILE && bad < 5; ++i) {
      const float want = h[t * TILE + i] + h[t * TILE + (i + 1) % TILE];
      if (o[t * TILE + i] != want) { printf("pipeline[%d][%d] = %g, want %g\n", t, i, o[t * TILE + i], want); ++bad; }
    }
  int *dp, hp[4 * 128];
  cudaMalloc(&dp, sizeof hp);
  const int rounds = 37;
  phases<<<4, 128>>>(dp, rounds);
  cudaMemcpy(hp, dp, sizeof hp, cudaMemcpyDeviceToHost);
  for (int b = 0; b < 4; ++b)
    for (int t = 0; t < 128 && bad < 10; ++t) {
      int want = 0;
      for (int r = 0; r < rounds; ++r) want += r * 1000 + (t + 1) % 128;
      if (hp[b * 128 + t] != want) { printf("phases[%d][%d] = %d, want %d\n", b, t, hp[b * 128 + t], want); ++bad; }
    }
  cudaMemset(dp, 0, sizeof hp);
  drop<<<1, 128>>>(dp);
  cudaMemcpy(hp, dp, sizeof hp, cudaMemcpyDeviceToHost);
  for (int t = 0; t < 64 && bad < 15; ++t)
    if (hp[t] != 128) { printf("drop[%d] = %d, want 128\n", t, hp[t]); ++bad; }
  if (cudaDeviceSynchronize() != cudaSuccess) { printf("CUDA error\n"); ++bad; }
  cudaFree(din); cudaFree(dout); cudaFree(dp);
  delete[] h; delete[] o;
  printf(bad ? "FAILED\n" : "OK\n");
  return bad != 0;
}
