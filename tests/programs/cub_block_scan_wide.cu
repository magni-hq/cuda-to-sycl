// cub::BlockScan over blocks of many warps (256, 512 and 1024 threads):
// exclusive/inclusive sums with the block aggregate, a max scan, a running
// prefix callback over several tiles, and the TempStorage reused after a
// __syncthreads (vLLM's moe_align_block_size scans 1024 threads).
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cub/cub.cuh>

struct Running {
  int total;
  __device__ int operator()(int block_aggregate) {
    const int old = total;
    total += block_aggregate;
    return old;
  }
};

template <int B>
__global__ void scans(const int *in, int *ex, int *inc, int *mx, int *agg, int *tiles_out, int tiles) {
  using Scan = cub::BlockScan<int, B>;
  __shared__ typename Scan::TempStorage ts;
  const int t = threadIdx.x;
  int e, a;
  Scan(ts).ExclusiveSum(in[t], e, a);
  ex[t] = e;
  if (t == 0) agg[0] = a;
  __syncthreads();
  int i;
  Scan(ts).InclusiveSum(in[t], i);
  inc[t] = i;
  __syncthreads();
  int m;
  Scan(ts).InclusiveScan(in[t] * ((t % 3) ? 1 : -1), m, cub::Max());
  mx[t] = m;
  __syncthreads();
  Running run{0};
  for (int k = 0; k < tiles; ++k) {
    int o;
    Scan(ts).ExclusiveSum(in[(t + k * 7) % B], o, run);
    tiles_out[k * B + t] = o;
    __syncthreads();
  }
}

template <int B>
int run() {
  const int tiles = 3;
  std::vector<int> in(B);
  for (int i = 0; i < B; ++i) in[i] = (i * 37 + B) % 13 - 3;
  int *d_in, *d_ex, *d_inc, *d_mx, *d_agg, *d_t;
  cudaMalloc(&d_in, B * sizeof(int)); cudaMalloc(&d_ex, B * sizeof(int)); cudaMalloc(&d_inc, B * sizeof(int));
  cudaMalloc(&d_mx, B * sizeof(int)); cudaMalloc(&d_agg, sizeof(int)); cudaMalloc(&d_t, tiles * B * sizeof(int));
  cudaMemcpy(d_in, in.data(), B * sizeof(int), cudaMemcpyHostToDevice);
  scans<B><<<1, B>>>(d_in, d_ex, d_inc, d_mx, d_agg, d_t, tiles);
  std::vector<int> ex(B), inc(B), mx(B), tl(tiles * B);
  int agg = 0;
  cudaMemcpy(ex.data(), d_ex, B * sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(inc.data(), d_inc, B * sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(mx.data(), d_mx, B * sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(&agg, d_agg, sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(tl.data(), d_t, tiles * B * sizeof(int), cudaMemcpyDeviceToHost);
  int bad = 0, s = 0, m = 0;
  for (int i = 0; i < B; ++i) {
    if (ex[i] != s) ++bad;
    s += in[i];
    if (inc[i] != s) ++bad;
    const int v = in[i] * ((i % 3) ? 1 : -1);
    m = i == 0 ? v : std::max(m, v);
    if (mx[i] != m) ++bad;
  }
  if (agg != s) ++bad;
  int total = 0;
  for (int k = 0; k < tiles; ++k) {
    int r = total;
    for (int t = 0; t < B; ++t) {
      if (tl[k * B + t] != r) ++bad;
      r += in[(t + k * 7) % B];
    }
    total = r;
  }
  if (bad) printf("B=%d: %d mismatches\n", B, bad);
  cudaFree(d_in); cudaFree(d_ex); cudaFree(d_inc); cudaFree(d_mx); cudaFree(d_agg); cudaFree(d_t);
  return bad;
}

int main() {
  int bad = run<256>() + run<512>() + run<1024>() + run<64>();
  printf(bad ? "FAIL (%d)\n" : "OK\n", bad);
  return bad ? 1 : 0;
}
