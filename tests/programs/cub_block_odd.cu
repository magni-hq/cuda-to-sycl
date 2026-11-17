// cub::BlockScan / BlockReduce on one-warp, multi-warp and partial-warp
// blocks (48, 40 threads): custom struct operators, a running prefix
// callback over several tiles, and reductions over fewer valid items.
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

struct AB { float a, b; };   // the linear recurrence x -> a * x + b, as in a selective scan
struct Compose {
  __device__ AB operator()(const AB &l, const AB &r) const { return {l.a * r.a, r.a * l.b + r.b}; }
};
struct RunningPrefix {
  AB run;
  __device__ AB operator()(const AB &block_aggregate) {
    AB old = run;
    run = Compose()(run, block_aggregate);
    return old;
  }
};

template <int T>
__global__ void recur(const AB *in, AB *out, int tiles) {
  using Scan = cub::BlockScan<AB, T, cub::BLOCK_SCAN_WARP_SCANS>;
  __shared__ typename Scan::TempStorage ts;
  RunningPrefix p{{1.f, 0.f}};
  for (int t = 0; t < tiles; ++t) {
    AB v = in[t * T + threadIdx.x], r;
    Scan(ts).InclusiveScan(v, r, Compose(), p);
    out[t * T + threadIdx.x] = r;
    __syncthreads();
  }
}

template <int T>
__global__ void excl(const int *in, int *out, int *agg) {
  using Scan = cub::BlockScan<int, T>;
  __shared__ typename Scan::TempStorage ts;
  int items[3] = {in[3 * threadIdx.x], in[3 * threadIdx.x + 1], in[3 * threadIdx.x + 2]}, o[3], a;
  Scan(ts).ExclusiveSum(items, o, a);
  for (int i = 0; i < 3; ++i) out[3 * threadIdx.x + i] = o[i];
  if (threadIdx.x == 0) *agg = a;
}

struct MaxOp {
  __device__ int operator()(int a, int b) const { return a > b ? a : b; }
};
template <int T>
__global__ void reduce(const int *in, int *out, int valid) {
  using Red = cub::BlockReduce<int, T>;
  __shared__ typename Red::TempStorage ts;
  int v = threadIdx.x < valid ? in[threadIdx.x] : -1000;
  int s = Red(ts).Sum(v, valid);
  __syncthreads();
  int m = Red(ts).Reduce(v, MaxOp(), valid);
  if (threadIdx.x == 0) { out[0] = s; out[1] = m; }
}

static int failures = 0;

template <int T>
void run_recur(int tiles) {
  int n = T * tiles;
  std::vector<AB> h(n);
  for (int i = 0; i < n; ++i) h[i] = {0.5f + 0.01f * (i % 37), 0.1f * ((i * 7) % 13) - 0.6f};
  AB *d, *o;
  cudaMalloc(&d, n * sizeof(AB));
  cudaMalloc(&o, n * sizeof(AB));
  cudaMemcpy(d, h.data(), n * sizeof(AB), cudaMemcpyHostToDevice);
  recur<T><<<1, T>>>(d, o, tiles);
  std::vector<AB> r(n);
  cudaMemcpy(r.data(), o, n * sizeof(AB), cudaMemcpyDeviceToHost);
  AB run{1.f, 0.f};
  for (int i = 0; i < n; ++i) {
    run = {run.a * h[i].a, h[i].a * run.b + h[i].b};
    float ea = run.a, eb = run.b;
    if (std::abs(r[i].a - ea) > 1e-4f * (1 + std::abs(ea)) || std::abs(r[i].b - eb) > 1e-3f * (1 + std::abs(eb))) {
      printf("recur<%d> %d: (%g, %g) want (%g, %g)\n", T, i, r[i].a, r[i].b, ea, eb);
      ++failures;
      break;
    }
  }
  cudaFree(d); cudaFree(o);
}

template <int T>
void run_excl() {
  int n = 3 * T;
  std::vector<int> h(n);
  for (int i = 0; i < n; ++i) h[i] = (i * 13) % 9 - 2;
  int *d, *o, *a;
  cudaMalloc(&d, n * sizeof(int));
  cudaMalloc(&o, n * sizeof(int));
  cudaMalloc(&a, sizeof(int));
  cudaMemcpy(d, h.data(), n * sizeof(int), cudaMemcpyHostToDevice);
  excl<T><<<1, T>>>(d, o, a);
  std::vector<int> r(n);
  int agg;
  cudaMemcpy(r.data(), o, n * sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(&agg, a, sizeof(int), cudaMemcpyDeviceToHost);
  int run = 0;
  for (int i = 0; i < n; ++i) {
    if (r[i] != run) { printf("excl<%d> %d: %d want %d\n", T, i, r[i], run); ++failures; break; }
    run += h[i];
  }
  if (agg != run) { printf("excl<%d> aggregate %d want %d\n", T, agg, run); ++failures; }
  cudaFree(d); cudaFree(o); cudaFree(a);
}

template <int T>
void run_reduce(int valid) {
  std::vector<int> h(T);
  for (int i = 0; i < T; ++i) h[i] = (i * 29) % 23 - 5;
  int *d, *o;
  cudaMalloc(&d, T * sizeof(int));
  cudaMalloc(&o, 2 * sizeof(int));
  cudaMemcpy(d, h.data(), T * sizeof(int), cudaMemcpyHostToDevice);
  reduce<T><<<1, T>>>(d, o, valid);
  int r[2];
  cudaMemcpy(r, o, sizeof(r), cudaMemcpyDeviceToHost);
  int s = 0, m = -1000;
  for (int i = 0; i < valid; ++i) { s += h[i]; m = h[i] > m ? h[i] : m; }
  if (r[0] != s || r[1] != m) { printf("reduce<%d> valid %d: %d %d want %d %d\n", T, valid, r[0], r[1], s, m); ++failures; }
  cudaFree(d); cudaFree(o);
}

int main() {
  run_recur<32>(4);
  run_recur<48>(3);
  run_recur<128>(2);
  run_excl<32>();
  run_excl<40>();
  run_excl<96>();
  run_reduce<32>(32);
  run_reduce<32>(20);
  run_reduce<40>(40);
  run_reduce<64>(64);
  run_reduce<64>(33);
  printf(failures ? "FAIL\n" : "OK\n");
  return failures ? 1 : 0;
}
