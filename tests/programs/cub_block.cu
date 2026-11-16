// CUB block-level collectives as llama.cpp uses them (cu2sycl/cub.hpp):
// BlockScan through a template alias with __shared__ TempStorage (cumsum.cu),
// float (SYCL group algorithm) and half (TempStorage path); BlockLoad /
// BlockStore WARP_TRANSPOSE through a kernel-local union under
// 'using namespace cub' (ssm-scan.cu); BlockReduce in a __device__ helper.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cub/cub.cuh>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace cub;

static int failures = 0;

// cumsum_cub_kernel: one row per block, tiles of BLOCK_SIZE * 4 with a carry
template <typename T, int BLOCK_SIZE>
__global__ void cumsum_rows(const T *src, T *dst, int ncols) {
  using BlockScanT = cub::BlockScan<T, BLOCK_SIZE>;
  __shared__ typename BlockScanT::TempStorage temp_storage;
  __shared__ T block_carry;
  const int tid = threadIdx.x;
  constexpr int UNROLL = 4, TILE = BLOCK_SIZE * UNROLL;
  const T *src_row = src + (size_t)blockIdx.x * ncols;
  T *dst_row = dst + (size_t)blockIdx.x * ncols;
  if (tid == 0) block_carry = 0;
  __syncthreads();
  for (int start = 0; start < ncols; start += TILE) {
    T items[UNROLL];
    T thread_sum = T(0);
    for (int i = 0; i < UNROLL; i++) {
      int idx = start + tid * UNROLL + i;
      T val = (idx < ncols) ? src_row[idx] : T(0);
      thread_sum += val;
      items[i] = thread_sum;
    }
    T thread_prefix, block_total;
    BlockScanT(temp_storage).InclusiveSum(thread_sum, thread_prefix, block_total);
    __syncthreads();
    T thread_offset = thread_prefix - thread_sum + block_carry;
    for (int i = 0; i < UNROLL; i++) {
      int idx = start + tid * UNROLL + i;
      if (idx < ncols) dst_row[idx] = items[i] + thread_offset;
    }
    __syncthreads();
    if (tid == 0) block_carry += block_total;
  }
}

// exclusive scans: per-thread arrays, initial value, custom (max) operator
struct MaxOp {
  __device__ int operator()(int a, int b) const { return a > b ? a : b; }
};
template <int BLOCK>
__global__ void scans(const int *in, int *excl, int *incl_max, int *agg) {
  typedef cub::BlockScan<int, BLOCK> Scan;
  __shared__ typename Scan::TempStorage ts;
  int x[2] = {in[threadIdx.x * 2], in[threadIdx.x * 2 + 1]};
  int y[2];
  int total;
  Scan(ts).ExclusiveSum(x, y, total);
  excl[threadIdx.x * 2] = y[0];
  excl[threadIdx.x * 2 + 1] = y[1];
  __syncthreads();
  int m;
  Scan(ts).InclusiveScan(x[0], m, MaxOp());  // non-SYCL operator: TempStorage path
  incl_max[threadIdx.x] = m;
  if (threadIdx.x == 0) *agg = total;
}

// ssm-scan.cu: BlockLoad / BlockStore with WARP_TRANSPOSE through a union
template <int THREADS, int N>
__global__ void load_store(const float *in, float *out) {
  using BlockLoad = cub::BlockLoad<float, THREADS, N, cub::BLOCK_LOAD_WARP_TRANSPOSE>;
  using BlockStore = cub::BlockStore<float, THREADS, N, cub::BLOCK_STORE_WARP_TRANSPOSE>;
  union CubTempStorage {
    typename BlockLoad::TempStorage load_temp;
    typename BlockStore::TempStorage store_temp;
  };
  __shared__ CubTempStorage cub_temp_storage;
  float reg[N];
  BlockLoad(cub_temp_storage.load_temp).Load(in + blockIdx.x * THREADS * N, reg);
  __syncthreads();
  // blocked arrangement: thread t holds elements t*N .. t*N+N-1
  for (int i = 0; i < N; ++i) reg[i] = reg[i] * 2.0f + (float)(threadIdx.x * N + i);
  BlockStore(cub_temp_storage.store_temp).Store(out + blockIdx.x * THREADS * N, reg);
}

// unqualified names under 'using namespace cub', guarded load, direct store
template <int THREADS>
__global__ void load_guarded(const int *in, int *out, int valid) {
  BlockLoad<int, THREADS, 3, BLOCK_LOAD_DIRECT> loader;
  int r[3];
  loader.Load(in, r, valid, -1);
  BlockStore<int, THREADS, 3, BLOCK_STORE_STRIPED>().Store(out, r);
}

// BlockReduce in a __device__ helper (the item is threaded through)
__device__ float block_sum(float v) {
  typedef cub::BlockReduce<float, 128> Reduce;
  __shared__ Reduce::TempStorage ts;
  return Reduce(ts).Sum(v);
}
__device__ __half block_sum_h(__half v) {
  typedef cub::BlockReduce<__half, 128> Reduce;
  __shared__ Reduce::TempStorage ts;
  return Reduce(ts).Sum(v);
}
__global__ void reduce_kernel(const float *in, float *out, int n) {
  float v = threadIdx.x < n ? in[threadIdx.x] : 0.f;
  float s = block_sum(v);
  __half hs = block_sum_h(__float2half(threadIdx.x < n ? 1.0f : 0.0f));
  if (threadIdx.x == 0) { out[0] = s; out[1] = __half2float(hs); }
}

template <class T>
static T *to_dev(const std::vector<T> &h) {
  T *d = nullptr;
  cudaMalloc(&d, h.size() * sizeof(T));
  cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
  return d;
}
template <class T>
static std::vector<T> from_dev(const T *d, size_t n) {
  std::vector<T> h(n);
  cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
  return h;
}

int main() {
  // cumsum, float and half, 3 rows, ncols spans several tiles
  {
    const int rows = 3, ncols = 2500;
    std::vector<float> h(rows * ncols);
    for (size_t i = 0; i < h.size(); ++i) h[i] = (float)((i * 7) % 5) - 2.0f;
    float *d = to_dev(h), *o = nullptr;
    cudaMalloc(&o, h.size() * sizeof(float));
    cumsum_rows<float, 128><<<rows, 128>>>(d, o, ncols);
    std::vector<float> got = from_dev(o, h.size());
    std::vector<__half> hh(h.size());
    for (size_t i = 0; i < h.size(); ++i) hh[i] = __float2half(h[i] * 0.125f);
    __half *dh = to_dev(hh), *oh = nullptr;
    cudaMalloc(&oh, hh.size() * sizeof(__half));
    cumsum_rows<__half, 64><<<rows, 64>>>(dh, oh, ncols);
    std::vector<__half> goth = from_dev(oh, hh.size());
    for (int r = 0; r < rows; ++r) {
      double acc = 0;
      for (int c = 0; c < ncols; ++c) {
        acc += h[r * ncols + c];
        if (got[r * ncols + c] != (float)acc) {
          printf("cumsum f32 row %d col %d: %f vs %f\n", r, c, got[r * ncols + c], acc);
          ++failures;
          break;
        }
        // values are multiples of 1/8 with |prefix| < 64: exact in half... within rounding
        if (std::fabs(__half2float(goth[r * ncols + c]) - acc * 0.125) > 0.07) {
          printf("cumsum f16 row %d col %d: %f vs %f\n", r, c, __half2float(goth[r * ncols + c]), acc * 0.125);
          ++failures;
          break;
        }
      }
    }
    cudaFree(d); cudaFree(o); cudaFree(dh); cudaFree(oh);
  }
  // exclusive array scan + custom-op inclusive scan
  {
    const int B = 64;
    std::vector<int> in(2 * B);
    for (int i = 0; i < 2 * B; ++i) in[i] = (i * 37) % 11;
    int *din1 = to_dev(in), *dex = nullptr, *dmax = nullptr, *dagg = nullptr;
    cudaMalloc(&dex, 2 * B * sizeof(int));
    cudaMalloc(&dmax, B * sizeof(int));
    cudaMalloc(&dagg, sizeof(int));
    scans<B><<<1, B>>>(din1, dex, dmax, dagg);
    std::vector<int> ex = from_dev(dex, 2 * B), mx = from_dev(dmax, B), agg = from_dev(dagg, 1);
    int run = 0, m = -1;
    for (int i = 0; i < 2 * B; ++i) {
      if (ex[i] != run) { printf("exclusive sum %d: %d vs %d\n", i, ex[i], run); ++failures; break; }
      run += in[i];
    }
    if (agg[0] != run) { printf("aggregate %d vs %d\n", agg[0], run); ++failures; }
    for (int t = 0; t < B; ++t) {
      m = in[2 * t] > m ? in[2 * t] : m;
      if (mx[t] != m) { printf("inclusive max %d: %d vs %d\n", t, mx[t], m); ++failures; break; }
    }
    cudaFree(din1); cudaFree(dex); cudaFree(dmax); cudaFree(dagg);
  }
  // BlockLoad / BlockStore transpose
  {
    const int T = 32, N = 4, blocks = 3;
    std::vector<float> in(T * N * blocks);
    for (size_t i = 0; i < in.size(); ++i) in[i] = (float)i;
    float *din2 = to_dev(in), *dout2 = nullptr;
    cudaMalloc(&dout2, in.size() * sizeof(float));
    load_store<T, N><<<blocks, T>>>(din2, dout2);
    std::vector<float> out = from_dev(dout2, in.size());
    for (int b = 0; b < blocks; ++b)
      for (int e = 0; e < T * N; ++e) {
        float want = in[b * T * N + e] * 2.0f + (float)e;
        if (out[b * T * N + e] != want) { printf("load/store %d %d: %f vs %f\n", b, e, out[b * T * N + e], want); ++failures; b = blocks; break; }
      }
    cudaFree(din2); cudaFree(dout2);
  }
  // guarded direct load (blocked) + striped store
  {
    const int T = 8, valid = 19;
    std::vector<int> in(T * 3);
    for (int i = 0; i < T * 3; ++i) in[i] = 100 + i;
    int *din3 = to_dev(in), *dout3 = nullptr;
    cudaMalloc(&dout3, T * 3 * sizeof(int));
    load_guarded<T><<<1, T>>>(din3, dout3, valid);
    std::vector<int> out = from_dev(dout3, T * 3);
    // thread t, item i holds element t*3+i (or -1); striped store writes it to i*T+t
    for (int t = 0; t < T; ++t)
      for (int i = 0; i < 3; ++i) {
        int e = t * 3 + i, want = e < valid ? 100 + e : -1;
        if (out[i * T + t] != want) { printf("guarded load %d %d: %d vs %d\n", t, i, out[i * T + t], want); ++failures; t = T; break; }
      }
    cudaFree(din3); cudaFree(dout3);
  }
  // BlockReduce
  {
    const int n = 100;
    std::vector<float> in(n);
    for (int i = 0; i < n; ++i) in[i] = 0.5f * i;
    float *din4 = to_dev(in), *dout4 = nullptr;
    cudaMalloc(&dout4, 2 * sizeof(float));
    reduce_kernel<<<1, 128>>>(din4, dout4, n);
    std::vector<float> out = from_dev(dout4, 2);
    if (out[0] != 0.5f * n * (n - 1) / 2) { printf("block reduce %f\n", out[0]); ++failures; }
    if (out[1] != (float)n) { printf("block reduce half %f\n", out[1]); ++failures; }
    cudaFree(din4); cudaFree(dout4);
  }
  printf(failures ? "FAIL\n" : "OK\n");
  return failures ? 1 : 0;
}
