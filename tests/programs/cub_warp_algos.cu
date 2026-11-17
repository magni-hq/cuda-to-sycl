// CUB block collectives on user types and operators (cu2sycl/cub.hpp warp-based
// paths): BlockScan of a non-commutative struct operator with a block prefix
// callback carried across tiles, ExclusiveSum with a callback, BlockReduce of
// cub::KeyValuePair with ArgMax / ArgMin and of an order-sensitive operator with
// num_valid, block sizes that are not a power of two, collectives named through
// a traits class ('typename Traits::LoadT(ts)').  Also CUDA builtins where
// library code puts them: warpSize as a default argument and in a macro,
// rsqrtf in a macro-qualified helper, and a dynamic-shared-memory launch inside
// a lambda that captures by copy.
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cmath>
#include <cstdio>
#include <vector>

static int failures = 0;

// affine maps x -> a * x + b, composed left to right (associative, not commutative)
struct Affine {
  float a, b;
};
struct ComposeOp {
  __device__ Affine operator()(const Affine &f, const Affine &g) const { return {f.a * g.a, g.a * f.b + g.b}; }
};
// CUB block prefix callback: carries the composition of all previous tiles
struct RunningPrefix {
  Affine running;
  __device__ RunningPrefix(Affine r) : running(r) {}
  __device__ Affine operator()(Affine block_aggregate) {
    Affine old = running;
    running = ComposeOp()(running, block_aggregate);
    return old;
  }
};

template <int B_, int N_>
struct ScanTraits {
  static constexpr int B = B_, N = N_;
  using LoadT = cub::BlockLoad<float, B_, N_, cub::BLOCK_LOAD_WARP_TRANSPOSE>;
  using ScanT = cub::BlockScan<Affine, B_, cub::BLOCK_SCAN_WARP_SCANS>;
};

// h[i] = a[i] * h[i-1] + b[i], h[-1] = 0, one row per block, tiles of B * N
template <class Traits>
__global__ void recurrence(const float *a, const float *b, float *h, float *last, int L) {
  constexpr int B = Traits::B, N = Traits::N;
  __shared__ typename Traits::LoadT::TempStorage lts;
  __shared__ typename Traits::ScanT::TempStorage sts;
  const float *ar = a + (size_t)blockIdx.x * L;
  const float *br = b + (size_t)blockIdx.x * L;
  float *hr = h + (size_t)blockIdx.x * L;
  RunningPrefix pre(Affine{1.f, 0.f});
  for (int t = 0; t < L; t += B * N) {
    float av[N], bv[N];
    typename Traits::LoadT(lts).Load(ar + t, av, L - t, 1.f);
    __syncthreads();
    typename Traits::LoadT(lts).Load(br + t, bv, L - t, 0.f);
    __syncthreads();
    Affine x[N];
    for (int i = 0; i < N; ++i) x[i] = Affine{av[i], bv[i]};
    typename Traits::ScanT(sts).InclusiveScan(x, x, ComposeOp(), pre);
    __syncthreads();
    for (int i = 0; i < N; ++i) {
      const int idx = t + threadIdx.x * N + i;
      if (idx < L) hr[idx] = x[i].b;
    }
  }
  if (threadIdx.x == 0) last[blockIdx.x] = pre.running.b;  // thread 0 holds the callback state
}

// running output offsets across tiles (stream compaction positions)
struct OffsetCb {
  int total;
  __device__ int operator()(int block_aggregate) {
    int old = total;
    total += block_aggregate;
    return old;
  }
};
__global__ void offsets(const int *flags, int *pos, int n) {
  typedef cub::BlockScan<int, 96> Scan;
  __shared__ Scan::TempStorage ts;
  OffsetCb cb{0};
  for (int t = 0; t < n; t += 96) {
    const int i = t + threadIdx.x;
    const int f = i < n ? flags[i] : 0;
    int p;
    Scan(ts).ExclusiveSum(f, p, cb);
    __syncthreads();
    if (i < n) pos[i] = p;
  }
}

struct Span {
  int first, last;
};
struct SpanOp {
  __device__ Span operator()(const Span &x, const Span &y) const { return {x.first, y.last}; }
};

template <int B>
__global__ void reductions(const float *v, int n, int valid, int *res) {
  using KV = cub::KeyValuePair<int, float>;
  using KVReduce = cub::BlockReduce<KV, B>;
  using SpanReduce = cub::BlockReduce<Span, B>;
  __shared__ typename KVReduce::TempStorage kts;
  __shared__ typename SpanReduce::TempStorage sts;
  KV best(0, -1e30f);
  for (int i = threadIdx.x; i < n; i += B) best = cub::ArgMax()(best, KV(i, v[i]));
  KV mx = KVReduce(kts).Reduce(best, cub::ArgMax());
  __syncthreads();
  KV mn = KVReduce(kts).Reduce(KV(threadIdx.x, v[threadIdx.x]), cub::ArgMin(), valid);
  Span s = SpanReduce(sts).Reduce(Span{(int)threadIdx.x, (int)threadIdx.x}, SpanOp(), valid);
  if (threadIdx.x == 0) {
    res[0] = mx.key;
    res[1] = (int)mx.value;
    res[2] = mn.key;
    res[3] = (int)mn.value;
    res[4] = s.first;
    res[5] = s.last;
  }
}

// warp shuffle wrapper with warpSize as a default argument (and in a macro)
template <typename T>
__device__ __forceinline__ T xor_shfl(T v, int lane_mask, int width = warpSize, unsigned mask = 0xffffffff) {
  return __shfl_xor_sync(mask, v, lane_mask, width);
}
#define HALF_WARP (warpSize / 2)
#define HD_INLINE __host__ __device__ inline
HD_INLINE float inv_sqrt(float x) { return rsqrtf(x); }

__global__ void warp_sums(const float *in, float *out) {
  float v = in[threadIdx.x];
  for (int m = HALF_WARP; m > 0; m >>= 1) v += xor_shfl(v, m);
  out[threadIdx.x] = v * inv_sqrt(4.0f);
}

__global__ void reverse_dyn(int *o) {
  extern __shared__ char raw[];
  // the array itself reinterpreted as typed storage (CUB TempStorage idiom)
  auto &s = reinterpret_cast<int (&)[64]>(raw);
  s[threadIdx.x] = (int)threadIdx.x * 3;
  __syncthreads();
  o[threadIdx.x] = s[blockDim.x - 1 - threadIdx.x];
}

// a namespace alias of cub, WarpReduce on 8-lane logical warps, and TempStorages
// shared through an anonymous __shared__ union
namespace alt_cub = cub;
template <int B>
__global__ void warp_and_union(const float *in, float *out) {
  typedef alt_cub::BlockLoad<float, B, 2, alt_cub::BLOCK_LOAD_WARP_TRANSPOSE> Load;
  typedef alt_cub::BlockReduce<float, B> Reduce;
  typedef alt_cub::WarpReduce<float, 8> WR;
  __shared__ union {
    typename Load::TempStorage load;
    typename Reduce::TempStorage reduce;
  } temp_storage;
  __shared__ typename WR::TempStorage wr[B / 8];
  float v[2];
  Load(temp_storage.load).Load(in, v);
  __syncthreads();
  const float m = WR(wr[threadIdx.x / 8]).Reduce(fmaxf(v[0], v[1]), alt_cub::Max());
  const float p = WR(wr[threadIdx.x / 8]).Sum(v[0], 5);
  if (threadIdx.x % 8 == 0) {
    out[1 + threadIdx.x / 8] = m;
    out[1 + B / 8 + threadIdx.x / 8] = p;
  }
  const float s = Reduce(temp_storage.reduce).Sum(v[0] + v[1]);
  if (threadIdx.x == 0) out[0] = s;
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
  std::vector<T> r(n);
  cudaMemcpy(r.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
  return r;
}

template <class Traits>
static void check_recurrence(const char *name) {
  const int rows = 3, L = 1000;
  std::vector<float> a(rows * L), b(rows * L);
  for (int i = 0; i < rows * L; ++i) {
    a[i] = 0.5f + 0.5f * (float)((i * 13) % 17) / 17.0f;
    b[i] = (float)((i * 7) % 11) / 11.0f - 0.4f;
  }
  float *da = to_dev(a), *db = to_dev(b), *dh = nullptr, *dl = nullptr;
  cudaMalloc(&dh, rows * L * sizeof(float));
  cudaMalloc(&dl, rows * sizeof(float));
  recurrence<Traits><<<rows, Traits::B>>>(da, db, dh, dl, L);
  std::vector<float> h = from_dev(dh, rows * L), last = from_dev(dl, rows);
  for (int r = 0; r < rows; ++r) {
    double x = 0;
    for (int i = 0; i < L; ++i) {
      x = a[r * L + i] * x + b[r * L + i];
      if (std::fabs(h[r * L + i] - x) > 1e-3 * (1 + std::fabs(x))) {
        printf("%s row %d i %d: %f vs %f\n", name, r, i, h[r * L + i], x);
        ++failures;
        break;
      }
    }
    if (std::fabs(last[r] - x) > 1e-3 * (1 + std::fabs(x))) {
      printf("%s row %d prefix state %f vs %f\n", name, r, last[r], x);
      ++failures;
    }
  }
  cudaFree(da); cudaFree(db); cudaFree(dh); cudaFree(dl);
}

int main() {
  check_recurrence<ScanTraits<96, 3>>("recurrence 96x3");
  check_recurrence<ScanTraits<128, 4>>("recurrence 128x4");
  {
    const int n = 1000;
    std::vector<int> flags(n);
    for (int i = 0; i < n; ++i) flags[i] = (i * 5) % 7 < 3;
    int *df = to_dev(flags), *dp = nullptr;
    cudaMalloc(&dp, n * sizeof(int));
    offsets<<<1, 96>>>(df, dp, n);
    std::vector<int> pos = from_dev(dp, n);
    int run = 0;
    for (int i = 0; i < n; ++i) {
      if (pos[i] != run) { printf("offsets %d: %d vs %d\n", i, pos[i], run); ++failures; break; }
      run += flags[i];
    }
    cudaFree(df); cudaFree(dp);
  }
  {
    const int B = 160, n = 1000, valid = 70;
    std::vector<float> v(n);
    for (int i = 0; i < n; ++i) v[i] = (float)((i * 37) % 101);
    float *dv = to_dev(v);
    int *dr = nullptr;
    cudaMalloc(&dr, 6 * sizeof(int));
    reductions<B><<<1, B>>>(dv, n, valid, dr);
    std::vector<int> r = from_dev(dr, 6);
    int mx = 0, mn = 0;
    for (int i = 1; i < n; ++i) if (v[i] > v[mx]) mx = i;          // first index of the maximum
    for (int i = 1; i < valid; ++i) if (v[i] < v[mn]) mn = i;      // first index of the minimum
    if (r[0] != mx || r[1] != (int)v[mx]) { printf("argmax %d %d vs %d %d\n", r[0], r[1], mx, (int)v[mx]); ++failures; }
    if (r[2] != mn || r[3] != (int)v[mn]) { printf("argmin %d %d vs %d %d\n", r[2], r[3], mn, (int)v[mn]); ++failures; }
    if (r[4] != 0 || r[5] != valid - 1) { printf("span %d %d vs 0 %d\n", r[4], r[5], valid - 1); ++failures; }
    cudaFree(dv); cudaFree(dr);
  }
  {
    std::vector<float> in(64);
    for (int i = 0; i < 64; ++i) in[i] = (float)i;
    float *di = to_dev(in), *dout = nullptr;
    cudaMalloc(&dout, 64 * sizeof(float));
    warp_sums<<<1, 64>>>(di, dout);
    std::vector<float> o = from_dev(dout, 64);
    for (int w = 0; w < 2; ++w) {
      float s = 0;
      for (int l = 0; l < 32; ++l) s += in[w * 32 + l];
      for (int l = 0; l < 32; ++l)
        if (std::fabs(o[w * 32 + l] - s * 0.5f) > 1e-4f * s) { printf("warp sum %d: %f vs %f\n", w * 32 + l, o[w * 32 + l], s * 0.5f); ++failures; w = 2; break; }
    }
    cudaFree(di); cudaFree(dout);
  }
  {
    int *d = nullptr;
    cudaMalloc(&d, 64 * sizeof(int));
    auto go = [=] { reverse_dyn<<<1, 64, 64 * sizeof(int)>>>(d); };
    go();
    std::vector<int> o = from_dev(d, 64);
    for (int i = 0; i < 64; ++i)
      if (o[i] != (63 - i) * 3) { printf("dyn smem lambda %d: %d\n", i, o[i]); ++failures; break; }
    cudaFree(d);
  }
  {
    const int B = 64;
    std::vector<float> in(2 * B);
    for (int i = 0; i < 2 * B; ++i) in[i] = (float)((i * 29) % 53);
    float *di = to_dev(in), *dout = nullptr;
    cudaMalloc(&dout, (1 + 2 * B / 8) * sizeof(float));
    warp_and_union<B><<<1, B>>>(di, dout);
    std::vector<float> o = from_dev(dout, 1 + 2 * B / 8);
    float total = 0;
    for (float x : in) total += x;
    if (o[0] != total) { printf("union block sum %f vs %f\n", o[0], total); ++failures; }
    for (int g = 0; g < B / 8; ++g) {
      float mx = in[16 * g], ps = 0;
      for (int e = 16 * g; e < 16 * g + 16; ++e) mx = in[e] > mx ? in[e] : mx;
      for (int l = 0; l < 5; ++l) ps += in[16 * g + 2 * l];
      if (o[1 + g] != mx) { printf("warp max %d: %f vs %f\n", g, o[1 + g], mx); ++failures; break; }
      if (o[1 + B / 8 + g] != ps) { printf("warp partial sum %d: %f vs %f\n", g, o[1 + B / 8 + g], ps); ++failures; break; }
    }
    cudaFree(di); cudaFree(dout);
  }
  printf(failures ? "FAIL\n" : "OK\n");
  return failures ? 1 : 0;
}
