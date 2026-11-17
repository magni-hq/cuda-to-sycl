// cub::BlockRadixSort (keys / key-value, ascending / descending, bit ranges,
// blocked and striped outputs, signed and float keys, a block size and item
// count that are not powers of two, the sort type named through a member alias
// of a traits template) and cub::BlockAdjacentDifference / BlockDiscontinuity
// (SubtractLeft / SubtractRight, partial tiles, tile neighbours, FlagHeads /
// FlagTails).  Checked against std::stable_sort on the host.
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <vector>

static int failures = 0;

template <bool WITH_VALUES, int B, int N>
struct PickSort;
template <int B, int N>
struct PickSort<true, B, N> { using Type = cub::BlockRadixSort<unsigned, B, N, int>; };
template <int B, int N>
struct PickSort<false, B, N> { using Type = cub::BlockRadixSort<unsigned, B, N>; };

// mode 0: keys+values ascending, bits [0, end_bit); 1: keys-only descending;
// 2: keys+values ascending, striped output
template <int B, int N, int MODE>
__global__ void sort_u32(unsigned *keys, int *vals, int end_bit) {
  using SortT = typename PickSort<MODE != 1, B, N>::Type;
  __shared__ typename SortT::TempStorage ts;
  unsigned k[N];
  int v[N];
  for (int i = 0; i < N; ++i) {
    k[i] = keys[threadIdx.x * N + i];
    v[i] = vals[threadIdx.x * N + i];
  }
  if constexpr (MODE == 0) {
    SortT(ts).Sort(k, v, 0, end_bit);
  } else if constexpr (MODE == 1) {
    SortT(ts).SortDescending(k);
  } else {
    SortT(ts).SortBlockedToStriped(k, v);
  }
  for (int i = 0; i < N; ++i) {
    const int pos = MODE == 2 ? i * B + threadIdx.x : threadIdx.x * N + i;
    keys[pos] = k[i];
    vals[pos] = v[i];
  }
}

template <int B, int N>
__global__ void sort_signed_float(int *ik, float *fk, int *fv) {
  typedef cub::BlockRadixSort<int, B, N> SI;
  typedef cub::BlockRadixSort<float, B, N, int> SF;
  __shared__ typename SI::TempStorage tsi;
  __shared__ typename SF::TempStorage tsf;
  int a[N];
  float f[N];
  int v[N];
  for (int i = 0; i < N; ++i) {
    a[i] = ik[threadIdx.x * N + i];
    f[i] = fk[threadIdx.x * N + i];
    v[i] = threadIdx.x * N + i;
  }
  SI(tsi).Sort(a);
  SF(tsf).SortDescending(f, v);
  for (int i = 0; i < N; ++i) {
    ik[threadIdx.x * N + i] = a[i];
    fk[threadIdx.x * N + i] = f[i];
    fv[threadIdx.x * N + i] = v[i];
  }
}

struct Minus {
  __device__ int operator()(int a, int b) const { return a - b; }
};
struct Differs {
  __device__ bool operator()(int a, int b) const { return a != b; }
};

template <int N>
__device__ void put(int *out, int base, const int (&r)[N]) {
  for (int i = 0; i < N; ++i) out[base + threadIdx.x * N + i] = r[i];
}

template <int B, int N>
__global__ void adjacent(const int *in, int *out, int valid) {
  using AD = cub::BlockAdjacentDifference<int, B>;
  using BD = cub::BlockDiscontinuity<int, B>;
  __shared__ typename AD::TempStorage ts;
  __shared__ typename BD::TempStorage tsd;
  int x[N], y[N], heads[N], tails[N];
  const int T = B * N;
  for (int i = 0; i < N; ++i) x[i] = in[threadIdx.x * N + i];
  AD(ts).SubtractLeft(x, y, Minus());
  put<N>(out, 0 * T, y);
  __syncthreads();
  AD(ts).SubtractLeft(x, y, Minus(), 1000);
  put<N>(out, 1 * T, y);
  __syncthreads();
  AD(ts).SubtractRight(x, y, Minus());
  put<N>(out, 2 * T, y);
  __syncthreads();
  AD(ts).SubtractLeftPartialTile(x, y, Minus(), valid);
  put<N>(out, 3 * T, y);
  __syncthreads();
  AD(ts).SubtractRightPartialTile(x, y, Minus(), valid);
  put<N>(out, 4 * T, y);
  __syncthreads();
  BD(tsd).FlagHeads(heads, x, Differs());
  put<N>(out, 5 * T, heads);
  __syncthreads();
  BD(tsd).FlagTails(tails, x, Differs());
  put<N>(out, 6 * T, tails);
  __syncthreads();
  AD(ts).SubtractLeft(x, x, Minus());  // in place
  put<N>(out, 7 * T, x);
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

template <int B, int N, int MODE>
static void check_u32(const char *name, int end_bit) {
  const int T = B * N;
  std::vector<unsigned> k(T);
  std::vector<int> v(T);
  for (int i = 0; i < T; ++i) {
    k[i] = (unsigned)(i * 2654435761u) ^ (unsigned)(i % 7 << 28);
    v[i] = i;
  }
  unsigned *dk = to_dev(k);
  int *dv = to_dev(v);
  sort_u32<B, N, MODE><<<1, B>>>(dk, dv, end_bit);
  std::vector<unsigned> gk = from_dev(dk, T);
  std::vector<int> gv = from_dev(dv, T);
  // reference: stable sort of (masked key, index)
  const unsigned mask = end_bit >= 32 ? ~0u : ((1u << end_bit) - 1u);
  std::vector<int> idx(T);
  for (int i = 0; i < T; ++i) idx[i] = i;
  std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
    return MODE == 1 ? k[a] > k[b] : (k[a] & mask) < (k[b] & mask);
  });
  for (int r = 0; r < T; ++r) {
    const bool kok = gk[r] == k[idx[r]];
    const bool vok = MODE == 1 || gv[r] == idx[r];
    if (!kok || !vok) {
      printf("%s rank %d: key %08x val %d, want %08x %d\n", name, r, gk[r], gv[r], k[idx[r]], idx[r]);
      ++failures;
      break;
    }
  }
  cudaFree(dk); cudaFree(dv);
}

int main() {
  check_u32<96, 5, 0>("sort kv 96x5 full", 32);
  check_u32<96, 5, 0>("sort kv 96x5 bits [0,13)", 13);
  check_u32<64, 4, 1>("sort desc keys 64x4", 32);
  check_u32<128, 3, 2>("sort kv striped 128x3", 32);
  {
    const int B = 64, N = 3, T = B * N;
    std::vector<int> ik(T);
    std::vector<float> fk(T);
    for (int i = 0; i < T; ++i) {
      ik[i] = (i * 7919) % 1001 - 500;
      fk[i] = (float)((i * 37) % 23) - 11.5f;
      if (i % 17 == 0) fk[i] = 0.0f;
    }
    int *dik = to_dev(ik), *dfv = nullptr;
    float *dfk = to_dev(fk);
    cudaMalloc(&dfv, T * sizeof(int));
    sort_signed_float<B, N><<<1, B>>>(dik, dfk, dfv);
    std::vector<int> gi = from_dev(dik, T), gfv = from_dev(dfv, T);
    std::vector<float> gf = from_dev(dfk, T);
    std::vector<int> ri = ik;
    std::sort(ri.begin(), ri.end());
    if (gi != ri) { printf("signed sort mismatch\n"); ++failures; }
    std::vector<int> idx(T);
    for (int i = 0; i < T; ++i) idx[i] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return fk[a] > fk[b]; });
    for (int r = 0; r < T; ++r)
      if (gf[r] != fk[idx[r]] || gfv[r] != idx[r]) {
        printf("float desc rank %d: %f/%d want %f/%d\n", r, gf[r], gfv[r], fk[idx[r]], idx[r]);
        ++failures;
        break;
      }
    cudaFree(dik); cudaFree(dfk); cudaFree(dfv);
  }
  {
    const int B = 96, N = 3, T = B * N, valid = 200;
    std::vector<int> in(T);
    for (int i = 0; i < T; ++i) in[i] = (i * i) % 13 + (i / 5);
    int *din = to_dev(in), *dout = nullptr;
    cudaMalloc(&dout, 8 * T * sizeof(int));
    adjacent<B, N><<<1, B>>>(din, dout, valid);
    std::vector<int> o = from_dev(dout, 8 * T);
    for (int e = 0; e < T; ++e) {
      const int want[8] = {
          e ? in[e] - in[e - 1] : in[e],
          e ? in[e] - in[e - 1] : in[e] - 1000,
          e < T - 1 ? in[e] - in[e + 1] : in[e],
          (e && e < valid) ? in[e] - in[e - 1] : in[e],
          e < valid - 1 ? in[e] - in[e + 1] : in[e],
          e ? (in[e - 1] != in[e]) : 1,
          e < T - 1 ? (in[e] != in[e + 1]) : 1,
          e ? in[e] - in[e - 1] : in[e]};
      for (int s = 0; s < 8; ++s)
        if (o[s * T + e] != want[s]) {
          printf("adjacent slot %d item %d: %d want %d\n", s, e, o[s * T + e], want[s]);
          ++failures;
          e = T;
          break;
        }
    }
    cudaFree(din); cudaFree(dout);
  }
  printf(failures ? "FAIL\n" : "OK\n");
  return failures ? 1 : 0;
}
