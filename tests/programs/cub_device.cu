// CUB device-wide algorithms as llama.cpp uses them (cu2sycl/cub.hpp), all
// with the two-phase temp-storage protocol on a user stream:
// DeviceReduce::Sum / Max (sum.cu, mean.cu), DeviceScan::InclusiveSum
// (cumsum.cu, f32 in place and f16), ExclusiveSum, DeviceRadixSort::SortPairs
// (+Descending, argsort.cu nrows == 1), SortKeys with a bit range,
// DeviceSegmentedRadixSort / DeviceSegmentedSort::SortPairs(+Descending)
// with offsets from a kernel (argsort.cu), and DeviceSelect::Flagged / If.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cub/cub.cuh>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>

using namespace cub;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { printf("check failed line %d: %s\n", __LINE__, #c); ++failures; } } while (0)
#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("line %d: error %d\n", __LINE__, (int)e_); ++failures; } } while (0)

struct IsOdd {
  __host__ __device__ bool operator()(const int x) const { return x & 1; }
};

static __global__ void init_offsets(int *offsets, const int ncols, const int nrows) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx <= nrows) offsets[idx] = idx * ncols;
}
static __global__ void init_indices(int *indices, const int ncols, const int nrows) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y;
  if (col < ncols && row < nrows) indices[row * ncols + col] = col;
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

// keys with negatives, duplicates, +-0.0 and both infinities
static std::vector<float> make_keys(int n, unsigned seed) {
  std::vector<float> k(n);
  for (int i = 0; i < n; ++i) {
    seed = seed * 1664525u + 1013904223u;
    k[i] = (float)((int)(seed >> 20) % 200 - 100) * 0.25f;
  }
  if (n > 8) { k[1] = -0.0f; k[2] = 0.0f; k[3] = INFINITY; k[4] = -INFINITY; k[5] = -0.0f; }
  return k;
}

// stable reference: equal keys (with -0 == +0) keep input order
static bool check_sorted(const float *keys_in, const float *keys, const int *vals, int n, bool desc,
                         const char *what) {
  std::vector<int> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
    return desc ? keys_in[a] > keys_in[b] : keys_in[a] < keys_in[b];
  });
  for (int i = 0; i < n; ++i)
    if (vals[i] != idx[i] || !(keys[i] == keys_in[idx[i]])) {
      printf("%s: position %d got (%f, %d) want (%f, %d)\n", what, i, keys[i], vals[i], keys_in[idx[i]], idx[i]);
      return false;
    }
  return true;
}

int main() {
  cudaStream_t stream;
  cudaStreamCreate(&stream);

  // DeviceReduce::Sum / Max
  {
    const int n = 100003;
    std::vector<float> h(n);
    for (int i = 0; i < n; ++i) h[i] = (float)(i % 17) - 8.0f;
    h[777] = 1000.f;
    double want = 0;
    for (int i = 0; i < n; ++i) want += h[i];
    float *d = to_dev(h), *out = nullptr;
    cudaMalloc(&out, 2 * sizeof(float));
    size_t tmp_size = 0;
    CUDA_CHECK(DeviceReduce::Sum(nullptr, tmp_size, d, out, n, stream));
    CHECK(tmp_size > 0);
    void *tmp = nullptr;
    cudaMalloc(&tmp, tmp_size);
    CUDA_CHECK(DeviceReduce::Sum(tmp, tmp_size, d, out, n, stream));
    size_t tmp2 = 0;
    CUDA_CHECK(cub::DeviceReduce::Max(nullptr, tmp2, d, out + 1, n, stream));
    CHECK(tmp2 <= tmp_size);
    CUDA_CHECK(cub::DeviceReduce::Max(tmp, tmp2, d, out + 1, n, stream));
    cudaStreamSynchronize(stream);
    std::vector<float> got = from_dev(out, 2);
    CHECK(got[0] == (float)want);
    CHECK(got[1] == 1000.f);
    cudaFree(d); cudaFree(out); cudaFree(tmp);
  }

  // DeviceScan::InclusiveSum: f32 in place, f16 out of place; ExclusiveSum on int
  {
    const int n = 50001;
    std::vector<float> h(n);
    for (int i = 0; i < n; ++i) h[i] = (float)((i * 3) % 7) - 3.0f;
    float *d = to_dev(h);
    size_t tmp_size = 0;
    cub::DeviceScan::InclusiveSum(nullptr, tmp_size, d, d, n, stream);
    void *tmp = nullptr;
    cudaMalloc(&tmp, tmp_size);
    cub::DeviceScan::InclusiveSum(tmp, tmp_size, d, d, n, stream);
    std::vector<float> got(n);
    cudaMemcpyAsync(got.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    float run = 0;
    for (int i = 0; i < n; ++i) {
      run += h[i];
      if (got[i] != run) { printf("inclusive sum %d: %f vs %f\n", i, got[i], run); ++failures; break; }
    }
    cudaFree(tmp);

    std::vector<__half> hh(3000);
    for (int i = 0; i < 3000; ++i) hh[i] = __float2half(((i % 5) - 2) * 0.5f);
    __half *dh = to_dev(hh), *oh = nullptr;
    cudaMalloc(&oh, hh.size() * sizeof(__half));
    tmp_size = 0;
    cub::DeviceScan::InclusiveSum(nullptr, tmp_size, dh, oh, 3000, stream);
    cudaMalloc(&tmp, tmp_size);
    cub::DeviceScan::InclusiveSum(tmp, tmp_size, dh, oh, 3000, stream);
    cudaStreamSynchronize(stream);
    std::vector<__half> goth = from_dev(oh, hh.size());
    float hr = 0;
    for (int i = 0; i < 3000; ++i) {
      hr += __half2float(hh[i]);
      if (__half2float(goth[i]) != hr) { printf("inclusive sum f16 %d: %f vs %f\n", i, __half2float(goth[i]), hr); ++failures; break; }
    }
    cudaFree(tmp); cudaFree(dh); cudaFree(oh);

    std::vector<int> hi(9000);
    for (int i = 0; i < 9000; ++i) hi[i] = i % 13;
    int *di = to_dev(hi), *oi = nullptr;
    cudaMalloc(&oi, hi.size() * sizeof(int));
    tmp_size = 0;
    cub::DeviceScan::ExclusiveSum(nullptr, tmp_size, di, oi, 9000, stream);
    cudaMalloc(&tmp, tmp_size);
    cub::DeviceScan::ExclusiveSum(tmp, tmp_size, di, oi, 9000, stream);
    cudaStreamSynchronize(stream);
    std::vector<int> goti = from_dev(oi, hi.size());
    int ir = 0;
    for (int i = 0; i < 9000; ++i) {
      if (goti[i] != ir) { printf("exclusive sum %d: %d vs %d\n", i, goti[i], ir); ++failures; break; }
      ir += hi[i];
    }
    cudaFree(tmp); cudaFree(di); cudaFree(oi); cudaFree(d);
  }

  // DeviceRadixSort::SortPairs / SortPairsDescending (one row, several tiles)
  for (int desc = 0; desc < 2; ++desc) {
    const int n = 10007;
    std::vector<float> keys = make_keys(n, 42 + desc);
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    float *kin = to_dev(keys), *kout = nullptr;
    int *vin = to_dev(idx), *vout = nullptr;
    cudaMalloc(&kout, n * sizeof(float));
    cudaMalloc(&vout, n * sizeof(int));
    size_t bytes = 0;
    if (desc) CUDA_CHECK(DeviceRadixSort::SortPairsDescending(nullptr, bytes, kin, kout, vin, vout, n, 0, sizeof(float) * 8, stream));
    else CUDA_CHECK(DeviceRadixSort::SortPairs(nullptr, bytes, kin, kout, vin, vout, n, 0, sizeof(float) * 8, stream));
    void *tmp = nullptr;
    cudaMalloc(&tmp, bytes);
    if (desc) CUDA_CHECK(DeviceRadixSort::SortPairsDescending(tmp, bytes, kin, kout, vin, vout, n, 0, sizeof(float) * 8, stream));
    else CUDA_CHECK(DeviceRadixSort::SortPairs(tmp, bytes, kin, kout, vin, vout, n, 0, sizeof(float) * 8, stream));
    cudaStreamSynchronize(stream);
    std::vector<float> k = from_dev(kout, n);
    std::vector<int> v = from_dev(vout, n);
    CHECK(check_sorted(keys.data(), k.data(), v.data(), n, desc, desc ? "radix desc" : "radix asc"));
    CHECK(from_dev(kin, n) == keys);  // input untouched
    cudaFree(kin); cudaFree(kout); cudaFree(vin); cudaFree(vout); cudaFree(tmp);
  }

  // SortKeys on unsigned with a bit range [4, 12): only those bits order, stably
  {
    const int n = 5000;
    std::vector<unsigned> keys(n);
    for (int i = 0; i < n; ++i) keys[i] = (unsigned)(i * 2654435761u);
    unsigned *ukin = to_dev(keys), *ukout = nullptr;
    cudaMalloc(&ukout, n * sizeof(unsigned));
    size_t bytes = 0;
    DeviceRadixSort::SortKeys(nullptr, bytes, ukin, ukout, n, 4, 12, stream);
    void *tmp = nullptr;
    cudaMalloc(&tmp, bytes);
    DeviceRadixSort::SortKeys(tmp, bytes, ukin, ukout, n, 4, 12, stream);
    cudaStreamSynchronize(stream);
    std::vector<unsigned> want = keys;
    std::stable_sort(want.begin(), want.end(), [](unsigned a, unsigned b) { return ((a >> 4) & 0xff) < ((b >> 4) & 0xff); });
    CHECK(from_dev(ukout, n) == want);
    cudaFree(ukin); cudaFree(ukout); cudaFree(tmp);
  }

  // argsort.cu: segmented sorts with offsets from init_offsets, indices from init_indices
  for (int variant = 0; variant < 4; ++variant) {
    const bool radix = variant & 1, desc = variant & 2;
    const int ncols = 700, nrows = 5;
    std::vector<float> keys = make_keys(ncols * nrows, 7 + variant);
    float *temp_keys = to_dev(keys), *temp_keys_out = nullptr;
    cudaMalloc(&temp_keys_out, keys.size() * sizeof(float));
    int *temp_indices = nullptr, *dst = nullptr, *offsets = nullptr;
    cudaMalloc(&temp_indices, keys.size() * sizeof(int));
    cudaMalloc(&dst, keys.size() * sizeof(int));
    cudaMalloc(&offsets, (nrows + 1) * sizeof(int));
    const int block_size = 256;
    const dim3 grid_size((ncols + block_size - 1) / block_size, nrows);
    init_indices<<<grid_size, block_size, 0, stream>>>(temp_indices, ncols, nrows);
    init_offsets<<<(nrows + 1 + block_size - 1) / block_size, block_size, 0, stream>>>(offsets, ncols, nrows);
    int *offset_iterator = offsets;
    size_t temp_storage_bytes = 0;
    for (int phase = 0; phase < 2; ++phase) {
      void *d_temp_storage = nullptr;
      if (phase) cudaMalloc(&d_temp_storage, temp_storage_bytes);
      if (radix && !desc)
        CUDA_CHECK(DeviceSegmentedRadixSort::SortPairs(d_temp_storage, temp_storage_bytes, temp_keys, temp_keys_out,
                                                       temp_indices, dst, ncols * nrows, nrows, offset_iterator,
                                                       offset_iterator + 1, 0, sizeof(float) * 8, stream));
      else if (radix)
        CUDA_CHECK(DeviceSegmentedRadixSort::SortPairsDescending(
            d_temp_storage, temp_storage_bytes, temp_keys, temp_keys_out, temp_indices, dst, ncols * nrows, nrows,
            offset_iterator, offset_iterator + 1, 0, sizeof(float) * 8, stream));
      else if (!desc)
        CUDA_CHECK(DeviceSegmentedSort::SortPairs(d_temp_storage, temp_storage_bytes, temp_keys, temp_keys_out,
                                                  temp_indices, dst, ncols * nrows, nrows, offset_iterator,
                                                  offset_iterator + 1, stream));
      else
        CUDA_CHECK(DeviceSegmentedSort::SortPairsDescending(d_temp_storage, temp_storage_bytes, temp_keys,
                                                            temp_keys_out, temp_indices, dst, ncols * nrows, nrows,
                                                            offset_iterator, offset_iterator + 1, stream));
      if (phase) { cudaStreamSynchronize(stream); cudaFree(d_temp_storage); }
    }
    std::vector<float> k = from_dev(temp_keys_out, keys.size());
    std::vector<int> v = from_dev(dst, keys.size());
    for (int r = 0; r < nrows; ++r)
      CHECK(check_sorted(keys.data() + r * ncols, k.data() + r * ncols, v.data() + r * ncols, ncols, desc,
                         radix ? "segmented radix" : "segmented sort"));
    cudaFree(temp_keys); cudaFree(temp_keys_out); cudaFree(temp_indices); cudaFree(dst); cudaFree(offsets);
  }

  // DeviceSelect::Flagged / If: stable compaction, count in device memory
  for (int n : {1, 1000, 5000}) {
    std::vector<int> h(n);
    std::vector<char> fl(n);
    for (int i = 0; i < n; ++i) { h[i] = (i * 7919) % 1013; fl[i] = (i % 3) == 0; }
    int *d = to_dev(h), *out = nullptr, *nsel = nullptr;
    char *dfl = to_dev(fl);
    cudaMalloc(&out, n * sizeof(int));
    cudaMalloc(&nsel, sizeof(int));
    for (int mode = 0; mode < 2; ++mode) {
      size_t bytes = 0;
      void *tmp = nullptr;
      for (int phase = 0; phase < 2; ++phase) {
        if (phase) cudaMalloc(&tmp, bytes);
        if (mode == 0) CUDA_CHECK(DeviceSelect::Flagged(tmp, bytes, d, dfl, out, nsel, n, stream));
        else CUDA_CHECK(cub::DeviceSelect::If(tmp, bytes, d, out, nsel, n, IsOdd(), stream));
      }
      cudaStreamSynchronize(stream);
      cudaFree(tmp);
      std::vector<int> want;
      for (int i = 0; i < n; ++i)
        if (mode == 0 ? fl[i] != 0 : (h[i] & 1) != 0) want.push_back(h[i]);
      int got_n = from_dev(nsel, 1)[0];
      CHECK(got_n == (int)want.size());
      std::vector<int> got = from_dev(out, want.size());
      CHECK(got == want);
    }
    cudaFree(d); cudaFree(dfl); cudaFree(out); cudaFree(nsel);
  }

  cudaStreamDestroy(stream);
  printf(failures ? "FAIL\n" : "OK\n");
  return failures ? 1 : 0;
}
