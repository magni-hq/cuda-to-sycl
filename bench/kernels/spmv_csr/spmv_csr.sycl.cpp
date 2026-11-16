// spmv_csr: hand-written SYCL 2020 reference port.
// One 32-wide sub-group per row, shared USM (the analogue of
// cudaMallocManaged), sub-group reduction via sycl::reduce_over_group.
// Read-only data is accessed through const pointers; DPC++ emits
// non-coherent/read-only loads for these on NVIDIA backends.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static const char* kName = "spmv_csr";
constexpr size_t WG = 256;
constexpr int SG = 32;

struct Lcg {
  uint32_t s;
  explicit Lcg(uint32_t seed) : s(seed) {}
  uint32_t nextu() {
    s = s * 1664525u + 1013904223u;
    return s;
  }
  float next() { return (nextu() >> 8) * (1.0f / 16777216.0f); }
};

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static void spmv(sycl::queue& q, int numRows, const int* rowPtr, const int* colIdx,
                 const float* vals, const float* x, float* y) {
  const size_t global = ((size_t)numRows * SG + WG - 1) / WG * WG;
  q.parallel_for(sycl::nd_range<1>{global, WG},
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                   sycl::sub_group sg = it.get_sub_group();
                   const int row = (int)(it.get_group(0) * (WG / SG) +
                                         sg.get_group_linear_id());
                   const int lane = (int)sg.get_local_linear_id();
                   if (row >= numRows) return;  // uniform per sub-group

                   const int start = rowPtr[row];
                   const int end = rowPtr[row + 1];
                   float sum = 0.0f;
                   for (int j = start + lane; j < end; j += SG) sum += vals[j] * x[colIdx[j]];
                   sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
                   if (lane == 0) y[row] = sum;
                 });
}

int main(int argc, char** argv) {
  int scale = argc > 1 ? atoi(argv[1]) : 1;
  if (scale < 1) scale = 1;
  const int numRows = (1 << 20) * scale;
  const int numCols = numRows;

  sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
  printf("# device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

  Lcg rng(4711u);
  int* rowPtr = sycl::malloc_shared<int>((size_t)numRows + 1, q);
  rowPtr[0] = 0;
  for (int r = 0; r < numRows; ++r) rowPtr[r + 1] = rowPtr[r] + 16 + (int)(rng.nextu() % 33u);
  const int nnz = rowPtr[numRows];

  int* colIdx = sycl::malloc_shared<int>(nnz, q);
  float* vals = sycl::malloc_shared<float>(nnz, q);
  float* x = sycl::malloc_shared<float>(numCols, q);
  float* y = sycl::malloc_shared<float>(numRows, q);
  for (int r = 0; r < numRows; ++r) {
    for (int j = rowPtr[r]; j < rowPtr[r + 1]; ++j) {
      int c = r + (int)(rng.nextu() % 8193u) - 4096;
      c = c < 0 ? c + numCols : (c >= numCols ? c - numCols : c);
      colIdx[j] = c;
      vals[j] = rng.next() * 2.0f - 1.0f;
    }
  }
  for (int i = 0; i < numCols; ++i) x[i] = rng.next() * 2.0f - 1.0f;
  for (int i = 0; i < numRows; ++i) y[i] = 0.0f;

  // Hint the runtime to migrate the read-only operands up front.
  q.prefetch(rowPtr, ((size_t)numRows + 1) * sizeof(int));
  q.prefetch(colIdx, (size_t)nnz * sizeof(int));
  q.prefetch(vals, (size_t)nnz * sizeof(float));
  q.prefetch(x, (size_t)numCols * sizeof(float));

  for (int w = 0; w < 2; ++w) spmv(q, numRows, rowPtr, colIdx, vals, x, y);
  q.wait();

  std::vector<double> times;
  for (int it = 0; it < 10; ++it) {
    auto t0 = std::chrono::steady_clock::now();
    spmv(q, numRows, rowPtr, colIdx, vals, x, y);
    q.wait();
    auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }

  size_t bad = 0;
  double maxErr = 0.0;
  for (int r = 0; r < numRows; ++r) {
    double ref = 0.0, mag = 0.0;
    for (int j = rowPtr[r]; j < rowPtr[r + 1]; ++j) {
      double p = (double)vals[j] * x[colIdx[j]];
      ref += p;
      mag += std::fabs(p);
    }
    double err = std::fabs(ref - y[r]);
    maxErr = std::max(maxErr, err);
    if (err > 1e-5 * (1.0 + mag)) ++bad;
  }

  printf("TIME_MS %s %.4f\n", kName, median(times));
  if (bad == 0)
    printf("RESULT %s PASS\n", kName);
  else
    printf("RESULT %s FAIL %zu_rows_wrong_maxerr_%g\n", kName, bad, maxErr);

  sycl::free(rowPtr, q);
  sycl::free(colIdx, q);
  sycl::free(vals, q);
  sycl::free(x, q);
  sycl::free(y, q);
  return bad == 0 ? 0 : 1;
}
