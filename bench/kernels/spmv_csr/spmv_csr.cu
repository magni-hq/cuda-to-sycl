// spmv_csr: y = A*x for a CSR sparse matrix, "vector" kernel with one warp
// per row. All arrays live in unified memory (cudaMallocManaged) and are
// initialized directly on the host.
// Features: __ldg, __restrict__, __launch_bounds__(256), cudaMallocManaged,
// cudaDeviceSynchronize, __shfl_down_sync.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                      \
  do {                                                                        \
    cudaError_t err_ = (call);                                                \
    if (err_ != cudaSuccess) {                                                \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,        \
              __LINE__, cudaGetErrorString(err_));                            \
      exit(EXIT_FAILURE);                                                     \
    }                                                                         \
  } while (0)

#define THREADS 256

static const char* kName = "spmv_csr";

struct Lcg {
  uint32_t s;
  explicit Lcg(uint32_t seed) : s(seed) {}
  uint32_t nextu() {
    s = s * 1664525u + 1013904223u;
    return s;
  }
  float next() { return (nextu() >> 8) * (1.0f / 16777216.0f); }
};

__global__ void __launch_bounds__(THREADS)
spmv_csr_vector(int numRows, const int* __restrict__ rowPtr, const int* __restrict__ colIdx,
                const float* __restrict__ vals, const float* __restrict__ x,
                float* __restrict__ y) {
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (row >= numRows) return;  // uniform per warp

  const int start = __ldg(&rowPtr[row]);
  const int end = __ldg(&rowPtr[row + 1]);
  float sum = 0.0f;
  for (int j = start + lane; j < end; j += 32) sum += __ldg(&vals[j]) * __ldg(&x[__ldg(&colIdx[j])]);

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down_sync(0xffffffff, sum, offset);
  if (lane == 0) y[row] = sum;
}

static float median(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (n % 2) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char** argv) {
  int scale = argc > 1 ? atoi(argv[1]) : 1;
  if (scale < 1) scale = 1;
  const int numRows = (1 << 20) * scale;
  const int numCols = numRows;

  // Banded random structure: 16..48 nonzeros per row, columns within +-4096.
  Lcg rng(4711u);
  int* rowPtr;
  CUDA_CHECK(cudaMallocManaged(&rowPtr, (size_t)(numRows + 1) * sizeof(int)));
  rowPtr[0] = 0;
  for (int r = 0; r < numRows; ++r) rowPtr[r + 1] = rowPtr[r] + 16 + (int)(rng.nextu() % 33u);
  const int nnz = rowPtr[numRows];

  int* colIdx;
  float *vals, *x, *y;
  CUDA_CHECK(cudaMallocManaged(&colIdx, (size_t)nnz * sizeof(int)));
  CUDA_CHECK(cudaMallocManaged(&vals, (size_t)nnz * sizeof(float)));
  CUDA_CHECK(cudaMallocManaged(&x, (size_t)numCols * sizeof(float)));
  CUDA_CHECK(cudaMallocManaged(&y, (size_t)numRows * sizeof(float)));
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

  const int blocks = (int)(((size_t)numRows * 32 + THREADS - 1) / THREADS);

  for (int w = 0; w < 2; ++w)
    spmv_csr_vector<<<blocks, THREADS>>>(numRows, rowPtr, colIdx, vals, x, y);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> times;
  for (int it = 0; it < 10; ++it) {
    CUDA_CHECK(cudaEventRecord(start));
    spmv_csr_vector<<<blocks, THREADS>>>(numRows, rowPtr, colIdx, vals, x, y);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    times.push_back(ms);
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());  // y is read on the host below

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

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(rowPtr));
  CUDA_CHECK(cudaFree(colIdx));
  CUDA_CHECK(cudaFree(vals));
  CUDA_CHECK(cudaFree(x));
  CUDA_CHECK(cudaFree(y));
  return bad == 0 ? 0 : 1;
}
