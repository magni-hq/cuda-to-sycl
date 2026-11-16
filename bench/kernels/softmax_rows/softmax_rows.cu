// softmax_rows: numerically-stable row-wise softmax, one warp per row.
// Features: __shfl_xor_sync butterfly reductions for max and sum, expf,
// __device__ __forceinline__ warp-reduce helpers, warpSize, blockDim a
// multiple of 32.
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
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

static const char* kName = "softmax_rows";

struct Lcg {
  uint32_t s;
  explicit Lcg(uint32_t seed) : s(seed) {}
  float next() {
    s = s * 1664525u + 1013904223u;
    return (s >> 8) * (1.0f / 16777216.0f);
  }
};

__device__ __forceinline__ float warpReduceMax(float v) {
#pragma unroll
  for (int offset = warpSize / 2; offset > 0; offset >>= 1)
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
  return v;
}

__device__ __forceinline__ float warpReduceSum(float v) {
#pragma unroll
  for (int offset = warpSize / 2; offset > 0; offset >>= 1)
    v += __shfl_xor_sync(0xffffffff, v, offset);
  return v;
}

__global__ void softmax_rows(const float* __restrict__ in, float* __restrict__ out,
                             int rows, int cols) {
  int warpId = (blockIdx.x * blockDim.x + threadIdx.x) / warpSize;
  int lane = threadIdx.x % warpSize;
  if (warpId >= rows) return;  // uniform per warp

  const float* rowIn = in + (size_t)warpId * cols;
  float* rowOut = out + (size_t)warpId * cols;

  float m = -FLT_MAX;
  for (int c = lane; c < cols; c += warpSize) m = fmaxf(m, rowIn[c]);
  m = warpReduceMax(m);

  float sum = 0.0f;
  for (int c = lane; c < cols; c += warpSize) sum += expf(rowIn[c] - m);
  sum = warpReduceSum(sum);

  float inv = 1.0f / sum;
  for (int c = lane; c < cols; c += warpSize) rowOut[c] = expf(rowIn[c] - m) * inv;
}

static float median(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (n % 2) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char** argv) {
  int scale = argc > 1 ? atoi(argv[1]) : 1;
  if (scale < 1) scale = 1;
  const int rows = 16384 * scale, cols = 1024;
  const size_t n = (size_t)rows * cols;

  std::vector<float> h_in(n), h_out(n);
  Lcg rng(8086u);
  for (auto& v : h_in) v = rng.next() * 16.0f - 8.0f;

  float *d_in, *d_out;
  CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), n * sizeof(float), cudaMemcpyHostToDevice));

  const int threads = 256;  // 8 warps -> 8 rows per block
  const int rowsPerBlock = threads / 32;
  const int blocks = (rows + rowsPerBlock - 1) / rowsPerBlock;

  for (int w = 0; w < 2; ++w) softmax_rows<<<blocks, threads>>>(d_in, d_out, rows, cols);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> times;
  for (int it = 0; it < 10; ++it) {
    CUDA_CHECK(cudaEventRecord(start));
    softmax_rows<<<blocks, threads>>>(d_in, d_out, rows, cols);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    times.push_back(ms);
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));

  size_t bad = 0;
  double maxErr = 0.0;
  for (int r = 0; r < rows; ++r) {
    const float* x = &h_in[(size_t)r * cols];
    double m = -1e300, s = 0.0;
    for (int c = 0; c < cols; ++c) m = std::max(m, (double)x[c]);
    for (int c = 0; c < cols; ++c) s += std::exp((double)x[c] - m);
    for (int c = 0; c < cols; ++c) {
      double ref = std::exp((double)x[c] - m) / s;
      double err = std::fabs(ref - h_out[(size_t)r * cols + c]);
      maxErr = std::max(maxErr, err);
      if (err > 1e-6 + 1e-4 * ref) ++bad;
    }
  }

  printf("TIME_MS %s %.4f\n", kName, median(times));
  if (bad == 0)
    printf("RESULT %s PASS\n", kName);
  else
    printf("RESULT %s FAIL %zu_mismatches_maxerr_%g\n", kName, bad, maxErr);

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));
  return bad == 0 ? 0 : 1;
}
