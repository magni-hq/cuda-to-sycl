// saxpy_streams: out = a*x + y, pipelined over several CUDA streams so that
// H2D copies, kernels and D2H copies of different chunks overlap.
// Features: cudaStream_t, cudaMemcpyAsync, cudaMallocHost (pinned),
// chunked overlap, cudaStreamSynchronize, cudaEvent timing.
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

#define NUM_STREAMS 4
#define CHUNKS_PER_STREAM 4

static const char* kName = "saxpy_streams";

struct Lcg {
  uint32_t s;
  explicit Lcg(uint32_t seed) : s(seed) {}
  float next() {
    s = s * 1664525u + 1013904223u;
    return (s >> 8) * (1.0f / 16777216.0f);
  }
};

__global__ void saxpy(int n, float a, const float* __restrict__ x,
                      const float* __restrict__ y, float* __restrict__ out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a * x[i] + y[i];
}

static float median(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (n % 2) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char** argv) {
  int scale = argc > 1 ? atoi(argv[1]) : 1;
  if (scale < 1) scale = 1;
  const size_t n = (size_t)(1u << 24) * scale;
  const size_t bytes = n * sizeof(float);
  const float alpha = 2.5f;

  float *h_x, *h_y, *h_out;
  CUDA_CHECK(cudaMallocHost(&h_x, bytes));
  CUDA_CHECK(cudaMallocHost(&h_y, bytes));
  CUDA_CHECK(cudaMallocHost(&h_out, bytes));
  Lcg rng(777u);
  for (size_t i = 0; i < n; ++i) {
    h_x[i] = rng.next() * 2.0f - 1.0f;
    h_y[i] = rng.next() * 2.0f - 1.0f;
    h_out[i] = 0.0f;
  }

  float *d_x, *d_y, *d_out;
  CUDA_CHECK(cudaMalloc(&d_x, bytes));
  CUDA_CHECK(cudaMalloc(&d_y, bytes));
  CUDA_CHECK(cudaMalloc(&d_out, bytes));

  cudaStream_t streams[NUM_STREAMS];
  for (int s = 0; s < NUM_STREAMS; ++s) CUDA_CHECK(cudaStreamCreate(&streams[s]));

  const int numChunks = NUM_STREAMS * CHUNKS_PER_STREAM;
  const size_t chunk = (n + numChunks - 1) / numChunks;
  const int threads = 256;

  auto pipeline = [&]() {
    for (int c = 0; c < numChunks; ++c) {
      size_t off = (size_t)c * chunk;
      if (off >= n) break;
      int len = (int)std::min(chunk, n - off);
      size_t cb = (size_t)len * sizeof(float);
      cudaStream_t st = streams[c % NUM_STREAMS];
      CUDA_CHECK(cudaMemcpyAsync(d_x + off, h_x + off, cb, cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(d_y + off, h_y + off, cb, cudaMemcpyHostToDevice, st));
      saxpy<<<(len + threads - 1) / threads, threads, 0, st>>>(len, alpha, d_x + off,
                                                               d_y + off, d_out + off);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaMemcpyAsync(h_out + off, d_out + off, cb, cudaMemcpyDeviceToHost, st));
    }
    for (int s = 0; s < NUM_STREAMS; ++s) CUDA_CHECK(cudaStreamSynchronize(streams[s]));
  };

  for (int w = 0; w < 2; ++w) pipeline();

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> times;
  for (int it = 0; it < 10; ++it) {
    CUDA_CHECK(cudaEventRecord(start, 0));
    pipeline();
    CUDA_CHECK(cudaEventRecord(stop, 0));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    times.push_back(ms);
  }

  size_t bad = 0;
  double maxErr = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double ref = (double)alpha * h_x[i] + h_y[i];
    double err = std::fabs(ref - h_out[i]);
    maxErr = std::max(maxErr, err);
    if (err > 1e-5 * (1.0 + std::fabs(ref))) ++bad;
  }

  printf("TIME_MS %s %.4f\n", kName, median(times));
  if (bad == 0)
    printf("RESULT %s PASS\n", kName);
  else
    printf("RESULT %s FAIL %zu_mismatches_maxerr_%g\n", kName, bad, maxErr);

  for (int s = 0; s < NUM_STREAMS; ++s) CUDA_CHECK(cudaStreamDestroy(streams[s]));
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_y));
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFreeHost(h_x));
  CUDA_CHECK(cudaFreeHost(h_y));
  CUDA_CHECK(cudaFreeHost(h_out));
  return bad == 0 ? 0 : 1;
}
