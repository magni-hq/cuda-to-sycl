// histogram: 256-bin byte histogram with per-block privatized shared-memory
// bins (shared atomicAdd) merged into the global histogram with global
// atomicAdd. Input is read four bytes at a time as uchar4.
#include <cuda_runtime.h>

#include <algorithm>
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

#define NUM_BINS 256

static const char* kName = "histogram";

struct Lcg {
  uint32_t s;
  explicit Lcg(uint32_t seed) : s(seed) {}
  uint32_t nextu() {
    s = s * 1664525u + 1013904223u;
    return s;
  }
};

__global__ void histogram256(const uchar4* __restrict__ data, size_t nWords,
                             unsigned int* __restrict__ hist) {
  __shared__ unsigned int sHist[NUM_BINS];
  for (int i = threadIdx.x; i < NUM_BINS; i += blockDim.x) sHist[i] = 0;
  __syncthreads();

  size_t stride = (size_t)blockDim.x * gridDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < nWords; i += stride) {
    uchar4 v = data[i];
    atomicAdd(&sHist[v.x], 1u);
    atomicAdd(&sHist[v.y], 1u);
    atomicAdd(&sHist[v.z], 1u);
    atomicAdd(&sHist[v.w], 1u);
  }
  __syncthreads();

  for (int i = threadIdx.x; i < NUM_BINS; i += blockDim.x) {
    unsigned int c = sHist[i];
    if (c) atomicAdd(&hist[i], c);
  }
}

static float median(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (n % 2) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char** argv) {
  int scale = argc > 1 ? atoi(argv[1]) : 1;
  if (scale < 1) scale = 1;
  const size_t nBytes = (size_t)(1u << 28) * scale;
  const size_t nWords = nBytes / 4;

  // Triangular (image-like) distribution: average of two uniform bytes.
  std::vector<unsigned char> h_data(nBytes);
  Lcg rng(2718u);
  for (size_t i = 0; i < nBytes; ++i) {
    uint32_t r = rng.nextu();
    h_data[i] = (unsigned char)(((r >> 24) + ((r >> 16) & 0xFF)) >> 1);
  }
  std::vector<unsigned int> ref(NUM_BINS, 0), h_hist(NUM_BINS, 0);
  for (size_t i = 0; i < nBytes; ++i) ref[h_data[i]]++;

  unsigned char* d_data;
  unsigned int* d_hist;
  CUDA_CHECK(cudaMalloc(&d_data, nBytes));
  CUDA_CHECK(cudaMalloc(&d_hist, NUM_BINS * sizeof(unsigned int)));
  CUDA_CHECK(cudaMemcpy(d_data, h_data.data(), nBytes, cudaMemcpyHostToDevice));

  int device = 0, numSMs = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, device));
  const int threads = 256;
  const int blocks = numSMs * 8;

  auto run = [&]() {
    CUDA_CHECK(cudaMemset(d_hist, 0, NUM_BINS * sizeof(unsigned int)));
    histogram256<<<blocks, threads>>>(reinterpret_cast<const uchar4*>(d_data), nWords, d_hist);
  };

  for (int w = 0; w < 2; ++w) run();
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> times;
  for (int it = 0; it < 10; ++it) {
    CUDA_CHECK(cudaEventRecord(start));
    run();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    times.push_back(ms);
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(h_hist.data(), d_hist, NUM_BINS * sizeof(unsigned int),
                        cudaMemcpyDeviceToHost));

  int bad = 0, firstBad = -1;
  for (int b = 0; b < NUM_BINS; ++b)
    if (h_hist[b] != ref[b]) {
      if (firstBad < 0) firstBad = b;
      ++bad;
    }

  printf("TIME_MS %s %.4f\n", kName, median(times));
  if (bad == 0)
    printf("RESULT %s PASS\n", kName);
  else
    printf("RESULT %s FAIL %d_bins_wrong_first_bin_%d_got_%u_expected_%u\n", kName, bad,
           firstBad, h_hist[firstBad], ref[firstBad]);

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_data));
  CUDA_CHECK(cudaFree(d_hist));
  return bad == 0 ? 0 : 1;
}
