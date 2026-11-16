// reduction: two-pass sum reduction of a float array.
// Features: template <unsigned BLOCK> __global__ kernel, static __shared__
// array sized by the template parameter, __syncthreads, warp-level final stage
// with __shfl_down_sync, launched as reduce<256><<<g, 256>>>.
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

static const char* kName = "reduction";

struct Lcg {
  uint32_t s;
  explicit Lcg(uint32_t seed) : s(seed) {}
  float next() {
    s = s * 1664525u + 1013904223u;
    return (s >> 8) * (1.0f / 16777216.0f);
  }
};

template <unsigned BLOCK>
__global__ void reduce(const float* __restrict__ in, float* __restrict__ out,
                       size_t n) {
  static_assert(BLOCK >= 64 && (BLOCK & (BLOCK - 1)) == 0,
                "BLOCK must be a power of two >= 64");
  __shared__ float sdata[BLOCK];
  const unsigned tid = threadIdx.x;

  // Grid-stride accumulation: each thread sums many elements first.
  float sum = 0.0f;
  for (size_t i = (size_t)blockIdx.x * BLOCK + tid; i < n;
       i += (size_t)BLOCK * gridDim.x)
    sum += in[i];
  sdata[tid] = sum;
  __syncthreads();

  // Shared-memory tree down to 64 partials.
#pragma unroll
  for (unsigned s = BLOCK / 2; s > 32; s >>= 1) {
    if (tid < s) sdata[tid] += sdata[tid + s];
    __syncthreads();
  }

  // Final warp: register shuffles, no more barriers.
  if (tid < 32) {
    float v = sdata[tid] + sdata[tid + 32];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      v += __shfl_down_sync(0xffffffff, v, offset);
    if (tid == 0) out[blockIdx.x] = v;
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
  const size_t n = (size_t)(1u << 26) * scale;
  const int kBlocks = 1024;  // pass-1 grid; pass 2 reduces kBlocks partials

  std::vector<float> h_in(n);
  Lcg rng(4242u);
  double ref = 0.0;
  for (size_t i = 0; i < n; ++i) {
    h_in[i] = rng.next();
    ref += h_in[i];
  }

  float *d_in, *d_partial, *d_out;
  CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_partial, kBlocks * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), n * sizeof(float), cudaMemcpyHostToDevice));

  auto run = [&]() {
    reduce<256><<<kBlocks, 256>>>(d_in, d_partial, n);
    reduce<256><<<1, 256>>>(d_partial, d_out, (size_t)kBlocks);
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

  float result = 0.f;
  CUDA_CHECK(cudaMemcpy(&result, d_out, sizeof(float), cudaMemcpyDeviceToHost));
  double relErr = std::fabs(result - ref) / std::fabs(ref);
  bool ok = relErr < 5e-5;

  printf("TIME_MS %s %.4f\n", kName, median(times));
  if (ok)
    printf("RESULT %s PASS\n", kName);
  else
    printf("RESULT %s FAIL got_%.6e_expected_%.6e_relerr_%.3e\n", kName, result, ref, relErr);

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_partial));
  CUDA_CHECK(cudaFree(d_out));
  return ok ? 0 : 1;
}
