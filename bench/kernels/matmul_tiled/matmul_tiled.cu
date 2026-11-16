// matmul_tiled: C[M x N] = A[M x K] * B[K x N], classic shared-memory tiling.
// Features: 2D dim3 grid/block, __shared__ float As[TILE][TILE], #define TILE,
// threadIdx.y/threadIdx.x 2D indexing.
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

#define TILE 16

static const char* kName = "matmul_tiled";

struct Lcg {
  uint32_t s;
  explicit Lcg(uint32_t seed) : s(seed) {}
  float next() {
    s = s * 1664525u + 1013904223u;
    return (s >> 8) * (1.0f / 16777216.0f);
  }
};

__global__ void matmul(const float* __restrict__ A, const float* __restrict__ B,
                       float* __restrict__ C, int M, int N, int K) {
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];

  int tx = threadIdx.x, ty = threadIdx.y;
  int row = blockIdx.y * TILE + ty;
  int col = blockIdx.x * TILE + tx;
  float acc = 0.0f;

  for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
    int aCol = t * TILE + tx;
    int bRow = t * TILE + ty;
    As[ty][tx] = (row < M && aCol < K) ? A[row * K + aCol] : 0.0f;
    Bs[ty][tx] = (bRow < K && col < N) ? B[bRow * N + col] : 0.0f;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];
    __syncthreads();
  }
  if (row < M && col < N) C[row * N + col] = acc;
}

static float median(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (n % 2) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char** argv) {
  int scale = argc > 1 ? atoi(argv[1]) : 1;
  if (scale < 1) scale = 1;
  const int M = 2048 * scale, N = 2048, K = 2048;

  std::vector<float> h_A((size_t)M * K), h_B((size_t)K * N), h_C((size_t)M * N);
  Lcg rng(99u);
  for (auto& v : h_A) v = rng.next() * 2.0f - 1.0f;
  for (auto& v : h_B) v = rng.next() * 2.0f - 1.0f;

  float *d_A, *d_B, *d_C;
  CUDA_CHECK(cudaMalloc(&d_A, h_A.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_B, h_B.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_C, h_C.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), h_A.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), h_B.size() * sizeof(float), cudaMemcpyHostToDevice));

  dim3 block(TILE, TILE);
  dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);

  for (int w = 0; w < 2; ++w) matmul<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> times;
  for (int it = 0; it < 10; ++it) {
    CUDA_CHECK(cudaEventRecord(start));
    matmul<<<grid, block>>>(d_A, d_B, d_C, M, N, K);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    times.push_back(ms);
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, h_C.size() * sizeof(float), cudaMemcpyDeviceToHost));

  // Spot-check 1024 pseudo-random entries against a double-precision dot.
  Lcg pick(2024u);
  int bad = 0;
  double maxErr = 0.0;
  for (int s = 0; s < 1024; ++s) {
    int r = (int)(pick.next() * M), c = (int)(pick.next() * N);
    double ref = 0.0;
    for (int k = 0; k < K; ++k) ref += (double)h_A[(size_t)r * K + k] * h_B[(size_t)k * N + c];
    double err = std::fabs(ref - h_C[(size_t)r * N + c]);
    maxErr = std::max(maxErr, err);
    if (err > 1e-3 * (1.0 + std::fabs(ref))) ++bad;
  }

  printf("TIME_MS %s %.4f\n", kName, median(times));
  if (bad == 0)
    printf("RESULT %s PASS\n", kName);
  else
    printf("RESULT %s FAIL %d_of_1024_samples_maxerr_%g\n", kName, bad, maxErr);

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_B));
  CUDA_CHECK(cudaFree(d_C));
  return bad == 0 ? 0 : 1;
}
