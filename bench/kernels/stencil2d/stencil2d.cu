// stencil2d: weighted 5-point Jacobi sweeps on a 2D grid with fixed boundary,
// ping-ponging between two buffers. Stencil weights live in __constant__
// memory uploaded with cudaMemcpyToSymbol.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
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

#define BX 32
#define BY 8
#define STEPS 20

static const char* kName = "stencil2d";

// center, north, south, west, east
__constant__ float coeffs[5];

struct Lcg {
  uint32_t s;
  explicit Lcg(uint32_t seed) : s(seed) {}
  float next() {
    s = s * 1664525u + 1013904223u;
    return (s >> 8) * (1.0f / 16777216.0f);
  }
};

__global__ void jacobi5(const float* __restrict__ in, float* __restrict__ out, int nx, int ny) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < 1 || y < 1 || x >= nx - 1 || y >= ny - 1) return;  // boundary is fixed
  size_t i = (size_t)y * nx + x;
  out[i] = coeffs[0] * in[i] + coeffs[1] * in[i - nx] + coeffs[2] * in[i + nx] +
           coeffs[3] * in[i - 1] + coeffs[4] * in[i + 1];
}

static void cpu_jacobi5(const std::vector<float>& in, std::vector<float>& out, int nx, int ny,
                        const float* c) {
  for (int y = 1; y < ny - 1; ++y)
    for (int x = 1; x < nx - 1; ++x) {
      size_t i = (size_t)y * nx + x;
      out[i] = c[0] * in[i] + c[1] * in[i - nx] + c[2] * in[i + nx] + c[3] * in[i - 1] +
               c[4] * in[i + 1];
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
  const int nx = 4096, ny = 4096 * scale;
  const size_t n = (size_t)nx * ny;
  const float h_coeffs[5] = {0.4f, 0.15f, 0.15f, 0.15f, 0.15f};
  CUDA_CHECK(cudaMemcpyToSymbol(coeffs, h_coeffs, sizeof(h_coeffs)));

  std::vector<float> h_init(n);
  Lcg rng(1618u);
  for (auto& v : h_init) v = rng.next();

  float *d_a, *d_b;
  CUDA_CHECK(cudaMalloc(&d_a, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_b, n * sizeof(float)));
  auto reset = [&]() {  // both buffers share the (fixed) boundary values
    CUDA_CHECK(cudaMemcpy(d_a, h_init.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_init.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  };
  reset();

  dim3 block(BX, BY);
  dim3 grid((nx + BX - 1) / BX, (ny + BY - 1) / BY);
  auto sweeps = [&]() -> float* {
    float* src = d_a;
    float* dst = d_b;
    for (int s = 0; s < STEPS; ++s) {
      jacobi5<<<grid, block>>>(src, dst, nx, ny);
      std::swap(src, dst);
    }
    return src;  // holds the latest result
  };

  for (int w = 0; w < 2; ++w) sweeps();
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> times;
  for (int it = 0; it < 10; ++it) {
    CUDA_CHECK(cudaEventRecord(start));
    sweeps();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    times.push_back(ms);
  }
  CUDA_CHECK(cudaGetLastError());

  // Verification run from the initial state.
  reset();
  float* d_res = sweeps();
  std::vector<float> h_res(n);
  CUDA_CHECK(cudaMemcpy(h_res.data(), d_res, n * sizeof(float), cudaMemcpyDeviceToHost));

  std::vector<float> ca(h_init), cb(h_init);
  for (int s = 0; s < STEPS; ++s) {
    cpu_jacobi5(ca, cb, nx, ny, h_coeffs);
    std::swap(ca, cb);
  }
  size_t bad = 0;
  double maxErr = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double err = std::fabs((double)h_res[i] - ca[i]);
    maxErr = std::max(maxErr, err);
    if (err > 1e-4) ++bad;
  }

  printf("TIME_MS %s %.4f\n", kName, median(times));
  if (bad == 0)
    printf("RESULT %s PASS\n", kName);
  else
    printf("RESULT %s FAIL %zu_mismatches_maxerr_%g\n", kName, bad, maxErr);

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_a));
  CUDA_CHECK(cudaFree(d_b));
  return bad == 0 ? 0 : 1;
}
