// matmul_tiled: hand-written SYCL 2020 reference port.
// Same 16x16 shared-memory tiling as the CUDA version, expressed with a 2D
// nd_range (dimension 1 = fastest-varying = column) and local_accessor tiles.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static const char* kName = "matmul_tiled";
constexpr int TILE = 16;

struct Lcg {
  uint32_t s;
  explicit Lcg(uint32_t seed) : s(seed) {}
  float next() {
    s = s * 1664525u + 1013904223u;
    return (s >> 8) * (1.0f / 16777216.0f);
  }
};

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static void matmul(sycl::queue& q, const float* A, const float* B, float* C,
                   int M, int N, int K) {
  const size_t gRows = (size_t)(M + TILE - 1) / TILE * TILE;
  const size_t gCols = (size_t)(N + TILE - 1) / TILE * TILE;
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 2> As{sycl::range<2>{TILE, TILE}, h};
    sycl::local_accessor<float, 2> Bs{sycl::range<2>{TILE, TILE}, h};
    h.parallel_for(
        sycl::nd_range<2>{{gRows, gCols}, {TILE, TILE}}, [=](sycl::nd_item<2> it) {
          const int ty = (int)it.get_local_id(0), tx = (int)it.get_local_id(1);
          const int row = (int)it.get_global_id(0), col = (int)it.get_global_id(1);
          float acc = 0.0f;
          for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
            const int aCol = t * TILE + tx, bRow = t * TILE + ty;
            As[ty][tx] = (row < M && aCol < K) ? A[(size_t)row * K + aCol] : 0.0f;
            Bs[ty][tx] = (bRow < K && col < N) ? B[(size_t)bRow * N + col] : 0.0f;
            sycl::group_barrier(it.get_group());
#pragma unroll
            for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];
            sycl::group_barrier(it.get_group());
          }
          if (row < M && col < N) C[(size_t)row * N + col] = acc;
        });
  });
}

int main(int argc, char** argv) {
  int scale = argc > 1 ? atoi(argv[1]) : 1;
  if (scale < 1) scale = 1;
  const int M = 2048 * scale, N = 2048, K = 2048;

  sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
  printf("# device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

  std::vector<float> h_A((size_t)M * K), h_B((size_t)K * N), h_C((size_t)M * N);
  Lcg rng(99u);
  for (auto& v : h_A) v = rng.next() * 2.0f - 1.0f;
  for (auto& v : h_B) v = rng.next() * 2.0f - 1.0f;

  float* d_A = sycl::malloc_device<float>(h_A.size(), q);
  float* d_B = sycl::malloc_device<float>(h_B.size(), q);
  float* d_C = sycl::malloc_device<float>(h_C.size(), q);
  q.memcpy(d_A, h_A.data(), h_A.size() * sizeof(float));
  q.memcpy(d_B, h_B.data(), h_B.size() * sizeof(float));
  q.wait();

  for (int w = 0; w < 2; ++w) matmul(q, d_A, d_B, d_C, M, N, K);
  q.wait();

  std::vector<double> times;
  for (int it = 0; it < 10; ++it) {
    auto t0 = std::chrono::steady_clock::now();
    matmul(q, d_A, d_B, d_C, M, N, K);
    q.wait();
    auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  q.memcpy(h_C.data(), d_C, h_C.size() * sizeof(float)).wait();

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

  sycl::free(d_A, q);
  sycl::free(d_B, q);
  sycl::free(d_C, q);
  return bad == 0 ? 0 : 1;
}
