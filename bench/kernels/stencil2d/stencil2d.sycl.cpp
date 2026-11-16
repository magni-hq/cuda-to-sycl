// stencil2d: hand-written SYCL 2020 reference port.
// SYCL has no __constant__ symbols; the five weights are captured by value in
// the kernel lambda (kernel arguments), which backends place in constant /
// parameter memory. Ping-pong between two USM device buffers.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

static const char* kName = "stencil2d";
constexpr int BX = 32, BY = 8, STEPS = 20;

struct Coeffs {
  float c[5];  // center, north, south, west, east
};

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

static void cpu_jacobi5(const std::vector<float>& in, std::vector<float>& out, int nx, int ny,
                        const float* c) {
  for (int y = 1; y < ny - 1; ++y)
    for (int x = 1; x < nx - 1; ++x) {
      size_t i = (size_t)y * nx + x;
      out[i] = c[0] * in[i] + c[1] * in[i - nx] + c[2] * in[i + nx] + c[3] * in[i - 1] +
               c[4] * in[i + 1];
    }
}

int main(int argc, char** argv) {
  int scale = argc > 1 ? atoi(argv[1]) : 1;
  if (scale < 1) scale = 1;
  const int nx = 4096, ny = 4096 * scale;
  const size_t n = (size_t)nx * ny;
  const Coeffs cf{{0.4f, 0.15f, 0.15f, 0.15f, 0.15f}};

  sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
  printf("# device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

  std::vector<float> h_init(n);
  Lcg rng(1618u);
  for (auto& v : h_init) v = rng.next();

  float* d_a = sycl::malloc_device<float>(n, q);
  float* d_b = sycl::malloc_device<float>(n, q);
  auto reset = [&] {
    q.memcpy(d_a, h_init.data(), n * sizeof(float));
    q.memcpy(d_b, h_init.data(), n * sizeof(float));
    q.wait();
  };
  reset();

  const sycl::range<2> global{(size_t)(ny + BY - 1) / BY * BY, (size_t)(nx + BX - 1) / BX * BX};
  const sycl::range<2> local{BY, BX};
  auto sweeps = [&]() -> float* {
    float* src = d_a;
    float* dst = d_b;
    for (int s = 0; s < STEPS; ++s) {
      const float* in = src;
      float* out = dst;
      q.parallel_for(sycl::nd_range<2>{global, local}, [=](sycl::nd_item<2> it) {
        const int x = (int)it.get_global_id(1), y = (int)it.get_global_id(0);
        if (x < 1 || y < 1 || x >= nx - 1 || y >= ny - 1) return;
        const size_t i = (size_t)y * nx + x;
        out[i] = cf.c[0] * in[i] + cf.c[1] * in[i - nx] + cf.c[2] * in[i + nx] +
                 cf.c[3] * in[i - 1] + cf.c[4] * in[i + 1];
      });
      std::swap(src, dst);
    }
    return src;
  };

  for (int w = 0; w < 2; ++w) sweeps();
  q.wait();

  std::vector<double> times;
  for (int it = 0; it < 10; ++it) {
    auto t0 = std::chrono::steady_clock::now();
    sweeps();
    q.wait();
    auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }

  reset();
  float* d_res = sweeps();
  std::vector<float> h_res(n);
  q.memcpy(h_res.data(), d_res, n * sizeof(float)).wait();

  std::vector<float> ca(h_init), cb(h_init);
  for (int s = 0; s < STEPS; ++s) {
    cpu_jacobi5(ca, cb, nx, ny, cf.c);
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

  sycl::free(d_a, q);
  sycl::free(d_b, q);
  return bad == 0 ? 0 : 1;
}
