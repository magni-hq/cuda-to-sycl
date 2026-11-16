// vector_add: hand-written SYCL 2020 reference port.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static const char* kName = "vector_add";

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

int main(int argc, char** argv) {
  int scale = argc > 1 ? atoi(argv[1]) : 1;
  if (scale < 1) scale = 1;
  const size_t n = (size_t)(1u << 25) * scale;

  sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
  printf("# device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

  std::vector<float> h_a(n), h_b(n), h_c(n);
  Lcg rng(12345u);
  for (size_t i = 0; i < n; ++i) {
    h_a[i] = rng.next() * 2.0f - 1.0f;
    h_b[i] = rng.next() * 2.0f - 1.0f;
  }

  float* a = sycl::malloc_device<float>(n, q);
  float* b = sycl::malloc_device<float>(n, q);
  float* c = sycl::malloc_device<float>(n, q);
  q.memcpy(a, h_a.data(), n * sizeof(float));
  q.memcpy(b, h_b.data(), n * sizeof(float));
  q.fill(c, 0.0f, n);
  q.wait();

  constexpr size_t wg = 256;
  const size_t global = (n + wg - 1) / wg * wg;
  auto run = [&] {
    q.parallel_for(sycl::nd_range<1>{global, wg}, [=](sycl::nd_item<1> it) {
      size_t i = it.get_global_id(0);
      if (i < n) c[i] = a[i] + b[i];
    });
  };

  for (int w = 0; w < 2; ++w) run();
  q.wait();

  std::vector<double> times;
  for (int it = 0; it < 10; ++it) {
    auto t0 = std::chrono::steady_clock::now();
    run();
    q.wait();
    auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }

  q.memcpy(h_c.data(), c, n * sizeof(float)).wait();

  size_t bad = 0, firstBad = 0;
  for (size_t i = 0; i < n; ++i) {
    if (h_c[i] != h_a[i] + h_b[i]) {
      if (bad == 0) firstBad = i;
      ++bad;
    }
  }

  printf("TIME_MS %s %.4f\n", kName, median(times));
  if (bad == 0)
    printf("RESULT %s PASS\n", kName);
  else
    printf("RESULT %s FAIL %zu_mismatches_first_at_%zu\n", kName, bad, firstBad);

  sycl::free(a, q);
  sycl::free(b, q);
  sycl::free(c, q);
  return bad == 0 ? 0 : 1;
}
