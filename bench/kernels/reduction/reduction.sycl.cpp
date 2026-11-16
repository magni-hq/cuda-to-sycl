// reduction: hand-written SYCL 2020 reference port.
// Two passes, each work-item accumulates a grid-stride slice in registers and
// the work-group combines with sycl::reduce_over_group (sub-group shuffles +
// minimal local memory under the hood).
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static const char* kName = "reduction";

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

template <size_t WG>
static void reduce_pass(sycl::queue& q, const float* in, float* out, size_t n,
                        size_t groups) {
  q.parallel_for(sycl::nd_range<1>{groups * WG, WG}, [=](sycl::nd_item<1> it) {
    const size_t stride = it.get_global_range(0);
    float sum = 0.0f;
    for (size_t i = it.get_global_id(0); i < n; i += stride) sum += in[i];
    float total = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
    if (it.get_local_id(0) == 0) out[it.get_group(0)] = total;
  });
}

int main(int argc, char** argv) {
  int scale = argc > 1 ? atoi(argv[1]) : 1;
  if (scale < 1) scale = 1;
  const size_t n = (size_t)(1u << 26) * scale;
  constexpr size_t kGroups = 1024;
  constexpr size_t kWG = 256;

  sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
  printf("# device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

  std::vector<float> h_in(n);
  Lcg rng(4242u);
  double ref = 0.0;
  for (size_t i = 0; i < n; ++i) {
    h_in[i] = rng.next();
    ref += h_in[i];
  }

  float* d_in = sycl::malloc_device<float>(n, q);
  float* d_partial = sycl::malloc_device<float>(kGroups, q);
  float* d_out = sycl::malloc_device<float>(1, q);
  q.memcpy(d_in, h_in.data(), n * sizeof(float)).wait();

  auto run = [&] {
    reduce_pass<kWG>(q, d_in, d_partial, n, kGroups);
    reduce_pass<kWG>(q, d_partial, d_out, kGroups, 1);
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

  float result = 0.f;
  q.memcpy(&result, d_out, sizeof(float)).wait();
  double relErr = std::fabs(result - ref) / std::fabs(ref);
  bool ok = relErr < 5e-5;

  printf("TIME_MS %s %.4f\n", kName, median(times));
  if (ok)
    printf("RESULT %s PASS\n", kName);
  else
    printf("RESULT %s FAIL got_%.6e_expected_%.6e_relerr_%.3e\n", kName, result, ref, relErr);

  sycl::free(d_in, q);
  sycl::free(d_partial, q);
  sycl::free(d_out, q);
  return ok ? 0 : 1;
}
