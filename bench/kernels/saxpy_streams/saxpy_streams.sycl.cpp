// saxpy_streams: hand-written SYCL 2020 reference port.
// One in-order queue per "stream" sharing a context; pinned host memory via
// sycl::malloc_host; chunks round-robin across queues so copies and kernels
// of different chunks can overlap.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static const char* kName = "saxpy_streams";
constexpr int kNumQueues = 4;
constexpr int kChunksPerQueue = 4;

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
  const size_t n = (size_t)(1u << 24) * scale;
  const float alpha = 2.5f;

  sycl::device dev{sycl::default_selector_v};
  sycl::context ctx{dev};
  std::vector<sycl::queue> qs;
  for (int s = 0; s < kNumQueues; ++s)
    qs.emplace_back(ctx, dev, sycl::property::queue::in_order{});
  sycl::queue& q0 = qs[0];
  printf("# device: %s\n", dev.get_info<sycl::info::device::name>().c_str());

  float* h_x = sycl::malloc_host<float>(n, q0);
  float* h_y = sycl::malloc_host<float>(n, q0);
  float* h_out = sycl::malloc_host<float>(n, q0);
  Lcg rng(777u);
  for (size_t i = 0; i < n; ++i) {
    h_x[i] = rng.next() * 2.0f - 1.0f;
    h_y[i] = rng.next() * 2.0f - 1.0f;
    h_out[i] = 0.0f;
  }
  float* d_x = sycl::malloc_device<float>(n, q0);
  float* d_y = sycl::malloc_device<float>(n, q0);
  float* d_out = sycl::malloc_device<float>(n, q0);

  const int numChunks = kNumQueues * kChunksPerQueue;
  const size_t chunk = (n + numChunks - 1) / numChunks;
  constexpr size_t wg = 256;

  auto pipeline = [&] {
    for (int c = 0; c < numChunks; ++c) {
      size_t off = (size_t)c * chunk;
      if (off >= n) break;
      size_t len = std::min(chunk, n - off);
      sycl::queue& q = qs[c % kNumQueues];
      const float* x = d_x + off;
      const float* y = d_y + off;
      float* out = d_out + off;
      q.memcpy(d_x + off, h_x + off, len * sizeof(float));
      q.memcpy(d_y + off, h_y + off, len * sizeof(float));
      q.parallel_for(sycl::nd_range<1>{(len + wg - 1) / wg * wg, wg},
                     [=](sycl::nd_item<1> it) {
                       size_t i = it.get_global_id(0);
                       if (i < len) out[i] = alpha * x[i] + y[i];
                     });
      q.memcpy(h_out + off, d_out + off, len * sizeof(float));
    }
    for (auto& q : qs) q.wait();
  };

  for (int w = 0; w < 2; ++w) pipeline();

  std::vector<double> times;
  for (int it = 0; it < 10; ++it) {
    auto t0 = std::chrono::steady_clock::now();
    pipeline();
    auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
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

  sycl::free(d_x, q0);
  sycl::free(d_y, q0);
  sycl::free(d_out, q0);
  sycl::free(h_x, q0);
  sycl::free(h_y, q0);
  sycl::free(h_out, q0);
  return bad == 0 ? 0 : 1;
}
