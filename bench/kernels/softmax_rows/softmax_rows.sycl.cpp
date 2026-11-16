// softmax_rows: hand-written SYCL 2020 reference port.
// One sub-group (fixed to 32 lanes) per row; max and sum use
// sycl::reduce_over_group on the sub-group, which lowers to shuffles.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static const char* kName = "softmax_rows";
constexpr int SG = 32;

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

static void softmax(sycl::queue& q, const float* in, float* out, int rows, int cols) {
  constexpr size_t wg = 256;  // 8 sub-groups -> 8 rows per work-group
  constexpr size_t rowsPerGroup = wg / SG;
  const size_t groups = ((size_t)rows + rowsPerGroup - 1) / rowsPerGroup;
  q.parallel_for(sycl::nd_range<1>{groups * wg, wg},
                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                   sycl::sub_group sg = it.get_sub_group();
                   const int row = (int)(it.get_group(0) * rowsPerGroup +
                                         sg.get_group_linear_id());
                   const int lane = (int)sg.get_local_linear_id();
                   if (row >= rows) return;  // uniform per sub-group

                   const float* x = in + (size_t)row * cols;
                   float* y = out + (size_t)row * cols;

                   float m = -FLT_MAX;
                   for (int c = lane; c < cols; c += SG) m = sycl::fmax(m, x[c]);
                   m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());

                   float s = 0.0f;
                   for (int c = lane; c < cols; c += SG) s += sycl::exp(x[c] - m);
                   s = sycl::reduce_over_group(sg, s, sycl::plus<float>());

                   const float inv = 1.0f / s;
                   for (int c = lane; c < cols; c += SG) y[c] = sycl::exp(x[c] - m) * inv;
                 });
}

int main(int argc, char** argv) {
  int scale = argc > 1 ? atoi(argv[1]) : 1;
  if (scale < 1) scale = 1;
  const int rows = 16384 * scale, cols = 1024;
  const size_t n = (size_t)rows * cols;

  sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
  printf("# device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

  std::vector<float> h_in(n), h_out(n);
  Lcg rng(8086u);
  for (auto& v : h_in) v = rng.next() * 16.0f - 8.0f;

  float* d_in = sycl::malloc_device<float>(n, q);
  float* d_out = sycl::malloc_device<float>(n, q);
  q.memcpy(d_in, h_in.data(), n * sizeof(float)).wait();

  for (int w = 0; w < 2; ++w) softmax(q, d_in, d_out, rows, cols);
  q.wait();

  std::vector<double> times;
  for (int it = 0; it < 10; ++it) {
    auto t0 = std::chrono::steady_clock::now();
    softmax(q, d_in, d_out, rows, cols);
    q.wait();
    auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  q.memcpy(h_out.data(), d_out, n * sizeof(float)).wait();

  size_t bad = 0;
  double maxErr = 0.0;
  for (int r = 0; r < rows; ++r) {
    const float* x = &h_in[(size_t)r * cols];
    double m = -1e300, s = 0.0;
    for (int c = 0; c < cols; ++c) m = std::max(m, (double)x[c]);
    for (int c = 0; c < cols; ++c) s += std::exp((double)x[c] - m);
    for (int c = 0; c < cols; ++c) {
      double ref = std::exp((double)x[c] - m) / s;
      double err = std::fabs(ref - h_out[(size_t)r * cols + c]);
      maxErr = std::max(maxErr, err);
      if (err > 1e-6 + 1e-4 * ref) ++bad;
    }
  }

  printf("TIME_MS %s %.4f\n", kName, median(times));
  if (bad == 0)
    printf("RESULT %s PASS\n", kName);
  else
    printf("RESULT %s FAIL %zu_mismatches_maxerr_%g\n", kName, bad, maxErr);

  sycl::free(d_in, q);
  sycl::free(d_out, q);
  return bad == 0 ? 0 : 1;
}
