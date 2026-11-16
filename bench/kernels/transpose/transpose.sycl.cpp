// transpose: hand-written SYCL 2020 reference port.
// 32x33 padded local tile, work-groups of {8 rows, 32 cols}; each work-item
// moves TILE/BLOCK_ROWS elements, reads and writes both coalesced.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static const char* kName = "transpose";
constexpr int TILE = 32;
constexpr int BLOCK_ROWS = 8;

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

static void transpose(sycl::queue& q, float* odata, const float* idata, int width,
                      int height) {
  const size_t gx = (size_t)(width + TILE - 1) / TILE;   // tiles along x
  const size_t gy = (size_t)(height + TILE - 1) / TILE;  // tiles along y
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 2> tile{sycl::range<2>{TILE, TILE + 1}, h};
    h.parallel_for(
        sycl::nd_range<2>{{gy * BLOCK_ROWS, gx * TILE}, {BLOCK_ROWS, TILE}},
        [=](sycl::nd_item<2> it) {
          const int tx = (int)it.get_local_id(1), ty = (int)it.get_local_id(0);
          const int bx = (int)it.get_group(1), by = (int)it.get_group(0);
          int x = bx * TILE + tx;
          int y = by * TILE + ty;
#pragma unroll
          for (int j = 0; j < TILE; j += BLOCK_ROWS)
            if (x < width && y + j < height)
              tile[ty + j][tx] = idata[(size_t)(y + j) * width + x];

          sycl::group_barrier(it.get_group());

          x = by * TILE + tx;
          y = bx * TILE + ty;
#pragma unroll
          for (int j = 0; j < TILE; j += BLOCK_ROWS)
            if (x < height && y + j < width)
              odata[(size_t)(y + j) * height + x] = tile[tx][ty + j];
        });
  });
}

int main(int argc, char** argv) {
  int scale = argc > 1 ? atoi(argv[1]) : 1;
  if (scale < 1) scale = 1;
  const int width = 8192;
  const int height = 8192 * scale;
  const size_t n = (size_t)width * height;

  sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
  printf("# device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

  std::vector<float> h_in(n), h_out(n);
  Lcg rng(31337u);
  for (auto& v : h_in) v = rng.next();

  float* d_in = sycl::malloc_device<float>(n, q);
  float* d_out = sycl::malloc_device<float>(n, q);
  q.memcpy(d_in, h_in.data(), n * sizeof(float)).wait();

  for (int w = 0; w < 2; ++w) transpose(q, d_out, d_in, width, height);
  q.wait();

  std::vector<double> times;
  for (int it = 0; it < 10; ++it) {
    auto t0 = std::chrono::steady_clock::now();
    transpose(q, d_out, d_in, width, height);
    q.wait();
    auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  q.memcpy(h_out.data(), d_out, n * sizeof(float)).wait();

  size_t bad = 0;
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x)
      if (h_out[(size_t)x * height + y] != h_in[(size_t)y * width + x]) ++bad;

  printf("TIME_MS %s %.4f\n", kName, median(times));
  if (bad == 0)
    printf("RESULT %s PASS\n", kName);
  else
    printf("RESULT %s FAIL %zu_mismatches\n", kName, bad);

  sycl::free(d_in, q);
  sycl::free(d_out, q);
  return bad == 0 ? 0 : 1;
}
