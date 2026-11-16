// scan: hand-written SYCL 2020 reference port.
// Same three-phase structure (tile scan -> recursive scan of tile totals ->
// add offsets). The work-group scan of per-item partial sums uses
// sycl::exclusive_scan_over_group; tiles are staged in a local_accessor for
// coalesced global loads/stores.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static const char* kName = "scan";
constexpr size_t BLOCK = 256;
constexpr size_t ITEMS = 4;
constexpr size_t TILE_ELEMS = BLOCK * ITEMS;

struct Lcg {
  uint32_t s;
  explicit Lcg(uint32_t seed) : s(seed) {}
  uint32_t nextu() {
    s = s * 1664525u + 1013904223u;
    return s;
  }
};

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static void scan_tiles(sycl::queue& q, const uint32_t* in, uint32_t* out, uint32_t* blockSums,
                       size_t n, size_t numBlocks) {
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<uint32_t, 1> tile{sycl::range<1>{TILE_ELEMS}, h};
    h.parallel_for(sycl::nd_range<1>{numBlocks * BLOCK, BLOCK}, [=](sycl::nd_item<1> it) {
      const size_t lid = it.get_local_id(0);
      const size_t base = it.get_group(0) * TILE_ELEMS;
      auto g = it.get_group();

#pragma unroll
      for (size_t k = 0; k < ITEMS; ++k) {
        const size_t gi = base + k * BLOCK + lid;
        tile[k * BLOCK + lid] = (gi < n) ? in[gi] : 0u;
      }
      sycl::group_barrier(g);

      uint32_t local[ITEMS];
      uint32_t sum = 0;
#pragma unroll
      for (size_t k = 0; k < ITEMS; ++k) {
        local[k] = tile[lid * ITEMS + k];
        sum += local[k];
      }

      uint32_t prefix = sycl::exclusive_scan_over_group(g, sum, sycl::plus<uint32_t>());
      const uint32_t total = sycl::group_broadcast(g, prefix + sum, BLOCK - 1);

#pragma unroll
      for (size_t k = 0; k < ITEMS; ++k) {
        tile[lid * ITEMS + k] = prefix;
        prefix += local[k];
      }
      sycl::group_barrier(g);

#pragma unroll
      for (size_t k = 0; k < ITEMS; ++k) {
        const size_t gi = base + k * BLOCK + lid;
        if (gi < n) out[gi] = tile[k * BLOCK + lid];
      }
      if (blockSums != nullptr && lid == 0) blockSums[it.get_group(0)] = total;
    });
  });
}

static void add_offsets(sycl::queue& q, uint32_t* data, const uint32_t* offsets, size_t n,
                        size_t numBlocks) {
  q.parallel_for(sycl::nd_range<1>{numBlocks * BLOCK, BLOCK}, [=](sycl::nd_item<1> it) {
    const size_t base = it.get_group(0) * TILE_ELEMS;
    const uint32_t off = offsets[it.get_group(0)];
    const size_t lid = it.get_local_id(0);
#pragma unroll
    for (size_t k = 0; k < ITEMS; ++k) {
      const size_t gi = base + k * BLOCK + lid;
      if (gi < n) data[gi] += off;
    }
  });
}

static void scan_device(sycl::queue& q, const uint32_t* in, uint32_t* out, size_t n,
                        const std::vector<uint32_t*>& bufs, int level) {
  const size_t numBlocks = (n + TILE_ELEMS - 1) / TILE_ELEMS;
  if (numBlocks == 1) {
    scan_tiles(q, in, out, nullptr, n, 1);
    return;
  }
  uint32_t* sums = bufs[2 * level];
  uint32_t* sumsScanned = bufs[2 * level + 1];
  scan_tiles(q, in, out, sums, n, numBlocks);
  scan_device(q, sums, sumsScanned, numBlocks, bufs, level + 1);
  add_offsets(q, out, sumsScanned, n, numBlocks);
}

int main(int argc, char** argv) {
  int scale = argc > 1 ? atoi(argv[1]) : 1;
  if (scale < 1) scale = 1;
  const size_t n = (size_t)(1u << 26) * scale;

  sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
  printf("# device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

  std::vector<uint32_t> h_in(n), h_out(n);
  Lcg rng(55u);
  for (auto& v : h_in) v = (rng.nextu() >> 16) & 15u;

  uint32_t* d_in = sycl::malloc_device<uint32_t>(n, q);
  uint32_t* d_out = sycl::malloc_device<uint32_t>(n, q);
  q.memcpy(d_in, h_in.data(), n * sizeof(uint32_t)).wait();

  std::vector<uint32_t*> bufs;
  for (size_t m = n; m > TILE_ELEMS;) {
    m = (m + TILE_ELEMS - 1) / TILE_ELEMS;
    bufs.push_back(sycl::malloc_device<uint32_t>(m, q));
    bufs.push_back(sycl::malloc_device<uint32_t>(m, q));
  }

  for (int w = 0; w < 2; ++w) scan_device(q, d_in, d_out, n, bufs, 0);
  q.wait();

  std::vector<double> times;
  for (int it = 0; it < 10; ++it) {
    auto t0 = std::chrono::steady_clock::now();
    scan_device(q, d_in, d_out, n, bufs, 0);
    q.wait();
    auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  q.memcpy(h_out.data(), d_out, n * sizeof(uint32_t)).wait();

  size_t bad = 0, firstBad = 0;
  uint32_t running = 0;
  for (size_t i = 0; i < n; ++i) {
    if (h_out[i] != running) {
      if (bad == 0) firstBad = i;
      ++bad;
    }
    running += h_in[i];
  }

  printf("TIME_MS %s %.4f\n", kName, median(times));
  if (bad == 0)
    printf("RESULT %s PASS\n", kName);
  else
    printf("RESULT %s FAIL %zu_mismatches_first_at_%zu\n", kName, bad, firstBad);

  for (auto p : bufs) sycl::free(p, q);
  sycl::free(d_in, q);
  sycl::free(d_out, q);
  return bad == 0 ? 0 : 1;
}
