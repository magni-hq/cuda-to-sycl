// histogram: hand-written SYCL 2020 reference port.
// Privatized 256-bin histogram in local memory updated with work-group-scope
// relaxed atomic_ref, merged into global memory with device-scope atomics.
// Input is consumed as 32-bit words (4 bytes per load).
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static const char* kName = "histogram";
constexpr int NUM_BINS = 256;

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

using local_atomic = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                      sycl::memory_scope::work_group,
                                      sycl::access::address_space::local_space>;
using global_atomic = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                       sycl::memory_scope::device,
                                       sycl::access::address_space::global_space>;

int main(int argc, char** argv) {
  int scale = argc > 1 ? atoi(argv[1]) : 1;
  if (scale < 1) scale = 1;
  const size_t nBytes = (size_t)(1u << 28) * scale;
  const size_t nWords = nBytes / 4;

  sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
  auto dev = q.get_device();
  printf("# device: %s\n", dev.get_info<sycl::info::device::name>().c_str());

  std::vector<unsigned char> h_data(nBytes);
  Lcg rng(2718u);
  for (size_t i = 0; i < nBytes; ++i) {
    uint32_t r = rng.nextu();
    h_data[i] = (unsigned char)(((r >> 24) + ((r >> 16) & 0xFF)) >> 1);
  }
  std::vector<uint32_t> ref(NUM_BINS, 0), h_hist(NUM_BINS, 0);
  for (size_t i = 0; i < nBytes; ++i) ref[h_data[i]]++;

  uint32_t* d_data = sycl::malloc_device<uint32_t>(nWords, q);
  uint32_t* d_hist = sycl::malloc_device<uint32_t>(NUM_BINS, q);
  q.memcpy(d_data, h_data.data(), nBytes).wait();

  constexpr size_t wg = 256;
  const size_t groups = (size_t)dev.get_info<sycl::info::device::max_compute_units>() * 8;

  auto run = [&] {
    q.fill(d_hist, 0u, NUM_BINS);
    q.submit([&](sycl::handler& h) {
      sycl::local_accessor<uint32_t, 1> sHist{sycl::range<1>{NUM_BINS}, h};
      h.parallel_for(sycl::nd_range<1>{groups * wg, wg}, [=](sycl::nd_item<1> it) {
        const size_t lid = it.get_local_id(0);
        for (size_t b = lid; b < NUM_BINS; b += wg) sHist[b] = 0;
        sycl::group_barrier(it.get_group());

        const size_t stride = it.get_global_range(0);
        for (size_t i = it.get_global_id(0); i < nWords; i += stride) {
          uint32_t w = d_data[i];
#pragma unroll
          for (int k = 0; k < 4; ++k)
            local_atomic(sHist[(w >> (8 * k)) & 0xFFu]).fetch_add(1u);
        }
        sycl::group_barrier(it.get_group());

        for (size_t b = lid; b < NUM_BINS; b += wg) {
          uint32_t c = sHist[b];
          if (c) global_atomic(d_hist[b]).fetch_add(c);
        }
      });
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
  q.memcpy(h_hist.data(), d_hist, NUM_BINS * sizeof(uint32_t)).wait();

  int bad = 0, firstBad = -1;
  for (int b = 0; b < NUM_BINS; ++b)
    if (h_hist[b] != ref[b]) {
      if (firstBad < 0) firstBad = b;
      ++bad;
    }

  printf("TIME_MS %s %.4f\n", kName, median(times));
  if (bad == 0)
    printf("RESULT %s PASS\n", kName);
  else
    printf("RESULT %s FAIL %d_bins_wrong_first_bin_%d_got_%u_expected_%u\n", kName, bad,
           firstBad, h_hist[firstBad], ref[firstBad]);

  sycl::free(d_data, q);
  sycl::free(d_hist, q);
  return bad == 0 ? 0 : 1;
}
