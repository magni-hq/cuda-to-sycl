// atomics_misc: hand-written SYCL 2020 reference port.
// SYCL 2020 atomic_ref provides fetch_max/fetch_min for float directly (no
// CAS loop in user code) and fetch_add for double (aspect::atomic64).
// Per-work-group partials are combined with group algorithms, then a single
// work-item publishes them; the last work-group is detected with an acq_rel
// fetch_sub followed by exchange.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static const char* kName = "atomics_misc";
constexpr int NUM_BUCKETS = 4096;
constexpr size_t WG = 256;

struct Stats {
  float fmax;
  int imin;
  int imax;
  double dsum;
  uint32_t count;
  uint32_t blocksLeft;
  int done;
};

template <typename T, sycl::memory_order O = sycl::memory_order::relaxed>
using dev_atomic = sycl::atomic_ref<T, O, sycl::memory_scope::device,
                                    sycl::access::address_space::global_space>;

struct Lcg {
  uint32_t s;
  explicit Lcg(uint32_t seed) : s(seed) {}
  uint32_t nextu() {
    s = s * 1664525u + 1013904223u;
    return s;
  }
  float next() { return (nextu() >> 8) * (1.0f / 16777216.0f); }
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
  const float thr = 0.5f;

  sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
  auto dev = q.get_device();
  printf("# device: %s\n", dev.get_info<sycl::info::device::name>().c_str());
  if (!dev.has(sycl::aspect::atomic64) || !dev.has(sycl::aspect::fp64)) {
    printf("TIME_MS %s 0\n", kName);
    printf("RESULT %s FAIL device_lacks_atomic64_or_fp64\n", kName);
    return 1;
  }

  std::vector<float> h_f(n);
  std::vector<int> h_i(n);
  Lcg rng(9001u);
  for (size_t i = 0; i < n; ++i) {
    h_f[i] = rng.next() * 2.0f - 1.0f;
    h_i[i] = (int)(rng.nextu() >> 1) - (1 << 30);
  }

  float* d_f = sycl::malloc_device<float>(n, q);
  int* d_i = sycl::malloc_device<int>(n, q);
  int* d_bmin = sycl::malloc_device<int>(NUM_BUCKETS, q);
  int* d_bmax = sycl::malloc_device<int>(NUM_BUCKETS, q);
  float* d_bfmax = sycl::malloc_device<float>(NUM_BUCKETS, q);
  Stats* d_st = sycl::malloc_device<Stats>(1, q);
  q.memcpy(d_f, h_f.data(), n * sizeof(float));
  q.memcpy(d_i, h_i.data(), n * sizeof(int));
  q.wait();

  const uint32_t groups = dev.get_info<sycl::info::device::max_compute_units>() * 8;

  auto run = [&] {
    q.parallel_for(sycl::nd_range<1>{(NUM_BUCKETS + WG - 1) / WG * WG, WG},
                   [=](sycl::nd_item<1> it) {
                     const size_t i = it.get_global_id(0);
                     if (i < NUM_BUCKETS) {
                       d_bmin[i] = INT_MAX;
                       d_bmax[i] = INT_MIN;
                       d_bfmax[i] = -FLT_MAX;
                     }
                     if (i == 0) *d_st = Stats{-FLT_MAX, INT_MAX, INT_MIN, 0.0, 0u, groups, 0};
                   });

    q.parallel_for(sycl::nd_range<1>{(size_t)groups * WG, WG}, [=](sycl::nd_item<1> it) {
      float fmx = -FLT_MAX;
      int imn = INT_MAX, imx = INT_MIN;
      double dsum = 0.0;
      uint32_t cnt = 0;
      const size_t stride = it.get_global_range(0);
      for (size_t i = it.get_global_id(0); i < n; i += stride) {
        const float fv = d_f[i];
        const int v = d_i[i];
        fmx = sycl::fmax(fmx, fv);
        imn = sycl::min(imn, v);
        imx = sycl::max(imx, v);
        dsum += (double)fv;
        cnt += fv > thr ? 1u : 0u;
      }
      auto g = it.get_group();
      fmx = sycl::reduce_over_group(g, fmx, sycl::maximum<float>());
      imn = sycl::reduce_over_group(g, imn, sycl::minimum<int>());
      imx = sycl::reduce_over_group(g, imx, sycl::maximum<int>());
      dsum = sycl::reduce_over_group(g, dsum, sycl::plus<double>());
      cnt = sycl::reduce_over_group(g, cnt, sycl::plus<uint32_t>());
      if (it.get_local_id(0) == 0) {
        dev_atomic<float>(d_st->fmax).fetch_max(fmx);
        dev_atomic<int>(d_st->imin).fetch_min(imn);
        dev_atomic<int>(d_st->imax).fetch_max(imx);
        dev_atomic<double>(d_st->dsum).fetch_add(dsum);
        dev_atomic<uint32_t>(d_st->count).fetch_add(cnt);
        uint32_t prev =
            dev_atomic<uint32_t, sycl::memory_order::acq_rel>(d_st->blocksLeft).fetch_sub(1u);
        if (prev == 1u) dev_atomic<int>(d_st->done).exchange(1);
      }
    });

    q.parallel_for(sycl::nd_range<1>{(size_t)groups * WG, WG}, [=](sycl::nd_item<1> it) {
      const size_t stride = it.get_global_range(0);
      for (size_t i = it.get_global_id(0); i < n; i += stride) {
        const int v = d_i[i];
        const unsigned k = (unsigned)v & (NUM_BUCKETS - 1);
        dev_atomic<int>(d_bmin[k]).fetch_min(v);
        dev_atomic<int>(d_bmax[k]).fetch_max(v);
        dev_atomic<float>(d_bfmax[k]).fetch_max(d_f[i]);
      }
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

  Stats st;
  std::vector<int> bmin(NUM_BUCKETS), bmax(NUM_BUCKETS);
  std::vector<float> bfmax(NUM_BUCKETS);
  q.memcpy(&st, d_st, sizeof(Stats));
  q.memcpy(bmin.data(), d_bmin, NUM_BUCKETS * sizeof(int));
  q.memcpy(bmax.data(), d_bmax, NUM_BUCKETS * sizeof(int));
  q.memcpy(bfmax.data(), d_bfmax, NUM_BUCKETS * sizeof(float));
  q.wait();

  float rfmax = -FLT_MAX;
  int rimin = INT_MAX, rimax = INT_MIN;
  double rdsum = 0.0, rabs = 0.0;
  uint32_t rcount = 0;
  std::vector<int> rbmin(NUM_BUCKETS, INT_MAX), rbmax(NUM_BUCKETS, INT_MIN);
  std::vector<float> rbfmax(NUM_BUCKETS, -FLT_MAX);
  for (size_t i = 0; i < n; ++i) {
    float fv = h_f[i];
    int v = h_i[i];
    rfmax = std::max(rfmax, fv);
    rimin = std::min(rimin, v);
    rimax = std::max(rimax, v);
    rdsum += fv;
    rabs += std::fabs(fv);
    if (fv > thr) ++rcount;
    unsigned k = (unsigned)v & (NUM_BUCKETS - 1);
    rbmin[k] = std::min(rbmin[k], v);
    rbmax[k] = std::max(rbmax[k], v);
    rbfmax[k] = std::max(rbfmax[k], fv);
  }

  char detail[256] = "";
  if (st.fmax != rfmax) snprintf(detail, sizeof(detail), "fmax_%g_vs_%g", st.fmax, rfmax);
  else if (st.imin != rimin || st.imax != rimax) snprintf(detail, sizeof(detail), "int_minmax");
  else if (std::fabs(st.dsum - rdsum) > 1e-9 * rabs) snprintf(detail, sizeof(detail), "dsum_%.10g_vs_%.10g", st.dsum, rdsum);
  else if (st.count != rcount) snprintf(detail, sizeof(detail), "count_%u_vs_%u", st.count, rcount);
  else if (st.blocksLeft != 0 || st.done != 1) snprintf(detail, sizeof(detail), "blocksLeft_%u_done_%d", st.blocksLeft, st.done);
  else
    for (int k = 0; k < NUM_BUCKETS; ++k)
      if (bmin[k] != rbmin[k] || bmax[k] != rbmax[k] || bfmax[k] != rbfmax[k]) {
        snprintf(detail, sizeof(detail), "bucket_%d", k);
        break;
      }
  bool ok = detail[0] == '\0';

  printf("TIME_MS %s %.4f\n", kName, median(times));
  if (ok)
    printf("RESULT %s PASS\n", kName);
  else
    printf("RESULT %s FAIL %s\n", kName, detail);

  sycl::free(d_f, q);
  sycl::free(d_i, q);
  sycl::free(d_bmin, q);
  sycl::free(d_bmax, q);
  sycl::free(d_bfmax, q);
  sycl::free(d_st, q);
  return ok ? 0 : 1;
}
