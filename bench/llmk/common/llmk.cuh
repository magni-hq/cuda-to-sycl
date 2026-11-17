// Shared helpers for the LLM-kernel drivers (bench/llmk).  Plain CUDA: the
// whole driver, this header included, is translated by cu2sycl as is.
//
// Output protocol (one line per measured case, parsed by bench/llmk/llmk.py):
//   LLMK case=<label> us=<device us per launch> err=<max error> ok=<1|0> stream_us=<stream us>
// and a final "LLMK_DONE fails=<n>" line.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define LLMK_CHECK(x)                                                                   \
  do {                                                                                  \
    cudaError_t e_ = (x);                                                               \
    if (e_ != cudaSuccess) {                                                            \
      std::printf("LLMK_ERROR %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
      std::exit(2);                                                                     \
    }                                                                                   \
  } while (0)

namespace llmk {

static int g_fails = 0;

// deterministic xorshift generator: identical inputs on every build
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
  uint32_t next() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return static_cast<uint32_t>(s >> 11);
  }
  float uniform(float lo = -1.f, float hi = 1.f) {
    return lo + (hi - lo) * (static_cast<float>(next() & 0xFFFFFF) / 16777216.f);
  }
};

inline std::vector<float> rand_vec(size_t n, uint64_t seed, float lo = -1.f, float hi = 1.f) {
  Rng r(seed);
  std::vector<float> v(n);
  for (auto &x : v) x = r.uniform(lo, hi);
  return v;
}

inline std::vector<half> to_half(const std::vector<float> &v) {
  std::vector<half> h(v.size());
  for (size_t i = 0; i < v.size(); ++i) h[i] = __float2half(v[i]);
  return h;
}
inline std::vector<float> from_half(const std::vector<half> &h) {
  std::vector<float> v(h.size());
  for (size_t i = 0; i < h.size(); ++i) v[i] = __half2float(h[i]);
  return v;
}
// values exactly representable in half, so CPU references see the same inputs
inline std::vector<float> round_half(std::vector<float> v) {
  for (auto &x : v) x = __half2float(__float2half(x));
  return v;
}
inline std::vector<__nv_bfloat16> to_bf16(const std::vector<float> &v) {
  std::vector<__nv_bfloat16> h(v.size());
  for (size_t i = 0; i < v.size(); ++i) h[i] = __float2bfloat16(v[i]);
  return h;
}
inline std::vector<float> from_bf16(const std::vector<__nv_bfloat16> &h) {
  std::vector<float> v(h.size());
  for (size_t i = 0; i < h.size(); ++i) v[i] = __bfloat162float(h[i]);
  return v;
}

template <class T>
T *to_device(const std::vector<T> &h) {
  T *d = nullptr;
  LLMK_CHECK(cudaMalloc(reinterpret_cast<void **>(&d), h.size() * sizeof(T) + 16));
  LLMK_CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}
template <class T>
T *dev_alloc(size_t n) {
  T *d = nullptr;
  LLMK_CHECK(cudaMalloc(reinterpret_cast<void **>(&d), n * sizeof(T) + 16));
  LLMK_CHECK(cudaMemset(d, 0, n * sizeof(T) + 16));
  return d;
}
template <class T>
std::vector<T> to_host(const T *d, size_t n) {
  std::vector<T> h(n);
  LLMK_CHECK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
  return h;
}

// max |got - ref| / (atol + rtol * |ref|); <= 1 passes
struct Cmp {
  double worst = 0, max_abs = 0;
  size_t bad_at = 0, n = 0;
  bool nan = false;
};
inline Cmp compare(const std::vector<float> &got, const std::vector<float> &ref, double atol, double rtol) {
  Cmp c;
  c.n = ref.size();
  for (size_t i = 0; i < ref.size() && i < got.size(); ++i) {
    double g = got[i], r = ref[i];
    if (std::isnan(g) != std::isnan(r)) {
      c.nan = true;
      c.worst = 1e30;
      c.bad_at = i;
      continue;
    }
    double d = std::fabs(g - r);
    c.max_abs = std::max(c.max_abs, d);
    double q = d / (atol + rtol * std::fabs(r));
    if (q > c.worst) {
      c.worst = q;
      c.bad_at = i;
    }
  }
  if (got.size() != ref.size()) c.worst = 1e30;
  return c;
}

// A dependent FMA chain on one warp: keeps the GPU busy for a calibrated time
// while the host enqueues the timed launches behind it.
__global__ void llmk_spin_kernel(float *sink, int n) {
  float x = threadIdx.x * 1e-6f;
  for (int i = 0; i < n; ++i) x = x * 1.0000001f + 1e-7f;
  if (x == 12345.678f) sink[0] = x;
}

static double g_stream_us = 0;  // stream time of the last time_us() call

// Time of one launch, in microseconds.  `launch` enqueues one kernel
// invocation (or one logical op) on the default stream.  Two numbers, both the
// median over `samples` batches of launches timed with CUDA events:
//  - device time (returned): the batch is enqueued behind a busy kernel, so the
//    GPU runs the launches back to back no matter how fast the host submits
//    them (what a CUDA-graph replay or a deep queue sees);
//  - stream time (g_stream_us): the batch is enqueued on an idle GPU, so small
//    kernels also pay for the host's per-launch submission cost.
template <class F>
double time_us(F launch, int samples = 25) {
  using clk = std::chrono::steady_clock;
  cudaEvent_t a, b;
  LLMK_CHECK(cudaEventCreate(&a));
  LLMK_CHECK(cudaEventCreate(&b));
  static float *sink = nullptr;
  static double spin_per_iter_us = 0;
  if (!sink) {  // calibrate the spin kernel once
    LLMK_CHECK(cudaMalloc(reinterpret_cast<void **>(&sink), 16));
    llmk_spin_kernel<<<1, 32>>>(sink, 1000);
    LLMK_CHECK(cudaEventRecord(a, 0));
    llmk_spin_kernel<<<1, 32>>>(sink, 200000);
    LLMK_CHECK(cudaEventRecord(b, 0));
    LLMK_CHECK(cudaEventSynchronize(b));
    float ms = 0;
    LLMK_CHECK(cudaEventElapsedTime(&ms, a, b));
    spin_per_iter_us = ms * 1000.0 / 200000;
  }
  for (int i = 0; i < 5; ++i) launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  LLMK_CHECK(cudaEventRecord(a, 0));
  for (int i = 0; i < 5; ++i) launch();
  LLMK_CHECK(cudaEventRecord(b, 0));
  LLMK_CHECK(cudaEventSynchronize(b));
  float ms = 0;
  LLMK_CHECK(cudaEventElapsedTime(&ms, a, b));
  double est = ms * 1000.0 / 5;
  int iters = static_cast<int>(std::min(200.0, std::max(1.0, 2000.0 / std::max(est, 1.0))));
  std::vector<double> t, td;
  double enqueue_us = 0;
  for (int s = 0; s < samples; ++s) {  // stream time
    LLMK_CHECK(cudaEventRecord(a, 0));
    auto h0 = clk::now();
    for (int i = 0; i < iters; ++i) launch();
    enqueue_us = std::max(enqueue_us, std::chrono::duration<double, std::micro>(clk::now() - h0).count());
    LLMK_CHECK(cudaEventRecord(b, 0));
    LLMK_CHECK(cudaEventSynchronize(b));
    LLMK_CHECK(cudaEventElapsedTime(&ms, a, b));
    t.push_back(ms * 1000.0 / iters);
  }
  // device time: the spin covers the host's enqueue time three times over
  const double spin_us = std::max(500.0, 3.0 * enqueue_us);
  const int spin_n = static_cast<int>(std::min(2.0e9, spin_us / std::max(spin_per_iter_us, 1e-6)));
  for (int s = 0; s < samples; ++s) {
    llmk_spin_kernel<<<1, 32>>>(sink, spin_n);
    LLMK_CHECK(cudaEventRecord(a, 0));
    for (int i = 0; i < iters; ++i) launch();
    LLMK_CHECK(cudaEventRecord(b, 0));
    LLMK_CHECK(cudaEventSynchronize(b));
    LLMK_CHECK(cudaEventElapsedTime(&ms, a, b));
    td.push_back(ms * 1000.0 / iters);
  }
  LLMK_CHECK(cudaGetLastError());
  std::sort(t.begin(), t.end());
  std::sort(td.begin(), td.end());
  LLMK_CHECK(cudaEventDestroy(a));
  LLMK_CHECK(cudaEventDestroy(b));
  g_stream_us = t[t.size() / 2];
  return td[td.size() / 2];
}

inline void report(const char *label, double us, const Cmp &c) {
  bool ok = !c.nan && c.worst <= 1.0;
  if (!ok) ++g_fails;
  std::printf("LLMK case=%s us=%.3f err=%.3g ok=%d stream_us=%.3f\n", label, us, c.max_abs, ok ? 1 : 0,
              us > 0 ? g_stream_us : 0.0);
  if (!ok) std::printf("  mismatch at %zu (score %.3g)\n", c.bad_at, c.worst);
  std::fflush(stdout);
  g_stream_us = 0;
}

inline int finish() {
  std::printf("LLMK_DONE fails=%d\n", g_fails);
  return g_fails ? 1 : 0;
}

}  // namespace llmk
