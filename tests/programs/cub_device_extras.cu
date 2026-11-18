// CUB device-wide algorithms with custom operators and fancy iterators:
// DeviceSegmentedReduce (Sum, Min, Max, Reduce with a functor, empty segments),
// DeviceScan Inclusive/ExclusiveScan and DeviceReduce::Reduce with a functor,
// TransformInputIterator + CountingInputIterator through DeviceReduce::Sum and
// DeviceSelect::Flagged.
#include <cub/cub.cuh>
#include <cmath>
#include <cstdio>
#include <vector>

static int bad = 0;
static void check(const char *what, double got, double want, double tol = 1e-6) {
  if (!(std::fabs(got - want) <= tol * (1 + std::fabs(want)))) {
    if (bad < 20) printf("%s: %g vs %g\n", what, got, want);
    bad++;
  }
}

struct AbsMax {   // custom, not one of cub::Sum / Max / Min
  __host__ __device__ float operator()(float a, float b) const { return fabsf(a) < fabsf(b) ? b : a; }
};
struct Plus2 {
  __host__ __device__ int operator()(int a, int b) const { return a + b; }
};
struct NonZero {
  __host__ __device__ bool operator()(float x) const { return x != 0.0f; }
};

template <class F>
static void run(F f) {
  void *t = nullptr;
  size_t b = 0;
  f(t, b);
  cudaMalloc(&t, b);
  f(t, b);
  cudaFree(t);
}

int main() {
  const int n = 5000;
  std::vector<float> h(n);
  for (int i = 0; i < n; ++i) h[i] = (i % 17 == 0) ? 0.0f : (float)((i * 37) % 101) - 50.0f;
  std::vector<int> off = {0, 10, 10, 777, 1500, 4999, 5000};   // segment 1 and the last are short / empty
  const int ns = (int)off.size() - 1;
  float *d, *dout;
  int *doff;
  cudaMalloc(&d, n * sizeof(float));
  cudaMalloc(&dout, n * sizeof(float));
  cudaMalloc(&doff, off.size() * sizeof(int));
  cudaMemcpy(d, h.data(), n * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(doff, off.data(), off.size() * sizeof(int), cudaMemcpyHostToDevice);
  std::vector<float> r(ns);

  run([&](void *t, size_t &b) { cub::DeviceSegmentedReduce::Sum(t, b, d, dout, ns, doff, doff + 1); });
  cudaMemcpy(r.data(), dout, ns * sizeof(float), cudaMemcpyDeviceToHost);
  for (int s = 0; s < ns; ++s) {
    double w = 0;
    for (int i = off[s]; i < off[s + 1]; ++i) w += h[i];
    check("segmented sum", r[s], w);
  }
  run([&](void *t, size_t &b) { cub::DeviceSegmentedReduce::Min(t, b, d, dout, ns, doff, doff + 1); });
  cudaMemcpy(r.data(), dout, ns * sizeof(float), cudaMemcpyDeviceToHost);
  for (int s = 0; s < ns; ++s) {
    float w = 3.4e38f;
    for (int i = off[s]; i < off[s + 1]; ++i) w = std::min(w, h[i]);
    if (off[s] < off[s + 1]) check("segmented min", r[s], w);
  }
  run([&](void *t, size_t &b) { cub::DeviceSegmentedReduce::Max(t, b, d, dout, ns, doff, doff + 1); });
  cudaMemcpy(r.data(), dout, ns * sizeof(float), cudaMemcpyDeviceToHost);
  for (int s = 0; s < ns; ++s) {
    float w = -3.4e38f;
    for (int i = off[s]; i < off[s + 1]; ++i) w = std::max(w, h[i]);
    if (off[s] < off[s + 1]) check("segmented max", r[s], w);
  }
  run([&](void *t, size_t &b) { cub::DeviceSegmentedReduce::Reduce(t, b, d, dout, ns, doff, doff + 1, AbsMax(), 0.0f); });
  cudaMemcpy(r.data(), dout, ns * sizeof(float), cudaMemcpyDeviceToHost);
  for (int s = 0; s < ns; ++s) {
    float w = 0.0f;
    for (int i = off[s]; i < off[s + 1]; ++i) w = std::fabs(w) < std::fabs(h[i]) ? h[i] : w;
    check("segmented reduce functor |max|", std::fabs(r[s]), std::fabs(w));
  }

  // scans with a functor (integers: exact)
  std::vector<int> hi(n);
  for (int i = 0; i < n; ++i) hi[i] = (i * 7) % 13 - 6;
  int *di, *dio;
  cudaMalloc(&di, n * sizeof(int));
  cudaMalloc(&dio, n * sizeof(int));
  cudaMemcpy(di, hi.data(), n * sizeof(int), cudaMemcpyHostToDevice);
  std::vector<int> ri(n);
  run([&](void *t, size_t &b) { cub::DeviceScan::ExclusiveScan(t, b, di, dio, Plus2(), 100, n); });
  cudaMemcpy(ri.data(), dio, n * sizeof(int), cudaMemcpyDeviceToHost);
  long long acc = 100;
  int mism = 0;
  for (int i = 0; i < n; ++i) { mism += ri[i] != acc; acc += hi[i]; }
  check("exclusive scan functor", mism, 0);
  run([&](void *t, size_t &b) { cub::DeviceScan::InclusiveScan(t, b, di, dio, Plus2(), n); });
  cudaMemcpy(ri.data(), dio, n * sizeof(int), cudaMemcpyDeviceToHost);
  acc = 0;
  mism = 0;
  for (int i = 0; i < n; ++i) { acc += hi[i]; mism += ri[i] != acc; }
  check("inclusive scan functor", mism, 0);
  int *dred, red;
  cudaMalloc(&dred, sizeof(int));
  run([&](void *t, size_t &b) { cub::DeviceReduce::Reduce(t, b, di, dred, n, Plus2(), 7); });
  cudaMemcpy(&red, dred, sizeof(int), cudaMemcpyDeviceToHost);
  check("reduce functor", red, acc + 7);

  // TransformInputIterator: count and select the non-zeros
  cub::TransformInputIterator<bool, NonZero, float *> nz(d, NonZero());
  int *dcount, count;
  cudaMalloc(&dcount, sizeof(int));
  run([&](void *t, size_t &b) { cub::DeviceReduce::Sum(t, b, nz, dcount, n); });
  cudaMemcpy(&count, dcount, sizeof(int), cudaMemcpyDeviceToHost);
  int want = 0;
  for (int i = 0; i < n; ++i) want += h[i] != 0.0f;
  check("transform iterator count", count, want);
  cub::CountingInputIterator<int> ci(0);
  int *dsel;
  cudaMalloc(&dsel, n * sizeof(int));
  run([&](void *t, size_t &b) { cub::DeviceSelect::Flagged(t, b, ci, nz, dsel, dcount, n); });
  cudaMemcpy(&count, dcount, sizeof(int), cudaMemcpyDeviceToHost);
  std::vector<int> sel(count);
  cudaMemcpy(sel.data(), dsel, count * sizeof(int), cudaMemcpyDeviceToHost);
  check("flagged count", count, want);
  int k = 0;
  mism = 0;
  for (int i = 0; i < n; ++i) if (h[i] != 0.0f) mism += k < count && sel[k++] != i;
  check("flagged indices", mism, 0);

  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
