// Thrust containers, iterators and algorithms against host references:
// device_vector / host_vector / device_ptr, transform (unary, binary, lambda),
// sequence, fill, reduce, transform_reduce, inner_product, count_if, find,
// min/max/minmax_element, inclusive/exclusive scan (also in place), copy_if,
// remove_if, unique, unique_by_key, reduce_by_key, gather, scatter, sort,
// sort_by_key (radix and comparator paths, stability), is_sorted, counting /
// transform / permutation / zip / constant / discard iterators, policies,
// complex, and host algorithms on host_vector.
#include <thrust/complex.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/extrema.h>
#include <thrust/find.h>
#include <thrust/functional.h>
#include <thrust/gather.h>
#include <thrust/host_vector.h>
#include <thrust/inner_product.h>
#include <thrust/partition.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/iterator/permutation_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/reduce.h>
#include <thrust/remove.h>
#include <thrust/scan.h>
#include <thrust/scatter.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>
#include <thrust/unique.h>
#include <algorithm>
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

struct square {
  __host__ __device__ float operator()(float x) const { return x * x; }
};
struct scale_by {   // operator() is not const (allowed by Thrust)
  float k;
  __host__ __device__ float operator()(float x) { return k * x; }
};
struct is_odd {
  __host__ __device__ bool operator()(int x) const { return x & 1; }
};
struct by_mod7 {   // comparator on (x % 7): many equal keys, checks stability
  __host__ __device__ bool operator()(int a, int b) const { return a % 7 < b % 7; }
};
struct pt {
  float x, y;
};
struct pt_less_x {
  __host__ __device__ bool operator()(const pt &a, const pt &b) const { return a.x < b.x; }
};

int main() {
  const int n = 10007;
  std::vector<int> hi(n);
  for (int i = 0; i < n; ++i) hi[i] = (i * 7919) % 1000 - 500;

  // containers and copies
  thrust::device_vector<int> d(hi.begin(), hi.end());
  thrust::host_vector<int> h = d;
  for (int i = 0; i < n; i += 997) check("copy", h[i], hi[i]);
  check("size", d.size(), n);
  check("element", (int)d[5], hi[5]);
  d[5] = 1234;
  check("element write", (int)d[5], 1234);
  d[5] = hi[5];

  // sequence / fill / transform
  thrust::device_vector<float> f(n);
  thrust::sequence(f.begin(), f.end(), 1.0f, 0.5f);
  thrust::transform(f.begin(), f.end(), f.begin(), square());
  thrust::host_vector<float> hf = f;
  for (int i = 0; i < n; i += 1009) check("sequence+transform", hf[i], (1 + 0.5 * i) * (1 + 0.5 * i), 1e-5);
  thrust::device_vector<float> g(n, 2.0f);
  thrust::transform(thrust::device, f.begin(), f.end(), g.begin(), g.begin(), thrust::multiplies<float>());
  thrust::transform(g.begin(), g.end(), g.begin(), [] __host__ __device__(float v) { return v + 1.0f; });
  float g0 = g[0], gl = g[n - 1];
  check("binary transform + lambda", g0, 3.0);
  check("binary transform + lambda (last)", gl, 2 * hf[n - 1] + 1, 1e-5);

  // reductions
  long long sref = 0;
  int mn = hi[0], mx = hi[0], imn = 0, imx = 0, odd = 0;
  for (int i = 0; i < n; ++i) {
    sref += hi[i];
    if (hi[i] < mn) { mn = hi[i]; imn = i; }
    if (hi[i] > mx) { mx = hi[i]; imx = i; }
    odd += hi[i] & 1;
  }
  check("reduce", thrust::reduce(d.begin(), d.end()), (double)sref);
  check("reduce max", thrust::reduce(d.begin(), d.end(), -100000, thrust::maximum<int>()), mx);
  check("count_if", thrust::count_if(d.begin(), d.end(), is_odd()), odd);
  check("min_element", thrust::min_element(d.begin(), d.end()) - d.begin(), imn);
  check("max_element", thrust::max_element(thrust::device, d.begin(), d.end()) - d.begin(), imx);
  auto mm = thrust::minmax_element(d.begin(), d.end());
  check("minmax_element", (mm.first - d.begin()) * 100000.0 + (mm.second - d.begin()), imn * 100000.0 + imx);
  check("find", thrust::find(d.begin(), d.end(), hi[4321]) - d.begin(),
        std::find(hi.begin(), hi.end(), hi[4321]) - hi.begin());
  check("find missing", thrust::find(d.begin(), d.end(), 99999) - d.begin(), n);
  double sq = 0;
  for (int i = 0; i < n; ++i) sq += (double)hi[i] * hi[i];
  check("transform_reduce", thrust::transform_reduce(d.begin(), d.end(), [] __host__ __device__(int v) { return (double)v * v; },
                                                     0.0, thrust::plus<double>()), sq);
  check("inner_product", thrust::inner_product(d.begin(), d.end(), d.begin(), 0.0), sq);
  // fancy iterators
  thrust::counting_iterator<int> c0(0);
  check("counting reduce", thrust::reduce(thrust::device, c0, c0 + 1000), 999 * 1000 / 2);
  auto tr = thrust::make_transform_iterator(c0, square());
  check("transform_iterator reduce", thrust::reduce(thrust::device, tr, tr + 100, 0.0f), 328350.0);
  thrust::device_vector<int> idx(4);
  idx[0] = 3; idx[1] = 0; idx[2] = 9; idx[3] = 3;
  auto perm = thrust::make_permutation_iterator(d.begin(), idx.begin());
  check("permutation reduce", thrust::reduce(perm, perm + 4), 2 * hi[3] + hi[0] + hi[9]);
  {
    long long w = 0;
    for (int i = 0; i < 10; ++i) w += 2 * hi[i];
    check("constant inner_product (value)",
          thrust::inner_product(d.begin(), d.begin() + 10, thrust::make_constant_iterator(2), 0), (double)w);
  }

  // scans
  thrust::device_vector<int> s(n);
  thrust::inclusive_scan(d.begin(), d.end(), s.begin());
  thrust::host_vector<int> hs = s;
  long long run = 0;
  for (int i = 0; i < n; ++i) { run += hi[i]; if (i % 503 == 0 || i == n - 1) check("inclusive_scan", hs[i], (double)run); }
  thrust::exclusive_scan(d.begin(), d.end(), s.begin(), 10);
  hs = s;
  run = 10;
  for (int i = 0; i < n; ++i) { if (i % 503 == 0 || i == n - 1) check("exclusive_scan", hs[i], (double)run); run += hi[i]; }
  thrust::device_vector<int> inplace = d;
  thrust::inclusive_scan(inplace.begin(), inplace.end(), inplace.begin(), thrust::maximum<int>());
  thrust::host_vector<int> hip = inplace;
  int rmax = hi[0];
  for (int i = 0; i < n; ++i) { rmax = std::max(rmax, hi[i]); if (i % 211 == 0) check("in-place max scan", hip[i], rmax); }

  // compaction
  thrust::device_vector<int> out(n);
  auto oe = thrust::copy_if(d.begin(), d.end(), out.begin(), is_odd());
  check("copy_if count", oe - out.begin(), odd);
  int first_odd = 0;
  for (int i = 0; i < n; ++i) if (hi[i] & 1) { first_odd = hi[i]; break; }
  check("copy_if first", (int)out[0], first_odd);
  thrust::device_vector<int> r = d;
  auto re = thrust::remove_if(r.begin(), r.end(), is_odd());
  check("remove_if count", re - r.begin(), n - odd);
  thrust::device_vector<int> u(n);
  thrust::transform(d.begin(), d.end(), u.begin(), [] __host__ __device__(int v) { return (v + 500) / 100; });
  thrust::sort(u.begin(), u.end());
  auto ue = thrust::unique(u.begin(), u.end());
  check("unique", ue - u.begin(), 10);
  // reduce_by_key / unique_by_key on sorted keys
  {
    std::vector<int> keys(n), vals(n);
    for (int i = 0; i < n; ++i) { keys[i] = i / 37; vals[i] = i % 5; }
    thrust::device_vector<int> dk(keys.begin(), keys.end()), dv(vals.begin(), vals.end());
    thrust::device_vector<int> ko(n), vo(n);
    auto ends = thrust::reduce_by_key(dk.begin(), dk.end(), dv.begin(), ko.begin(), vo.begin());
    const int segs = (n + 36) / 37;
    check("reduce_by_key segments", ends.first - ko.begin(), segs);
    thrust::host_vector<int> hko = ko, hvo = vo;
    for (int sgi = 0; sgi < segs; sgi += 17) {
      int want = 0;
      for (int i = sgi * 37; i < std::min(n, sgi * 37 + 37); ++i) want += vals[i];
      check("reduce_by_key key", hko[sgi], sgi);
      check("reduce_by_key value", hvo[sgi], want);
    }
    auto ends2 = thrust::reduce_by_key(dk.begin(), dk.end(), dv.begin(), thrust::make_discard_iterator(), vo.begin());
    check("reduce_by_key discard", ends2.second - vo.begin(), segs);
    auto ub = thrust::unique_by_key(dk.begin(), dk.end(), dv.begin());
    check("unique_by_key", ub.first - dk.begin(), segs);
    check("unique_by_key value", (int)dv[1], vals[37]);
  }

  // partition (stable) and partition_copy
  {
    thrust::device_vector<int> pv = d;
    auto mid = thrust::partition(pv.begin(), pv.end(), is_odd());
    check("partition count", mid - pv.begin(), odd);
    check("partition first", (int)pv[0], first_odd);
    check("is_partitioned", thrust::is_partitioned(pv.begin(), pv.end(), is_odd()), 1);
    thrust::device_vector<int> yes(n), no(n);
    auto ends = thrust::partition_copy(d.begin(), d.end(), yes.begin(), no.begin(), is_odd());
    check("partition_copy", (ends.first - yes.begin()) * 100000.0 + (ends.second - no.begin()), odd * 100000.0 + (n - odd));
  }

  // gather / scatter
  {
    thrust::device_vector<int> map(n), gat(n), sca(n);
    thrust::sequence(map.begin(), map.end(), n - 1, -1);   // reversal
    thrust::gather(map.begin(), map.end(), d.begin(), gat.begin());
    thrust::scatter(d.begin(), d.end(), map.begin(), sca.begin());
    check("gather", (int)gat[0], hi[n - 1]);
    check("scatter", (int)sca[n - 1], hi[0]);
  }

  // sort: radix path, comparator path (stable), sort_by_key, greater, raw pointers
  {
    thrust::device_vector<int> a = d;
    thrust::sort(a.begin(), a.end());
    check("sort is_sorted", thrust::is_sorted(a.begin(), a.end()), 1);
    check("sort min", (int)a[0], mn);
    thrust::sort(a.begin(), a.end(), thrust::greater<int>());
    check("sort greater", (int)a[0], mx);
    std::vector<int> b(n), bi(n);
    for (int i = 0; i < n; ++i) { b[i] = (i * 31) % 1000; bi[i] = i; }
    thrust::device_vector<int> db(b.begin(), b.end()), dbi(bi.begin(), bi.end());
    thrust::sort_by_key(db.begin(), db.end(), dbi.begin(), by_mod7());   // merge sort, stable
    std::vector<int> rk(b), ri(bi);
    std::stable_sort(ri.begin(), ri.end(), [&](int x, int y) { return b[x] % 7 < b[y] % 7; });
    thrust::host_vector<int> hbi = dbi;
    int mism = 0;
    for (int i = 0; i < n; ++i) mism += hbi[i] != ri[i];
    check("stable sort_by_key (comparator)", mism, 0);
    thrust::device_vector<float> fk(n);
    thrust::device_vector<int> fv(n);
    thrust::sequence(fv.begin(), fv.end());
    thrust::transform(d.begin(), d.end(), fk.begin(), [] __host__ __device__(int v) { return 0.25f * v; });
    thrust::sort_by_key(fk.begin(), fk.end(), fv.begin());                 // radix, stable
    thrust::host_vector<float> hfk = fk;
    thrust::host_vector<int> hfv = fv;
    int bad_order = 0;
    for (int i = 1; i < n; ++i)
      bad_order += hfk[i - 1] > hfk[i] || (hfk[i - 1] == hfk[i] && hfv[i - 1] > hfv[i]);
    check("radix sort_by_key stable", bad_order, 0);
    int *raw;
    cudaMalloc(&raw, n * sizeof(int));
    cudaMemcpy(raw, hi.data(), n * sizeof(int), cudaMemcpyHostToDevice);
    thrust::device_ptr<int> dp(raw);
    thrust::sort(dp, dp + n);
    int r0;
    cudaMemcpy(&r0, raw, sizeof(int), cudaMemcpyDeviceToHost);
    check("sort device_ptr", r0, mn);
    thrust::sort(thrust::device, raw, raw + n, thrust::greater<int>());
    cudaMemcpy(&r0, raw, sizeof(int), cudaMemcpyDeviceToHost);
    check("sort raw pointer + policy", r0, mx);
    cudaStream_t st;
    cudaStreamCreate(&st);
    check("reduce on stream", thrust::reduce(thrust::cuda::par.on(st), dp, dp + n, 0LL), (double)sref);
    cudaStreamDestroy(st);
    cudaFree(raw);
    // struct keys with a comparator
    std::vector<pt> hp(1000);
    for (int i = 0; i < 1000; ++i) hp[i] = pt{(float)((i * 37) % 1000), (float)i};
    thrust::device_vector<pt> dpts(hp.begin(), hp.end());
    thrust::sort(dpts.begin(), dpts.end(), pt_less_x());
    pt p0 = dpts[0], p999 = dpts[999];
    check("struct sort", p0.x * 10000 + p999.x, 999);
  }

  // zip iterator: sort two arrays together, transform over pairs
  {
    thrust::device_vector<int> za(100), zb(100);
    thrust::sequence(za.begin(), za.end(), 99, -1);
    thrust::sequence(zb.begin(), zb.end());
    auto zf = thrust::make_zip_iterator(thrust::make_tuple(za.begin(), zb.begin()));
    thrust::device_vector<int> zs(100);
    thrust::transform(zf, zf + 100, zs.begin(),
                      [] __host__ __device__(thrust::tuple<int, int> t) { return thrust::get<0>(t) * 1000 + thrust::get<1>(t); });
    check("zip transform", (int)zs[1], 98 * 1000 + 1);
  }

  // a functor with a non-const operator()
  {
    thrust::device_vector<float> nc(8, 2.0f);
    thrust::transform(nc.begin(), nc.end(), nc.begin(), scale_by{1.5f});
    check("non-const functor", (float)nc[7], 3.0);
  }

  // complex and host algorithms on host_vector
  thrust::complex<double> z(3, 4);
  check("complex abs", thrust::abs(z), 5);
  check("complex mul", (z * thrust::conj(z)).real(), 25);
  thrust::host_vector<int> hv(hi.begin(), hi.end());
  check("host reduce", thrust::reduce(hv.begin(), hv.end()), (double)sref);
  check("host count_if", thrust::count_if(hv.begin(), hv.end(), is_odd()), odd);

  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
