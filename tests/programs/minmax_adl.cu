// Unqualified min / max on class types resolve (by argument-dependent lookup)
// to the program's own overloads, here element-wise vector ones defined
// through a macro, in a namespace and at global scope; on scalars they keep
// CUDA's mixed-type and fminf / fmaxf semantics.
#include <cmath>
#include <cstdio>

namespace geo {
struct v3 {
  int x, y, z;
  __host__ __device__ v3(int a, int b, int c) : x(a), y(b), z(c) {}
  __host__ __device__ long long prod() const { return (long long)x * y * z; }
};
// a lexicographic operator<, so that a scalar compare-and-select would pick
// one whole vector instead of the element-wise result
__host__ __device__ inline bool operator<(const v3 &a, const v3 &b) {
  return a.x != b.x ? a.x < b.x : a.y != b.y ? a.y < b.y : a.z < b.z;
}
#define GEO_BINARY(op, f)                                         \
  __host__ __device__ inline v3 op(const v3 &a, const v3 &b) {    \
    return v3(f(a.x, b.x), f(a.y, b.y), f(a.z, b.z));             \
  }
__host__ __device__ inline int lo(int a, int b) { return a < b ? a : b; }
__host__ __device__ inline int hi(int a, int b) { return a < b ? b : a; }
GEO_BINARY(min, lo)
GEO_BINARY(max, hi)
}  // namespace geo

struct g2 {
  float a, b;
};
__host__ __device__ inline bool operator<(const g2 &p, const g2 &q) { return p.a < q.a; }
#define G2_BINARY(op, f) \
  __host__ __device__ inline g2 op(const g2 &p, const g2 &q) { return g2{f(p.a, q.a), f(p.b, q.b)}; }
G2_BINARY(min, fminf)
G2_BINARY(max, fmaxf)

__global__ void k(int *out, float *fo) {
  const geo::v3 a(4096, 16, 16), b(4096, 1024, 1024), c(10, 2000, 5);
  const geo::v3 m = min(a, b), n = max(a, c), r = min(b, c);
  out[0] = m.x; out[1] = m.y; out[2] = m.z;
  out[3] = n.x; out[4] = n.y; out[5] = n.z;
  out[6] = r.x; out[7] = r.y; out[8] = r.z;
  out[9] = min(-3, 5u) == 5u;          // usual arithmetic conversions: unsigned
  out[10] = max(7, 2);
  const g2 p{1.f, 9.f}, q{5.f, 2.f};
  const g2 s = min(p, q), t = max(p, q);
  fo[0] = s.a; fo[1] = s.b; fo[2] = t.a; fo[3] = t.b;
  fo[4] = min(NAN, 2.f);                // fminf: the non-NaN operand
  fo[5] = max(1.5f, 2);
}

int main() {
  int *d, h[11];
  float *df, hf[6];
  cudaMalloc(&d, sizeof h);
  cudaMalloc(&df, sizeof hf);
  k<<<1, 1>>>(d, df);
  cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
  cudaMemcpy(hf, df, sizeof hf, cudaMemcpyDeviceToHost);
  const int want[11] = {4096, 16, 16, 4096, 2000, 16, 10, 1024, 5, 1, 7};
  const float wantf[6] = {1.f, 2.f, 5.f, 9.f, 2.f, 2.f};
  int bad = 0;
  for (int i = 0; i < 11; ++i)
    if (h[i] != want[i]) { printf("int %d: %d, want %d\n", i, h[i], want[i]); ++bad; }
  for (int i = 0; i < 6; ++i)
    if (hf[i] != wantf[i]) { printf("float %d: %g, want %g\n", i, hf[i], wantf[i]); ++bad; }
  // host side too (the ssim pattern: block sizes from an element-wise min)
  const geo::v3 dims(4096, 1024, 1024);
  const geo::v3 batch = min(geo::v3(4096, 16, 16), dims);
  if (batch.prod() != 4096LL * 16 * 16) { printf("host min: %lld\n", batch.prod()); ++bad; }
  const g2 hm = max(g2{3.f, 1.f}, g2{2.f, 4.f});
  if (hm.a != 3.f || hm.b != 4.f) { printf("host max: %g %g\n", hm.a, hm.b); ++bad; }
  if (min(2u, 3) != 2u || max(2.5, 1) != 2.5) { printf("host scalar\n"); ++bad; }
  cudaFree(d);
  cudaFree(df);
  printf(bad ? "FAILED\n" : "OK\n");
  return bad != 0;
}
