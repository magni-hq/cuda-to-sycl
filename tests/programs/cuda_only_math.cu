// CUDA-only math functions (no C or SYCL equivalent), checked against
// identities and host references to a few ulp; plus funnel shifts, __fns,
// cache-hinted loads/stores, umin/umax and clock64 in device code.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>

__global__ void fns(const float *x, float *o, unsigned *u) {
  int i = threadIdx.x;
  float v = x[i];
  float s, c;
  sincospif(v, &s, &c);
  float *r = o + 16 * i;
  r[0] = s; r[1] = c;
  r[2] = erff(erfinvf(v * 0.9f));           // identity
  r[3] = normcdff(v);
  r[4] = rcbrtf(v + 2.0f);
  r[5] = rhypotf(v, 2.0f);
  r[6] = norm3df(v, 1.0f, 2.0f);
  r[7] = rnorm3df(v, 1.0f, 2.0f);
  r[8] = j0f(v * 4.0f);
  r[9] = y0f(v * 4.0f + 5.0f);
  r[10] = cyl_bessel_i0f(v);
  r[11] = erfcf(erfcinvf(v * 0.5f + 0.75f));  // identity
  r[12] = normcdfinvf(normcdff(v));          // identity
  unsigned w = 0x12345678u ^ (unsigned)i;
  unsigned *q = u + 8 * i;
  q[0] = __funnelshift_l(w, 0x9abcdef0u, (unsigned)i);
  q[1] = __funnelshift_rc(w, 0x9abcdef0u, (unsigned)i * 3u);
  q[2] = __fns(w, 4, 2);
  q[3] = umin(w, 1000u) + umax(w, 7u);
  __stcg(q + 4, __ldcg(q + 0) + 1u);
  long long t0 = clock64(), t1 = clock64();
  q[5] = t1 >= t0;
}

static unsigned fl(unsigned lo, unsigned hi, unsigned s) { return (unsigned)(((((unsigned long long)hi << 32) | lo) << (s & 31)) >> 32); }
static unsigned frc(unsigned lo, unsigned hi, unsigned s) { return (unsigned)((((unsigned long long)hi << 32) | lo) >> (s < 32 ? s : 32)); }
static unsigned nth(unsigned m, int base, int n) {
  for (int b = base; b < 32; ++b) if ((m >> b) & 1 && --n == 0) return b;
  return 0xffffffffu;
}

int main() {
  const int n = 32;
  float h[n], r[16 * n];
  unsigned ru[8 * n];
  for (int i = 0; i < n; ++i) h[i] = -0.95f + 1.9f * i / (n - 1);
  float *dx, *dr; unsigned *du;
  cudaMalloc(&dx, sizeof h); cudaMalloc(&dr, sizeof r); cudaMalloc(&du, sizeof ru);
  cudaMemcpy(dx, h, sizeof h, cudaMemcpyHostToDevice);
  fns<<<1, n>>>(dx, dr, du);
  cudaMemcpy(r, dr, sizeof r, cudaMemcpyDeviceToHost);
  cudaMemcpy(ru, du, sizeof ru, cudaMemcpyDeviceToHost);
  int bad = 0;
  auto near = [&](int i, int k, double got, double want, double tol) {
    if (!(std::fabs(got - want) <= tol * (1.0 + std::fabs(want)))) {
      if (bad < 10) printf("x=%g f%d: %.9g vs %.9g\n", h[i], k, got, want);
      bad++;
    }
  };
  const double pi = 3.14159265358979323846;
  for (int i = 0; i < n; ++i) {
    double v = h[i];
    float *q = r + 16 * i;
    near(i, 0, q[0], std::sin(pi * v), 2e-6); near(i, 1, q[1], std::cos(pi * v), 2e-6);
    near(i, 2, q[2], 0.9 * v, 2e-5);
    near(i, 3, q[3], 0.5 * std::erfc(-v / std::sqrt(2.0)), 2e-6);
    near(i, 4, q[4], 1.0 / std::cbrt(v + 2.0), 2e-6);
    near(i, 5, q[5], 1.0 / std::hypot(v, 2.0), 2e-6);
    near(i, 6, q[6], std::sqrt(v * v + 5.0), 2e-6); near(i, 7, q[7], 1.0 / std::sqrt(v * v + 5.0), 2e-6);
    near(i, 8, q[8], std::cyl_bessel_j(0.0, std::fabs(4.0 * v)), 2e-5);
    near(i, 9, q[9], std::cyl_neumann(0.0, 4.0 * v + 5.0), 2e-5);
    near(i, 10, q[10], std::cyl_bessel_i(0.0, std::fabs(v)), 2e-5);
    near(i, 11, q[11], 0.5 * v + 0.75, 2e-5);
    near(i, 12, q[12], v, 2e-4);
    unsigned w = 0x12345678u ^ (unsigned)i, *u = ru + 8 * i;
    unsigned want[6] = {fl(w, 0x9abcdef0u, i), frc(w, 0x9abcdef0u, 3u * i), nth(w, 4, 2),
                        (w < 1000u ? w : 1000u) + (w > 7u ? w : 7u), fl(w, 0x9abcdef0u, i) + 1u, 1u};
    for (int k = 0; k < 6; ++k)
      if (u[k] != want[k]) { if (bad < 10) printf("[%d] int %d: %u vs %u\n", i, k, u[k], want[k]); bad++; }
  }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
