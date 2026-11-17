// cuda_fp16.h / cuda_bf16.h API coverage with exact expected bits: scalar and
// paired arithmetic (incl. _sat/_relu/_nan variants and fma, rounded once),
// comparisons (h2, hb..2, _mask, unordered), directed-rounding and integer
// conversions, lane manipulation, bit casts, math on exact values, atomicAdd
// on __half/__half2/__nv_bfloat16/__nv_bfloat162 (global and shared),
// __shfl_*_sync and __ldg on the paired types.  The host references round
// double-precision results by hand, independently of the runtime.
#include <cstdio>
#include <cstring>
#include <cmath>
#include <climits>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define NOPS 20
#define NCVT 8
#define N 2048

__device__ __forceinline__ unsigned short hb(__half v) { return __half_as_ushort(v); }
__device__ __forceinline__ unsigned short bb(__nv_bfloat16 v) { return __bfloat16_as_ushort(v); }

// arithmetic: a, b, c are 16-bit patterns; [0, N) half, [N, 2N) bfloat16
__global__ void arith(const unsigned short *a, const unsigned short *b, const unsigned short *c,
                      unsigned short *o, unsigned *masks) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  unsigned short *r = o + i * NOPS;
  {
    const __half x = __ushort_as_half(a[i]), y = __ushort_as_half(b[i]), z = __ushort_as_half(c[i]);
    r[0] = hb(__hadd(x, y)); r[1] = hb(__hsub(x, y)); r[2] = hb(__hmul(x, y)); r[3] = hb(__hdiv(x, y));
    r[4] = hb(__hfma(x, y, z)); r[5] = hb(__hadd_sat(x, y)); r[6] = hb(__hfma_relu(x, y, z));
    r[7] = hb(__hmax(x, y)); r[8] = hb(__hmin(x, y)); r[9] = hb(__habs(x)); r[10] = hb(__hneg(x));
    r[11] = hb(__hmul_sat(x, y)); r[12] = hb(__hsub_rn(x, y));
    const __half2 p = __halves2half2(x, y), q = __halves2half2(y, z), s = __halves2half2(z, x);
    __half2 t = __hfma2(p, q, s);
    r[13] = hb(__low2half(t)); r[14] = hb(__high2half(t));
    t = __hsub2(p, q) * s;
    r[15] = hb(t.x); r[16] = hb(t.y);
    t = p; t += q; t = __h2div(t, s);
    r[17] = hb(t.x); r[18] = hb(t.y);
    r[19] = hb(__hfma2_relu(p, q, s).y);
    masks[i] = __hlt2_mask(p, q) ^ (__hgeu2_mask(p, s) << 1) ^ ((unsigned)__hbgt2(p, q) << 7) ^
               ((unsigned)__hbequ2(p, p) << 9) ^ ((unsigned)__hne(x, y) << 11) ^ ((unsigned)__hisnan(x) << 13);
  }
  {
    const int j = i + N;
    unsigned short *r2 = o + j * NOPS;
    const __nv_bfloat16 x = __ushort_as_bfloat16(a[j]), y = __ushort_as_bfloat16(b[j]), z = __ushort_as_bfloat16(c[j]);
    r2[0] = bb(__hadd(x, y)); r2[1] = bb(__hsub(x, y)); r2[2] = bb(__hmul(x, y)); r2[3] = bb(__hdiv(x, y));
    r2[4] = bb(__hfma(x, y, z)); r2[5] = bb(__hadd_sat(x, y)); r2[6] = bb(__hfma_relu(x, y, z));
    r2[7] = bb(__hmax(x, y)); r2[8] = bb(__hmin(x, y)); r2[9] = bb(__habs(x)); r2[10] = bb(__hneg(x));
    r2[11] = bb(__hmul_sat(x, y)); r2[12] = bb(__hsub_rn(x, y));
    const __nv_bfloat162 p = __halves2bfloat162(x, y), q = make_bfloat162(y, z), s = __halves2bfloat162(z, x);
    __nv_bfloat162 t = __hfma2(p, q, s);
    r2[13] = bb(__low2bfloat16(t)); r2[14] = bb(__high2bfloat16(t));
    t = __hsub2(p, q) * s;
    r2[15] = bb(t.x); r2[16] = bb(t.y);
    t = p; t += q; t = __h2div(t, s);
    r2[17] = bb(t.x); r2[18] = bb(t.y);
    r2[19] = bb(__hfma2_relu(p, q, s).y);
    masks[j] = __hlt2_mask(p, q) ^ (__hgeu2_mask(p, s) << 1) ^ ((unsigned)__hbgt2(p, q) << 7) ^
               ((unsigned)__hbequ2(p, p) << 9) ^ ((unsigned)__hne(x, y) << 11) ^ ((unsigned)__hisnan(x) << 13);
  }
}

// float / double / integer conversions
__global__ void cvt(const float *f, const double *d, const long long *ll, unsigned short *o, long long *io) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  unsigned short *r = o + i * NCVT * 2;
  r[0] = hb(__float2half_rn(f[i])); r[1] = hb(__float2half_rz(f[i]));
  r[2] = hb(__float2half_rd(f[i])); r[3] = hb(__float2half_ru(f[i]));
  r[4] = bb(__float2bfloat16(f[i])); r[5] = bb(__float2bfloat16_rz(f[i]));
  r[6] = bb(__float2bfloat16_rd(f[i])); r[7] = bb(__float2bfloat16_ru(f[i]));
  r[8] = hb(__double2half(d[i])); r[9] = bb(__double2bfloat16(d[i]));
  r[10] = hb(__ll2half_rn(ll[i])); r[11] = bb(__ll2bfloat16_rn(ll[i]));
  r[12] = hb(__int2half_rd((int)(ll[i] >> 40))); r[13] = bb(__int2bfloat16_ru((int)(ll[i] >> 33)));
  r[14] = bb(__ull2bfloat16_rz((unsigned long long)ll[i])); r[15] = hb(__uint2half_ru((unsigned)ll[i]));
  const __half h = __float2half_rn(f[i]);
  const __nv_bfloat16 bf = __float2bfloat16(f[i]);
  long long *q = io + i * 8;
  q[0] = __half2int_rn(h); q[1] = __half2int_rd(h); q[2] = __half2short_ru(h); q[3] = __half2ushort_rz(h);
  q[4] = __bfloat162int_rn(bf); q[5] = __bfloat162ll_rz(bf); q[6] = (long long)__bfloat162uint_ru(bf);
  q[7] = __bfloat162short_rd(bf);
}

// lanes, bit casts, math on exact values, atomics, shuffles, __ldg
__global__ void misc(const __nv_bfloat162 *bin, const __half2 *hin, float *out, __half *ah, __half2 *ah2,
                     __nv_bfloat16 *ab, __nv_bfloat162 *ab2) {
  __shared__ __half sh;
  __shared__ __nv_bfloat162 sb2;
  const int i = threadIdx.x;
  if (i == 0) { sh = __float2half(0.0f); sb2 = __float2bfloat162_rn(0.0f); }
  __syncthreads();
  atomicAdd(ah, __float2half(1.0f));
  atomicAdd(ah2, __floats2half2_rn(1.0f, 2.0f));
  atomicAdd(ab, __float2bfloat16(1.0f));
  atomicAdd(ab2, __floats2bfloat162_rn(1.0f, 0.5f));
  atomicAdd(&sh, __float2half(0.5f));
  atomicAdd(&sb2, __floats2bfloat162_rn(-1.0f, 2.0f));
  // warp reductions on the paired and scalar types
  __nv_bfloat162 v = __ldg(&bin[i]);
  for (int m = 16; m > 0; m >>= 1) v = __hadd2(v, __shfl_xor_sync(0xffffffff, v, m));
  __nv_bfloat16 s = __low2bfloat16(__ldg(&bin[i]));
  for (int d = 16; d > 0; d >>= 1) s = __hadd(s, __shfl_down_sync(0xffffffff, s, d));
  __half2 hv = __shfl_sync(0xffffffff, __ldg(&hin[i]), 31 - i);
  float *r = out + i * 24;
  r[0] = __low2float(v); r[1] = __high2float(v); r[2] = __bfloat162float(s);
  r[3] = __low2float(hv); r[4] = __high2float(hv);
  const __nv_bfloat162 w = __floats2bfloat162_rn(1.5f, -2.25f);
  r[5] = __high2float(__lowhigh2highlow(w)); r[6] = __low2float(__high2bfloat162(w));
  r[7] = __bfloat162float(__high2bfloat16(__bfloat162bfloat162(__low2bfloat16(w))));
  const float2 f2 = __bfloat1622float2(__lows2bfloat162(w, __highs2bfloat162(w, w)));
  r[8] = f2.x; r[9] = f2.y;
  r[10] = __half2float(hexp2(__float2half(3.0f))); r[11] = __low2float(h2log2(__floats2half2_rn(8.0f, 0.25f)));
  r[12] = __bfloat162float(hsqrt(__float2bfloat16(16.0f))); r[13] = __high2float(h2rcp(__floats2bfloat162_rn(2.0f, 4.0f)));
  r[14] = __bfloat162float(hrint(__float2bfloat16(2.5f))); r[15] = __half2float(hfloor(__float2half(-1.5f)));
  r[16] = __high2float(h2ceil(__floats2half2_rn(0.0f, 1.25f))); r[17] = __bfloat162float(htrunc(__float2bfloat16(-3.75f)));
  r[18] = (float)__bfloat16_as_short(__short_as_bfloat16((short)-16512));  // 0xbf80 = -1.0
  r[19] = __bfloat162float(__short_as_bfloat16((short)0xbf80));
  r[20] = __half2float(__hmax_nan(__float2half(1.0f), __ushort_as_half(0x7e00))) ;
  r[21] = (float)__hisinf(__hneg(CUDART_INF_FP16)) + 10.0f * (float)__hisinf(CUDART_INF_BF16);
  r[22] = __low2float(__hmax2(__floats2bfloat162_rn(-0.0f, 1.0f), __floats2bfloat162_rn(0.0f, 2.0f)));
  __syncthreads();
  if (i == 0) { r[23] = __half2float(sh); out[32 * 24] = __low2float(sb2); out[32 * 24 + 1] = __high2float(sb2); }
}

// ---- host reference rounding ------------------------------------------------
struct F16 { int P, Emin, Emax, bias; };
static const F16 HALF = {11, -14, 15, 15}, BF = {8, -126, 127, 127};
enum { RN, RZ, RD, RU };
// round s (with the exact value = s + something of sign es) to the format
static double rnd(const F16 &f, double s, int es, int mode = RN) {
  if (std::isnan(s) || std::isinf(s)) return s;
  if (s == 0) return s;  // exact zero (TwoSum residuals vanish with it)
  const bool neg = s < 0;
  const double a = std::fabs(s);
  const int e = std::ilogb(a);
  const int q = (e > f.Emin ? e : f.Emin) - (f.P - 1);
  const double x = std::ldexp(a, -q);
  const double n = std::floor(x), fr = x - n;
  const int ea = neg ? -es : es;  // sign of the residual relative to |s|
  bool up;
  if (mode == RN) up = fr > 0.5 || (fr == 0.5 && (ea > 0 || (ea == 0 && std::fmod(n, 2.0) == 1.0)));
  else {
    const bool inexact = fr > 0 || ea > 0 || (fr == 0 && ea < 0);
    const bool away = (mode == RU && !neg) || (mode == RD && neg);
    // truncation toward zero: n, or n - 1 when exactly integral but residual negative
    double t = n;
    if (fr == 0 && ea < 0) t = n - 1;
    const double r = std::ldexp(t + (away && inexact ? 1 : 0), q);
    const double maxv = std::ldexp(2.0 - std::ldexp(1.0, 1 - f.P), f.Emax);
    const double v = r > maxv ? (away ? INFINITY : maxv) : r;
    return neg ? -v : v;
  }
  double r = std::ldexp(n + (up ? 1 : 0), q);
  if (r >= std::ldexp(1.0, f.Emax + 1)) r = INFINITY;
  return neg ? -r : r;
}
static double val16(const F16 &f, unsigned short b) {
  const int e = (b >> (f.P - 1)) & ((1 << (16 - f.P)) - 1), m = b & ((1 << (f.P - 1)) - 1);
  const int emax_field = (1 << (16 - f.P)) - 1;
  double v;
  if (e == emax_field) v = m ? NAN : INFINITY;
  else if (e == 0) v = std::ldexp((double)m, f.Emin - (f.P - 1));
  else v = std::ldexp((double)(m | (1 << (f.P - 1))), e - f.bias - (f.P - 1));
  return (b & 0x8000) ? -v : v;
}
static bool same(const F16 &f, unsigned short got, double want) {
  const double g = val16(f, got);
  if (std::isnan(want)) return std::isnan(g);
  return g == want && std::signbit(g) == std::signbit(want);
}
static int esign_sum(double a, double b, double s) {  // TwoSum residual sign of a + b
  const double bb = s - a, err = (a - (s - bb)) + (b - bb);
  return err > 0 ? 1 : (err < 0 ? -1 : 0);
}
static double sat(double v) { return std::isnan(v) ? 0.0 : (v <= 0 ? 0.0 : (v > 1 ? 1.0 : v)); }
static double relu(double v) { return std::isnan(v) ? NAN : (v < 0 ? 0.0 : v); }
static double hmax(double a, double b) {
  if (a == b) return std::signbit(a) ? b : a;
  return a > b ? a : b;
}
static double hmin(double a, double b) {
  if (a == b) return std::signbit(a) ? a : b;
  return a < b ? a : b;
}
static double add(const F16 &f, double a, double b) { const double s = a + b; return rnd(f, s, esign_sum(a, b, s)); }
static double mul(const F16 &f, double a, double b) { return rnd(f, a * b, 0); }  // exact in double
static double fma3(const F16 &f, double a, double b, double c) {
  const double p = a * b, s = p + c;
  return rnd(f, s, esign_sum(p, c, s));
}
static double divr(const F16 &f, double a, double b) {
  const double q = a / b;
  if (!std::isfinite(q) || q == 0) return rnd(f, q, 0);
  const double r = std::fma(-q, b, a);  // exact remainder
  const int es = (r == 0) ? 0 : (((r > 0) == (b > 0)) ? 1 : -1);
  return rnd(f, q, es);
}

static int bad = 0;
static void fail(const char *what, int i, int k, double x, double y, double z, double got, double want) {
  if (bad++ < 25) printf("%s i=%d op=%d: %a %a %a -> %a want %a\n", what, i, k, x, y, z, got, want);
}
static unsigned lcg(unsigned &s) { s = s * 1664525u + 1013904223u; return s; }

static void check_arith(const F16 &f, int base, const unsigned short *A, const unsigned short *B,
                        const unsigned short *C, const unsigned short *O, const unsigned *M) {
  for (int i = 0; i < N; ++i) {
    const int j = base + i;
    const double x = val16(f, A[j]), y = val16(f, B[j]), z = val16(f, C[j]);
    double w[NOPS];
    w[0] = add(f, x, y); w[1] = add(f, x, -y); w[2] = mul(f, x, y); w[3] = divr(f, x, y);
    w[4] = fma3(f, x, y, z); w[5] = sat(w[0]); w[6] = relu(w[4]); w[7] = hmax(x, y); w[8] = hmin(x, y);
    w[9] = std::fabs(x); w[10] = -x; w[11] = sat(w[2]); w[12] = w[1];
    w[13] = fma3(f, x, y, z); w[14] = fma3(f, y, z, x);
    w[15] = mul(f, add(f, x, -y), z); w[16] = mul(f, add(f, y, -z), x);
    w[17] = divr(f, add(f, x, y), z); w[18] = divr(f, add(f, y, z), x);
    w[19] = relu(fma3(f, y, z, x));
    for (int k = 0; k < NOPS; ++k)
      if (!same(f, O[j * NOPS + k], w[k])) fail(f.P == 11 ? "half" : "bf16", i, k, x, y, z, val16(f, O[j * NOPS + k]), w[k]);
    // comparisons (no NaN inputs here: ordered == unordered except for the mask bit layout)
    const unsigned lt = (x < y ? 0xffffu : 0u) | (y < z ? 0xffff0000u : 0u);
    const unsigned geu = (x >= z ? 0xffffu : 0u) | (y >= x ? 0xffff0000u : 0u);
    const unsigned want = lt ^ (geu << 1) ^ ((unsigned)(x > y && y > z) << 7) ^ (1u << 9) ^
                          ((unsigned)(x != y) << 11);
    if (M[j] != want) fail("compare", i, 0, x, y, z, M[j], want);
  }
}

int main() {
  static unsigned short A[2 * N], B[2 * N], C[2 * N], O[2 * N * NOPS];
  static unsigned M[2 * N];
  unsigned s = 12345;
  for (int i = 0; i < 2 * N; ++i) {
    const bool bf = i >= N;
    const unsigned emask = bf ? 0x7f80u : 0x7c00u;
    unsigned short *dst[3] = {&A[i], &B[i], &C[i]};
    for (unsigned short *p : dst) {
      unsigned short v;
      do {
        v = (unsigned short)(lcg(s) >> 16);
        // concentrate exponents near the middle so sums/fma interact often
        if (lcg(s) & 1) {
          const unsigned mid = bf ? 0x3f80u : 0x3c00u;
          const int shift = bf ? 7 : 10;
          const int de = (int)((lcg(s) >> 24) % 9) - 4;
          v = (unsigned short)((v & 0x8000u) | ((mid + ((unsigned)de << shift)) & emask) | (v & ((1u << shift) - 1)));
        }
      } while ((v & emask) == emask);
      *p = v;
    }
  }
  // special comparisons: a few exact ties
  for (int i = 0; i < 2 * N; i += 97) B[i] = A[i];

  unsigned short *dA, *dB, *dC, *dO; unsigned *dM;
  cudaMalloc(&dA, sizeof(A)); cudaMalloc(&dB, sizeof(B)); cudaMalloc(&dC, sizeof(C));
  cudaMalloc(&dO, sizeof(O)); cudaMalloc(&dM, sizeof(M));
  cudaMemcpy(dA, A, sizeof(A), cudaMemcpyHostToDevice);
  cudaMemcpy(dB, B, sizeof(B), cudaMemcpyHostToDevice);
  cudaMemcpy(dC, C, sizeof(C), cudaMemcpyHostToDevice);
  arith<<<N / 128, 128>>>(dA, dB, dC, dO, dM);
  cudaMemcpy(O, dO, sizeof(O), cudaMemcpyDeviceToHost);
  cudaMemcpy(M, dM, sizeof(M), cudaMemcpyDeviceToHost);
  check_arith(HALF, 0, A, B, C, O, M);
  check_arith(BF, N, A, B, C, O, M);

  // conversions
  static float Fv[N]; static double Dv[N]; static long long Lv[N];
  static unsigned short CO[N * NCVT * 2]; static long long IO[N * 8];
  for (int i = 0; i < N; ++i) {
    unsigned u;
    do { u = lcg(s); if (i & 1) u = (u & 0x807fffffu) | ((100u + (lcg(s) >> 27)) << 23); } while ((u & 0x7f800000u) == 0x7f800000u);
    std::memcpy(&Fv[i], &u, 4);
    if (i % 7 == 0) Fv[i] = (float)((int)(lcg(s) % 200001) - 100000) / 64.0f;  // integral and half-integral values
    Dv[i] = std::ldexp((double)(lcg(s) | 1u) * 4294967296.0 + lcg(s), (int)(lcg(s) % 80) - 100) * ((i & 2) ? -1 : 1);
    Lv[i] = (long long)(((unsigned long long)lcg(s) << 29) ^ lcg(s)) * ((i & 4) ? -1 : 1);
  }
  float *dF; double *dD; long long *dL, *dIO; unsigned short *dCO;
  cudaMalloc(&dF, sizeof(Fv)); cudaMalloc(&dD, sizeof(Dv)); cudaMalloc(&dL, sizeof(Lv));
  cudaMalloc(&dCO, sizeof(CO)); cudaMalloc(&dIO, sizeof(IO));
  cudaMemcpy(dF, Fv, sizeof(Fv), cudaMemcpyHostToDevice);
  cudaMemcpy(dD, Dv, sizeof(Dv), cudaMemcpyHostToDevice);
  cudaMemcpy(dL, Lv, sizeof(Lv), cudaMemcpyHostToDevice);
  cvt<<<N / 128, 128>>>(dF, dD, dL, dCO, dIO);
  cudaMemcpy(CO, dCO, sizeof(CO), cudaMemcpyDeviceToHost);
  cudaMemcpy(IO, dIO, sizeof(IO), cudaMemcpyDeviceToHost);
  for (int i = 0; i < N; ++i) {
    const unsigned short *r = CO + i * NCVT * 2;
    const double f = Fv[i];
    const double w[16] = {
        rnd(HALF, f, 0, RN), rnd(HALF, f, 0, RZ), rnd(HALF, f, 0, RD), rnd(HALF, f, 0, RU),
        rnd(BF, f, 0, RN), rnd(BF, f, 0, RZ), rnd(BF, f, 0, RD), rnd(BF, f, 0, RU),
        rnd(HALF, Dv[i], 0), rnd(BF, Dv[i], 0), 0, 0,
        rnd(HALF, (double)(int)(Lv[i] >> 40), 0, RD), rnd(BF, (double)(int)(Lv[i] >> 33), 0, RU), 0,
        rnd(HALF, (double)(unsigned)Lv[i], 0, RU)};
    double ww[16];
    std::memcpy(ww, w, sizeof(w));
    {
      const double ld = (double)Lv[i];
      const long long back = (long long)ld;  // |Lv| < 2^62: exact
      const int es = Lv[i] > back ? 1 : (Lv[i] < back ? -1 : 0);
      ww[10] = rnd(HALF, ld, es); ww[11] = rnd(BF, ld, es);
      const unsigned long long ul = (unsigned long long)Lv[i];
      // the double rounding may have gone up past ul: residual sign from an exact split
      const unsigned long long hi = ul >> 11 << 11;
      const double uh = (double)hi;  // exact (53 bits)
      ww[14] = rnd(BF, uh, (ul != hi) ? 1 : 0, RZ);
    }
    for (int k = 0; k < 16; ++k) {
      const F16 &fm = (k >= 4 && k < 8) || k == 9 || k == 11 || k == 13 || k == 14 ? BF : HALF;
      if (!same(fm, r[k], ww[k])) fail("convert", i, k, f, Dv[i], (double)Lv[i], val16(fm, r[k]), ww[k]);
    }
    // 16-bit -> integer
    const double h = rnd(HALF, f, 0);
    const double bv = rnd(BF, f, 0);
    auto clampd = [](double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); };
    const long long wi[8] = {
        (long long)clampd(std::nearbyint(h), INT_MIN, INT_MAX), (long long)clampd(std::floor(h), INT_MIN, INT_MAX),
        (long long)clampd(std::ceil(h), SHRT_MIN, SHRT_MAX), (long long)clampd(std::trunc(h), 0, USHRT_MAX),
        (long long)clampd(std::nearbyint(bv), INT_MIN, INT_MAX), std::trunc(bv) >= 9.2233720368547758e18 ? LLONG_MAX
            : std::trunc(bv) <= -9.2233720368547758e18 ? LLONG_MIN : (long long)std::trunc(bv),
        (long long)clampd(std::ceil(bv), 0, UINT_MAX), (long long)clampd(std::floor(bv), SHRT_MIN, SHRT_MAX)};
    for (int k = 0; k < 8; ++k)
      if (IO[i * 8 + k] != wi[k]) fail("to-int", i, k, f, h, bv, (double)IO[i * 8 + k], (double)wi[k]);
  }

  // misc
  __nv_bfloat162 bin[32]; __half2 hin[32];
  float bsum_x = 0, bsum_y = 0, bs = 0;
  for (int i = 0; i < 32; ++i) {
    bin[i] = __floats2bfloat162_rn((float)(i % 5), 0.5f * (float)(i % 4));  // every partial sum is exact
    hin[i] = __floats2half2_rn((float)i, -0.5f * (float)i);
    bsum_x += (float)(i % 5); bsum_y += 0.5f * (float)(i % 4);
  }
  // the shfl_down reduction only reaches lane 0 completely; lane 0 = full sum
  bs = bsum_x;
  __nv_bfloat162 *dbin; __half2 *dhin, *dah2; float *dout; __half *dah; __nv_bfloat16 *dab; __nv_bfloat162 *dab2;
  cudaMalloc(&dbin, sizeof(bin)); cudaMalloc(&dhin, sizeof(hin)); cudaMalloc(&dout, (32 * 24 + 2) * sizeof(float));
  cudaMalloc(&dah, sizeof(__half)); cudaMalloc(&dah2, sizeof(__half2)); cudaMalloc(&dab, sizeof(__nv_bfloat16));
  cudaMalloc(&dab2, sizeof(__nv_bfloat162));
  cudaMemset(dah, 0, sizeof(__half)); cudaMemset(dah2, 0, sizeof(__half2));
  cudaMemset(dab, 0, sizeof(__nv_bfloat16)); cudaMemset(dab2, 0, sizeof(__nv_bfloat162));
  cudaMemcpy(dbin, bin, sizeof(bin), cudaMemcpyHostToDevice);
  cudaMemcpy(dhin, hin, sizeof(hin), cudaMemcpyHostToDevice);
  const int reps = 4;
  for (int k = 0; k < reps; ++k) misc<<<1, 32>>>(dbin, dhin, dout, dah, dah2, dab, dab2);
  static float out[32 * 24 + 2];
  __half ah; __half2 ah2; __nv_bfloat16 ab; __nv_bfloat162 ab2;
  cudaMemcpy(out, dout, sizeof(out), cudaMemcpyDeviceToHost);
  cudaMemcpy(&ah, dah, sizeof(ah), cudaMemcpyDeviceToHost);
  cudaMemcpy(&ah2, dah2, sizeof(ah2), cudaMemcpyDeviceToHost);
  cudaMemcpy(&ab, dab, sizeof(ab), cudaMemcpyDeviceToHost);
  cudaMemcpy(&ab2, dab2, sizeof(ab2), cudaMemcpyDeviceToHost);
  for (int i = 0; i < 32; ++i) {
    const float *r = out + i * 24;
    const float want[23] = {bsum_x, bsum_y, 0, (float)(31 - i), -0.5f * (float)(31 - i), 1.5f, -2.25f, 1.5f,
                            1.5f, -2.25f, 8.0f, 3.0f, 4.0f, 0.25f, 2.0f, -2.0f, 2.0f, -3.0f, -16512.0f, -1.0f,
                            NAN, -1.0f + 10.0f, 0.0f};
    for (int k = 0; k < 23; ++k) {
      if (k == 2 && i != 0) continue;
      const float w = k == 2 ? bs : want[k];
      const bool ok = std::isnan(w) ? std::isnan(r[k]) : (r[k] == w && std::signbit(r[k]) == std::signbit(w));
      if (!ok) fail("misc", i, k, 0, 0, 0, r[k], w);
    }
  }
  if (out[23] != 16.0f) fail("shared atomicAdd half", 0, 0, 0, 0, 0, out[23], 16.0f);
  if (out[32 * 24] != -32.0f || out[32 * 24 + 1] != 64.0f) fail("shared atomicAdd bf162", 0, 0, 0, 0, 0, out[32 * 24], -32.0f);
  const float n = 32.0f * reps;
  if (__half2float(ah) != n) fail("atomicAdd half", 0, 0, 0, 0, 0, __half2float(ah), n);
  if (__low2float(ah2) != n || __high2float(ah2) != 2 * n) fail("atomicAdd half2", 0, 0, 0, 0, 0, __high2float(ah2), 2 * n);
  if (__bfloat162float(ab) != n) fail("atomicAdd bf16", 0, 0, 0, 0, 0, __bfloat162float(ab), n);
  if (__low2float(ab2) != n || __high2float(ab2) != 0.5f * n) fail("atomicAdd bf162", 0, 0, 0, 0, 0, __high2float(ab2), 0.5f * n);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
