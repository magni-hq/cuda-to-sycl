// cuda_fp16.h / cuda_bf16.h API: directed-rounding conversions (checked to
// bracket the input), integer conversions (saturation, NaN), bfloat16
// arithmetic and fma, half2/bfloat162 comparisons (__hgt2, __hbeq2, unordered),
// _sat / relu / NaN-propagating variants, __hadd on half, bfloat16 and int,
// and atomicAdd on __half2 / __nv_bfloat162.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>

#define NV 12
__device__ __constant__ float vals[NV] = {0.1f, -0.1f, 1.0f / 3.0f, -2.5f, 65519.0f, 70000.0f, -70000.0f,
                                          1e-8f, 3.14159265f, 123456.0f, -0.0f, 2049.5f};

struct Out {
  float hrz[NV], hrd[NV], hru[NV], hrn[NV];
  float brz[NV], brd[NV], bru[NV], brn[NV];
  int hi_rd[NV], hi_ru[NV], bi_rn[NV], bi_rz[NV];
  unsigned bu_rn[NV];
  short hs_rn[NV];
  float badd, bmul, bfma, bdiv, hsat, hrelu, hmaxnan;
  float gt2x, gt2y, bgt2x, bgt2y;
  int hbeq, hbequ, hequ, nanmax;
  float hadd_h, hadd_b;
  int hadd_i;
  float atom_h[2], atom_b[2];
};

__global__ void k(Out *o, __half2 *ah, __nv_bfloat162 *ab) {
  const int t = threadIdx.x;
  if (t < NV) {
    const float v = vals[t];
    o->hrz[t] = __half2float(__float2half_rz(v));
    o->hrd[t] = __half2float(__float2half_rd(v));
    o->hru[t] = __half2float(__float2half_ru(v));
    o->hrn[t] = __half2float(__float2half_rn(v));
    o->brz[t] = __bfloat162float(__float2bfloat16_rz(v));
    o->brd[t] = __bfloat162float(__float2bfloat16_rd(v));
    o->bru[t] = __bfloat162float(__float2bfloat16_ru(v));
    o->brn[t] = __bfloat162float(__float2bfloat16_rn(v));
    const __half h = __float2half(v);
    const __nv_bfloat16 b = __float2bfloat16(v);
    o->hi_rd[t] = __half2int_rd(h);
    o->hi_ru[t] = __half2int_ru(h);
    o->bi_rn[t] = __bfloat162int_rn(b);
    o->bi_rz[t] = __bfloat162int_rz(b);
    o->bu_rn[t] = __bfloat162uint_rn(b);
    o->hs_rn[t] = __half2short_rn(h);
  }
  if (t == 0) {
    const __nv_bfloat16 a = __float2bfloat16(1.5f), b = __float2bfloat16(-0.375f), c = __float2bfloat16(1024.0f);
    o->badd = __bfloat162float(__hadd(a, b));
    o->bmul = __bfloat162float(__hmul(a, b));
    o->bfma = __bfloat162float(__hfma(a, c, b));
    o->bdiv = __bfloat162float(__hdiv(a, b));
    o->hsat = __half2float(__hadd_sat(__float2half(0.75f), __float2half(0.5f)));
    o->hrelu = __half2float(__hfma_relu(__float2half(2.0f), __float2half(-3.0f), __float2half(1.0f)));
    o->hmaxnan = __half2float(__hmax_nan(__float2half(1.0f), __float2half(NAN)));
    const __half2 g = __hgt2(__floats2half2_rn(1.0f, -1.0f), __floats2half2_rn(0.0f, 0.0f));
    o->gt2x = __low2float(g);
    o->gt2y = __high2float(g);
    const __nv_bfloat162 bg = __hgt2(__floats2bfloat162_rn(-2.0f, 3.0f), __floats2bfloat162_rn(0.0f, 0.0f));
    o->bgt2x = __low2float(bg);
    o->bgt2y = __high2float(bg);
    const __half2 n2 = __floats2half2_rn(NAN, 2.0f);
    o->hbeq = __hbeq2(n2, n2);
    o->hbequ = __hbequ2(n2, n2);
    o->hequ = __hequ(__float2half(NAN), __float2half(1.0f));
    o->nanmax = __hisnan(__hmax2_nan(n2, n2).x);
    o->hadd_h = __half2float(__hadd(__float2half(1.25f), __float2half(2.5f)));
    o->hadd_b = __bfloat162float(__hadd(__float2bfloat16(1.25f), __float2bfloat16(2.5f)));
    o->hadd_i = __hadd(7, 10);   // integer halving add
  }
  atomicAdd(ah, __floats2half2_rn(1.0f, 0.5f));
  atomicAdd(ab, __floats2bfloat162_rn(2.0f, 0.25f));
  __syncthreads();
  if (t == 0) {
    o->atom_h[0] = __low2float(*ah); o->atom_h[1] = __high2float(*ah);
    o->atom_b[0] = __low2float(*ab); o->atom_b[1] = __high2float(*ab);
  }
}

static int bad = 0;
static void check(const char *what, double got, double want) {
  if (!(got == want || (std::isnan(got) && std::isnan(want)))) {
    if (bad < 30) printf("%s: %.9g vs %.9g\n", what, got, want);
    bad++;
  }
}
static void cond(const char *what, bool ok, double v) {
  if (!ok) {
    if (bad < 30) printf("%s failed (%.9g)\n", what, v);
    bad++;
  }
}

int main() {
  const float hv[NV] = {0.1f, -0.1f, 1.0f / 3.0f, -2.5f, 65519.0f, 70000.0f, -70000.0f, 1e-8f, 3.14159265f, 123456.0f, -0.0f, 2049.5f};
  Out *d, h;
  __half2 *ah;
  __nv_bfloat162 *ab;
  cudaMalloc(&d, sizeof(Out));
  cudaMalloc(&ah, sizeof(__half2));
  cudaMalloc(&ab, sizeof(__nv_bfloat162));
  cudaMemset(ah, 0, sizeof(__half2));
  cudaMemset(ab, 0, sizeof(__nv_bfloat162));
  k<<<1, 64>>>(d, ah, ab);
  cudaMemcpy(&h, d, sizeof(Out), cudaMemcpyDeviceToHost);
  for (int i = 0; i < NV; ++i) {
    const double v = hv[i];
    // directed roundings bracket v, round-to-nearest lies between them
    cond("half rd <= v", h.hrd[i] <= v, h.hrd[i]);
    cond("half ru >= v", h.hru[i] >= v, h.hru[i]);
    cond("half rz toward 0", std::fabs(h.hrz[i]) <= std::fabs(v), h.hrz[i]);
    cond("half rz is rd or ru", h.hrz[i] == h.hrd[i] || h.hrz[i] == h.hru[i], h.hrz[i]);
    cond("half rn is rd or ru", h.hrn[i] == h.hrd[i] || h.hrn[i] == h.hru[i] || std::isinf(h.hrn[i]), h.hrn[i]);
    cond("bf16 rd <= v", h.brd[i] <= v, h.brd[i]);
    cond("bf16 ru >= v", h.bru[i] >= v, h.bru[i]);
    cond("bf16 rz toward 0", std::fabs(h.brz[i]) <= std::fabs(v), h.brz[i]);
    cond("bf16 rn is rd or ru", h.brn[i] == h.brd[i] || h.brn[i] == h.bru[i], h.brn[i]);
    const float hh = __half2float(__float2half(hv[i]));
    const float bb = __bfloat162float(__float2bfloat16(hv[i]));
    check("half2int_rd", h.hi_rd[i], std::isinf(hh) ? (hh > 0 ? 2147483647 : -2147483647 - 1) : (int)std::floor(hh));
    check("half2int_ru", h.hi_ru[i], std::isinf(hh) ? (hh > 0 ? 2147483647 : -2147483647 - 1) : (int)std::ceil(hh));
    check("bfloat162int_rn", h.bi_rn[i], (int)std::nearbyint(bb));
    check("bfloat162int_rz", h.bi_rz[i], (int)std::trunc(bb));
    check("bfloat162uint_rn", h.bu_rn[i], bb <= 0 ? 0u : (unsigned)std::nearbyint(bb));
    const double r = std::nearbyint(hh);
    check("half2short_rn", h.hs_rn[i], r > 32767 ? 32767 : r < -32768 ? -32768 : (short)r);
  }
  check("bf16 add", h.badd, 1.125);
  check("bf16 mul", h.bmul, -0.5625);
  check("bf16 fma", h.bfma, 1536.0);          // 1.5*1024 - 0.375 = 1535.625 -> 1536 in bf16
  check("bf16 div", h.bdiv, -4.0);
  check("hadd_sat", h.hsat, 1.0);
  check("hfma_relu", h.hrelu, 0.0);
  check("hmax_nan", std::isnan(h.hmaxnan) ? 1 : 0, 1);
  check("hgt2", h.gt2x * 10 + h.gt2y, 10);
  check("bf16 hgt2", h.bgt2x * 10 + h.bgt2y, 1);
  check("hbeq2 with NaN", h.hbeq, 0);
  check("hbequ2 with NaN", h.hbequ, 1);
  check("hequ with NaN", h.hequ, 1);
  check("hmax2_nan", h.nanmax, 1);
  check("hadd half", h.hadd_h, 3.75);
  check("hadd bf16", h.hadd_b, 3.75);
  check("hadd int", h.hadd_i, 8);
  check("atomicAdd half2 .x", h.atom_h[0], 64);
  check("atomicAdd half2 .y", h.atom_h[1], 32);
  check("atomicAdd bf162 .x", h.atom_b[0], 128);
  check("atomicAdd bf162 .y", h.atom_b[1], 16);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
