// cuda_fp8.h types and raw conversions in device code: __nv_fp8_e4m3 /
// __nv_fp8_e5m2 (saturating constructors, explicit conversions), the x2 / x4
// packed types, fp8 -> half raw bits (incl. NaN and subnormals), half / bf16
// raw sources, and the non-saturating mode.  Expected values are hand-computed.
#include <cstdio>
#include <cmath>
#include <limits>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#define NR 40

__global__ void fp8_kernel(unsigned *r, float *fr, float qnan) {
  if (threadIdx.x != 0) return;
  int i = 0;
  // fp8 -> half raw bits
  r[i++] = __nv_cvt_fp8_to_halfraw(0x38, __NV_E4M3).x;   // 1.0      -> 0x3C00
  r[i++] = __nv_cvt_fp8_to_halfraw(0xB8, __NV_E4M3).x;   // -1.0     -> 0xBC00
  r[i++] = __nv_cvt_fp8_to_halfraw(0x01, __NV_E4M3).x;   // 2^-9     -> 0x1800
  r[i++] = __nv_cvt_fp8_to_halfraw(0x07, __NV_E4M3).x;   // 7*2^-9   -> 0x2300
  r[i++] = __nv_cvt_fp8_to_halfraw(0x7E, __NV_E4M3).x;   // 448      -> 0x5F00
  r[i++] = __nv_cvt_fp8_to_halfraw(0xFF, __NV_E4M3).x;   // NaN      -> 0x7FFF
  r[i++] = __nv_cvt_fp8_to_halfraw(0x80, __NV_E4M3).x;   // -0       -> 0x8000
  r[i++] = __nv_cvt_fp8_to_halfraw(0x7C, __NV_E5M2).x;   // inf      -> 0x7C00
  r[i++] = __nv_cvt_fp8_to_halfraw(0x7F, __NV_E5M2).x;   // NaN      -> 0x7FFF (canonical, as sm_89 cvt)
  r[i++] = __nv_cvt_fp8_to_halfraw(0xFE, __NV_E5M2).x;   // -NaN     -> 0x7FFF
  __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(0xC038, __NV_E4M3);
  r[i++] = h2.x | (unsigned)h2.y << 16;                  // {1, -2}  -> 0xC0003C00
  // saturating class constructors
  r[i++] = __nv_fp8_e4m3(1000.0f).__x;                   // 0x7E
  r[i++] = __nv_fp8_e4m3(-1000.0f).__x;                  // 0xFE
  r[i++] = __nv_fp8_e4m3(qnan).__x;                       // 0x7F
  r[i++] = __nv_fp8_e4m3(__float2half(1.0f)).__x;        // 0x38
  r[i++] = __nv_fp8_e4m3(__float2bfloat16(-0.5f)).__x;   // 0xB0
  r[i++] = __nv_fp8_e4m3(3).__x;                         // 0x44
  r[i++] = __nv_fp8_e4m3(0.0009765625).__x;              // 2^-10 (double), tie -> even 0x00
  r[i++] = __nv_fp8_e5m2(70000.0f).__x;                  // 0x7B
  r[i++] = __nv_fp8_e5m2(1.0f).__x;                      // 0x3C
  // raw half / bf16 sources
  __half_raw hr;
  hr.x = 0x1A00;                                         // 3*2^-10 -> 1.5 ulp, even -> 0x02
  r[i++] = __nv_cvt_halfraw_to_fp8(hr, __NV_SATFINITE, __NV_E4M3);
  __nv_bfloat16_raw br;
  br.x = 0x3F80;                                         // 1.0
  r[i++] = __nv_cvt_bfloat16raw_to_fp8(br, __NV_SATFINITE, __NV_E5M2);   // 0x3C
  // non-saturating mode
  r[i++] = __nv_cvt_float_to_fp8(1000.0f, __NV_NOSAT, __NV_E4M3);         // 0x7F
  r[i++] = __nv_cvt_float_to_fp8(-1e6f, __NV_NOSAT, __NV_E5M2);           // 0xFC
  // packed types
  r[i++] = __nv_fp8x2_e4m3(make_float2(1.0f, -2.0f)).__x;                // 0xC038
  r[i++] = __nv_cvt_float2_to_fp8x2(make_float2(0.0f, 1e-3f), __NV_SATFINITE, __NV_E4M3);  // 0x0100
  r[i++] = __nv_fp8x4_e4m3(make_float4(1.0f, 2.0f, 0.5f, -448.0f)).__x;  // 0xFE304038
  r[i++] = __nv_fp8x2_e5m2(__floats2half2_rn(1.0f, 65504.0f)).__x;       // 0x7B3C
  // explicit conversions out of the classes
  __nv_fp8_e4m3 v;
  v.__x = 0x7E;
  r[i++] = (unsigned)static_cast<int>(v);                // 448
  v.__x = 0x80;
  r[i++] = static_cast<bool>(v) ? 1u : 0u;               // -0 -> false
  v.__x = 0xC4;
  r[i++] = (unsigned)(static_cast<int>(v) + 100);        // -3 + 100 = 97
  int j = 0;
  v.__x = 0x01;
  fr[j++] = static_cast<float>(v);                       // 2^-9
  v.__x = 0x7F;
  fr[j++] = static_cast<float>(v);                       // NaN
  fr[j++] = __half2float(static_cast<__half>(v));        // NaN
  __nv_fp8x2_e4m3 p;
  p.__x = 0xC038;
  float2 f2 = static_cast<float2>(p);
  fr[j++] = f2.x;                                        // 1
  fr[j++] = f2.y;                                        // -2
  __nv_fp8x4_e4m3 q;
  q.__x = 0xFE304038u;
  float4 f4 = static_cast<float4>(q);
  fr[j++] = f4.z;                                        // 0.5
  fr[j++] = f4.w;                                        // -448
  __half2 hh = static_cast<__half2>(p);
  fr[j++] = __high2float(hh);                            // -2
  __nv_fp8_e5m2 w;
  w.__x = 0x01;
  fr[j++] = __bfloat162float(static_cast<__nv_bfloat16>(w));   // 2^-16
  r[NR - 1] = i;
}

int main() {
  const unsigned want[] = {0x3C00, 0xBC00, 0x1800, 0x2300, 0x5F00, 0x7FFF, 0x8000, 0x7C00, 0x7FFF, 0x7FFF, 0xC0003C00u,
                           0x7E, 0xFE, 0x7F, 0x38, 0xB0, 0x44, 0x00, 0x7B, 0x3C,
                           0x02, 0x3C,
                           0x7F, 0xFC,
                           0xC038, 0x0100, 0xFE304038u, 0x7B3C,
                           448, 0, 97};
  const int nw = sizeof(want) / sizeof(want[0]);
  const float nanv = std::numeric_limits<float>::quiet_NaN();
  const float wantf[] = {ldexpf(1.f, -9), nanv, nanv, 1.f, -2.f, 0.5f, -448.f, -2.f, ldexpf(1.f, -16)};
  const int nf = sizeof(wantf) / sizeof(wantf[0]);
  unsigned *d_r;
  float *d_f;
  cudaMalloc(&d_r, NR * sizeof(unsigned));
  cudaMalloc(&d_f, NR * sizeof(float));
  cudaMemset(d_r, 0, NR * sizeof(unsigned));
  fp8_kernel<<<1, 32>>>(d_r, d_f, nanv);
  unsigned r[NR];
  float f[NR];
  cudaMemcpy(r, d_r, sizeof(r), cudaMemcpyDeviceToHost);
  cudaMemcpy(f, d_f, sizeof(f), cudaMemcpyDeviceToHost);
  int bad = 0;
  if ((int)r[NR - 1] != nw) {
    printf("kernel produced %u results, want %d\n", r[NR - 1], nw);
    ++bad;
  }
  for (int i = 0; i < nw; ++i) {
    if (r[i] != want[i]) {
      printf("r[%d] = 0x%X, want 0x%X\n", i, r[i], want[i]);
      ++bad;
    }
  }
  for (int i = 0; i < nf; ++i) {
    const bool ok = std::isnan(wantf[i]) ? std::isnan(f[i]) : f[i] == wantf[i];
    if (!ok) {
      printf("f[%d] = %g, want %g\n", i, f[i], wantf[i]);
      ++bad;
    }
  }
  // the same conversions on the host
  if (__nv_fp8_e4m3(-1000.0f).__x != 0xFE || __nv_cvt_fp8_to_halfraw(0x07, __NV_E4M3).x != 0x2300 ||
      __nv_fp8x2_e4m3(make_float2(1.0f, -2.0f)).__x != 0xC038) {
    printf("host conversions differ\n");
    ++bad;
  }
  cudaFree(d_r);
  cudaFree(d_f);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
