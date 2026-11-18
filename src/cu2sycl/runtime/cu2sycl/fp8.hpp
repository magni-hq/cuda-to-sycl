// cu2sycl replacement for <cuda_fp8.h>.  fp8 values are stored as bytes in the
// E4M3 ("fn": no infinities, 0x7F = NaN) and E5M2 encodings and converted with
// round-to-nearest-even like CUDA: results below half the smallest subnormal
// become zero, and overflow saturates to the largest finite value with
// __NV_SATFINITE (NaN / infinity with __NV_NOSAT).  fp8 -> half is exact: an
// E4M3 NaN becomes the canonical half NaN 0x7FFF and an E5M2 byte is the high
// byte of the half.  half / bf16 sources are widened to float first, as in
// CUDA's software path, so results are bit-identical on every device.
#pragma once
#include "cu2sycl/fp16.hpp"
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

typedef unsigned char __nv_fp8_storage_t;
typedef unsigned short __nv_fp8x2_storage_t;
typedef unsigned int __nv_fp8x4_storage_t;
enum __nv_saturation_t { __NV_NOSAT, __NV_SATFINITE };
enum __nv_fp8_interpretation_t { __NV_E4M3, __NV_E5M2 };

namespace cu2sycl {
inline __nv_fp8_storage_t cvt_to_fp8(double x, __nv_saturation_t sat, __nv_fp8_interpretation_t fmt) {
  const int mbits = fmt == __NV_E4M3 ? 3 : 2;            // stored mantissa bits
  const int bias = fmt == __NV_E4M3 ? 7 : 15;
  const unsigned maxnorm = fmt == __NV_E4M3 ? 0x7Eu : 0x7Bu;
  const unsigned overflow = sat == __NV_SATFINITE ? maxnorm : (fmt == __NV_E4M3 ? 0x7Fu : 0x7Cu);

  std::uint64_t bits;
  std::memcpy(&bits, &x, sizeof bits);
  const unsigned sign = (unsigned)(bits >> 63) << 7;
  const int dexp = (int)((bits >> 52) & 0x7FF);
  const std::uint64_t dman = bits & ((std::uint64_t(1) << 52) - 1);
  if (dexp == 0x7FF)                                       // NaN / infinity
    return (unsigned char)(sign | (dman ? 0x7Fu : overflow));
  if (dexp == 0)                                           // zero / double subnormal
    return (unsigned char)sign;

  // |x| = M * 2^(e - 52) with a 53-bit integer significand M
  const std::uint64_t M = dman | (std::uint64_t(1) << 52);
  const int e = dexp - 1023;
  const int emin = 1 - bias;                               // smallest normal exponent
  const int eq = (e > emin ? e : emin) - mbits;            // exponent of the result's quantum
  const int rshift = eq - (e - 52);                        // >= 50 for every finite double
  std::uint64_t r;
  if (rshift >= 64) {
    r = 0;
  } else {
    r = M >> rshift;
    const std::uint64_t rem = M & ((std::uint64_t(1) << rshift) - 1);
    const std::uint64_t half = std::uint64_t(1) << (rshift - 1);
    if (rem > half || (rem == half && (r & 1))) ++r;       // round to nearest even
  }
  if (r == 0) return (unsigned char)sign;

  unsigned enc;
  if (r < (std::uint64_t(1) << mbits)) {
    enc = (unsigned)r;                                     // subnormal (exponent field 0)
  } else {
    int qe = eq;
    if (r == (std::uint64_t(2) << mbits)) {                // rounding carried into the exponent
      r >>= 1;
      ++qe;
    }
    const int exp_field = qe + mbits + bias;
    if (exp_field > 31) return (unsigned char)(sign | overflow);
    enc = ((unsigned)exp_field << mbits) | (unsigned)(r - (std::uint64_t(1) << mbits));
  }
  if (enc > maxnorm) enc = overflow;
  return (unsigned char)(sign | enc);
}
}  // namespace cu2sycl

// sm_89+ NVPTX: the conversions CUDA's cuda_fp8.hpp does in hardware there
// (cvt.rn.satfinite.{e4m3x2,e5m2x2}.{f32,f16x2}, cvt.rn.f16x2.{e4m3x2,e5m2x2});
// the software path above runs through double, which is 1/64 rate on Ada.
#if CU2SYCL_PTX && defined(__SYCL_CUDA_ARCH__) && __SYCL_CUDA_ARCH__ >= 890
#define CU2SYCL_PTX_FP8 1
#else
#define CU2SYCL_PTX_FP8 0
#endif
namespace cu2sycl {
#if CU2SYCL_PTX_FP8
// lo -> low byte, hi -> high byte (PTX: the first source goes to the upper half)
inline unsigned short ptx_cvt_f32x2_to_fp8x2(float lo, float hi, __nv_fp8_interpretation_t fmt) {
  unsigned short r;
  if (fmt == __NV_E4M3)
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  else
    asm("cvt.rn.satfinite.e5m2x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
inline unsigned short ptx_cvt_f16x2_to_fp8x2(unsigned int h2, __nv_fp8_interpretation_t fmt) {
  unsigned short r;
  if (fmt == __NV_E4M3)
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2));
  else
    asm("cvt.rn.satfinite.e5m2x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2));
  return r;
}
inline unsigned int ptx_cvt_fp8x2_to_f16x2(unsigned short x, __nv_fp8_interpretation_t fmt) {
  unsigned int r;
  if (fmt == __NV_E4M3)
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(x));
  else
    asm("cvt.rn.f16x2.e5m2x2 %0, %1;" : "=r"(r) : "h"(x));
  return r;
}
#endif
}  // namespace cu2sycl

inline __nv_fp8_storage_t __nv_cvt_float_to_fp8(float x, __nv_saturation_t sat, __nv_fp8_interpretation_t fmt) {
#if CU2SYCL_PTX_FP8
  if (sat == __NV_SATFINITE) return (__nv_fp8_storage_t)(cu2sycl::ptx_cvt_f32x2_to_fp8x2(x, 0.f, fmt) & 0xFFu);
#endif
  return cu2sycl::cvt_to_fp8((double)x, sat, fmt);
}
inline __nv_fp8_storage_t __nv_cvt_double_to_fp8(double x, __nv_saturation_t sat, __nv_fp8_interpretation_t fmt) {
  return cu2sycl::cvt_to_fp8(x, sat, fmt);
}

inline __nv_fp8x2_storage_t __nv_cvt_double2_to_fp8x2(double2 x, __nv_saturation_t sat, __nv_fp8_interpretation_t fmt) {
  return (__nv_fp8x2_storage_t)(cu2sycl::cvt_to_fp8(x.x, sat, fmt) | (cu2sycl::cvt_to_fp8(x.y, sat, fmt) << 8));
}
inline __nv_fp8x2_storage_t __nv_cvt_float2_to_fp8x2(float2 x, __nv_saturation_t sat, __nv_fp8_interpretation_t fmt) {
#if CU2SYCL_PTX_FP8
  if (sat == __NV_SATFINITE) return cu2sycl::ptx_cvt_f32x2_to_fp8x2(x.x, x.y, fmt);
#endif
  return (__nv_fp8x2_storage_t)(cu2sycl::cvt_to_fp8((double)x.x, sat, fmt) |
                                (cu2sycl::cvt_to_fp8((double)x.y, sat, fmt) << 8));
}
inline __nv_fp8_storage_t __nv_cvt_halfraw_to_fp8(__half_raw x, __nv_saturation_t sat, __nv_fp8_interpretation_t fmt) {
#if CU2SYCL_PTX_FP8
  if (sat == __NV_SATFINITE) return (__nv_fp8_storage_t)(cu2sycl::ptx_cvt_f16x2_to_fp8x2(x.x, fmt) & 0xFFu);
#endif
  return cu2sycl::cvt_to_fp8((double)float(sycl::half(x)), sat, fmt);
}
inline __nv_fp8x2_storage_t __nv_cvt_halfraw2_to_fp8x2(__half2_raw x, __nv_saturation_t sat,
                                                      __nv_fp8_interpretation_t fmt) {
#if CU2SYCL_PTX_FP8
  if (sat == __NV_SATFINITE)
    return cu2sycl::ptx_cvt_f16x2_to_fp8x2((unsigned)x.x | ((unsigned)x.y << 16), fmt);
#endif
  return (__nv_fp8x2_storage_t)(__nv_cvt_halfraw_to_fp8(__half_raw{x.x}, sat, fmt) |
                                (__nv_cvt_halfraw_to_fp8(__half_raw{x.y}, sat, fmt) << 8));
}
inline __nv_fp8_storage_t __nv_cvt_bfloat16raw_to_fp8(__nv_bfloat16_raw x, __nv_saturation_t sat,
                                                      __nv_fp8_interpretation_t fmt) {
  const std::uint32_t bits = (std::uint32_t)x.x << 16;     // bf16 -> float is a shift
  float f;
  std::memcpy(&f, &bits, sizeof f);
  return cu2sycl::cvt_to_fp8((double)f, sat, fmt);
}
inline __nv_fp8x2_storage_t __nv_cvt_bfloat16raw2_to_fp8x2(__nv_bfloat162_raw x, __nv_saturation_t sat,
                                                          __nv_fp8_interpretation_t fmt) {
  return (__nv_fp8x2_storage_t)(__nv_cvt_bfloat16raw_to_fp8(__nv_bfloat16_raw{x.x}, sat, fmt) |
                                (__nv_cvt_bfloat16raw_to_fp8(__nv_bfloat16_raw{x.y}, sat, fmt) << 8));
}

inline __half_raw __nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t x, __nv_fp8_interpretation_t fmt) {
#if CU2SYCL_PTX_FP8
  return {(unsigned short)(cu2sycl::ptx_cvt_fp8x2_to_f16x2((unsigned short)x, fmt) & 0xFFFFu)};
#endif
  if (fmt == __NV_E5M2) {
    // e5m2 is the top byte of a half, except NaN: the hardware conversion
    // (cvt.rn.f16x2.e5m2x2) returns the canonical half NaN 0x7FFF
    if (((unsigned)x & 0x7Fu) > 0x7Cu) return {(unsigned short)0x7FFFu};
    return {(unsigned short)((unsigned)x << 8)};
  }
  const unsigned sign = ((unsigned)x & 0x80u) << 8;
  const unsigned absx = (unsigned)x & 0x7Fu;
  if (absx == 0x7Fu) return {(unsigned short)0x7FFFu};    // NaN -> canonical half NaN (sign dropped)
  const unsigned e = absx >> 3;
  unsigned m = absx & 7u;
  if (e == 0) {
    if (m == 0) return {(unsigned short)sign};
    int ex = 1 - 7;                                         // subnormal (m/8) * 2^-6: normalise
    while (!(m & 8u)) {
      m <<= 1;
      --ex;
    }
    return {(unsigned short)(sign | (unsigned)(ex + 15) << 10 | (m & 7u) << 7)};
  }
  return {(unsigned short)(sign | (e - 7 + 15) << 10 | m << 7)};
}
inline __half2_raw __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t x, __nv_fp8_interpretation_t fmt) {
#if CU2SYCL_PTX_FP8
  const unsigned int r = cu2sycl::ptx_cvt_fp8x2_to_f16x2(x, fmt);
  return {(unsigned short)(r & 0xFFFFu), (unsigned short)(r >> 16)};
#endif
  return {__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)(x & 0xFFu), fmt).x,
          __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)(x >> 8), fmt).x};
}

namespace cu2sycl {
inline float fp8_to_float(__nv_fp8_storage_t x, __nv_fp8_interpretation_t fmt) {
  return float(sycl::half(__nv_cvt_fp8_to_halfraw(x, fmt)));
}
inline float2 fp8x2_to_float2(__nv_fp8x2_storage_t x, __nv_fp8_interpretation_t fmt) {
  return {fp8_to_float((__nv_fp8_storage_t)(x & 0xFFu), fmt), fp8_to_float((__nv_fp8_storage_t)(x >> 8), fmt)};
}
// Integer conversions truncate toward zero like CUDA's (__half2int_rz & co.):
// NaN -> 0, values outside the destination range clamp to it.
template <class I>
inline I fp8_to_int(__nv_fp8_storage_t x, __nv_fp8_interpretation_t fmt) {
  const float f = fp8_to_float(x, fmt);
  if (f != f) return 0;
  const float lo = (float)std::numeric_limits<I>::min(), hi = (float)std::numeric_limits<I>::max();
  return f <= lo ? std::numeric_limits<I>::min() : (f >= hi ? std::numeric_limits<I>::max() : (I)f);
}

// The scalar / x2 / x4 classes of one interpretation (CUDA's __nv_fp8_e4m3,
// __nv_fp8x2_e4m3, ...): the storage member __x and explicit conversions, all
// saturating to the largest finite value like CUDA's constructors.
template <__nv_fp8_interpretation_t F>
struct fp8 {
  __nv_fp8_storage_t __x;
  fp8() = default;
  explicit fp8(const sycl::half f) { __x = __nv_cvt_halfraw_to_fp8(to_raw(f), __NV_SATFINITE, F); }
  explicit fp8(const __nv_bfloat16 f) { __x = __nv_cvt_bfloat16raw_to_fp8(to_raw(f), __NV_SATFINITE, F); }
  explicit fp8(const float f) { __x = cvt_to_fp8((double)f, __NV_SATFINITE, F); }
  explicit fp8(const double f) { __x = cvt_to_fp8(f, __NV_SATFINITE, F); }
  template <class I, std::enable_if_t<std::is_integral_v<I>, int> = 0>
  explicit fp8(const I v) {
    // 8/16/32-bit integers go through float, 64-bit ones through double
    __x = sizeof(I) > 4 ? cvt_to_fp8((double)v, __NV_SATFINITE, F)
                        : cvt_to_fp8((double)(float)v, __NV_SATFINITE, F);
  }
  explicit operator sycl::half() const { return sycl::half(__nv_cvt_fp8_to_halfraw(__x, F)); }
  explicit operator float() const { return fp8_to_float(__x, F); }
  explicit operator double() const { return (double)fp8_to_float(__x, F); }
  explicit operator __nv_bfloat16() const { return __nv_bfloat16(fp8_to_float(__x, F)); }  // exact
  explicit operator bool() const { return (__x & 0x7Fu) != 0; }
  template <class I, std::enable_if_t<std::is_integral_v<I> && !std::is_same_v<I, bool>, int> = 0>
  explicit operator I() const { return fp8_to_int<I>(__x, F); }
};

template <__nv_fp8_interpretation_t F>
struct fp8x2 {
  __nv_fp8x2_storage_t __x;
  fp8x2() = default;
  explicit fp8x2(const __half2 f) { __x = __nv_cvt_halfraw2_to_fp8x2(to_raw(f), __NV_SATFINITE, F); }
  explicit fp8x2(const __nv_bfloat162 f) { __x = __nv_cvt_bfloat16raw2_to_fp8x2(to_raw(f), __NV_SATFINITE, F); }
  explicit fp8x2(const float2 f) { __x = __nv_cvt_float2_to_fp8x2(f, __NV_SATFINITE, F); }
  explicit fp8x2(const double2 f) { __x = __nv_cvt_double2_to_fp8x2(f, __NV_SATFINITE, F); }
  explicit operator __half2() const { return __half2(__nv_cvt_fp8x2_to_halfraw2(__x, F)); }
  explicit operator float2() const { return fp8x2_to_float2(__x, F); }
};

template <__nv_fp8_interpretation_t F>
struct fp8x4 {
  __nv_fp8x4_storage_t __x;
  fp8x4() = default;
  explicit fp8x4(const __half2 lo, const __half2 hi) {
    __x = (__nv_fp8x4_storage_t)__nv_cvt_halfraw2_to_fp8x2(to_raw(lo), __NV_SATFINITE, F) |
          (__nv_fp8x4_storage_t)__nv_cvt_halfraw2_to_fp8x2(to_raw(hi), __NV_SATFINITE, F) << 16;
  }
  explicit fp8x4(const __nv_bfloat162 lo, const __nv_bfloat162 hi) {
    __x = (__nv_fp8x4_storage_t)__nv_cvt_bfloat16raw2_to_fp8x2(to_raw(lo), __NV_SATFINITE, F) |
          (__nv_fp8x4_storage_t)__nv_cvt_bfloat16raw2_to_fp8x2(to_raw(hi), __NV_SATFINITE, F) << 16;
  }
  explicit fp8x4(const float4 f) {
    __x = (__nv_fp8x4_storage_t)__nv_cvt_float2_to_fp8x2(float2{f.x, f.y}, __NV_SATFINITE, F) |
          (__nv_fp8x4_storage_t)__nv_cvt_float2_to_fp8x2(float2{f.z, f.w}, __NV_SATFINITE, F) << 16;
  }
  explicit fp8x4(const double4 f) {
    __x = (__nv_fp8x4_storage_t)__nv_cvt_double2_to_fp8x2(double2{f.x, f.y}, __NV_SATFINITE, F) |
          (__nv_fp8x4_storage_t)__nv_cvt_double2_to_fp8x2(double2{f.z, f.w}, __NV_SATFINITE, F) << 16;
  }
  explicit operator float4() const {
    const float2 lo = fp8x2_to_float2((__nv_fp8x2_storage_t)(__x & 0xFFFFu), F);
    const float2 hi = fp8x2_to_float2((__nv_fp8x2_storage_t)(__x >> 16), F);
    return {lo.x, lo.y, hi.x, hi.y};
  }
};
}  // namespace cu2sycl

typedef cu2sycl::fp8<__NV_E4M3> __nv_fp8_e4m3;
typedef cu2sycl::fp8<__NV_E5M2> __nv_fp8_e5m2;
typedef cu2sycl::fp8x2<__NV_E4M3> __nv_fp8x2_e4m3;
typedef cu2sycl::fp8x2<__NV_E5M2> __nv_fp8x2_e5m2;
typedef cu2sycl::fp8x4<__NV_E4M3> __nv_fp8x4_e4m3;
typedef cu2sycl::fp8x4<__NV_E5M2> __nv_fp8x4_e5m2;
