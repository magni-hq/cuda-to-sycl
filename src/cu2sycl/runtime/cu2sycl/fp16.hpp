// cu2sycl replacement for <cuda_fp16.h> and <cuda_bf16.h>: the storage types,
// conversions and scalar/paired arithmetic.  __half is sycl::half and
// __nv_bfloat16 is sycl::ext::oneapi::bfloat16; the paired types keep CUDA's
// layout (two adjacent elements with .x/.y members, 4-byte aligned) so code that
// reinterprets memory as half2 still works.  Paired arithmetic is computed in
// float and rounded once per element, like CUDA's non-fused intrinsics.
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include "cu2sycl/runtime.hpp"
#include <cmath>
#include <cstdint>
#include <limits>

using __half = sycl::half;
using half = sycl::half;
using __nv_bfloat16 = sycl::ext::oneapi::bfloat16;
using nv_bfloat16 = __nv_bfloat16;

namespace cu2sycl {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
// NVPTX device code: half pairs as a native <2 x half> vector, so +, -, * and
// fma lower to add/sub/mul/fma.rn.f16x2 like CUDA's half2 intrinsics.  The
// results are bit-identical to the float path below: float has 24 >= 2*11+2
// significand bits, so rounding a half +, -, * through float and then to half
// equals rounding it to half directly.
#define CU2SYCL_HALF2_NATIVE 1
typedef _Float16 half2_vec __attribute__((ext_vector_type(2)));
#endif

template <class T>
struct alignas(2 * sizeof(T)) pair2 {
  T x, y;
  pair2() = default;
  constexpr pair2(T a, T b) : x(a), y(b) {}
#ifdef CU2SYCL_HALF2_NATIVE
  static constexpr bool native = std::is_same<T, sycl::half>::value;
  static half2_vec v(pair2 a) { return __builtin_bit_cast(half2_vec, a); }
  static pair2 p(half2_vec a) { return __builtin_bit_cast(pair2, a); }
#else
  static constexpr bool native = false;
#endif
  friend pair2 operator+(pair2 a, pair2 b) {
#ifdef CU2SYCL_HALF2_NATIVE
    if constexpr (native) return p(v(a) + v(b));
#endif
    return {T(float(a.x) + float(b.x)), T(float(a.y) + float(b.y))};
  }
  friend pair2 operator-(pair2 a, pair2 b) {
#ifdef CU2SYCL_HALF2_NATIVE
    if constexpr (native) return p(v(a) - v(b));
#endif
    return {T(float(a.x) - float(b.x)), T(float(a.y) - float(b.y))};
  }
  friend pair2 operator*(pair2 a, pair2 b) {
#ifdef CU2SYCL_HALF2_NATIVE
    if constexpr (native) return p(v(a) * v(b));
#endif
    return {T(float(a.x) * float(b.x)), T(float(a.y) * float(b.y))};
  }
  friend pair2 operator/(pair2 a, pair2 b) { return {T(float(a.x) / float(b.x)), T(float(a.y) / float(b.y))}; }
  friend pair2 operator-(pair2 a) { return {T(-float(a.x)), T(-float(a.y))}; }
  pair2 &operator+=(pair2 b) { return *this = *this + b; }
  pair2 &operator-=(pair2 b) { return *this = *this - b; }
  pair2 &operator*=(pair2 b) { return *this = *this * b; }
  pair2 &operator/=(pair2 b) { return *this = *this / b; }
  friend bool operator==(pair2 a, pair2 b) { return a.x == b.x && a.y == b.y; }
  friend bool operator!=(pair2 a, pair2 b) { return !(a == b); }
};
}  // namespace cu2sycl

using __half2 = cu2sycl::pair2<sycl::half>;
using half2 = __half2;
using __nv_bfloat162 = cu2sycl::pair2<__nv_bfloat16>;
using nv_bfloat162 = __nv_bfloat162;

// Raw storage types (cuda_fp16.h / cuda_bf16.h): plain aggregates holding the
// bits, convertible to the value types like CUDA's.  The value types are SYCL
// classes, so the opposite direction is spelled with a cast helper below
// (CUDA's '__half_raw r = h;' has no equivalent here).
struct __half_raw {
  unsigned short x;
  operator sycl::half() const { return sycl::bit_cast<sycl::half>(x); }
};
struct __half2_raw {
  unsigned short x, y;
  operator __half2() const { return {sycl::bit_cast<sycl::half>(x), sycl::bit_cast<sycl::half>(y)}; }
};
struct __nv_bfloat16_raw {
  unsigned short x;
  operator __nv_bfloat16() const { return sycl::bit_cast<__nv_bfloat16>(x); }
};
struct __nv_bfloat162_raw {
  unsigned short x, y;
  operator __nv_bfloat162() const { return {sycl::bit_cast<__nv_bfloat16>(x), sycl::bit_cast<__nv_bfloat16>(y)}; }
};
namespace cu2sycl {
inline __half_raw to_raw(sycl::half a) { return {sycl::bit_cast<unsigned short>(a)}; }
inline __half2_raw to_raw(__half2 a) { return {sycl::bit_cast<unsigned short>(a.x), sycl::bit_cast<unsigned short>(a.y)}; }
inline __nv_bfloat16_raw to_raw(__nv_bfloat16 a) { return {sycl::bit_cast<unsigned short>(a)}; }
inline __nv_bfloat162_raw to_raw(__nv_bfloat162 a) {
  return {sycl::bit_cast<unsigned short>(a.x), sycl::bit_cast<unsigned short>(a.y)};
}
}  // namespace cu2sycl

#ifndef CUDART_INF_FP16
#define CUDART_INF_FP16 (sycl::half(INFINITY))
#define CUDART_ZERO_FP16 (sycl::half(0.0f))
#define CUDART_ONE_FP16 (sycl::half(1.0f))
#endif

// ---- half conversions ------------------------------------------------------
inline sycl::half __float2half(float a) { return sycl::half(a); }
inline sycl::half __float2half_rn(float a) { return sycl::half(a); }
inline sycl::half __double2half(double a) { return sycl::half(float(a)); }
inline float __half2float(sycl::half a) { return float(a); }
inline sycl::half __int2half_rn(int a) { return sycl::half(float(a)); }
inline sycl::half __uint2half_rn(unsigned a) { return sycl::half(float(a)); }
inline int __half2int_rn(sycl::half a) { return int(sycl::rint(float(a))); }
inline int __half2int_rz(sycl::half a) { return int(float(a)); }
inline unsigned short __half_as_ushort(sycl::half a) { return sycl::bit_cast<unsigned short>(a); }
inline short __half_as_short(sycl::half a) { return sycl::bit_cast<short>(a); }
inline sycl::half __ushort_as_half(unsigned short a) { return sycl::bit_cast<sycl::half>(a); }
inline sycl::half __short_as_half(short a) { return sycl::bit_cast<sycl::half>(a); }

inline __half2 make_half2(sycl::half a, sycl::half b) { return {a, b}; }
inline __half2 __halves2half2(sycl::half a, sycl::half b) { return {a, b}; }
inline __half2 __half2half2(sycl::half a) { return {a, a}; }
inline __half2 __float2half2_rn(float a) { return {sycl::half(a), sycl::half(a)}; }
inline __half2 __floats2half2_rn(float a, float b) { return {sycl::half(a), sycl::half(b)}; }
inline __half2 __float22half2_rn(float2 a) { return {sycl::half(a.x), sycl::half(a.y)}; }
inline sycl::half __low2half(__half2 a) { return a.x; }
inline sycl::half __high2half(__half2 a) { return a.y; }
inline float __low2float(__half2 a) { return float(a.x); }
inline float __high2float(__half2 a) { return float(a.y); }
inline __half2 __lows2half2(__half2 a, __half2 b) { return {a.x, b.x}; }
inline __half2 __highs2half2(__half2 a, __half2 b) { return {a.y, b.y}; }
inline __half2 __low2half2(__half2 a) { return {a.x, a.x}; }
inline __half2 __high2half2(__half2 a) { return {a.y, a.y}; }
inline __half2 __lowhigh2highlow(__half2 a) { return {a.y, a.x}; }

// ---- half arithmetic -------------------------------------------------------
inline sycl::half __hadd(sycl::half a, sycl::half b) { return a + b; }
inline sycl::half __hsub(sycl::half a, sycl::half b) { return a - b; }
inline sycl::half __hmul(sycl::half a, sycl::half b) { return a * b; }
inline sycl::half __hdiv(sycl::half a, sycl::half b) { return a / b; }
inline sycl::half __hneg(sycl::half a) { return -a; }
inline sycl::half __habs(sycl::half a) { return sycl::fabs(a); }
inline sycl::half __hfma(sycl::half a, sycl::half b, sycl::half c) { return sycl::fma(a, b, c); }
inline sycl::half __hmax(sycl::half a, sycl::half b) { return sycl::fmax(a, b); }
inline sycl::half __hmin(sycl::half a, sycl::half b) { return sycl::fmin(a, b); }
inline bool __heq(sycl::half a, sycl::half b) { return a == b; }
inline bool __hne(sycl::half a, sycl::half b) { return a != b; }
inline bool __hlt(sycl::half a, sycl::half b) { return a < b; }
inline bool __hle(sycl::half a, sycl::half b) { return a <= b; }
inline bool __hgt(sycl::half a, sycl::half b) { return a > b; }
inline bool __hge(sycl::half a, sycl::half b) { return a >= b; }
inline bool __hisnan(sycl::half a) { return sycl::isnan(a); }
inline int __hisinf(sycl::half a) { return sycl::isinf(a) ? (float(a) < 0 ? -1 : 1) : 0; }
inline sycl::half hexp(sycl::half a) { return sycl::half(sycl::exp(float(a))); }
inline sycl::half hlog(sycl::half a) { return sycl::half(sycl::log(float(a))); }
inline sycl::half hsqrt(sycl::half a) { return sycl::half(sycl::sqrt(float(a))); }
inline sycl::half hrsqrt(sycl::half a) { return sycl::half(sycl::rsqrt(float(a))); }
inline sycl::half hrcp(sycl::half a) { return sycl::half(1.0f / float(a)); }
inline sycl::half hfloor(sycl::half a) { return sycl::floor(a); }
inline sycl::half hceil(sycl::half a) { return sycl::ceil(a); }

inline __half2 __hadd2(__half2 a, __half2 b) { return a + b; }
inline __half2 __hsub2(__half2 a, __half2 b) { return a - b; }
inline __half2 __hmul2(__half2 a, __half2 b) { return a * b; }
inline __half2 __h2div(__half2 a, __half2 b) { return a / b; }
inline __half2 __hneg2(__half2 a) { return -a; }
inline __half2 __habs2(__half2 a) { return {__habs(a.x), __habs(a.y)}; }
inline __half2 __hfma2(__half2 a, __half2 b, __half2 c) {
#ifdef CU2SYCL_HALF2_NATIVE
  return __half2::p(__builtin_elementwise_fma(__half2::v(a), __half2::v(b), __half2::v(c)));
#else
  return {__hfma(a.x, b.x, c.x), __hfma(a.y, b.y, c.y)};
#endif
}
inline __half2 __hmax2(__half2 a, __half2 b) { return {__hmax(a.x, b.x), __hmax(a.y, b.y)}; }
inline __half2 __hmin2(__half2 a, __half2 b) { return {__hmin(a.x, b.x), __hmin(a.y, b.y)}; }
inline float2 __half22float2(__half2 a) { return {float(a.x), float(a.y)}; }
inline __half2 h2exp(__half2 a) { return {hexp(a.x), hexp(a.y)}; }

// ---- bfloat16 --------------------------------------------------------------
inline __nv_bfloat16 __float2bfloat16(float a) { return __nv_bfloat16(a); }
inline __nv_bfloat16 __float2bfloat16_rn(float a) { return __nv_bfloat16(a); }
inline float __bfloat162float(__nv_bfloat16 a) { return float(a); }
inline __nv_bfloat162 make_bfloat162(__nv_bfloat16 a, __nv_bfloat16 b) { return {a, b}; }
inline __nv_bfloat162 __floats2bfloat162_rn(float a, float b) { return {__nv_bfloat16(a), __nv_bfloat16(b)}; }
inline __nv_bfloat162 __float22bfloat162_rn(float2 a) { return {__nv_bfloat16(a.x), __nv_bfloat16(a.y)}; }
inline float2 __bfloat1622float2(__nv_bfloat162 a) { return {float(a.x), float(a.y)}; }
inline float __low2float(__nv_bfloat162 a) { return float(a.x); }
inline float __high2float(__nv_bfloat162 a) { return float(a.y); }
inline unsigned short __bfloat16_as_ushort(__nv_bfloat16 a) { return sycl::bit_cast<unsigned short>(a); }
inline __nv_bfloat16 __ushort_as_bfloat16(unsigned short a) { return sycl::bit_cast<__nv_bfloat16>(a); }

// ===========================================================================
// More of cuda_fp16.h / cuda_bf16.h: directed-rounding and integer
// conversions, bfloat16 arithmetic, half2/bfloat162 comparisons, saturating,
// relu and NaN-propagating variants, math functions.  Rounding follows CUDA:
// _rn nearest-even, _rz toward zero, _rd down, _ru up; conversions to integers
// saturate and give 0 for NaN, like PTX cvt.
// ===========================================================================
namespace cu2sycl {
namespace fp16x {
enum rmode { RN, RZ, RD, RU };
// the next representable 16-bit value up or down (sign bit 15, as in half and bfloat16)
template <class H> inline H step(H h, bool up) {
  unsigned short b = sycl::bit_cast<unsigned short>(h);
  if ((b & 0x7fffu) == 0) return sycl::bit_cast<H>(static_cast<unsigned short>(up ? 0x0001u : 0x8001u));
  const bool neg = (b & 0x8000u) != 0;
  b = static_cast<unsigned short>(up != neg ? b + 1 : b - 1);
  return sycl::bit_cast<H>(b);
}
// float -> H with the given rounding (H(float) rounds to nearest even)
template <class H> inline H from_float(float f, rmode m) {
  const H h = H(f);
  if (m == RN || sycl::isnan(f)) return h;
  const float g = float(h);
  if (g == f) return h;
  if (m == RZ) return sycl::fabs(g) > sycl::fabs(f) ? step(h, g < 0.0f) : h;
  if (m == RD) return g > f ? step(h, false) : h;
  return g < f ? step(h, true) : h;
}
// double -> float rounded to odd, so a second rounding to 16 bits is exact
inline float to_float_odd(double d) {
  float f = static_cast<float>(d);
  if (static_cast<double>(f) == d || sycl::isnan(d) || sycl::isinf(f)) return f;
  if (sycl::fabs(static_cast<double>(f)) > sycl::fabs(d)) f = sycl::nextafter(f, 0.0f);
  return sycl::bit_cast<float>(sycl::bit_cast<unsigned int>(f) | 1u);
}
template <class H> inline H from_double(double d, rmode m) {
  if (m == RN) return H(to_float_odd(d));
  const H h = from_float<H>(to_float_odd(d), RN);
  const double g = static_cast<double>(float(h));
  if (g == d || sycl::isnan(d)) return h;
  if (m == RZ) return sycl::fabs(g) > sycl::fabs(d) ? step(h, g < 0.0) : h;
  if (m == RD) return g > d ? step(h, false) : h;
  return g < d ? step(h, true) : h;
}
// float -> integer with rounding, saturated, NaN -> 0
template <class I> inline I to_int(float f, rmode m) {
  if (sycl::isnan(f)) return I(0);
  const float r = m == RN ? sycl::rint(f) : m == RZ ? sycl::trunc(f) : m == RD ? sycl::floor(f) : sycl::ceil(f);
  const double lo = static_cast<double>(std::numeric_limits<I>::min());
  const double hi = static_cast<double>(std::numeric_limits<I>::max());
  if (static_cast<double>(r) <= lo) return std::numeric_limits<I>::min();
  if (static_cast<double>(r) >= hi) return std::numeric_limits<I>::max();
  return static_cast<I>(r);
}
template <class H> inline H sat(H a) {
  const float f = float(a);
  return sycl::isnan(f) ? H(0.0f) : f < 0.0f ? H(0.0f) : f > 1.0f ? H(1.0f) : a;
}
template <class H> inline H relu(H a) { return float(a) < 0.0f ? H(0.0f) : a; }   // NaN stays NaN
template <class H> inline H max_nan(H a, H b) {
  if (sycl::isnan(float(a)) || sycl::isnan(float(b))) return H(NAN);
  return float(a) < float(b) ? b : a;
}
template <class H> inline H min_nan(H a, H b) {
  if (sycl::isnan(float(a)) || sycl::isnan(float(b))) return H(NAN);
  return float(b) < float(a) ? b : a;
}
}  // namespace fp16x
}  // namespace cu2sycl

#define CU2SYCL_FP16X_CONV(H, hname, Hname)                                                                     \
  inline H __float2##hname##_rz(float a) { return cu2sycl::fp16x::from_float<H>(a, cu2sycl::fp16x::RZ); }       \
  inline H __float2##hname##_rd(float a) { return cu2sycl::fp16x::from_float<H>(a, cu2sycl::fp16x::RD); }       \
  inline H __float2##hname##_ru(float a) { return cu2sycl::fp16x::from_float<H>(a, cu2sycl::fp16x::RU); }       \
  inline H __double2##hname##_rn(double a) { return cu2sycl::fp16x::from_double<H>(a, cu2sycl::fp16x::RN); }    \
  inline H __double2##hname##_rz(double a) { return cu2sycl::fp16x::from_double<H>(a, cu2sycl::fp16x::RZ); }    \
  inline H __double2##hname##_rd(double a) { return cu2sycl::fp16x::from_double<H>(a, cu2sycl::fp16x::RD); }    \
  inline H __double2##hname##_ru(double a) { return cu2sycl::fp16x::from_double<H>(a, cu2sycl::fp16x::RU); }
CU2SYCL_FP16X_CONV(sycl::half, half, Half)
CU2SYCL_FP16X_CONV(__nv_bfloat16, bfloat16, Bfloat16)
#undef CU2SYCL_FP16X_CONV
inline __nv_bfloat16 __double2bfloat16(double a) { return __double2bfloat16_rn(a); }

// half / bfloat16 <-> integers: <h>2<int>_r{n,z,d,u} and <int>2<h>_r{n,z,d,u}
#define CU2SYCL_FP16X_INT(H, hname, I, iname, skip_rn_to_h, skip_rn_rz_from_h)                                      \
  inline I __##hname##2##iname##_rd(H a) { return cu2sycl::fp16x::to_int<I>(float(a), cu2sycl::fp16x::RD); }      \
  inline I __##hname##2##iname##_ru(H a) { return cu2sycl::fp16x::to_int<I>(float(a), cu2sycl::fp16x::RU); }      \
  inline H __##iname##2##hname##_rz(I a) { return cu2sycl::fp16x::from_double<H>((double)a, cu2sycl::fp16x::RZ); } \
  inline H __##iname##2##hname##_rd(I a) { return cu2sycl::fp16x::from_double<H>((double)a, cu2sycl::fp16x::RD); } \
  inline H __##iname##2##hname##_ru(I a) { return cu2sycl::fp16x::from_double<H>((double)a, cu2sycl::fp16x::RU); }
#define CU2SYCL_FP16X_INT_RN(H, hname, I, iname)                                                                    \
  inline I __##hname##2##iname##_rn(H a) { return cu2sycl::fp16x::to_int<I>(float(a), cu2sycl::fp16x::RN); }      \
  inline I __##hname##2##iname##_rz(H a) { return cu2sycl::fp16x::to_int<I>(float(a), cu2sycl::fp16x::RZ); }
#define CU2SYCL_FP16X_INT_TO_H_RN(H, hname, I, iname)                                                               \
  inline H __##iname##2##hname##_rn(I a) { return cu2sycl::fp16x::from_double<H>((double)a, cu2sycl::fp16x::RN); }
// half: int rn/rz and int2half_rn / uint2half_rn already exist above
CU2SYCL_FP16X_INT(sycl::half, half, int, int, 1, 1)
CU2SYCL_FP16X_INT(sycl::half, half, unsigned int, uint, 1, 0)
CU2SYCL_FP16X_INT_RN(sycl::half, half, unsigned int, uint)
CU2SYCL_FP16X_INT(sycl::half, half, short, short, 0, 0)
CU2SYCL_FP16X_INT_RN(sycl::half, half, short, short)
CU2SYCL_FP16X_INT_TO_H_RN(sycl::half, half, short, short)
CU2SYCL_FP16X_INT(sycl::half, half, unsigned short, ushort, 0, 0)
CU2SYCL_FP16X_INT_RN(sycl::half, half, unsigned short, ushort)
CU2SYCL_FP16X_INT_TO_H_RN(sycl::half, half, unsigned short, ushort)
CU2SYCL_FP16X_INT(sycl::half, half, long long, ll, 0, 0)
CU2SYCL_FP16X_INT_RN(sycl::half, half, long long, ll)
CU2SYCL_FP16X_INT_TO_H_RN(sycl::half, half, long long, ll)
CU2SYCL_FP16X_INT(sycl::half, half, unsigned long long, ull, 0, 0)
CU2SYCL_FP16X_INT_RN(sycl::half, half, unsigned long long, ull)
CU2SYCL_FP16X_INT_TO_H_RN(sycl::half, half, unsigned long long, ull)
// bfloat16: all of them
CU2SYCL_FP16X_INT(__nv_bfloat16, bfloat16, int, int, 0, 0)
CU2SYCL_FP16X_INT_RN(__nv_bfloat16, bfloat16, int, int)
CU2SYCL_FP16X_INT_TO_H_RN(__nv_bfloat16, bfloat16, int, int)
CU2SYCL_FP16X_INT(__nv_bfloat16, bfloat16, unsigned int, uint, 0, 0)
CU2SYCL_FP16X_INT_RN(__nv_bfloat16, bfloat16, unsigned int, uint)
CU2SYCL_FP16X_INT_TO_H_RN(__nv_bfloat16, bfloat16, unsigned int, uint)
CU2SYCL_FP16X_INT(__nv_bfloat16, bfloat16, short, short, 0, 0)
CU2SYCL_FP16X_INT_RN(__nv_bfloat16, bfloat16, short, short)
CU2SYCL_FP16X_INT_TO_H_RN(__nv_bfloat16, bfloat16, short, short)
CU2SYCL_FP16X_INT(__nv_bfloat16, bfloat16, unsigned short, ushort, 0, 0)
CU2SYCL_FP16X_INT_RN(__nv_bfloat16, bfloat16, unsigned short, ushort)
CU2SYCL_FP16X_INT_TO_H_RN(__nv_bfloat16, bfloat16, unsigned short, ushort)
CU2SYCL_FP16X_INT(__nv_bfloat16, bfloat16, long long, ll, 0, 0)
CU2SYCL_FP16X_INT_RN(__nv_bfloat16, bfloat16, long long, ll)
CU2SYCL_FP16X_INT_TO_H_RN(__nv_bfloat16, bfloat16, long long, ll)
CU2SYCL_FP16X_INT(__nv_bfloat16, bfloat16, unsigned long long, ull, 0, 0)
CU2SYCL_FP16X_INT_RN(__nv_bfloat16, bfloat16, unsigned long long, ull)
CU2SYCL_FP16X_INT_TO_H_RN(__nv_bfloat16, bfloat16, unsigned long long, ull)
#undef CU2SYCL_FP16X_INT
#undef CU2SYCL_FP16X_INT_RN
#undef CU2SYCL_FP16X_INT_TO_H_RN
inline short __bfloat16_as_short(__nv_bfloat16 a) { return sycl::bit_cast<short>(a); }
inline __nv_bfloat16 __short_as_bfloat16(short a) { return sycl::bit_cast<__nv_bfloat16>(a); }

// ---- bfloat16 scalar arithmetic and comparisons (computed in float, rounded once) ----
inline __nv_bfloat16 __hadd(__nv_bfloat16 a, __nv_bfloat16 b) { return __nv_bfloat16(float(a) + float(b)); }
inline __nv_bfloat16 __hsub(__nv_bfloat16 a, __nv_bfloat16 b) { return __nv_bfloat16(float(a) - float(b)); }
inline __nv_bfloat16 __hmul(__nv_bfloat16 a, __nv_bfloat16 b) { return __nv_bfloat16(float(a) * float(b)); }
inline __nv_bfloat16 __hdiv(__nv_bfloat16 a, __nv_bfloat16 b) { return __nv_bfloat16(float(a) / float(b)); }
inline __nv_bfloat16 __hneg(__nv_bfloat16 a) { return sycl::bit_cast<__nv_bfloat16>(static_cast<unsigned short>(sycl::bit_cast<unsigned short>(a) ^ 0x8000u)); }
inline __nv_bfloat16 __habs(__nv_bfloat16 a) { return sycl::bit_cast<__nv_bfloat16>(static_cast<unsigned short>(sycl::bit_cast<unsigned short>(a) & 0x7fffu)); }
inline __nv_bfloat16 __hfma(__nv_bfloat16 a, __nv_bfloat16 b, __nv_bfloat16 c) {
  // a*b is exact in double, the sum is rounded once to bfloat16
  return cu2sycl::fp16x::from_double<__nv_bfloat16>(static_cast<double>(float(a)) * float(b) + float(c), cu2sycl::fp16x::RN);
}
inline __nv_bfloat16 __hmax(__nv_bfloat16 a, __nv_bfloat16 b) { return __nv_bfloat16(sycl::fmax(float(a), float(b))); }
inline __nv_bfloat16 __hmin(__nv_bfloat16 a, __nv_bfloat16 b) { return __nv_bfloat16(sycl::fmin(float(a), float(b))); }
inline bool __heq(__nv_bfloat16 a, __nv_bfloat16 b) { return float(a) == float(b); }
inline bool __hne(__nv_bfloat16 a, __nv_bfloat16 b) { return float(a) != float(b); }
inline bool __hlt(__nv_bfloat16 a, __nv_bfloat16 b) { return float(a) < float(b); }
inline bool __hle(__nv_bfloat16 a, __nv_bfloat16 b) { return float(a) <= float(b); }
inline bool __hgt(__nv_bfloat16 a, __nv_bfloat16 b) { return float(a) > float(b); }
inline bool __hge(__nv_bfloat16 a, __nv_bfloat16 b) { return float(a) >= float(b); }
inline bool __hisnan(__nv_bfloat16 a) { return sycl::isnan(float(a)); }
inline int __hisinf(__nv_bfloat16 a) { return sycl::isinf(float(a)) ? (float(a) < 0 ? -1 : 1) : 0; }

// ---- variants for both types: _rn, _sat, relu, NaN-propagating, unordered comparisons ----
#define CU2SYCL_FP16X_SCALAR(H)                                                                          \
  inline H __hadd_rn(H a, H b) { return __hadd(a, b); }                                                  \
  inline H __hsub_rn(H a, H b) { return __hsub(a, b); }                                                  \
  inline H __hmul_rn(H a, H b) { return __hmul(a, b); }                                                  \
  inline H __hadd_sat(H a, H b) { return cu2sycl::fp16x::sat(__hadd(a, b)); }                            \
  inline H __hsub_sat(H a, H b) { return cu2sycl::fp16x::sat(__hsub(a, b)); }                            \
  inline H __hmul_sat(H a, H b) { return cu2sycl::fp16x::sat(__hmul(a, b)); }                            \
  inline H __hfma_sat(H a, H b, H c) { return cu2sycl::fp16x::sat(__hfma(a, b, c)); }                    \
  inline H __hfma_relu(H a, H b, H c) { return cu2sycl::fp16x::relu(__hfma(a, b, c)); }                  \
  inline H __hmax_nan(H a, H b) { return cu2sycl::fp16x::max_nan(a, b); }                                \
  inline H __hmin_nan(H a, H b) { return cu2sycl::fp16x::min_nan(a, b); }                                \
  inline bool __hequ(H a, H b) { return !(float(a) < float(b) || float(a) > float(b)); }                 \
  inline bool __hneu(H a, H b) { return !(float(a) == float(b)); }                                       \
  inline bool __hltu(H a, H b) { return !(float(a) >= float(b)); }                                       \
  inline bool __hleu(H a, H b) { return !(float(a) > float(b)); }                                        \
  inline bool __hgtu(H a, H b) { return !(float(a) <= float(b)); }                                       \
  inline bool __hgeu(H a, H b) { return !(float(a) < float(b)); }
CU2SYCL_FP16X_SCALAR(sycl::half)
CU2SYCL_FP16X_SCALAR(__nv_bfloat16)
#undef CU2SYCL_FP16X_SCALAR

// ---- math (computed in float, rounded once) ----
#define CU2SYCL_FP16X_MATH1(H, name, expr) \
  inline H name(H a) { const float x = float(a); return H(expr); }
CU2SYCL_FP16X_MATH1(sycl::half, hsin, sycl::sin(x))
CU2SYCL_FP16X_MATH1(sycl::half, hcos, sycl::cos(x))
CU2SYCL_FP16X_MATH1(sycl::half, htanh, sycl::tanh(x))
CU2SYCL_FP16X_MATH1(sycl::half, hexp2, sycl::exp2(x))
CU2SYCL_FP16X_MATH1(sycl::half, hexp10, sycl::exp10(x))
CU2SYCL_FP16X_MATH1(sycl::half, hlog2, sycl::log2(x))
CU2SYCL_FP16X_MATH1(sycl::half, hlog10, sycl::log10(x))
CU2SYCL_FP16X_MATH1(sycl::half, htrunc, sycl::trunc(x))
CU2SYCL_FP16X_MATH1(sycl::half, hrint, sycl::rint(x))
CU2SYCL_FP16X_MATH1(__nv_bfloat16, hexp, sycl::exp(x))
CU2SYCL_FP16X_MATH1(__nv_bfloat16, hlog, sycl::log(x))
CU2SYCL_FP16X_MATH1(__nv_bfloat16, hsqrt, sycl::sqrt(x))
CU2SYCL_FP16X_MATH1(__nv_bfloat16, hrsqrt, sycl::rsqrt(x))
CU2SYCL_FP16X_MATH1(__nv_bfloat16, hrcp, 1.0f / x)
CU2SYCL_FP16X_MATH1(__nv_bfloat16, hfloor, sycl::floor(x))
CU2SYCL_FP16X_MATH1(__nv_bfloat16, hceil, sycl::ceil(x))
CU2SYCL_FP16X_MATH1(__nv_bfloat16, htrunc, sycl::trunc(x))
CU2SYCL_FP16X_MATH1(__nv_bfloat16, hrint, sycl::rint(x))
CU2SYCL_FP16X_MATH1(__nv_bfloat16, hsin, sycl::sin(x))
CU2SYCL_FP16X_MATH1(__nv_bfloat16, hcos, sycl::cos(x))
CU2SYCL_FP16X_MATH1(__nv_bfloat16, htanh, sycl::tanh(x))
CU2SYCL_FP16X_MATH1(__nv_bfloat16, hexp2, sycl::exp2(x))
CU2SYCL_FP16X_MATH1(__nv_bfloat16, hexp10, sycl::exp10(x))
CU2SYCL_FP16X_MATH1(__nv_bfloat16, hlog2, sycl::log2(x))
CU2SYCL_FP16X_MATH1(__nv_bfloat16, hlog10, sycl::log10(x))
#undef CU2SYCL_FP16X_MATH1

// ---- bfloat16 pairs: construction ----
inline __nv_bfloat162 __halves2bfloat162(__nv_bfloat16 a, __nv_bfloat16 b) { return {a, b}; }
inline __nv_bfloat162 __bfloat162bfloat162(__nv_bfloat16 a) { return {a, a}; }
inline __nv_bfloat162 __float2bfloat162_rn(float a) { return {__nv_bfloat16(a), __nv_bfloat16(a)}; }
inline __nv_bfloat16 __low2bfloat16(__nv_bfloat162 a) { return a.x; }
inline __nv_bfloat16 __high2bfloat16(__nv_bfloat162 a) { return a.y; }
inline __nv_bfloat162 __lows2bfloat162(__nv_bfloat162 a, __nv_bfloat162 b) { return {a.x, b.x}; }
inline __nv_bfloat162 __highs2bfloat162(__nv_bfloat162 a, __nv_bfloat162 b) { return {a.y, b.y}; }
inline __nv_bfloat162 __low2bfloat162(__nv_bfloat162 a) { return {a.x, a.x}; }
inline __nv_bfloat162 __high2bfloat162(__nv_bfloat162 a) { return {a.y, a.y}; }
inline __nv_bfloat162 __lowhigh2highlow(__nv_bfloat162 a) { return {a.y, a.x}; }

// ---- pairs (half2 and bfloat162): arithmetic, comparisons, math ----
#define CU2SYCL_FP16X_PAIR(H, P)                                                                                   \
  inline P __hadd2_rn(P a, P b) { return {__hadd(a.x, b.x), __hadd(a.y, b.y)}; }                                   \
  inline P __hsub2_rn(P a, P b) { return {__hsub(a.x, b.x), __hsub(a.y, b.y)}; }                                   \
  inline P __hmul2_rn(P a, P b) { return {__hmul(a.x, b.x), __hmul(a.y, b.y)}; }                                   \
  inline P __hadd2_sat(P a, P b) { return {__hadd_sat(a.x, b.x), __hadd_sat(a.y, b.y)}; }                          \
  inline P __hsub2_sat(P a, P b) { return {__hsub_sat(a.x, b.x), __hsub_sat(a.y, b.y)}; }                          \
  inline P __hmul2_sat(P a, P b) { return {__hmul_sat(a.x, b.x), __hmul_sat(a.y, b.y)}; }                          \
  inline P __hfma2_sat(P a, P b, P c) { return {__hfma_sat(a.x, b.x, c.x), __hfma_sat(a.y, b.y, c.y)}; }           \
  inline P __hfma2_relu(P a, P b, P c) { return {__hfma_relu(a.x, b.x, c.x), __hfma_relu(a.y, b.y, c.y)}; }        \
  inline P __hmax2_nan(P a, P b) { return {__hmax_nan(a.x, b.x), __hmax_nan(a.y, b.y)}; }                          \
  inline P __hmin2_nan(P a, P b) { return {__hmin_nan(a.x, b.x), __hmin_nan(a.y, b.y)}; }                          \
  inline P __heq2(P a, P b) { return {H(__heq(a.x, b.x) ? 1.0f : 0.0f), H(__heq(a.y, b.y) ? 1.0f : 0.0f)}; }       \
  inline P __hne2(P a, P b) { return {H(__hne(a.x, b.x) ? 1.0f : 0.0f), H(__hne(a.y, b.y) ? 1.0f : 0.0f)}; }       \
  inline P __hlt2(P a, P b) { return {H(__hlt(a.x, b.x) ? 1.0f : 0.0f), H(__hlt(a.y, b.y) ? 1.0f : 0.0f)}; }       \
  inline P __hle2(P a, P b) { return {H(__hle(a.x, b.x) ? 1.0f : 0.0f), H(__hle(a.y, b.y) ? 1.0f : 0.0f)}; }       \
  inline P __hgt2(P a, P b) { return {H(__hgt(a.x, b.x) ? 1.0f : 0.0f), H(__hgt(a.y, b.y) ? 1.0f : 0.0f)}; }       \
  inline P __hge2(P a, P b) { return {H(__hge(a.x, b.x) ? 1.0f : 0.0f), H(__hge(a.y, b.y) ? 1.0f : 0.0f)}; }       \
  inline P __hequ2(P a, P b) { return {H(__hequ(a.x, b.x) ? 1.0f : 0.0f), H(__hequ(a.y, b.y) ? 1.0f : 0.0f)}; }    \
  inline P __hneu2(P a, P b) { return {H(__hneu(a.x, b.x) ? 1.0f : 0.0f), H(__hneu(a.y, b.y) ? 1.0f : 0.0f)}; }    \
  inline P __hltu2(P a, P b) { return {H(__hltu(a.x, b.x) ? 1.0f : 0.0f), H(__hltu(a.y, b.y) ? 1.0f : 0.0f)}; }    \
  inline P __hleu2(P a, P b) { return {H(__hleu(a.x, b.x) ? 1.0f : 0.0f), H(__hleu(a.y, b.y) ? 1.0f : 0.0f)}; }    \
  inline P __hgtu2(P a, P b) { return {H(__hgtu(a.x, b.x) ? 1.0f : 0.0f), H(__hgtu(a.y, b.y) ? 1.0f : 0.0f)}; }    \
  inline P __hgeu2(P a, P b) { return {H(__hgeu(a.x, b.x) ? 1.0f : 0.0f), H(__hgeu(a.y, b.y) ? 1.0f : 0.0f)}; }    \
  inline bool __hbeq2(P a, P b) { return __heq(a.x, b.x) && __heq(a.y, b.y); }                                     \
  inline bool __hbne2(P a, P b) { return __hne(a.x, b.x) && __hne(a.y, b.y); }                                     \
  inline bool __hblt2(P a, P b) { return __hlt(a.x, b.x) && __hlt(a.y, b.y); }                                     \
  inline bool __hble2(P a, P b) { return __hle(a.x, b.x) && __hle(a.y, b.y); }                                     \
  inline bool __hbgt2(P a, P b) { return __hgt(a.x, b.x) && __hgt(a.y, b.y); }                                     \
  inline bool __hbge2(P a, P b) { return __hge(a.x, b.x) && __hge(a.y, b.y); }                                     \
  inline bool __hbequ2(P a, P b) { return __hequ(a.x, b.x) && __hequ(a.y, b.y); }                                  \
  inline bool __hbneu2(P a, P b) { return __hneu(a.x, b.x) && __hneu(a.y, b.y); }                                  \
  inline bool __hbltu2(P a, P b) { return __hltu(a.x, b.x) && __hltu(a.y, b.y); }                                  \
  inline bool __hbleu2(P a, P b) { return __hleu(a.x, b.x) && __hleu(a.y, b.y); }                                  \
  inline bool __hbgtu2(P a, P b) { return __hgtu(a.x, b.x) && __hgtu(a.y, b.y); }                                  \
  inline bool __hbgeu2(P a, P b) { return __hgeu(a.x, b.x) && __hgeu(a.y, b.y); }                                  \
  inline P __hisnan2(P a) { return {H(__hisnan(a.x) ? 1.0f : 0.0f), H(__hisnan(a.y) ? 1.0f : 0.0f)}; }              \
  inline P h2log(P a) { return {hlog(a.x), hlog(a.y)}; }                                                           \
  inline P h2log2(P a) { return {hlog2(a.x), hlog2(a.y)}; }                                                        \
  inline P h2log10(P a) { return {hlog10(a.x), hlog10(a.y)}; }                                                     \
  inline P h2exp2(P a) { return {hexp2(a.x), hexp2(a.y)}; }                                                        \
  inline P h2exp10(P a) { return {hexp10(a.x), hexp10(a.y)}; }                                                     \
  inline P h2sqrt(P a) { return {hsqrt(a.x), hsqrt(a.y)}; }                                                        \
  inline P h2rsqrt(P a) { return {hrsqrt(a.x), hrsqrt(a.y)}; }                                                     \
  inline P h2rcp(P a) { return {hrcp(a.x), hrcp(a.y)}; }                                                           \
  inline P h2sin(P a) { return {hsin(a.x), hsin(a.y)}; }                                                           \
  inline P h2cos(P a) { return {hcos(a.x), hcos(a.y)}; }                                                           \
  inline P h2tanh(P a) { return {htanh(a.x), htanh(a.y)}; }                                                        \
  inline P h2floor(P a) { return {hfloor(a.x), hfloor(a.y)}; }                                                     \
  inline P h2ceil(P a) { return {hceil(a.x), hceil(a.y)}; }                                                        \
  inline P h2trunc(P a) { return {htrunc(a.x), htrunc(a.y)}; }                                                     \
  inline P h2rint(P a) { return {hrint(a.x), hrint(a.y)}; }
CU2SYCL_FP16X_PAIR(sycl::half, __half2)
CU2SYCL_FP16X_PAIR(__nv_bfloat16, __nv_bfloat162)
#undef CU2SYCL_FP16X_PAIR

// bfloat162 arithmetic (half2's exist above)
inline __nv_bfloat162 __hadd2(__nv_bfloat162 a, __nv_bfloat162 b) { return {__hadd(a.x, b.x), __hadd(a.y, b.y)}; }
inline __nv_bfloat162 __hsub2(__nv_bfloat162 a, __nv_bfloat162 b) { return {__hsub(a.x, b.x), __hsub(a.y, b.y)}; }
inline __nv_bfloat162 __hmul2(__nv_bfloat162 a, __nv_bfloat162 b) { return {__hmul(a.x, b.x), __hmul(a.y, b.y)}; }
inline __nv_bfloat162 __h2div(__nv_bfloat162 a, __nv_bfloat162 b) { return {__hdiv(a.x, b.x), __hdiv(a.y, b.y)}; }
inline __nv_bfloat162 __hneg2(__nv_bfloat162 a) { return {__hneg(a.x), __hneg(a.y)}; }
inline __nv_bfloat162 __habs2(__nv_bfloat162 a) { return {__habs(a.x), __habs(a.y)}; }
inline __nv_bfloat162 __hfma2(__nv_bfloat162 a, __nv_bfloat162 b, __nv_bfloat162 c) {
  return {__hfma(a.x, b.x, c.x), __hfma(a.y, b.y, c.y)};
}
inline __nv_bfloat162 __hmax2(__nv_bfloat162 a, __nv_bfloat162 b) { return {__hmax(a.x, b.x), __hmax(a.y, b.y)}; }
inline __nv_bfloat162 __hmin2(__nv_bfloat162 a, __nv_bfloat162 b) { return {__hmin(a.x, b.x), __hmin(a.y, b.y)}; }
inline __nv_bfloat162 h2exp(__nv_bfloat162 a) { return {hexp(a.x), hexp(a.y)}; }
