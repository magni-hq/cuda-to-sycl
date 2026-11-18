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
