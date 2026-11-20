// cu2sycl replacement for <cuda_fp16.h> and <cuda_bf16.h>: the storage types,
// conversions (all rounding modes), scalar and paired arithmetic, comparisons,
// math functions, bit casts and atomics.  __half is sycl::half and
// __nv_bfloat16 derives from sycl::ext::oneapi::bfloat16; the paired types keep CUDA's
// layout (two adjacent elements with .x/.y members, 4-byte aligned) so code that
// reinterprets memory as half2 still works.
//
// Rounding follows CUDA's documentation:
//  - +, -, *, / are computed in float and rounded once to the 16-bit type.
//    float has 24 >= 2p+2 significand bits for both half (p=11) and bfloat16
//    (p=8), so that equals rounding the exact result directly (what the
//    add/sub/mul.rn.f16 and fma.rn.bf16 instructions do).
//  - fma is rounded once from the exact a*b+c (integer arithmetic on the
//    host/CPU path, fma.rn.f16 / fma.rn.bf16 instructions on NVPTX).
//  - directed-rounding conversions (_rz/_rd/_ru), double and 64-bit integer
//    sources are rounded once from the exact value.
//  - math functions (hexp, h2log, ...) are computed in float and rounded once;
//    CUDA uses approximate instructions there, so results may differ in the
//    last bit.
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include "cu2sycl/runtime.hpp"
#include <climits>
#include <limits>
#include <utility>
#include <cmath>
#include <cstdint>
#include <type_traits>

using __half = sycl::half;
using half = sycl::half;
using nv_half = __half;

#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
// NVPTX device code: half pairs as a native <2 x half> vector, so +, -, * and
// fma lower to add/sub/mul/fma.rn.f16x2 like CUDA's half2 intrinsics.  The
// results are bit-identical to the float path below.
#define CU2SYCL_HALF2_NATIVE 1
#if defined(__SYCL_CUDA_ARCH__) && __SYCL_CUDA_ARCH__ >= 800
// sm_80+: bfloat16 scalars and pairs through fma.rn.bf16 / fma.rn.bf16x2
// (CUDA's own lowering of __hadd/__hsub/__hmul and their x2 forms before sm_90).
#define CU2SYCL_BF16X2_NATIVE 1
#endif
#endif

// __nv_bfloat16: sycl::ext::oneapi::bfloat16 (same 2-byte layout, conversions,
// comparisons and SYCL interop, through the base class) with CUDA's own
// operators for two bfloat16 operands: +, -, * as one fma.rn.bf16 on sm_80+
// (a*1+b, b*-1+a, a*b+-0, cuda_bf16.hpp's sm_8x sequences) and / as CUDA's
// __internal_device_hdiv (div.approx.f32 with operand scaling).  Each result
// is the exactly rounded value, as SYCL's float-based operators give, so only
// the instruction count changes.  Mixed bfloat16/float expressions (ambiguous
// in CUDA) keep the base class's operators.
struct __nv_bfloat16 : sycl::ext::oneapi::bfloat16 {
  using base = sycl::ext::oneapi::bfloat16;
  using base::base;
  __nv_bfloat16() = default;
  __nv_bfloat16(const base &b) : base(b) {}

  static unsigned short bits_(const __nv_bfloat16 &v) { return sycl::bit_cast<unsigned short>(v); }
  static __nv_bfloat16 from_bits_(unsigned short b) { return sycl::bit_cast<__nv_bfloat16>(b); }
#ifdef CU2SYCL_BF16X2_NATIVE
  static __nv_bfloat16 fma_(unsigned short a, unsigned short b, unsigned short c) {
    unsigned short r;
    asm("fma.rn.bf16 %0, %1, %2, %3;" : "=h"(r) : "h"(a), "h"(b), "h"(c));
    return from_bits_(r);
  }
#endif
  friend __nv_bfloat16 operator+(const __nv_bfloat16 &a, const __nv_bfloat16 &b) {
#ifdef CU2SYCL_BF16X2_NATIVE
    return fma_(bits_(a), 0x3f80, bits_(b));
#else
    return __nv_bfloat16(float(a) + float(b));
#endif
  }
  friend __nv_bfloat16 operator-(const __nv_bfloat16 &a, const __nv_bfloat16 &b) {
#ifdef CU2SYCL_BF16X2_NATIVE
    return fma_(bits_(b), 0xbf80, bits_(a));
#else
    return __nv_bfloat16(float(a) - float(b));
#endif
  }
  friend __nv_bfloat16 operator*(const __nv_bfloat16 &a, const __nv_bfloat16 &b) {
#ifdef CU2SYCL_BF16X2_NATIVE
    return fma_(bits_(a), bits_(b), 0x8000);
#else
    return __nv_bfloat16(float(a) * float(b));
#endif
  }
  friend __nv_bfloat16 operator/(const __nv_bfloat16 &a, const __nv_bfloat16 &b) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
    const float af = float(a);
    float bf = float(b), r;
    const bool big = sycl::fabs(bf) >= 0x1p126f;
    if (big) bf *= 0.25f;
    asm("div.approx.f32 %0, %1, %2;" : "=f"(r) : "f"(af), "f"(bf));
    if (big) r = sycl::fma(r, 0.25f, -0.0f);
    return __nv_bfloat16(r);
#else
    return __nv_bfloat16(float(a) / float(b));
#endif
  }
  friend __nv_bfloat16 &operator+=(__nv_bfloat16 &a, const __nv_bfloat16 &b) { return a = a + b; }
  friend __nv_bfloat16 &operator-=(__nv_bfloat16 &a, const __nv_bfloat16 &b) { return a = a - b; }
  friend __nv_bfloat16 &operator*=(__nv_bfloat16 &a, const __nv_bfloat16 &b) { return a = a * b; }
  friend __nv_bfloat16 &operator/=(__nv_bfloat16 &a, const __nv_bfloat16 &b) { return a = a / b; }
  friend __nv_bfloat16 operator-(const __nv_bfloat16 &a) {
#ifdef CU2SYCL_BF16X2_NATIVE
    unsigned short r;
    asm("neg.bf16 %0, %1;" : "=h"(r) : "h"(bits_(a)));
    return from_bits_(r);
#else
    return from_bits_(bits_(a) ^ 0x8000);
#endif
  }
  friend __nv_bfloat16 operator+(const __nv_bfloat16 &a) { return a; }
  // comparisons of two __nv_bfloat16 (the base class's mixed-type templates
  // would otherwise be ambiguous for a derived operand on both sides)
  friend bool operator==(const __nv_bfloat16 &a, const __nv_bfloat16 &b) { return float(a) == float(b); }
  friend bool operator!=(const __nv_bfloat16 &a, const __nv_bfloat16 &b) { return float(a) != float(b); }
  friend bool operator<(const __nv_bfloat16 &a, const __nv_bfloat16 &b) { return float(a) < float(b); }
  friend bool operator<=(const __nv_bfloat16 &a, const __nv_bfloat16 &b) { return float(a) <= float(b); }
  friend bool operator>(const __nv_bfloat16 &a, const __nv_bfloat16 &b) { return float(a) > float(b); }
  friend bool operator>=(const __nv_bfloat16 &a, const __nv_bfloat16 &b) { return float(a) >= float(b); }
};
static_assert(sizeof(__nv_bfloat16) == 2 && std::is_standard_layout_v<__nv_bfloat16> &&
                  std::is_trivially_copyable_v<__nv_bfloat16>,
              "__nv_bfloat16 must keep the 2-byte bfloat16 layout");
using nv_bfloat16 = __nv_bfloat16;
namespace std {
template <>
struct numeric_limits<__nv_bfloat16> : numeric_limits<sycl::ext::oneapi::bfloat16> {};
}  // namespace std

namespace cu2sycl {
#ifdef CU2SYCL_HALF2_NATIVE
typedef _Float16 half2_vec __attribute__((ext_vector_type(2)));
#endif

namespace fp16_detail {
using bf16 = ::__nv_bfloat16;
template <class T>
inline constexpr bool is16 = std::is_same_v<T, sycl::half> || std::is_same_v<T, bf16>;

template <class T> inline std::uint16_t bits(T v) { return sycl::bit_cast<std::uint16_t>(v); }
template <class T> inline T from_bits(std::uint16_t b) { return sycl::bit_cast<T>(b); }

// format parameters: significand bits (with the hidden bit), exponent range
template <class T> struct fmt;
template <> struct fmt<sycl::half> {
  static constexpr int P = 11, Emin = -14, Emax = 15, bias = 15;
  static constexpr std::uint16_t inf = 0x7c00, maxf = 0x7bff, nan = 0x7fff;
};
template <> struct fmt<bf16> {
  static constexpr int P = 8, Emin = -126, Emax = 127, bias = 127;
  static constexpr std::uint16_t inf = 0x7f80, maxf = 0x7f7f, nan = 0x7fff;
};

enum rmode { rn, rz, rd, ru };

inline int bitlen(std::uint64_t m) { return 64 - __builtin_clzll(m); }  // m != 0

// (-1)^neg * mant * 2^exp rounded once to T with mode m (finite input)
template <class T>
inline T round_exact(bool neg, std::uint64_t mant, int exp, rmode m) {
  using F = fmt<T>;
  constexpr int P = F::P;
  const std::uint16_t s = neg ? 0x8000 : 0;
  if (mant == 0) return from_bits<T>(s);
  const int te = exp + bitlen(mant) - 1;
  int qe = (te > F::Emin ? te : F::Emin) - (P - 1);
  const int sh = qe - exp;
  std::uint64_t n;
  if (sh <= 0) {
    n = mant << -sh;
  } else {
    bool gt, eq, nz;
    if (sh >= 64) {
      n = 0; gt = false; eq = false; nz = true;
    } else {
      n = mant >> sh;
      const std::uint64_t rem = mant & ((1ull << sh) - 1), hlf = 1ull << (sh - 1);
      gt = rem > hlf; eq = rem == hlf; nz = rem != 0;
    }
    bool inc = false;
    switch (m) {
    case rn: inc = gt || (eq && (n & 1)); break;
    case rz: break;
    case ru: inc = nz && !neg; break;
    case rd: inc = nz && neg; break;
    }
    n += inc;
  }
  if (n >> P) { n >>= 1; ++qe; }
  if (qe + P - 1 > F::Emax) {
    const bool to_inf = m == rn || (m == ru && !neg) || (m == rd && neg);
    return from_bits<T>(s | (to_inf ? F::inf : F::maxf));
  }
  const unsigned ef = (n >> (P - 1)) ? unsigned(qe + P - 1 + F::bias) : 0u;
  return from_bits<T>(std::uint16_t(s | (ef << (P - 1)) | (unsigned(n) & ((1u << (P - 1)) - 1))));
}

struct parts { bool neg; std::uint64_t mant; int exp; bool special; };
inline parts split(float f) {
  const std::uint32_t u = sycl::bit_cast<std::uint32_t>(f);
  const unsigned e = (u >> 23) & 255, m = u & 0x7fffff;
  if (e == 255) return {bool(u >> 31), m, 0, true};
  if (e == 0) return {bool(u >> 31), m, -149, false};
  return {bool(u >> 31), m | 0x800000u, int(e) - 150, false};
}
inline parts split(double f) {
  const std::uint64_t u = sycl::bit_cast<std::uint64_t>(f);
  const unsigned e = unsigned(u >> 52) & 2047;
  const std::uint64_t m = u & ((1ull << 52) - 1);
  if (e == 2047) return {bool(u >> 63), m, 0, true};
  if (e == 0) return {bool(u >> 63), m, -1074, false};
  return {bool(u >> 63), m | (1ull << 52), int(e) - 1075, false};
}
template <class T, class F>
inline T from_fp(F f, rmode m) {
  const parts p = split(f);
  if (p.special) return from_bits<T>(p.mant ? fmt<T>::nan : std::uint16_t((p.neg ? 0x8000 : 0) | fmt<T>::inf));
  return round_exact<T>(p.neg, p.mant, p.exp, m);
}
template <class T, class I>
inline T from_int(I v, rmode m) {
  if constexpr (sizeof(I) <= 4) {
    if (m == rn) {
#if defined(__SYCL_DEVICE_ONLY__)
      if constexpr (std::is_same_v<T, sycl::half>)
        // one sitofp/uitofp to f16: cvt.rn.f16.{s,u}32 (I2F.F16), as nvcc emits
        return sycl::bit_cast<T>(static_cast<_Float16>(v));
#endif
      // |v| <= 2^24 converts to float exactly, so the one float -> T rounding is
      // the correctly rounded result (two instructions instead of the generic
      // 64-bit path below)
      const std::int64_t w = static_cast<std::int64_t>(v);
      if (w >= -(std::int64_t(1) << 24) && w <= (std::int64_t(1) << 24)) return T(float(v));
    }
  }
  if constexpr (std::is_signed_v<I>) {
    const bool neg = v < 0;
    const std::uint64_t a = neg ? 0ull - std::uint64_t(std::int64_t(v)) : std::uint64_t(v);
    return round_exact<T>(neg, a, 0, m);
  } else {
    return round_exact<T>(false, std::uint64_t(v), 0, m);
  }
}
// round-to-nearest float -> T (the common case: a single conversion instruction)
template <class T> inline T round_rn(float f) { return T(f); }

// 16-bit -> integer with CUDA's saturation; NaN -> nan_val
template <class I, class T>
inline I to_int(T v, rmode m, I nan_val = 0) {
  const float f = float(v);
  if (bits_isnan(f)) return nan_val;
  float r;
  switch (m) {
  case rn: r = sycl::rint(f); break;
  case rz: r = sycl::trunc(f); break;
  case rd: r = sycl::floor(f); break;
  default: r = sycl::ceil(f); break;
  }
  using L = std::numeric_limits<I>;
  if (r <= float(L::min())) return L::min();
  if (r >= float(L::max())) return L::max();
  return I(r);
}

// a*b+c rounded once (round-to-nearest-even)
template <class T>
inline T fma_exact(T a, T b, T c) {
  const float fa = float(a), fb = float(b), fc = float(c);
  const parts pa = split(fa), pb = split(fb), pc = split(fc);
  if (pa.special || pb.special || pc.special) return T(fa * fb + fc);  // inf/nan propagate
  bool np = pa.neg != pb.neg, nc = pc.neg;
  std::uint64_t mp = pa.mant * pb.mant, mc = pc.mant;
  int ep = pa.exp + pb.exp, ec = pc.exp;
  if (mp == 0 && mc == 0) return from_bits<T>((np && nc) ? 0x8000 : 0);
  if (mp == 0) return c;
  if (mc == 0) return round_exact<T>(np, mp, ep, rn);
  // align both significands to bit 61, add with a sticky bit
  const int sp = 61 - (bitlen(mp) - 1), sc = 61 - (bitlen(mc) - 1);
  mp <<= sp; ep -= sp; mc <<= sc; ec -= sc;
  if (ep < ec) { std::swap(mp, mc); std::swap(ep, ec); std::swap(np, nc); }
  const int d = ep - ec;
  if (d >= 63) mc = 1;
  else if (d > 0) mc = (mc >> d) | ((mc & ((1ull << d) - 1)) != 0);
  std::uint64_t r;
  bool nr;
  if (np == nc) { r = mp + mc; nr = np; }
  else if (mp >= mc) { r = mp - mc; nr = np; }
  else { r = mc - mp; nr = nc; }
  if (r == 0) return from_bits<T>(0);
  return round_exact<T>(nr, r, ep, rn);
}

template <class T> inline bool isnan16(T v) { return (bits(v) & 0x7fff) > fmt<T>::inf; }
template <class T> inline T canon_nan() { return from_bits<T>(fmt<T>::nan); }

// ---- scalar operations shared by __half and __nv_bfloat16 ----------------
template <class T> inline T add(T a, T b) {
#ifdef CU2SYCL_HALF2_NATIVE
  if constexpr (std::is_same_v<T, sycl::half>) return a + b;
#endif
  if constexpr (std::is_same_v<T, bf16>) return a + b;  // __nv_bfloat16's CUDA operators
  return round_rn<T>(float(a) + float(b));
}
template <class T> inline T sub(T a, T b) {
#ifdef CU2SYCL_HALF2_NATIVE
  if constexpr (std::is_same_v<T, sycl::half>) return a - b;
#endif
  if constexpr (std::is_same_v<T, bf16>) return a - b;  // __nv_bfloat16's CUDA operators
  return round_rn<T>(float(a) - float(b));
}
template <class T> inline T mul(T a, T b) {
#ifdef CU2SYCL_HALF2_NATIVE
  if constexpr (std::is_same_v<T, sycl::half>) return a * b;
#endif
  if constexpr (std::is_same_v<T, bf16>) return a * b;  // __nv_bfloat16's CUDA operators
  return round_rn<T>(float(a) * float(b));
}
template <class T> inline T div(T a, T b) {
  if constexpr (std::is_same_v<T, bf16>) return a / b;  // CUDA's __hdiv sequence
  return round_rn<T>(float(a) / float(b));
}
template <class T> inline T fma(T a, T b, T c) {
#ifdef CU2SYCL_HALF2_NATIVE
  if constexpr (std::is_same_v<T, sycl::half>) return sycl::fma(a, b, c);
#endif
#ifdef CU2SYCL_BF16X2_NATIVE
  if constexpr (std::is_same_v<T, bf16>) {
    unsigned short r;
    asm("fma.rn.bf16 %0, %1, %2, %3;" : "=h"(r) : "h"(bits(a)), "h"(bits(b)), "h"(bits(c)));
    return from_bits<T>(r);
  }
#endif
  return fma_exact(a, b, c);
}
#ifdef CU2SYCL_BF16X2_NATIVE
// sm_80+ bfloat16: CUDA's neg/abs/max/min.bf16 instructions
#define CU2SYCL_BF16_ASM1(INS, a)   ([&] { unsigned short r_; asm(INS " %0, %1;" : "=h"(r_) : "h"(bits(a))); return from_bits<bf16>(r_); }())
#define CU2SYCL_BF16_ASM2(INS, a, b)   ([&] { unsigned short r_; asm(INS " %0, %1, %2;" : "=h"(r_) : "h"(bits(a)), "h"(bits(b))); return from_bits<bf16>(r_); }())
#endif
template <class T> inline T neg(T a) {
#ifdef CU2SYCL_BF16X2_NATIVE
  if constexpr (std::is_same_v<T, bf16>) return CU2SYCL_BF16_ASM1("neg.bf16", a);
#endif
  return from_bits<T>(bits(a) ^ 0x8000);
}
template <class T> inline T abs(T a) {
#ifdef CU2SYCL_BF16X2_NATIVE
  if constexpr (std::is_same_v<T, bf16>) return CU2SYCL_BF16_ASM1("abs.bf16", a);
#endif
  return from_bits<T>(bits(a) & 0x7fff);
}
template <class T> inline T sat(T a) {  // clamp to [0, 1], NaN and -0 -> +0
  if (isnan16(a)) return from_bits<T>(0);
  const float f = float(a);
  return f <= 0.0f ? from_bits<T>(0) : (f > 1.0f ? T(1.0f) : a);
}
template <class T> inline T relu(T a) {  // negative -> 0, NaN -> canonical NaN
  if (isnan16(a)) return canon_nan<T>();
  return float(a) < 0.0f ? from_bits<T>(0) : a;
}
// CUDA __hmax/__hmin: a NaN operand yields the other one; +0 > -0
template <class T> inline T vmax(T a, T b, bool nan_prop) {
#ifdef CU2SYCL_BF16X2_NATIVE
  if constexpr (std::is_same_v<T, bf16>)
    return nan_prop ? CU2SYCL_BF16_ASM2("max.NaN.bf16", a, b) : CU2SYCL_BF16_ASM2("max.bf16", a, b);
#endif
  const bool na = isnan16(a), nb = isnan16(b);
  if (na || nb) return (nan_prop || (na && nb)) ? canon_nan<T>() : (na ? b : a);
  const float fa = float(a), fb = float(b);
  if (fa == fb) return (bits(a) & 0x8000) ? b : a;
  return fa > fb ? a : b;
}
template <class T> inline T vmin(T a, T b, bool nan_prop) {
#ifdef CU2SYCL_BF16X2_NATIVE
  if constexpr (std::is_same_v<T, bf16>)
    return nan_prop ? CU2SYCL_BF16_ASM2("min.NaN.bf16", a, b) : CU2SYCL_BF16_ASM2("min.bf16", a, b);
#endif
  const bool na = isnan16(a), nb = isnan16(b);
  if (na || nb) return (nan_prop || (na && nb)) ? canon_nan<T>() : (na ? b : a);
  const float fa = float(a), fb = float(b);
  if (fa == fb) return (bits(a) & 0x8000) ? a : b;
  return fa < fb ? a : b;
}
enum cmp { eq, ne, lt, le, gt, ge, equ, neu, ltu, leu, gtu, geu };
// The conversion to float is exact and keeps NaN, so each comparison is one
// ordered (x < y is false for a NaN) or unordered (!(x >= y)) float compare
// -- one setp, with no separate NaN tests on the 16-bit patterns.  Under
// -ffast-math (no NaNs assumed) the patterns are tested, as nvcc's 16-bit
// setp keeps NaN semantics with --use_fast_math.
template <class T> inline bool compare(T a, T b, cmp c) {
#ifdef __FAST_MATH__
  const bool un = isnan16(a) || isnan16(b);
  const float x = float(a), y = float(b);
  switch (c) {
  case eq: return !un && x == y;
  case ne: return !un && x != y;
  case lt: return !un && x < y;
  case le: return !un && x <= y;
  case gt: return !un && x > y;
  case ge: return !un && x >= y;
  case equ: return un || x == y;
  case neu: return un || x != y;
  case ltu: return un || x < y;
  case leu: return un || x <= y;
  case gtu: return un || x > y;
  default: return un || x >= y;
  }
#else
  const float x = float(a), y = float(b);
  switch (c) {
  case eq: return x == y;
  case ne: return x < y || x > y;
  case lt: return x < y;
  case le: return x <= y;
  case gt: return x > y;
  case ge: return x >= y;
  case equ: return !(x < y || x > y);
  case neu: return x != y;
  case ltu: return !(x >= y);
  case leu: return !(x > y);
  case gtu: return !(x <= y);
  default: return !(x < y);
  }
#endif
}
}  // namespace fp16_detail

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
#ifdef CU2SYCL_BF16X2_NATIVE
  static constexpr bool native_bf = std::is_same<T, ::__nv_bfloat16>::value;
  static unsigned u(pair2 a) { return __builtin_bit_cast(unsigned, a); }
  static pair2 q(unsigned a) { return __builtin_bit_cast(pair2, a); }
  static pair2 bfma(unsigned a, unsigned b, unsigned c) {
    unsigned r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return q(r);
  }
#endif
  friend pair2 operator+(pair2 a, pair2 b) {
#ifdef CU2SYCL_HALF2_NATIVE
    if constexpr (native) return p(v(a) + v(b));
#endif
#ifdef CU2SYCL_BF16X2_NATIVE
    if constexpr (native_bf) return bfma(u(a), 0x3f803f80u, u(b));
#endif
    return {fp16_detail::add(a.x, b.x), fp16_detail::add(a.y, b.y)};
  }
  friend pair2 operator-(pair2 a, pair2 b) {
#ifdef CU2SYCL_HALF2_NATIVE
    if constexpr (native) return p(v(a) - v(b));
#endif
#ifdef CU2SYCL_BF16X2_NATIVE
    if constexpr (native_bf) return bfma(u(b), 0xbf80bf80u, u(a));
#endif
    return {fp16_detail::sub(a.x, b.x), fp16_detail::sub(a.y, b.y)};
  }
  friend pair2 operator*(pair2 a, pair2 b) {
#ifdef CU2SYCL_HALF2_NATIVE
    if constexpr (native) return p(v(a) * v(b));
#endif
#ifdef CU2SYCL_BF16X2_NATIVE
    if constexpr (native_bf) return bfma(u(a), u(b), 0x80008000u);
#endif
    return {fp16_detail::mul(a.x, b.x), fp16_detail::mul(a.y, b.y)};
  }
  friend pair2 operator/(pair2 a, pair2 b) { return {fp16_detail::div(a.x, b.x), fp16_detail::div(a.y, b.y)}; }
  friend pair2 operator-(pair2 a) { return {fp16_detail::neg(a.x), fp16_detail::neg(a.y)}; }
  friend pair2 operator+(pair2 a) { return a; }
  pair2 &operator+=(pair2 b) { return *this = *this + b; }
  pair2 &operator-=(pair2 b) { return *this = *this - b; }
  pair2 &operator*=(pair2 b) { return *this = *this * b; }
  pair2 &operator/=(pair2 b) { return *this = *this / b; }
  pair2 &operator++() { return *this = *this + pair2(T(1.0f), T(1.0f)); }
  pair2 &operator--() { return *this = *this - pair2(T(1.0f), T(1.0f)); }
  // CUDA's half2/bfloat162 comparison operators hold for both halves
  friend bool operator==(pair2 a, pair2 b) { return a.x == b.x && a.y == b.y; }
  friend bool operator!=(pair2 a, pair2 b) {
    using namespace fp16_detail;
    return compare(a.x, b.x, ne) && compare(a.y, b.y, ne);
  }
  friend bool operator<(pair2 a, pair2 b) { return a.x < b.x && a.y < b.y; }
  friend bool operator<=(pair2 a, pair2 b) { return a.x <= b.x && a.y <= b.y; }
  friend bool operator>(pair2 a, pair2 b) { return a.x > b.x && a.y > b.y; }
  friend bool operator>=(pair2 a, pair2 b) { return a.x >= b.x && a.y >= b.y; }
};

// __ldg on a pair: one 32-bit read-only load
template <class T>
inline pair2<T> ldg(const pair2<T> *p) {
  return sycl::bit_cast<pair2<T>>(ldg(reinterpret_cast<const unsigned int *>(p)));
}
}  // namespace cu2sycl

using __half2 = cu2sycl::pair2<sycl::half>;
using half2 = __half2;
using nv_half2 = __half2;
using __nv_bfloat162 = cu2sycl::pair2<__nv_bfloat16>;
using nv_bfloat162 = __nv_bfloat162;

// Raw storage types (cuda_fp16.h / cuda_bf16.h): plain aggregates holding the
// bits, convertible to the value types like CUDA's.  The value types are SYCL
// classes, so the opposite direction is a converting constructor of the raw
// type ('__half_raw r = h;', '__half_raw(h)'), plus the cu2sycl::to_raw helper.
struct __half_raw {
  unsigned short x;
  __half_raw() = default;
  constexpr __half_raw(unsigned short v) : x(v) {}
  __half_raw(sycl::half h) : x(sycl::bit_cast<unsigned short>(h)) {}
  operator sycl::half() const { return sycl::bit_cast<sycl::half>(x); }
};
struct __half2_raw {
  unsigned short x, y;
  __half2_raw() = default;
  constexpr __half2_raw(unsigned short a, unsigned short b) : x(a), y(b) {}
  __half2_raw(__half2 h) : x(sycl::bit_cast<unsigned short>(h.x)), y(sycl::bit_cast<unsigned short>(h.y)) {}
  operator __half2() const { return {sycl::bit_cast<sycl::half>(x), sycl::bit_cast<sycl::half>(y)}; }
};
struct __nv_bfloat16_raw {
  unsigned short x;
  __nv_bfloat16_raw() = default;
  constexpr __nv_bfloat16_raw(unsigned short v) : x(v) {}
  __nv_bfloat16_raw(__nv_bfloat16 h) : x(sycl::bit_cast<unsigned short>(h)) {}
  operator __nv_bfloat16() const { return sycl::bit_cast<__nv_bfloat16>(x); }
};
struct __nv_bfloat162_raw {
  unsigned short x, y;
  __nv_bfloat162_raw() = default;
  constexpr __nv_bfloat162_raw(unsigned short a, unsigned short b) : x(a), y(b) {}
  __nv_bfloat162_raw(__nv_bfloat162 h) : x(sycl::bit_cast<unsigned short>(h.x)), y(sycl::bit_cast<unsigned short>(h.y)) {}
  operator __nv_bfloat162() const { return {sycl::bit_cast<__nv_bfloat16>(x), sycl::bit_cast<__nv_bfloat16>(y)}; }
};
namespace cu2sycl {
inline __half_raw to_raw(sycl::half a) { return {sycl::bit_cast<unsigned short>(a)}; }
inline __half2_raw to_raw(__half2 a) { return {sycl::bit_cast<unsigned short>(a.x), sycl::bit_cast<unsigned short>(a.y)}; }
inline __nv_bfloat16_raw to_raw(__nv_bfloat16 a) { return {sycl::bit_cast<unsigned short>(a)}; }
inline __nv_bfloat162_raw to_raw(__nv_bfloat162 a) {
  return {sycl::bit_cast<unsigned short>(a.x), sycl::bit_cast<unsigned short>(a.y)};
}
// __hadd: the integer halving add (translator rewrites __hadd -> cu2sycl::hadd)
// also names the 16-bit float add
inline sycl::half hadd(sycl::half a, sycl::half b) { return fp16_detail::add(a, b); }
inline __nv_bfloat16 hadd(__nv_bfloat16 a, __nv_bfloat16 b) { return fp16_detail::add(a, b); }

// atomicAdd on the 16-bit types and pairs (runtime.hpp's atomic_add hook)
template <class T>
struct custom_atomic<T, std::enable_if_t<fp16_detail::is16<T> || std::is_same_v<T, __half2> ||
                                         std::is_same_v<T, __nv_bfloat162>>> {
  static constexpr bool value = true;
  template <sycl::access::address_space S, sycl::memory_scope Sc>
  static T add(T *p, T v) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__) && defined(__SYCL_CUDA_ARCH__)
    if constexpr (std::is_same_v<T, sycl::half> && __SYCL_CUDA_ARCH__ >= 700) {
      unsigned short r;
      CU2SYCL_PTX_SCOPED(Sc, "add.noftz.f16 %0, [%1], %2;", : "=h"(r) : "l"(p), "h"(fp16_detail::bits(v)))
      return fp16_detail::from_bits<T>(r);
    } else if constexpr (std::is_same_v<T, __half2> && __SYCL_CUDA_ARCH__ >= 700) {
      unsigned r;
      CU2SYCL_PTX_SCOPED(Sc, "add.noftz.f16x2 %0, [%1], %2;", : "=r"(r) : "l"(p), "r"(sycl::bit_cast<unsigned>(v)))
      return sycl::bit_cast<T>(r);
    } else if constexpr (std::is_same_v<T, __nv_bfloat16> && __SYCL_CUDA_ARCH__ >= 900) {
      unsigned short r;
      CU2SYCL_PTX_SCOPED(Sc, "add.noftz.bf16 %0, [%1], %2;", : "=h"(r) : "l"(p), "h"(fp16_detail::bits(v)))
      return fp16_detail::from_bits<T>(r);
    } else if constexpr (std::is_same_v<T, __nv_bfloat162> && __SYCL_CUDA_ARCH__ >= 900) {
      unsigned r;
      CU2SYCL_PTX_SCOPED(Sc, "add.noftz.bf16x2 %0, [%1], %2;", : "=r"(r) : "l"(p), "r"(sycl::bit_cast<unsigned>(v)))
      return sycl::bit_cast<T>(r);
    } else
#endif
    {
      // compare-exchange on the aligned 32-bit word holding the value
      const std::uintptr_t a = reinterpret_cast<std::uintptr_t>(p);
      auto w = aref<S, Sc>(reinterpret_cast<unsigned int *>(a & ~std::uintptr_t(3)));
      unsigned int old = w.load();
      for (;;) {
        unsigned int nw;
        T cur;
        if constexpr (sizeof(T) == 2) {
          const int sh = (a & 2) ? 16 : 0;
          cur = fp16_detail::from_bits<T>(std::uint16_t(old >> sh));
          nw = (old & ~(0xffffu << sh)) | (unsigned(fp16_detail::bits(fp16_detail::add(cur, v))) << sh);
        } else {
          cur = sycl::bit_cast<T>(old);
          nw = sycl::bit_cast<unsigned int>(cur + v);
        }
        if (w.compare_exchange_weak(old, nw)) return cur;
      }
    }
  }
};
}  // namespace cu2sycl

#ifndef CUDART_INF_FP16
#define CUDART_INF_FP16 (sycl::bit_cast<sycl::half>((unsigned short)0x7c00u))
#define CUDART_NAN_FP16 (sycl::bit_cast<sycl::half>((unsigned short)0x7fffu))
#define CUDART_MIN_DENORM_FP16 (sycl::bit_cast<sycl::half>((unsigned short)0x0001u))
#define CUDART_MAX_NORMAL_FP16 (sycl::bit_cast<sycl::half>((unsigned short)0x7bffu))
#define CUDART_NEG_ZERO_FP16 (sycl::bit_cast<sycl::half>((unsigned short)0x8000u))
#define CUDART_ZERO_FP16 (sycl::bit_cast<sycl::half>((unsigned short)0x0000u))
#define CUDART_ONE_FP16 (sycl::bit_cast<sycl::half>((unsigned short)0x3c00u))
#endif
#ifndef CUDART_INF_BF16
#define CUDART_INF_BF16 (sycl::bit_cast<__nv_bfloat16>((unsigned short)0x7f80u))
#define CUDART_NAN_BF16 (sycl::bit_cast<__nv_bfloat16>((unsigned short)0x7fffu))
#define CUDART_MIN_DENORM_BF16 (sycl::bit_cast<__nv_bfloat16>((unsigned short)0x0001u))
#define CUDART_MAX_NORMAL_BF16 (sycl::bit_cast<__nv_bfloat16>((unsigned short)0x7f7fu))
#define CUDART_NEG_ZERO_BF16 (sycl::bit_cast<__nv_bfloat16>((unsigned short)0x8000u))
#define CUDART_ZERO_BF16 (sycl::bit_cast<__nv_bfloat16>((unsigned short)0x0000u))
#define CUDART_ONE_BF16 (sycl::bit_cast<__nv_bfloat16>((unsigned short)0x3f80u))
#endif

// ---- conversions -----------------------------------------------------------
#define CU2SYCL_FP16_CVT(T, TN, FN)                                                                         \
  inline T __float2##FN(float a) { return T(a); }                                                         \
  inline T __float2##FN##_rn(float a) { return T(a); }                                                    \
  inline T __float2##FN##_rz(float a) { return cu2sycl::fp16_detail::from_fp<T>(a, cu2sycl::fp16_detail::rz); } \
  inline T __float2##FN##_rd(float a) { return cu2sycl::fp16_detail::from_fp<T>(a, cu2sycl::fp16_detail::rd); } \
  inline T __float2##FN##_ru(float a) { return cu2sycl::fp16_detail::from_fp<T>(a, cu2sycl::fp16_detail::ru); } \
  inline T __double2##FN(double a) { return cu2sycl::fp16_detail::from_fp<T>(a, cu2sycl::fp16_detail::rn); }   \
  inline float __##TN##2float(T a) { return float(a); }
CU2SYCL_FP16_CVT(sycl::half, half, half)
CU2SYCL_FP16_CVT(__nv_bfloat16, bfloat16, bfloat16)
#undef CU2SYCL_FP16_CVT

// integer <-> 16-bit, all rounding modes.  CUDA saturates out-of-range values;
// NaN becomes 0 (0x8000000000000000 for the 64-bit forms).
#define CU2SYCL_FP16_INT_MODE(T, TN, FN, I, IN, MODE, NANV)                                       \
  inline I __##TN##2##IN##_##MODE(T a) {                                                           \
    return cu2sycl::fp16_detail::to_int<I>(a, cu2sycl::fp16_detail::MODE, (I)(NANV));             \
  }                                                                                                \
  inline T __##IN##2##FN##_##MODE(I a) { return cu2sycl::fp16_detail::from_int<T>(a, cu2sycl::fp16_detail::MODE); }
#define CU2SYCL_FP16_INT(T, TN, FN, I, IN, NANV)        \
  CU2SYCL_FP16_INT_MODE(T, TN, FN, I, IN, rn, NANV)     \
  CU2SYCL_FP16_INT_MODE(T, TN, FN, I, IN, rz, NANV)     \
  CU2SYCL_FP16_INT_MODE(T, TN, FN, I, IN, rd, NANV)     \
  CU2SYCL_FP16_INT_MODE(T, TN, FN, I, IN, ru, NANV)
#define CU2SYCL_FP16_INTS(T, TN, FN)                                       \
  CU2SYCL_FP16_INT(T, TN, FN, int, int, 0)                                 \
  CU2SYCL_FP16_INT(T, TN, FN, unsigned int, uint, 0)                       \
  CU2SYCL_FP16_INT(T, TN, FN, short, short, 0)                             \
  CU2SYCL_FP16_INT(T, TN, FN, unsigned short, ushort, 0)                   \
  CU2SYCL_FP16_INT(T, TN, FN, long long, ll, 0x8000000000000000ull)        \
  CU2SYCL_FP16_INT(T, TN, FN, unsigned long long, ull, 0x8000000000000000ull) \
  inline signed char __##TN##2char_rz(T a) { return cu2sycl::fp16_detail::to_int<signed char>(a, cu2sycl::fp16_detail::rz); } \
  inline unsigned char __##TN##2uchar_rz(T a) {                            \
    return cu2sycl::fp16_detail::to_int<unsigned char>(a, cu2sycl::fp16_detail::rz);              \
  }
CU2SYCL_FP16_INTS(sycl::half, half, half)
CU2SYCL_FP16_INTS(__nv_bfloat16, bfloat16, bfloat16)
#undef CU2SYCL_FP16_INTS
#undef CU2SYCL_FP16_INT
#undef CU2SYCL_FP16_INT_MODE

inline unsigned short __half_as_ushort(sycl::half a) { return sycl::bit_cast<unsigned short>(a); }
inline short __half_as_short(sycl::half a) { return sycl::bit_cast<short>(a); }
inline sycl::half __ushort_as_half(unsigned short a) { return sycl::bit_cast<sycl::half>(a); }
inline sycl::half __short_as_half(short a) { return sycl::bit_cast<sycl::half>(a); }
inline unsigned short __bfloat16_as_ushort(__nv_bfloat16 a) { return sycl::bit_cast<unsigned short>(a); }
inline short __bfloat16_as_short(__nv_bfloat16 a) { return sycl::bit_cast<short>(a); }
inline __nv_bfloat16 __ushort_as_bfloat16(unsigned short a) { return sycl::bit_cast<__nv_bfloat16>(a); }
inline __nv_bfloat16 __short_as_bfloat16(short a) { return sycl::bit_cast<__nv_bfloat16>(a); }

// ---- pairs: construction and lane access -----------------------------------
inline __half2 make_half2(sycl::half a, sycl::half b) { return {a, b}; }
inline __half2 __halves2half2(sycl::half a, sycl::half b) { return {a, b}; }
inline __half2 __half2half2(sycl::half a) { return {a, a}; }
// two floats -> a rounded pair: sm_80+ packs both in one cvt.rn.{f16,bf16}x2.f32
// (CUDA's lowering; the high half comes from the first operand)
namespace cu2sycl::fp16_detail {
template <class T>
inline pair2<T> floats2pair_rn(float lo, float hi) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__) && defined(__SYCL_CUDA_ARCH__) && __SYCL_CUDA_ARCH__ >= 800
  unsigned r;
  if constexpr (std::is_same_v<T, sycl::half>) asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  else asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return sycl::bit_cast<pair2<T>>(r);
#else
  return {T(lo), T(hi)};
#endif
}
}  // namespace cu2sycl::fp16_detail
inline __half2 __float2half2_rn(float a) { return cu2sycl::fp16_detail::floats2pair_rn<sycl::half>(a, a); }
inline __half2 __floats2half2_rn(float a, float b) { return cu2sycl::fp16_detail::floats2pair_rn<sycl::half>(a, b); }
inline __half2 __float22half2_rn(float2 a) { return cu2sycl::fp16_detail::floats2pair_rn<sycl::half>(a.x, a.y); }
inline float2 __half22float2(__half2 a) { return {float(a.x), float(a.y)}; }
inline sycl::half __low2half(__half2 a) { return a.x; }
inline sycl::half __high2half(__half2 a) { return a.y; }
inline __half2 __lows2half2(__half2 a, __half2 b) { return {a.x, b.x}; }
inline __half2 __highs2half2(__half2 a, __half2 b) { return {a.y, b.y}; }
inline __half2 __low2half2(__half2 a) { return {a.x, a.x}; }
inline __half2 __high2half2(__half2 a) { return {a.y, a.y}; }

inline __nv_bfloat162 make_bfloat162(__nv_bfloat16 a, __nv_bfloat16 b) { return {a, b}; }
inline __nv_bfloat162 __halves2bfloat162(__nv_bfloat16 a, __nv_bfloat16 b) { return {a, b}; }
inline __nv_bfloat162 __bfloat162bfloat162(__nv_bfloat16 a) { return {a, a}; }
inline __nv_bfloat162 __float2bfloat162_rn(float a) { return cu2sycl::fp16_detail::floats2pair_rn<__nv_bfloat16>(a, a); }
inline __nv_bfloat162 __floats2bfloat162_rn(float a, float b) {
  return cu2sycl::fp16_detail::floats2pair_rn<__nv_bfloat16>(a, b);
}
inline __nv_bfloat162 __float22bfloat162_rn(float2 a) {
  return cu2sycl::fp16_detail::floats2pair_rn<__nv_bfloat16>(a.x, a.y);
}
inline float2 __bfloat1622float2(__nv_bfloat162 a) { return {float(a.x), float(a.y)}; }
inline __nv_bfloat16 __low2bfloat16(__nv_bfloat162 a) { return a.x; }
inline __nv_bfloat16 __high2bfloat16(__nv_bfloat162 a) { return a.y; }
inline __nv_bfloat162 __lows2bfloat162(__nv_bfloat162 a, __nv_bfloat162 b) { return {a.x, b.x}; }
inline __nv_bfloat162 __highs2bfloat162(__nv_bfloat162 a, __nv_bfloat162 b) { return {a.y, b.y}; }
inline __nv_bfloat162 __low2bfloat162(__nv_bfloat162 a) { return {a.x, a.x}; }
inline __nv_bfloat162 __high2bfloat162(__nv_bfloat162 a) { return {a.y, a.y}; }

// overloaded for both pair types
#define CU2SYCL_FP16_PAIR_LANES(P)                                     \
  inline float __low2float(P a) { return float(a.x); }                 \
  inline float __high2float(P a) { return float(a.y); }                \
  inline P __lowhigh2highlow(P a) { return {a.y, a.x}; }
CU2SYCL_FP16_PAIR_LANES(__half2)
CU2SYCL_FP16_PAIR_LANES(__nv_bfloat162)
#undef CU2SYCL_FP16_PAIR_LANES

// ---- arithmetic, comparisons and math, for __half and __nv_bfloat16 --------
inline __half2 __hfma2(__half2 a, __half2 b, __half2 c) {
#ifdef CU2SYCL_HALF2_NATIVE
  return __half2::p(__builtin_elementwise_fma(__half2::v(a), __half2::v(b), __half2::v(c)));
#else
  return {cu2sycl::fp16_detail::fma(a.x, b.x, c.x), cu2sycl::fp16_detail::fma(a.y, b.y, c.y)};
#endif
}
inline __nv_bfloat162 __hfma2(__nv_bfloat162 a, __nv_bfloat162 b, __nv_bfloat162 c) {
#ifdef CU2SYCL_BF16X2_NATIVE
  return __nv_bfloat162::bfma(__nv_bfloat162::u(a), __nv_bfloat162::u(b), __nv_bfloat162::u(c));
#else
  return {cu2sycl::fp16_detail::fma(a.x, b.x, c.x), cu2sycl::fp16_detail::fma(a.y, b.y, c.y)};
#endif
}

#define CU2SYCL_FP16_OPS(T, P)                                                                             \
  inline T __hadd(T a, T b) { return cu2sycl::fp16_detail::add(a, b); }                                  \
  inline T __hsub(T a, T b) { return cu2sycl::fp16_detail::sub(a, b); }                                  \
  inline T __hmul(T a, T b) { return cu2sycl::fp16_detail::mul(a, b); }                                  \
  inline T __hdiv(T a, T b) { return cu2sycl::fp16_detail::div(a, b); }                                  \
  inline T __hadd_rn(T a, T b) { return cu2sycl::fp16_detail::add(a, b); }                               \
  inline T __hsub_rn(T a, T b) { return cu2sycl::fp16_detail::sub(a, b); }                               \
  inline T __hmul_rn(T a, T b) { return cu2sycl::fp16_detail::mul(a, b); }                               \
  inline T __hadd_sat(T a, T b) { return cu2sycl::fp16_detail::sat(__hadd(a, b)); }                      \
  inline T __hsub_sat(T a, T b) { return cu2sycl::fp16_detail::sat(__hsub(a, b)); }                      \
  inline T __hmul_sat(T a, T b) { return cu2sycl::fp16_detail::sat(__hmul(a, b)); }                      \
  inline T __hfma(T a, T b, T c) { return cu2sycl::fp16_detail::fma(a, b, c); }                          \
  inline T __hfma_sat(T a, T b, T c) { return cu2sycl::fp16_detail::sat(__hfma(a, b, c)); }              \
  inline T __hfma_relu(T a, T b, T c) { return cu2sycl::fp16_detail::relu(__hfma(a, b, c)); }            \
  inline T __hneg(T a) { return cu2sycl::fp16_detail::neg(a); }                                          \
  inline T __habs(T a) { return cu2sycl::fp16_detail::abs(a); }                                          \
  inline T __hmax(T a, T b) { return cu2sycl::fp16_detail::vmax(a, b, false); }                          \
  inline T __hmin(T a, T b) { return cu2sycl::fp16_detail::vmin(a, b, false); }                          \
  inline T __hmax_nan(T a, T b) { return cu2sycl::fp16_detail::vmax(a, b, true); }                       \
  inline T __hmin_nan(T a, T b) { return cu2sycl::fp16_detail::vmin(a, b, true); }                       \
  inline P __hadd2(P a, P b) { return a + b; }                                                           \
  inline P __hsub2(P a, P b) { return a - b; }                                                           \
  inline P __hmul2(P a, P b) { return a * b; }                                                           \
  inline P __h2div(P a, P b) { return a / b; }                                                           \
  inline P __hadd2_rn(P a, P b) { return a + b; }                                                        \
  inline P __hsub2_rn(P a, P b) { return a - b; }                                                        \
  inline P __hmul2_rn(P a, P b) { return a * b; }                                                        \
  inline P __hadd2_sat(P a, P b) { P r = a + b; return {cu2sycl::fp16_detail::sat(r.x), cu2sycl::fp16_detail::sat(r.y)}; } \
  inline P __hsub2_sat(P a, P b) { P r = a - b; return {cu2sycl::fp16_detail::sat(r.x), cu2sycl::fp16_detail::sat(r.y)}; } \
  inline P __hmul2_sat(P a, P b) { P r = a * b; return {cu2sycl::fp16_detail::sat(r.x), cu2sycl::fp16_detail::sat(r.y)}; } \
  inline P __hfma2_sat(P a, P b, P c) { P r = __hfma2(a, b, c); return {cu2sycl::fp16_detail::sat(r.x), cu2sycl::fp16_detail::sat(r.y)}; } \
  inline P __hfma2_relu(P a, P b, P c) { P r = __hfma2(a, b, c); return {cu2sycl::fp16_detail::relu(r.x), cu2sycl::fp16_detail::relu(r.y)}; } \
  inline P __hneg2(P a) { return -a; }                                                                   \
  inline P __habs2(P a) { return {__habs(a.x), __habs(a.y)}; }                                           \
  inline P __hmax2(P a, P b) { return {__hmax(a.x, b.x), __hmax(a.y, b.y)}; }                            \
  inline P __hmin2(P a, P b) { return {__hmin(a.x, b.x), __hmin(a.y, b.y)}; }                            \
  inline P __hmax2_nan(P a, P b) { return {__hmax_nan(a.x, b.x), __hmax_nan(a.y, b.y)}; }                \
  inline P __hmin2_nan(P a, P b) { return {__hmin_nan(a.x, b.x), __hmin_nan(a.y, b.y)}; }                \
  inline bool __hisnan(T a) { return cu2sycl::fp16_detail::isnan16(a); }                                 \
  inline int __hisinf(T a) {                                                                             \
    const unsigned short b = cu2sycl::fp16_detail::bits(a);                                              \
    return (b & 0x7fff) == cu2sycl::fp16_detail::fmt<T>::inf ? ((b & 0x8000) ? -1 : 1) : 0;             \
  }                                                                                                      \
  inline P __hisnan2(P a) { return {T(__hisnan(a.x) ? 1.0f : 0.0f), T(__hisnan(a.y) ? 1.0f : 0.0f)}; }
CU2SYCL_FP16_OPS(sycl::half, __half2)
CU2SYCL_FP16_OPS(__nv_bfloat16, __nv_bfloat162)
#undef CU2SYCL_FP16_OPS

// comparisons: scalar (bool), paired (1.0/0.0 per lane), both lanes (bool)
// and per-lane masks (0xffff per true lane)
#define CU2SYCL_FP16_CMP(T, P, NAME, C)                                                                   \
  inline bool __h##NAME(T a, T b) { return cu2sycl::fp16_detail::compare(a, b, cu2sycl::fp16_detail::C); } \
  inline P __h##NAME##2(P a, P b) {                                                                       \
    return {T(__h##NAME(a.x, b.x) ? 1.0f : 0.0f), T(__h##NAME(a.y, b.y) ? 1.0f : 0.0f)};                  \
  }                                                                                                       \
  inline bool __hb##NAME##2(P a, P b) { return __h##NAME(a.x, b.x) && __h##NAME(a.y, b.y); }              \
  inline unsigned __h##NAME##2_mask(P a, P b) {                                                           \
    return (__h##NAME(a.x, b.x) ? 0xffffu : 0u) | (__h##NAME(a.y, b.y) ? 0xffff0000u : 0u);               \
  }
#define CU2SYCL_FP16_CMPS(T, P)                                                    \
  CU2SYCL_FP16_CMP(T, P, eq, eq) CU2SYCL_FP16_CMP(T, P, ne, ne)                    \
  CU2SYCL_FP16_CMP(T, P, lt, lt) CU2SYCL_FP16_CMP(T, P, le, le)                    \
  CU2SYCL_FP16_CMP(T, P, gt, gt) CU2SYCL_FP16_CMP(T, P, ge, ge)                    \
  CU2SYCL_FP16_CMP(T, P, equ, equ) CU2SYCL_FP16_CMP(T, P, neu, neu)                \
  CU2SYCL_FP16_CMP(T, P, ltu, ltu) CU2SYCL_FP16_CMP(T, P, leu, leu)                \
  CU2SYCL_FP16_CMP(T, P, gtu, gtu) CU2SYCL_FP16_CMP(T, P, geu, geu)
CU2SYCL_FP16_CMPS(sycl::half, __half2)
CU2SYCL_FP16_CMPS(__nv_bfloat16, __nv_bfloat162)
#undef CU2SYCL_FP16_CMPS
#undef CU2SYCL_FP16_CMP

// math: computed in float, rounded once
#define CU2SYCL_FP16_MATH(T, P, NAME, EXPR)                                \
  inline T h##NAME(T a) { const float x = float(a); return T(EXPR); }      \
  inline P h2##NAME(P a) { return {h##NAME(a.x), h##NAME(a.y)}; }
#define CU2SYCL_FP16_MATHS(T, P)                                           \
  CU2SYCL_FP16_MATH(T, P, exp, sycl::exp(x))                               \
  CU2SYCL_FP16_MATH(T, P, exp2, sycl::exp2(x))                             \
  CU2SYCL_FP16_MATH(T, P, exp10, sycl::exp10(x))                           \
  CU2SYCL_FP16_MATH(T, P, log, sycl::log(x))                               \
  CU2SYCL_FP16_MATH(T, P, log2, sycl::log2(x))                             \
  CU2SYCL_FP16_MATH(T, P, log10, sycl::log10(x))                           \
  CU2SYCL_FP16_MATH(T, P, sqrt, sycl::sqrt(x))                             \
  CU2SYCL_FP16_MATH(T, P, rsqrt, sycl::rsqrt(x))                           \
  CU2SYCL_FP16_MATH(T, P, rcp, 1.0f / x)                                   \
  CU2SYCL_FP16_MATH(T, P, sin, sycl::sin(x))                               \
  CU2SYCL_FP16_MATH(T, P, cos, sycl::cos(x))                               \
  CU2SYCL_FP16_MATH(T, P, tanh, sycl::tanh(x))                             \
  CU2SYCL_FP16_MATH(T, P, tanh_approx, sycl::tanh(x))                      \
  CU2SYCL_FP16_MATH(T, P, floor, sycl::floor(x))                           \
  CU2SYCL_FP16_MATH(T, P, ceil, sycl::ceil(x))                             \
  CU2SYCL_FP16_MATH(T, P, trunc, sycl::trunc(x))                           \
  CU2SYCL_FP16_MATH(T, P, rint, sycl::rint(x))
CU2SYCL_FP16_MATHS(sycl::half, __half2)
CU2SYCL_FP16_MATHS(__nv_bfloat16, __nv_bfloat162)
#undef CU2SYCL_FP16_MATHS
#undef CU2SYCL_FP16_MATH
