// cu2sycl replacement for the conversion part of <cuda_fp8.h>.  fp8 values are
// stored as bytes in the E4M3 ("fn": no infinities, 0x7F = NaN) and E5M2
// encodings and converted with round-to-nearest-even like CUDA: results below
// half the smallest subnormal become zero, and overflow saturates to the
// largest finite value with __NV_SATFINITE (NaN / infinity with __NV_NOSAT).
#pragma once
#include <cstdint>
#include <cstring>

typedef unsigned char __nv_fp8_storage_t;
typedef unsigned short __nv_fp8x2_storage_t;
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

inline __nv_fp8_storage_t __nv_cvt_float_to_fp8(float x, __nv_saturation_t sat, __nv_fp8_interpretation_t fmt) {
  return cu2sycl::cvt_to_fp8((double)x, sat, fmt);
}
inline __nv_fp8_storage_t __nv_cvt_double_to_fp8(double x, __nv_saturation_t sat, __nv_fp8_interpretation_t fmt) {
  return cu2sycl::cvt_to_fp8(x, sat, fmt);
}
