// CUDA bit-manipulation / reinterpretation intrinsics as ordinary functions.
//
// The translator rewrites these calls in code it knows to be device code
// (tables.py INTRINSICS).  Libraries also call them from host-device helpers
// behind their own device-pass macros, e.g. PyTorch's torch/headeronly
// (`#elif defined(__SYCL_DEVICE_ONLY__) ... __uint_as_float(w)`), where the
// translator cannot see a __device__ qualifier.  These definitions make such
// calls valid in both SYCL passes, with CUDA's semantics.
#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>

// __grid_constant__ (CUDA 11.7+): a const kernel parameter that may be used by
// address without a copy.  SYCL kernel arguments are already by-value constants.
#ifndef __grid_constant__
#define __grid_constant__
#endif

inline float __int_as_float(int x) { return sycl::bit_cast<float>(x); }
inline float __uint_as_float(unsigned int x) { return sycl::bit_cast<float>(x); }
inline int __float_as_int(float x) { return sycl::bit_cast<int>(x); }
inline unsigned int __float_as_uint(float x) { return sycl::bit_cast<unsigned int>(x); }
inline double __longlong_as_double(long long x) { return sycl::bit_cast<double>(x); }
inline long long __double_as_longlong(double x) { return sycl::bit_cast<long long>(x); }
inline int __double2hiint(double x) { return static_cast<int>(sycl::bit_cast<unsigned long long>(x) >> 32); }
inline int __double2loint(double x) { return static_cast<int>(sycl::bit_cast<unsigned long long>(x)); }
inline double __hiloint2double(int hi, int lo) {
  return sycl::bit_cast<double>((static_cast<unsigned long long>(static_cast<unsigned>(hi)) << 32) |
                                static_cast<unsigned>(lo));
}
// counts (CUDA: __clz(0) == 32, __ffs(0) == 0)
inline int __clz(int x) { return static_cast<int>(sycl::clz(static_cast<unsigned int>(x))); }
inline int __clzll(long long x) { return static_cast<int>(sycl::clz(static_cast<unsigned long long>(x))); }
inline int __popc(unsigned int x) { return static_cast<int>(sycl::popcount(x)); }
inline int __popcll(unsigned long long x) { return static_cast<int>(sycl::popcount(x)); }
inline int __ffs(int x) {
  return x == 0 ? 0 : static_cast<int>(sycl::ctz(static_cast<unsigned int>(x))) + 1;
}
inline int __ffsll(long long x) {
  return x == 0 ? 0 : static_cast<int>(sycl::ctz(static_cast<unsigned long long>(x))) + 1;
}
inline unsigned int __brev(unsigned int x) {
  x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
  x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
  x = ((x >> 4) & 0x0F0F0F0Fu) | ((x & 0x0F0F0F0Fu) << 4);
  x = ((x >> 8) & 0x00FF00FFu) | ((x & 0x00FF00FFu) << 8);
  return (x >> 16) | (x << 16);
}
inline unsigned long long __brevll(unsigned long long x) {
  return (static_cast<unsigned long long>(__brev(static_cast<unsigned int>(x))) << 32) |
         __brev(static_cast<unsigned int>(x >> 32));
}
// funnel shifts: the 64-bit value hi:lo shifted, high (left) or low (right)
// word kept; the shift is taken mod 32 (_l/_r) or clamped to 32 (_lc/_rc)
inline unsigned int __funnelshift_l(unsigned int lo, unsigned int hi, unsigned int shift) {
  const unsigned long long v = (static_cast<unsigned long long>(hi) << 32) | lo;
  return static_cast<unsigned int>((v << (shift & 31u)) >> 32);
}
inline unsigned int __funnelshift_lc(unsigned int lo, unsigned int hi, unsigned int shift) {
  const unsigned long long v = (static_cast<unsigned long long>(hi) << 32) | lo;
  return static_cast<unsigned int>((v << (shift < 32u ? shift : 32u)) >> 32);
}
inline unsigned int __funnelshift_r(unsigned int lo, unsigned int hi, unsigned int shift) {
  const unsigned long long v = (static_cast<unsigned long long>(hi) << 32) | lo;
  return static_cast<unsigned int>(v >> (shift & 31u));
}
inline unsigned int __funnelshift_rc(unsigned int lo, unsigned int hi, unsigned int shift) {
  const unsigned long long v = (static_cast<unsigned long long>(hi) << 32) | lo;
  return static_cast<unsigned int>(v >> (shift < 32u ? shift : 32u));
}
