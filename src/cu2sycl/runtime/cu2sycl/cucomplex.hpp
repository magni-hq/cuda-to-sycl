// cu2sycl replacement for <cuComplex.h>: complex numbers stored as float2 /
// double2, with the same arithmetic as the CUDA header (including its scaled
// division and hypot-style absolute value).
#pragma once
#include "cu2sycl/runtime.hpp"

typedef float2 cuFloatComplex;
typedef double2 cuDoubleComplex;
typedef cuFloatComplex cuComplex;

inline float cuCrealf(cuFloatComplex x) { return x.x; }
inline float cuCimagf(cuFloatComplex x) { return x.y; }
inline cuFloatComplex make_cuFloatComplex(float r, float i) { return cuFloatComplex{r, i}; }
inline cuFloatComplex make_cuComplex(float r, float i) { return cuFloatComplex{r, i}; }
inline cuFloatComplex cuConjf(cuFloatComplex x) { return cuFloatComplex{x.x, -x.y}; }
inline cuFloatComplex cuCaddf(cuFloatComplex x, cuFloatComplex y) { return {x.x + y.x, x.y + y.y}; }
inline cuFloatComplex cuCsubf(cuFloatComplex x, cuFloatComplex y) { return {x.x - y.x, x.y - y.y}; }
inline cuFloatComplex cuCmulf(cuFloatComplex x, cuFloatComplex y) {
  return {x.x * y.x - x.y * y.y, x.x * y.y + x.y * y.x};
}
inline cuFloatComplex cuCdivf(cuFloatComplex x, cuFloatComplex y) {
  float s = sycl::fabs(y.x) + sycl::fabs(y.y);
  float oos = 1.0f / s;
  float ars = x.x * oos, ais = x.y * oos, brs = y.x * oos, bis = y.y * oos;
  s = brs * brs + bis * bis;
  oos = 1.0f / s;
  return {(ars * brs + ais * bis) * oos, (ais * brs - ars * bis) * oos};
}
inline float cuCabsf(cuFloatComplex x) {
  float a = sycl::fabs(x.x), b = sycl::fabs(x.y);
  float v = sycl::fmax(a, b), w = sycl::fmin(a, b);
  float t = w / v;
  t = 1.0f + t * t;
  t = v * sycl::sqrt(t);
  if (v == 0.0f || v > 3.402823466e38f || w > 3.402823466e38f) t = v + w;
  return t;
}
inline cuFloatComplex cuCfmaf(cuFloatComplex x, cuFloatComplex y, cuFloatComplex d) {
  float r = (x.x * y.x) + d.x;
  float i = (x.x * y.y) + d.y;
  r = -(x.y * y.y) + r;
  i = (x.y * y.x) + i;
  return {r, i};
}

inline double cuCreal(cuDoubleComplex x) { return x.x; }
inline double cuCimag(cuDoubleComplex x) { return x.y; }
inline cuDoubleComplex make_cuDoubleComplex(double r, double i) { return cuDoubleComplex{r, i}; }
inline cuDoubleComplex cuConj(cuDoubleComplex x) { return cuDoubleComplex{x.x, -x.y}; }
inline cuDoubleComplex cuCadd(cuDoubleComplex x, cuDoubleComplex y) { return {x.x + y.x, x.y + y.y}; }
inline cuDoubleComplex cuCsub(cuDoubleComplex x, cuDoubleComplex y) { return {x.x - y.x, x.y - y.y}; }
inline cuDoubleComplex cuCmul(cuDoubleComplex x, cuDoubleComplex y) {
  return {x.x * y.x - x.y * y.y, x.x * y.y + x.y * y.x};
}
inline cuDoubleComplex cuCdiv(cuDoubleComplex x, cuDoubleComplex y) {
  double s = sycl::fabs(y.x) + sycl::fabs(y.y);
  double oos = 1.0 / s;
  double ars = x.x * oos, ais = x.y * oos, brs = y.x * oos, bis = y.y * oos;
  s = brs * brs + bis * bis;
  oos = 1.0 / s;
  return {(ars * brs + ais * bis) * oos, (ais * brs - ars * bis) * oos};
}
inline double cuCabs(cuDoubleComplex x) {
  double a = sycl::fabs(x.x), b = sycl::fabs(x.y);
  double v = sycl::fmax(a, b), w = sycl::fmin(a, b);
  double t = w / v;
  t = 1.0 + t * t;
  t = v * sycl::sqrt(t);
  if (v == 0.0 || v > 1.79769313486231570e+308 || w > 1.79769313486231570e+308) t = v + w;
  return t;
}
inline cuDoubleComplex cuCfma(cuDoubleComplex x, cuDoubleComplex y, cuDoubleComplex d) {
  double r = (x.x * y.x) + d.x;
  double i = (x.x * y.y) + d.y;
  r = -(x.y * y.y) + r;
  i = (x.y * y.x) + i;
  return {r, i};
}
inline cuDoubleComplex cuComplexFloatToDouble(cuFloatComplex c) { return {(double)c.x, (double)c.y}; }
inline cuFloatComplex cuComplexDoubleToFloat(cuDoubleComplex c) { return {(float)c.x, (float)c.y}; }
