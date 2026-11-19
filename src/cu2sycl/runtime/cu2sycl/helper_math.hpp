// cu2sycl/helper_math.hpp — vector operators and functions in the style of the
// CUDA samples' helper_math.h, for programs that include it from the samples
// (it is not part of the CUDA toolkit).  Global namespace, like CUDA's vector
// types, so argument-dependent lookup finds them from any namespace.
// Generated (tools are not shipped); host and device inline functions.
#pragma once

#include <cmath>
#include <sycl/sycl.hpp>

#define CU2SYCL_HM inline

CU2SYCL_HM float2 make_float2(float a) { return make_float2(a, a); }
CU2SYCL_HM float2 make_float2(int2 a) { return make_float2((float)a.x, (float)a.y); }
CU2SYCL_HM float2 make_float2(uint2 a) { return make_float2((float)a.x, (float)a.y); }
CU2SYCL_HM float2 make_float2(float3 a) { return make_float2(a.x, a.y); }
CU2SYCL_HM float2 operator-(const float2 &a) { return make_float2(-a.x, -a.y); }
CU2SYCL_HM float2 operator+(const float2 &a, const float2 &b) { return make_float2(a.x + b.x, a.y + b.y); }
CU2SYCL_HM float2 operator+(const float2 &a, float b) { return make_float2(a.x + b, a.y + b); }
CU2SYCL_HM float2 operator+(float b, const float2 &a) { return make_float2(b + a.x, b + a.y); }
CU2SYCL_HM void operator+=(float2 &a, const float2 &b) { a.x += b.x; a.y += b.y; }
CU2SYCL_HM void operator+=(float2 &a, float b) { a.x += b; a.y += b; }
CU2SYCL_HM float2 operator-(const float2 &a, const float2 &b) { return make_float2(a.x - b.x, a.y - b.y); }
CU2SYCL_HM float2 operator-(const float2 &a, float b) { return make_float2(a.x - b, a.y - b); }
CU2SYCL_HM float2 operator-(float b, const float2 &a) { return make_float2(b - a.x, b - a.y); }
CU2SYCL_HM void operator-=(float2 &a, const float2 &b) { a.x -= b.x; a.y -= b.y; }
CU2SYCL_HM void operator-=(float2 &a, float b) { a.x -= b; a.y -= b; }
CU2SYCL_HM float2 operator*(const float2 &a, const float2 &b) { return make_float2(a.x * b.x, a.y * b.y); }
CU2SYCL_HM float2 operator*(const float2 &a, float b) { return make_float2(a.x * b, a.y * b); }
CU2SYCL_HM float2 operator*(float b, const float2 &a) { return make_float2(b * a.x, b * a.y); }
CU2SYCL_HM void operator*=(float2 &a, const float2 &b) { a.x *= b.x; a.y *= b.y; }
CU2SYCL_HM void operator*=(float2 &a, float b) { a.x *= b; a.y *= b; }
CU2SYCL_HM float2 operator/(const float2 &a, const float2 &b) { return make_float2(a.x / b.x, a.y / b.y); }
CU2SYCL_HM float2 operator/(const float2 &a, float b) { return make_float2(a.x / b, a.y / b); }
CU2SYCL_HM float2 operator/(float b, const float2 &a) { return make_float2(b / a.x, b / a.y); }
CU2SYCL_HM void operator/=(float2 &a, const float2 &b) { a.x /= b.x; a.y /= b.y; }
CU2SYCL_HM void operator/=(float2 &a, float b) { a.x /= b; a.y /= b; }
CU2SYCL_HM float2 fminf(const float2 &a, const float2 &b) { return make_float2(sycl::fmin(a.x, b.x), sycl::fmin(a.y, b.y)); }
CU2SYCL_HM float2 fmaxf(const float2 &a, const float2 &b) { return make_float2(sycl::fmax(a.x, b.x), sycl::fmax(a.y, b.y)); }
CU2SYCL_HM float2 clamp(const float2 &v, float a, float b) { return make_float2(sycl::fmax(a, sycl::fmin(v.x, b)), sycl::fmax(a, sycl::fmin(v.y, b))); }
CU2SYCL_HM float2 clamp(const float2 &v, const float2 &a, const float2 &b) { return make_float2(sycl::fmax(a.x, sycl::fmin(v.x, b.x)), sycl::fmax(a.y, sycl::fmin(v.y, b.y))); }
CU2SYCL_HM float2 lerp(const float2 &a, const float2 &b, float t) { return a + t * (b - a); }
CU2SYCL_HM float dot(const float2 &a, const float2 &b) { return a.x * b.x + a.y * b.y; }
CU2SYCL_HM float length(const float2 &v) { return sycl::sqrt(dot(v, v)); }
CU2SYCL_HM float2 normalize(const float2 &v) { return v * sycl::rsqrt(dot(v, v)); }
CU2SYCL_HM float2 floorf(const float2 &v) { return make_float2(sycl::floor(v.x), sycl::floor(v.y)); }
CU2SYCL_HM float2 fabs(const float2 &v) { return make_float2(sycl::fabs(v.x), sycl::fabs(v.y)); }
CU2SYCL_HM float2 fracf(const float2 &v) { return make_float2(v.x - sycl::floor(v.x), v.y - sycl::floor(v.y)); }
CU2SYCL_HM float2 fmodf(const float2 &a, const float2 &b) { return make_float2(sycl::fmod(a.x, b.x), sycl::fmod(a.y, b.y)); }
CU2SYCL_HM float2 smoothstep(const float2 &a, const float2 &b, const float2 &x) { float2 y = clamp((x - a) / (b - a), 0.0f, 1.0f); return y * y * (make_float2(3.0f) - make_float2(2.0f) * y); }
CU2SYCL_HM float2 abs(const float2 &v) { return make_float2(sycl::fabs(v.x), sycl::fabs(v.y)); }
CU2SYCL_HM float3 make_float3(float a) { return make_float3(a, a, a); }
CU2SYCL_HM float3 make_float3(int3 a) { return make_float3((float)a.x, (float)a.y, (float)a.z); }
CU2SYCL_HM float3 make_float3(uint3 a) { return make_float3((float)a.x, (float)a.y, (float)a.z); }
CU2SYCL_HM float3 make_float3(float2 a) { return make_float3(a.x, a.y, (float)0); }
CU2SYCL_HM float3 make_float3(float2 a, float s) { return make_float3(a.x, a.y, s); }
CU2SYCL_HM float3 make_float3(float4 a) { return make_float3(a.x, a.y, a.z); }
CU2SYCL_HM float3 operator-(const float3 &a) { return make_float3(-a.x, -a.y, -a.z); }
CU2SYCL_HM float3 operator+(const float3 &a, const float3 &b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
CU2SYCL_HM float3 operator+(const float3 &a, float b) { return make_float3(a.x + b, a.y + b, a.z + b); }
CU2SYCL_HM float3 operator+(float b, const float3 &a) { return make_float3(b + a.x, b + a.y, b + a.z); }
CU2SYCL_HM void operator+=(float3 &a, const float3 &b) { a.x += b.x; a.y += b.y; a.z += b.z; }
CU2SYCL_HM void operator+=(float3 &a, float b) { a.x += b; a.y += b; a.z += b; }
CU2SYCL_HM float3 operator-(const float3 &a, const float3 &b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
CU2SYCL_HM float3 operator-(const float3 &a, float b) { return make_float3(a.x - b, a.y - b, a.z - b); }
CU2SYCL_HM float3 operator-(float b, const float3 &a) { return make_float3(b - a.x, b - a.y, b - a.z); }
CU2SYCL_HM void operator-=(float3 &a, const float3 &b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; }
CU2SYCL_HM void operator-=(float3 &a, float b) { a.x -= b; a.y -= b; a.z -= b; }
CU2SYCL_HM float3 operator*(const float3 &a, const float3 &b) { return make_float3(a.x * b.x, a.y * b.y, a.z * b.z); }
CU2SYCL_HM float3 operator*(const float3 &a, float b) { return make_float3(a.x * b, a.y * b, a.z * b); }
CU2SYCL_HM float3 operator*(float b, const float3 &a) { return make_float3(b * a.x, b * a.y, b * a.z); }
CU2SYCL_HM void operator*=(float3 &a, const float3 &b) { a.x *= b.x; a.y *= b.y; a.z *= b.z; }
CU2SYCL_HM void operator*=(float3 &a, float b) { a.x *= b; a.y *= b; a.z *= b; }
CU2SYCL_HM float3 operator/(const float3 &a, const float3 &b) { return make_float3(a.x / b.x, a.y / b.y, a.z / b.z); }
CU2SYCL_HM float3 operator/(const float3 &a, float b) { return make_float3(a.x / b, a.y / b, a.z / b); }
CU2SYCL_HM float3 operator/(float b, const float3 &a) { return make_float3(b / a.x, b / a.y, b / a.z); }
CU2SYCL_HM void operator/=(float3 &a, const float3 &b) { a.x /= b.x; a.y /= b.y; a.z /= b.z; }
CU2SYCL_HM void operator/=(float3 &a, float b) { a.x /= b; a.y /= b; a.z /= b; }
CU2SYCL_HM float3 fminf(const float3 &a, const float3 &b) { return make_float3(sycl::fmin(a.x, b.x), sycl::fmin(a.y, b.y), sycl::fmin(a.z, b.z)); }
CU2SYCL_HM float3 fmaxf(const float3 &a, const float3 &b) { return make_float3(sycl::fmax(a.x, b.x), sycl::fmax(a.y, b.y), sycl::fmax(a.z, b.z)); }
CU2SYCL_HM float3 clamp(const float3 &v, float a, float b) { return make_float3(sycl::fmax(a, sycl::fmin(v.x, b)), sycl::fmax(a, sycl::fmin(v.y, b)), sycl::fmax(a, sycl::fmin(v.z, b))); }
CU2SYCL_HM float3 clamp(const float3 &v, const float3 &a, const float3 &b) { return make_float3(sycl::fmax(a.x, sycl::fmin(v.x, b.x)), sycl::fmax(a.y, sycl::fmin(v.y, b.y)), sycl::fmax(a.z, sycl::fmin(v.z, b.z))); }
CU2SYCL_HM float3 lerp(const float3 &a, const float3 &b, float t) { return a + t * (b - a); }
CU2SYCL_HM float dot(const float3 &a, const float3 &b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
CU2SYCL_HM float length(const float3 &v) { return sycl::sqrt(dot(v, v)); }
CU2SYCL_HM float3 normalize(const float3 &v) { return v * sycl::rsqrt(dot(v, v)); }
CU2SYCL_HM float3 floorf(const float3 &v) { return make_float3(sycl::floor(v.x), sycl::floor(v.y), sycl::floor(v.z)); }
CU2SYCL_HM float3 fabs(const float3 &v) { return make_float3(sycl::fabs(v.x), sycl::fabs(v.y), sycl::fabs(v.z)); }
CU2SYCL_HM float3 fracf(const float3 &v) { return make_float3(v.x - sycl::floor(v.x), v.y - sycl::floor(v.y), v.z - sycl::floor(v.z)); }
CU2SYCL_HM float3 fmodf(const float3 &a, const float3 &b) { return make_float3(sycl::fmod(a.x, b.x), sycl::fmod(a.y, b.y), sycl::fmod(a.z, b.z)); }
CU2SYCL_HM float3 smoothstep(const float3 &a, const float3 &b, const float3 &x) { float3 y = clamp((x - a) / (b - a), 0.0f, 1.0f); return y * y * (make_float3(3.0f) - make_float3(2.0f) * y); }
CU2SYCL_HM float3 cross(const float3 &a, const float3 &b) { return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
CU2SYCL_HM float3 reflect(const float3 &i, const float3 &n) { return i - 2.0f * n * dot(n, i); }
CU2SYCL_HM float3 abs(const float3 &v) { return make_float3(sycl::fabs(v.x), sycl::fabs(v.y), sycl::fabs(v.z)); }
CU2SYCL_HM float4 make_float4(float a) { return make_float4(a, a, a, a); }
CU2SYCL_HM float4 make_float4(int4 a) { return make_float4((float)a.x, (float)a.y, (float)a.z, (float)a.w); }
CU2SYCL_HM float4 make_float4(uint4 a) { return make_float4((float)a.x, (float)a.y, (float)a.z, (float)a.w); }
CU2SYCL_HM float4 make_float4(float3 a) { return make_float4(a.x, a.y, a.z, (float)0); }
CU2SYCL_HM float4 make_float4(float3 a, float w) { return make_float4(a.x, a.y, a.z, w); }
CU2SYCL_HM float4 operator-(const float4 &a) { return make_float4(-a.x, -a.y, -a.z, -a.w); }
CU2SYCL_HM float4 operator+(const float4 &a, const float4 &b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
CU2SYCL_HM float4 operator+(const float4 &a, float b) { return make_float4(a.x + b, a.y + b, a.z + b, a.w + b); }
CU2SYCL_HM float4 operator+(float b, const float4 &a) { return make_float4(b + a.x, b + a.y, b + a.z, b + a.w); }
CU2SYCL_HM void operator+=(float4 &a, const float4 &b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
CU2SYCL_HM void operator+=(float4 &a, float b) { a.x += b; a.y += b; a.z += b; a.w += b; }
CU2SYCL_HM float4 operator-(const float4 &a, const float4 &b) { return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
CU2SYCL_HM float4 operator-(const float4 &a, float b) { return make_float4(a.x - b, a.y - b, a.z - b, a.w - b); }
CU2SYCL_HM float4 operator-(float b, const float4 &a) { return make_float4(b - a.x, b - a.y, b - a.z, b - a.w); }
CU2SYCL_HM void operator-=(float4 &a, const float4 &b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; a.w -= b.w; }
CU2SYCL_HM void operator-=(float4 &a, float b) { a.x -= b; a.y -= b; a.z -= b; a.w -= b; }
CU2SYCL_HM float4 operator*(const float4 &a, const float4 &b) { return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
CU2SYCL_HM float4 operator*(const float4 &a, float b) { return make_float4(a.x * b, a.y * b, a.z * b, a.w * b); }
CU2SYCL_HM float4 operator*(float b, const float4 &a) { return make_float4(b * a.x, b * a.y, b * a.z, b * a.w); }
CU2SYCL_HM void operator*=(float4 &a, const float4 &b) { a.x *= b.x; a.y *= b.y; a.z *= b.z; a.w *= b.w; }
CU2SYCL_HM void operator*=(float4 &a, float b) { a.x *= b; a.y *= b; a.z *= b; a.w *= b; }
CU2SYCL_HM float4 operator/(const float4 &a, const float4 &b) { return make_float4(a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w); }
CU2SYCL_HM float4 operator/(const float4 &a, float b) { return make_float4(a.x / b, a.y / b, a.z / b, a.w / b); }
CU2SYCL_HM float4 operator/(float b, const float4 &a) { return make_float4(b / a.x, b / a.y, b / a.z, b / a.w); }
CU2SYCL_HM void operator/=(float4 &a, const float4 &b) { a.x /= b.x; a.y /= b.y; a.z /= b.z; a.w /= b.w; }
CU2SYCL_HM void operator/=(float4 &a, float b) { a.x /= b; a.y /= b; a.z /= b; a.w /= b; }
CU2SYCL_HM float4 fminf(const float4 &a, const float4 &b) { return make_float4(sycl::fmin(a.x, b.x), sycl::fmin(a.y, b.y), sycl::fmin(a.z, b.z), sycl::fmin(a.w, b.w)); }
CU2SYCL_HM float4 fmaxf(const float4 &a, const float4 &b) { return make_float4(sycl::fmax(a.x, b.x), sycl::fmax(a.y, b.y), sycl::fmax(a.z, b.z), sycl::fmax(a.w, b.w)); }
CU2SYCL_HM float4 clamp(const float4 &v, float a, float b) { return make_float4(sycl::fmax(a, sycl::fmin(v.x, b)), sycl::fmax(a, sycl::fmin(v.y, b)), sycl::fmax(a, sycl::fmin(v.z, b)), sycl::fmax(a, sycl::fmin(v.w, b))); }
CU2SYCL_HM float4 clamp(const float4 &v, const float4 &a, const float4 &b) { return make_float4(sycl::fmax(a.x, sycl::fmin(v.x, b.x)), sycl::fmax(a.y, sycl::fmin(v.y, b.y)), sycl::fmax(a.z, sycl::fmin(v.z, b.z)), sycl::fmax(a.w, sycl::fmin(v.w, b.w))); }
CU2SYCL_HM float4 lerp(const float4 &a, const float4 &b, float t) { return a + t * (b - a); }
CU2SYCL_HM float dot(const float4 &a, const float4 &b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
CU2SYCL_HM float length(const float4 &v) { return sycl::sqrt(dot(v, v)); }
CU2SYCL_HM float4 normalize(const float4 &v) { return v * sycl::rsqrt(dot(v, v)); }
CU2SYCL_HM float4 floorf(const float4 &v) { return make_float4(sycl::floor(v.x), sycl::floor(v.y), sycl::floor(v.z), sycl::floor(v.w)); }
CU2SYCL_HM float4 fabs(const float4 &v) { return make_float4(sycl::fabs(v.x), sycl::fabs(v.y), sycl::fabs(v.z), sycl::fabs(v.w)); }
CU2SYCL_HM float4 fracf(const float4 &v) { return make_float4(v.x - sycl::floor(v.x), v.y - sycl::floor(v.y), v.z - sycl::floor(v.z), v.w - sycl::floor(v.w)); }
CU2SYCL_HM float4 fmodf(const float4 &a, const float4 &b) { return make_float4(sycl::fmod(a.x, b.x), sycl::fmod(a.y, b.y), sycl::fmod(a.z, b.z), sycl::fmod(a.w, b.w)); }
CU2SYCL_HM float4 smoothstep(const float4 &a, const float4 &b, const float4 &x) { float4 y = clamp((x - a) / (b - a), 0.0f, 1.0f); return y * y * (make_float4(3.0f) - make_float4(2.0f) * y); }
CU2SYCL_HM float4 abs(const float4 &v) { return make_float4(sycl::fabs(v.x), sycl::fabs(v.y), sycl::fabs(v.z), sycl::fabs(v.w)); }

CU2SYCL_HM int2 make_int2(int a) { return make_int2(a, a); }
CU2SYCL_HM int2 make_int2(float2 a) { return make_int2((int)a.x, (int)a.y); }
CU2SYCL_HM int2 make_int2(uint2 a) { return make_int2((int)a.x, (int)a.y); }
CU2SYCL_HM int2 make_int2(int3 a) { return make_int2(a.x, a.y); }
CU2SYCL_HM int2 operator-(const int2 &a) { return make_int2(-a.x, -a.y); }
CU2SYCL_HM int2 operator+(const int2 &a, const int2 &b) { return make_int2(a.x + b.x, a.y + b.y); }
CU2SYCL_HM int2 operator+(const int2 &a, int b) { return make_int2(a.x + b, a.y + b); }
CU2SYCL_HM int2 operator+(int b, const int2 &a) { return make_int2(b + a.x, b + a.y); }
CU2SYCL_HM void operator+=(int2 &a, const int2 &b) { a.x += b.x; a.y += b.y; }
CU2SYCL_HM void operator+=(int2 &a, int b) { a.x += b; a.y += b; }
CU2SYCL_HM int2 operator-(const int2 &a, const int2 &b) { return make_int2(a.x - b.x, a.y - b.y); }
CU2SYCL_HM int2 operator-(const int2 &a, int b) { return make_int2(a.x - b, a.y - b); }
CU2SYCL_HM int2 operator-(int b, const int2 &a) { return make_int2(b - a.x, b - a.y); }
CU2SYCL_HM void operator-=(int2 &a, const int2 &b) { a.x -= b.x; a.y -= b.y; }
CU2SYCL_HM void operator-=(int2 &a, int b) { a.x -= b; a.y -= b; }
CU2SYCL_HM int2 operator*(const int2 &a, const int2 &b) { return make_int2(a.x * b.x, a.y * b.y); }
CU2SYCL_HM int2 operator*(const int2 &a, int b) { return make_int2(a.x * b, a.y * b); }
CU2SYCL_HM int2 operator*(int b, const int2 &a) { return make_int2(b * a.x, b * a.y); }
CU2SYCL_HM void operator*=(int2 &a, const int2 &b) { a.x *= b.x; a.y *= b.y; }
CU2SYCL_HM void operator*=(int2 &a, int b) { a.x *= b; a.y *= b; }
CU2SYCL_HM int2 operator/(const int2 &a, const int2 &b) { return make_int2(a.x / b.x, a.y / b.y); }
CU2SYCL_HM int2 operator/(const int2 &a, int b) { return make_int2(a.x / b, a.y / b); }
CU2SYCL_HM int2 operator/(int b, const int2 &a) { return make_int2(b / a.x, b / a.y); }
CU2SYCL_HM void operator/=(int2 &a, const int2 &b) { a.x /= b.x; a.y /= b.y; }
CU2SYCL_HM void operator/=(int2 &a, int b) { a.x /= b; a.y /= b; }
CU2SYCL_HM int2 min(const int2 &a, const int2 &b) { return make_int2((a.x < b.x ? a.x : b.x), (a.y < b.y ? a.y : b.y)); }
CU2SYCL_HM int2 max(const int2 &a, const int2 &b) { return make_int2((a.x > b.x ? a.x : b.x), (a.y > b.y ? a.y : b.y)); }
CU2SYCL_HM int2 clamp(const int2 &v, int a, int b) { return make_int2((v.x < a ? a : (v.x > b ? b : v.x)), (v.y < a ? a : (v.y > b ? b : v.y))); }
CU2SYCL_HM int2 clamp(const int2 &v, const int2 &a, const int2 &b) { return make_int2((v.x < a.x ? a.x : (v.x > b.x ? b.x : v.x)), (v.y < a.y ? a.y : (v.y > b.y ? b.y : v.y))); }
CU2SYCL_HM int dot(const int2 &a, const int2 &b) { return a.x * b.x + a.y * b.y; }
CU2SYCL_HM int2 abs(const int2 &v) { return make_int2((v.x < 0 ? -v.x : v.x), (v.y < 0 ? -v.y : v.y)); }
CU2SYCL_HM int3 make_int3(int a) { return make_int3(a, a, a); }
CU2SYCL_HM int3 make_int3(float3 a) { return make_int3((int)a.x, (int)a.y, (int)a.z); }
CU2SYCL_HM int3 make_int3(uint3 a) { return make_int3((int)a.x, (int)a.y, (int)a.z); }
CU2SYCL_HM int3 make_int3(int2 a) { return make_int3(a.x, a.y, (int)0); }
CU2SYCL_HM int3 make_int3(int2 a, int s) { return make_int3(a.x, a.y, s); }
CU2SYCL_HM int3 make_int3(int4 a) { return make_int3(a.x, a.y, a.z); }
CU2SYCL_HM int3 operator-(const int3 &a) { return make_int3(-a.x, -a.y, -a.z); }
CU2SYCL_HM int3 operator+(const int3 &a, const int3 &b) { return make_int3(a.x + b.x, a.y + b.y, a.z + b.z); }
CU2SYCL_HM int3 operator+(const int3 &a, int b) { return make_int3(a.x + b, a.y + b, a.z + b); }
CU2SYCL_HM int3 operator+(int b, const int3 &a) { return make_int3(b + a.x, b + a.y, b + a.z); }
CU2SYCL_HM void operator+=(int3 &a, const int3 &b) { a.x += b.x; a.y += b.y; a.z += b.z; }
CU2SYCL_HM void operator+=(int3 &a, int b) { a.x += b; a.y += b; a.z += b; }
CU2SYCL_HM int3 operator-(const int3 &a, const int3 &b) { return make_int3(a.x - b.x, a.y - b.y, a.z - b.z); }
CU2SYCL_HM int3 operator-(const int3 &a, int b) { return make_int3(a.x - b, a.y - b, a.z - b); }
CU2SYCL_HM int3 operator-(int b, const int3 &a) { return make_int3(b - a.x, b - a.y, b - a.z); }
CU2SYCL_HM void operator-=(int3 &a, const int3 &b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; }
CU2SYCL_HM void operator-=(int3 &a, int b) { a.x -= b; a.y -= b; a.z -= b; }
CU2SYCL_HM int3 operator*(const int3 &a, const int3 &b) { return make_int3(a.x * b.x, a.y * b.y, a.z * b.z); }
CU2SYCL_HM int3 operator*(const int3 &a, int b) { return make_int3(a.x * b, a.y * b, a.z * b); }
CU2SYCL_HM int3 operator*(int b, const int3 &a) { return make_int3(b * a.x, b * a.y, b * a.z); }
CU2SYCL_HM void operator*=(int3 &a, const int3 &b) { a.x *= b.x; a.y *= b.y; a.z *= b.z; }
CU2SYCL_HM void operator*=(int3 &a, int b) { a.x *= b; a.y *= b; a.z *= b; }
CU2SYCL_HM int3 operator/(const int3 &a, const int3 &b) { return make_int3(a.x / b.x, a.y / b.y, a.z / b.z); }
CU2SYCL_HM int3 operator/(const int3 &a, int b) { return make_int3(a.x / b, a.y / b, a.z / b); }
CU2SYCL_HM int3 operator/(int b, const int3 &a) { return make_int3(b / a.x, b / a.y, b / a.z); }
CU2SYCL_HM void operator/=(int3 &a, const int3 &b) { a.x /= b.x; a.y /= b.y; a.z /= b.z; }
CU2SYCL_HM void operator/=(int3 &a, int b) { a.x /= b; a.y /= b; a.z /= b; }
CU2SYCL_HM int3 min(const int3 &a, const int3 &b) { return make_int3((a.x < b.x ? a.x : b.x), (a.y < b.y ? a.y : b.y), (a.z < b.z ? a.z : b.z)); }
CU2SYCL_HM int3 max(const int3 &a, const int3 &b) { return make_int3((a.x > b.x ? a.x : b.x), (a.y > b.y ? a.y : b.y), (a.z > b.z ? a.z : b.z)); }
CU2SYCL_HM int3 clamp(const int3 &v, int a, int b) { return make_int3((v.x < a ? a : (v.x > b ? b : v.x)), (v.y < a ? a : (v.y > b ? b : v.y)), (v.z < a ? a : (v.z > b ? b : v.z))); }
CU2SYCL_HM int3 clamp(const int3 &v, const int3 &a, const int3 &b) { return make_int3((v.x < a.x ? a.x : (v.x > b.x ? b.x : v.x)), (v.y < a.y ? a.y : (v.y > b.y ? b.y : v.y)), (v.z < a.z ? a.z : (v.z > b.z ? b.z : v.z))); }
CU2SYCL_HM int dot(const int3 &a, const int3 &b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
CU2SYCL_HM int3 abs(const int3 &v) { return make_int3((v.x < 0 ? -v.x : v.x), (v.y < 0 ? -v.y : v.y), (v.z < 0 ? -v.z : v.z)); }
CU2SYCL_HM int4 make_int4(int a) { return make_int4(a, a, a, a); }
CU2SYCL_HM int4 make_int4(float4 a) { return make_int4((int)a.x, (int)a.y, (int)a.z, (int)a.w); }
CU2SYCL_HM int4 make_int4(uint4 a) { return make_int4((int)a.x, (int)a.y, (int)a.z, (int)a.w); }
CU2SYCL_HM int4 make_int4(int3 a) { return make_int4(a.x, a.y, a.z, (int)0); }
CU2SYCL_HM int4 make_int4(int3 a, int w) { return make_int4(a.x, a.y, a.z, w); }
CU2SYCL_HM int4 operator-(const int4 &a) { return make_int4(-a.x, -a.y, -a.z, -a.w); }
CU2SYCL_HM int4 operator+(const int4 &a, const int4 &b) { return make_int4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
CU2SYCL_HM int4 operator+(const int4 &a, int b) { return make_int4(a.x + b, a.y + b, a.z + b, a.w + b); }
CU2SYCL_HM int4 operator+(int b, const int4 &a) { return make_int4(b + a.x, b + a.y, b + a.z, b + a.w); }
CU2SYCL_HM void operator+=(int4 &a, const int4 &b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
CU2SYCL_HM void operator+=(int4 &a, int b) { a.x += b; a.y += b; a.z += b; a.w += b; }
CU2SYCL_HM int4 operator-(const int4 &a, const int4 &b) { return make_int4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
CU2SYCL_HM int4 operator-(const int4 &a, int b) { return make_int4(a.x - b, a.y - b, a.z - b, a.w - b); }
CU2SYCL_HM int4 operator-(int b, const int4 &a) { return make_int4(b - a.x, b - a.y, b - a.z, b - a.w); }
CU2SYCL_HM void operator-=(int4 &a, const int4 &b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; a.w -= b.w; }
CU2SYCL_HM void operator-=(int4 &a, int b) { a.x -= b; a.y -= b; a.z -= b; a.w -= b; }
CU2SYCL_HM int4 operator*(const int4 &a, const int4 &b) { return make_int4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
CU2SYCL_HM int4 operator*(const int4 &a, int b) { return make_int4(a.x * b, a.y * b, a.z * b, a.w * b); }
CU2SYCL_HM int4 operator*(int b, const int4 &a) { return make_int4(b * a.x, b * a.y, b * a.z, b * a.w); }
CU2SYCL_HM void operator*=(int4 &a, const int4 &b) { a.x *= b.x; a.y *= b.y; a.z *= b.z; a.w *= b.w; }
CU2SYCL_HM void operator*=(int4 &a, int b) { a.x *= b; a.y *= b; a.z *= b; a.w *= b; }
CU2SYCL_HM int4 operator/(const int4 &a, const int4 &b) { return make_int4(a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w); }
CU2SYCL_HM int4 operator/(const int4 &a, int b) { return make_int4(a.x / b, a.y / b, a.z / b, a.w / b); }
CU2SYCL_HM int4 operator/(int b, const int4 &a) { return make_int4(b / a.x, b / a.y, b / a.z, b / a.w); }
CU2SYCL_HM void operator/=(int4 &a, const int4 &b) { a.x /= b.x; a.y /= b.y; a.z /= b.z; a.w /= b.w; }
CU2SYCL_HM void operator/=(int4 &a, int b) { a.x /= b; a.y /= b; a.z /= b; a.w /= b; }
CU2SYCL_HM int4 min(const int4 &a, const int4 &b) { return make_int4((a.x < b.x ? a.x : b.x), (a.y < b.y ? a.y : b.y), (a.z < b.z ? a.z : b.z), (a.w < b.w ? a.w : b.w)); }
CU2SYCL_HM int4 max(const int4 &a, const int4 &b) { return make_int4((a.x > b.x ? a.x : b.x), (a.y > b.y ? a.y : b.y), (a.z > b.z ? a.z : b.z), (a.w > b.w ? a.w : b.w)); }
CU2SYCL_HM int4 clamp(const int4 &v, int a, int b) { return make_int4((v.x < a ? a : (v.x > b ? b : v.x)), (v.y < a ? a : (v.y > b ? b : v.y)), (v.z < a ? a : (v.z > b ? b : v.z)), (v.w < a ? a : (v.w > b ? b : v.w))); }
CU2SYCL_HM int4 clamp(const int4 &v, const int4 &a, const int4 &b) { return make_int4((v.x < a.x ? a.x : (v.x > b.x ? b.x : v.x)), (v.y < a.y ? a.y : (v.y > b.y ? b.y : v.y)), (v.z < a.z ? a.z : (v.z > b.z ? b.z : v.z)), (v.w < a.w ? a.w : (v.w > b.w ? b.w : v.w))); }
CU2SYCL_HM int dot(const int4 &a, const int4 &b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
CU2SYCL_HM int4 abs(const int4 &v) { return make_int4((v.x < 0 ? -v.x : v.x), (v.y < 0 ? -v.y : v.y), (v.z < 0 ? -v.z : v.z), (v.w < 0 ? -v.w : v.w)); }

CU2SYCL_HM uint2 make_uint2(unsigned int a) { return make_uint2(a, a); }
CU2SYCL_HM uint2 make_uint2(float2 a) { return make_uint2((unsigned int)a.x, (unsigned int)a.y); }
CU2SYCL_HM uint2 make_uint2(int2 a) { return make_uint2((unsigned int)a.x, (unsigned int)a.y); }
CU2SYCL_HM uint2 make_uint2(uint3 a) { return make_uint2(a.x, a.y); }
CU2SYCL_HM uint2 operator+(const uint2 &a, const uint2 &b) { return make_uint2(a.x + b.x, a.y + b.y); }
CU2SYCL_HM uint2 operator+(const uint2 &a, unsigned int b) { return make_uint2(a.x + b, a.y + b); }
CU2SYCL_HM uint2 operator+(unsigned int b, const uint2 &a) { return make_uint2(b + a.x, b + a.y); }
CU2SYCL_HM void operator+=(uint2 &a, const uint2 &b) { a.x += b.x; a.y += b.y; }
CU2SYCL_HM void operator+=(uint2 &a, unsigned int b) { a.x += b; a.y += b; }
CU2SYCL_HM uint2 operator-(const uint2 &a, const uint2 &b) { return make_uint2(a.x - b.x, a.y - b.y); }
CU2SYCL_HM uint2 operator-(const uint2 &a, unsigned int b) { return make_uint2(a.x - b, a.y - b); }
CU2SYCL_HM uint2 operator-(unsigned int b, const uint2 &a) { return make_uint2(b - a.x, b - a.y); }
CU2SYCL_HM void operator-=(uint2 &a, const uint2 &b) { a.x -= b.x; a.y -= b.y; }
CU2SYCL_HM void operator-=(uint2 &a, unsigned int b) { a.x -= b; a.y -= b; }
CU2SYCL_HM uint2 operator*(const uint2 &a, const uint2 &b) { return make_uint2(a.x * b.x, a.y * b.y); }
CU2SYCL_HM uint2 operator*(const uint2 &a, unsigned int b) { return make_uint2(a.x * b, a.y * b); }
CU2SYCL_HM uint2 operator*(unsigned int b, const uint2 &a) { return make_uint2(b * a.x, b * a.y); }
CU2SYCL_HM void operator*=(uint2 &a, const uint2 &b) { a.x *= b.x; a.y *= b.y; }
CU2SYCL_HM void operator*=(uint2 &a, unsigned int b) { a.x *= b; a.y *= b; }
CU2SYCL_HM uint2 operator/(const uint2 &a, const uint2 &b) { return make_uint2(a.x / b.x, a.y / b.y); }
CU2SYCL_HM uint2 operator/(const uint2 &a, unsigned int b) { return make_uint2(a.x / b, a.y / b); }
CU2SYCL_HM uint2 operator/(unsigned int b, const uint2 &a) { return make_uint2(b / a.x, b / a.y); }
CU2SYCL_HM void operator/=(uint2 &a, const uint2 &b) { a.x /= b.x; a.y /= b.y; }
CU2SYCL_HM void operator/=(uint2 &a, unsigned int b) { a.x /= b; a.y /= b; }
CU2SYCL_HM uint2 min(const uint2 &a, const uint2 &b) { return make_uint2((a.x < b.x ? a.x : b.x), (a.y < b.y ? a.y : b.y)); }
CU2SYCL_HM uint2 max(const uint2 &a, const uint2 &b) { return make_uint2((a.x > b.x ? a.x : b.x), (a.y > b.y ? a.y : b.y)); }
CU2SYCL_HM uint2 clamp(const uint2 &v, unsigned int a, unsigned int b) { return make_uint2((v.x < a ? a : (v.x > b ? b : v.x)), (v.y < a ? a : (v.y > b ? b : v.y))); }
CU2SYCL_HM uint2 clamp(const uint2 &v, const uint2 &a, const uint2 &b) { return make_uint2((v.x < a.x ? a.x : (v.x > b.x ? b.x : v.x)), (v.y < a.y ? a.y : (v.y > b.y ? b.y : v.y))); }
CU2SYCL_HM unsigned int dot(const uint2 &a, const uint2 &b) { return a.x * b.x + a.y * b.y; }
CU2SYCL_HM uint3 make_uint3(unsigned int a) { return make_uint3(a, a, a); }
CU2SYCL_HM uint3 make_uint3(float3 a) { return make_uint3((unsigned int)a.x, (unsigned int)a.y, (unsigned int)a.z); }
CU2SYCL_HM uint3 make_uint3(int3 a) { return make_uint3((unsigned int)a.x, (unsigned int)a.y, (unsigned int)a.z); }
CU2SYCL_HM uint3 make_uint3(uint2 a) { return make_uint3(a.x, a.y, (unsigned int)0); }
CU2SYCL_HM uint3 make_uint3(uint2 a, unsigned int s) { return make_uint3(a.x, a.y, s); }
CU2SYCL_HM uint3 make_uint3(uint4 a) { return make_uint3(a.x, a.y, a.z); }
CU2SYCL_HM uint3 operator+(const uint3 &a, const uint3 &b) { return make_uint3(a.x + b.x, a.y + b.y, a.z + b.z); }
CU2SYCL_HM uint3 operator+(const uint3 &a, unsigned int b) { return make_uint3(a.x + b, a.y + b, a.z + b); }
CU2SYCL_HM uint3 operator+(unsigned int b, const uint3 &a) { return make_uint3(b + a.x, b + a.y, b + a.z); }
CU2SYCL_HM void operator+=(uint3 &a, const uint3 &b) { a.x += b.x; a.y += b.y; a.z += b.z; }
CU2SYCL_HM void operator+=(uint3 &a, unsigned int b) { a.x += b; a.y += b; a.z += b; }
CU2SYCL_HM uint3 operator-(const uint3 &a, const uint3 &b) { return make_uint3(a.x - b.x, a.y - b.y, a.z - b.z); }
CU2SYCL_HM uint3 operator-(const uint3 &a, unsigned int b) { return make_uint3(a.x - b, a.y - b, a.z - b); }
CU2SYCL_HM uint3 operator-(unsigned int b, const uint3 &a) { return make_uint3(b - a.x, b - a.y, b - a.z); }
CU2SYCL_HM void operator-=(uint3 &a, const uint3 &b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; }
CU2SYCL_HM void operator-=(uint3 &a, unsigned int b) { a.x -= b; a.y -= b; a.z -= b; }
CU2SYCL_HM uint3 operator*(const uint3 &a, const uint3 &b) { return make_uint3(a.x * b.x, a.y * b.y, a.z * b.z); }
CU2SYCL_HM uint3 operator*(const uint3 &a, unsigned int b) { return make_uint3(a.x * b, a.y * b, a.z * b); }
CU2SYCL_HM uint3 operator*(unsigned int b, const uint3 &a) { return make_uint3(b * a.x, b * a.y, b * a.z); }
CU2SYCL_HM void operator*=(uint3 &a, const uint3 &b) { a.x *= b.x; a.y *= b.y; a.z *= b.z; }
CU2SYCL_HM void operator*=(uint3 &a, unsigned int b) { a.x *= b; a.y *= b; a.z *= b; }
CU2SYCL_HM uint3 operator/(const uint3 &a, const uint3 &b) { return make_uint3(a.x / b.x, a.y / b.y, a.z / b.z); }
CU2SYCL_HM uint3 operator/(const uint3 &a, unsigned int b) { return make_uint3(a.x / b, a.y / b, a.z / b); }
CU2SYCL_HM uint3 operator/(unsigned int b, const uint3 &a) { return make_uint3(b / a.x, b / a.y, b / a.z); }
CU2SYCL_HM void operator/=(uint3 &a, const uint3 &b) { a.x /= b.x; a.y /= b.y; a.z /= b.z; }
CU2SYCL_HM void operator/=(uint3 &a, unsigned int b) { a.x /= b; a.y /= b; a.z /= b; }
CU2SYCL_HM uint3 min(const uint3 &a, const uint3 &b) { return make_uint3((a.x < b.x ? a.x : b.x), (a.y < b.y ? a.y : b.y), (a.z < b.z ? a.z : b.z)); }
CU2SYCL_HM uint3 max(const uint3 &a, const uint3 &b) { return make_uint3((a.x > b.x ? a.x : b.x), (a.y > b.y ? a.y : b.y), (a.z > b.z ? a.z : b.z)); }
CU2SYCL_HM uint3 clamp(const uint3 &v, unsigned int a, unsigned int b) { return make_uint3((v.x < a ? a : (v.x > b ? b : v.x)), (v.y < a ? a : (v.y > b ? b : v.y)), (v.z < a ? a : (v.z > b ? b : v.z))); }
CU2SYCL_HM uint3 clamp(const uint3 &v, const uint3 &a, const uint3 &b) { return make_uint3((v.x < a.x ? a.x : (v.x > b.x ? b.x : v.x)), (v.y < a.y ? a.y : (v.y > b.y ? b.y : v.y)), (v.z < a.z ? a.z : (v.z > b.z ? b.z : v.z))); }
CU2SYCL_HM unsigned int dot(const uint3 &a, const uint3 &b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
CU2SYCL_HM uint4 make_uint4(unsigned int a) { return make_uint4(a, a, a, a); }
CU2SYCL_HM uint4 make_uint4(float4 a) { return make_uint4((unsigned int)a.x, (unsigned int)a.y, (unsigned int)a.z, (unsigned int)a.w); }
CU2SYCL_HM uint4 make_uint4(int4 a) { return make_uint4((unsigned int)a.x, (unsigned int)a.y, (unsigned int)a.z, (unsigned int)a.w); }
CU2SYCL_HM uint4 make_uint4(uint3 a) { return make_uint4(a.x, a.y, a.z, (unsigned int)0); }
CU2SYCL_HM uint4 make_uint4(uint3 a, unsigned int w) { return make_uint4(a.x, a.y, a.z, w); }
CU2SYCL_HM uint4 operator+(const uint4 &a, const uint4 &b) { return make_uint4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }
CU2SYCL_HM uint4 operator+(const uint4 &a, unsigned int b) { return make_uint4(a.x + b, a.y + b, a.z + b, a.w + b); }
CU2SYCL_HM uint4 operator+(unsigned int b, const uint4 &a) { return make_uint4(b + a.x, b + a.y, b + a.z, b + a.w); }
CU2SYCL_HM void operator+=(uint4 &a, const uint4 &b) { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
CU2SYCL_HM void operator+=(uint4 &a, unsigned int b) { a.x += b; a.y += b; a.z += b; a.w += b; }
CU2SYCL_HM uint4 operator-(const uint4 &a, const uint4 &b) { return make_uint4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w); }
CU2SYCL_HM uint4 operator-(const uint4 &a, unsigned int b) { return make_uint4(a.x - b, a.y - b, a.z - b, a.w - b); }
CU2SYCL_HM uint4 operator-(unsigned int b, const uint4 &a) { return make_uint4(b - a.x, b - a.y, b - a.z, b - a.w); }
CU2SYCL_HM void operator-=(uint4 &a, const uint4 &b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; a.w -= b.w; }
CU2SYCL_HM void operator-=(uint4 &a, unsigned int b) { a.x -= b; a.y -= b; a.z -= b; a.w -= b; }
CU2SYCL_HM uint4 operator*(const uint4 &a, const uint4 &b) { return make_uint4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }
CU2SYCL_HM uint4 operator*(const uint4 &a, unsigned int b) { return make_uint4(a.x * b, a.y * b, a.z * b, a.w * b); }
CU2SYCL_HM uint4 operator*(unsigned int b, const uint4 &a) { return make_uint4(b * a.x, b * a.y, b * a.z, b * a.w); }
CU2SYCL_HM void operator*=(uint4 &a, const uint4 &b) { a.x *= b.x; a.y *= b.y; a.z *= b.z; a.w *= b.w; }
CU2SYCL_HM void operator*=(uint4 &a, unsigned int b) { a.x *= b; a.y *= b; a.z *= b; a.w *= b; }
CU2SYCL_HM uint4 operator/(const uint4 &a, const uint4 &b) { return make_uint4(a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w); }
CU2SYCL_HM uint4 operator/(const uint4 &a, unsigned int b) { return make_uint4(a.x / b, a.y / b, a.z / b, a.w / b); }
CU2SYCL_HM uint4 operator/(unsigned int b, const uint4 &a) { return make_uint4(b / a.x, b / a.y, b / a.z, b / a.w); }
CU2SYCL_HM void operator/=(uint4 &a, const uint4 &b) { a.x /= b.x; a.y /= b.y; a.z /= b.z; a.w /= b.w; }
CU2SYCL_HM void operator/=(uint4 &a, unsigned int b) { a.x /= b; a.y /= b; a.z /= b; a.w /= b; }
CU2SYCL_HM uint4 min(const uint4 &a, const uint4 &b) { return make_uint4((a.x < b.x ? a.x : b.x), (a.y < b.y ? a.y : b.y), (a.z < b.z ? a.z : b.z), (a.w < b.w ? a.w : b.w)); }
CU2SYCL_HM uint4 max(const uint4 &a, const uint4 &b) { return make_uint4((a.x > b.x ? a.x : b.x), (a.y > b.y ? a.y : b.y), (a.z > b.z ? a.z : b.z), (a.w > b.w ? a.w : b.w)); }
CU2SYCL_HM uint4 clamp(const uint4 &v, unsigned int a, unsigned int b) { return make_uint4((v.x < a ? a : (v.x > b ? b : v.x)), (v.y < a ? a : (v.y > b ? b : v.y)), (v.z < a ? a : (v.z > b ? b : v.z)), (v.w < a ? a : (v.w > b ? b : v.w))); }
CU2SYCL_HM uint4 clamp(const uint4 &v, const uint4 &a, const uint4 &b) { return make_uint4((v.x < a.x ? a.x : (v.x > b.x ? b.x : v.x)), (v.y < a.y ? a.y : (v.y > b.y ? b.y : v.y)), (v.z < a.z ? a.z : (v.z > b.z ? b.z : v.z)), (v.w < a.w ? a.w : (v.w > b.w ? b.w : v.w))); }
CU2SYCL_HM unsigned int dot(const uint4 &a, const uint4 &b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

CU2SYCL_HM float lerp(float a, float b, float t) { return a + t * (b - a); }
CU2SYCL_HM float clamp(float f, float a, float b) { return sycl::fmax(a, sycl::fmin(f, b)); }
CU2SYCL_HM int clamp(int f, int a, int b) { return f < a ? a : (f > b ? b : f); }
CU2SYCL_HM unsigned int clamp(unsigned int f, unsigned int a, unsigned int b) { return f < a ? a : (f > b ? b : f); }
CU2SYCL_HM float smoothstep(float a, float b, float x) { float y = clamp((x - a) / (b - a), 0.0f, 1.0f); return y * y * (3.0f - 2.0f * y); }
CU2SYCL_HM float fracf(float v) { return v - sycl::floor(v); }

#undef CU2SYCL_HM
