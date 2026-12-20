/* cu2sycl: C-compatible stand-in for CUDA's <vector_functions.h>, for C sources that use CUDA's types
 * but no CUDA calls (those are translated as C++).  Same layout as cu2sycl's types. */

#ifndef CU2SYCL_C_VECTOR_FUNCTIONS_H
#define CU2SYCL_C_VECTOR_FUNCTIONS_H
#include "vector_types.h"

static inline float1 make_float1(float x) { float1 r = { x }; return r; }
static inline float2 make_float2(float x, float y) { float2 r = { x, y }; return r; }
static inline float3 make_float3(float x, float y, float z) { float3 r = { x, y, z }; return r; }
static inline float4 make_float4(float x, float y, float z, float w) { float4 r = { x, y, z, w }; return r; }
static inline double1 make_double1(double x) { double1 r = { x }; return r; }
static inline double2 make_double2(double x, double y) { double2 r = { x, y }; return r; }
static inline double3 make_double3(double x, double y, double z) { double3 r = { x, y, z }; return r; }
static inline double4 make_double4(double x, double y, double z, double w) { double4 r = { x, y, z, w }; return r; }
static inline int1 make_int1(int x) { int1 r = { x }; return r; }
static inline int2 make_int2(int x, int y) { int2 r = { x, y }; return r; }
static inline int3 make_int3(int x, int y, int z) { int3 r = { x, y, z }; return r; }
static inline int4 make_int4(int x, int y, int z, int w) { int4 r = { x, y, z, w }; return r; }
static inline uint1 make_uint1(unsigned int x) { uint1 r = { x }; return r; }
static inline uint2 make_uint2(unsigned int x, unsigned int y) { uint2 r = { x, y }; return r; }
static inline uint3 make_uint3(unsigned int x, unsigned int y, unsigned int z) { uint3 r = { x, y, z }; return r; }
static inline uint4 make_uint4(unsigned int x, unsigned int y, unsigned int z, unsigned int w) { uint4 r = { x, y, z, w }; return r; }
static inline short1 make_short1(short x) { short1 r = { x }; return r; }
static inline short2 make_short2(short x, short y) { short2 r = { x, y }; return r; }
static inline short3 make_short3(short x, short y, short z) { short3 r = { x, y, z }; return r; }
static inline short4 make_short4(short x, short y, short z, short w) { short4 r = { x, y, z, w }; return r; }
static inline ushort1 make_ushort1(unsigned short x) { ushort1 r = { x }; return r; }
static inline ushort2 make_ushort2(unsigned short x, unsigned short y) { ushort2 r = { x, y }; return r; }
static inline ushort3 make_ushort3(unsigned short x, unsigned short y, unsigned short z) { ushort3 r = { x, y, z }; return r; }
static inline ushort4 make_ushort4(unsigned short x, unsigned short y, unsigned short z, unsigned short w) { ushort4 r = { x, y, z, w }; return r; }
static inline char1 make_char1(signed char x) { char1 r = { x }; return r; }
static inline char2 make_char2(signed char x, signed char y) { char2 r = { x, y }; return r; }
static inline char3 make_char3(signed char x, signed char y, signed char z) { char3 r = { x, y, z }; return r; }
static inline char4 make_char4(signed char x, signed char y, signed char z, signed char w) { char4 r = { x, y, z, w }; return r; }
static inline uchar1 make_uchar1(unsigned char x) { uchar1 r = { x }; return r; }
static inline uchar2 make_uchar2(unsigned char x, unsigned char y) { uchar2 r = { x, y }; return r; }
static inline uchar3 make_uchar3(unsigned char x, unsigned char y, unsigned char z) { uchar3 r = { x, y, z }; return r; }
static inline uchar4 make_uchar4(unsigned char x, unsigned char y, unsigned char z, unsigned char w) { uchar4 r = { x, y, z, w }; return r; }
static inline longlong1 make_longlong1(long long x) { longlong1 r = { x }; return r; }
static inline longlong2 make_longlong2(long long x, long long y) { longlong2 r = { x, y }; return r; }
static inline longlong3 make_longlong3(long long x, long long y, long long z) { longlong3 r = { x, y, z }; return r; }
static inline longlong4 make_longlong4(long long x, long long y, long long z, long long w) { longlong4 r = { x, y, z, w }; return r; }
static inline ulonglong1 make_ulonglong1(unsigned long long x) { ulonglong1 r = { x }; return r; }
static inline ulonglong2 make_ulonglong2(unsigned long long x, unsigned long long y) { ulonglong2 r = { x, y }; return r; }
static inline ulonglong3 make_ulonglong3(unsigned long long x, unsigned long long y, unsigned long long z) { ulonglong3 r = { x, y, z }; return r; }
static inline ulonglong4 make_ulonglong4(unsigned long long x, unsigned long long y, unsigned long long z, unsigned long long w) { ulonglong4 r = { x, y, z, w }; return r; }
static inline long1 make_long1(long x) { long1 r = { x }; return r; }
static inline long2 make_long2(long x, long y) { long2 r = { x, y }; return r; }
static inline long3 make_long3(long x, long y, long z) { long3 r = { x, y, z }; return r; }
static inline long4 make_long4(long x, long y, long z, long w) { long4 r = { x, y, z, w }; return r; }
static inline ulong1 make_ulong1(unsigned long x) { ulong1 r = { x }; return r; }
static inline ulong2 make_ulong2(unsigned long x, unsigned long y) { ulong2 r = { x, y }; return r; }
static inline ulong3 make_ulong3(unsigned long x, unsigned long y, unsigned long z) { ulong3 r = { x, y, z }; return r; }
static inline ulong4 make_ulong4(unsigned long x, unsigned long y, unsigned long z, unsigned long w) { ulong4 r = { x, y, z, w }; return r; }

#endif
