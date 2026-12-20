/* cu2sycl: C-compatible stand-in for CUDA's <vector_types.h>, for C sources that use CUDA's types
 * but no CUDA calls (those are translated as C++).  Same layout as cu2sycl's types. */

#ifndef CU2SYCL_C_VECTOR_TYPES_H
#define CU2SYCL_C_VECTOR_TYPES_H
#include "host_defines.h"

typedef struct { float x; } float1;
typedef struct __attribute__((aligned(8))) { float x, y; } float2;
typedef struct { float x, y, z; } float3;
typedef struct __attribute__((aligned(16))) { float x, y, z, w; } float4;
typedef struct { double x; } double1;
typedef struct __attribute__((aligned(16))) { double x, y; } double2;
typedef struct { double x, y, z; } double3;
typedef struct __attribute__((aligned(16))) { double x, y, z, w; } double4;
typedef struct { int x; } int1;
typedef struct __attribute__((aligned(8))) { int x, y; } int2;
typedef struct { int x, y, z; } int3;
typedef struct __attribute__((aligned(16))) { int x, y, z, w; } int4;
typedef struct { unsigned int x; } uint1;
typedef struct __attribute__((aligned(8))) { unsigned int x, y; } uint2;
typedef struct { unsigned int x, y, z; } uint3;
typedef struct __attribute__((aligned(16))) { unsigned int x, y, z, w; } uint4;
typedef struct { short x; } short1;
typedef struct __attribute__((aligned(4))) { short x, y; } short2;
typedef struct { short x, y, z; } short3;
typedef struct __attribute__((aligned(8))) { short x, y, z, w; } short4;
typedef struct { unsigned short x; } ushort1;
typedef struct __attribute__((aligned(4))) { unsigned short x, y; } ushort2;
typedef struct { unsigned short x, y, z; } ushort3;
typedef struct __attribute__((aligned(8))) { unsigned short x, y, z, w; } ushort4;
typedef struct { signed char x; } char1;
typedef struct __attribute__((aligned(2))) { signed char x, y; } char2;
typedef struct { signed char x, y, z; } char3;
typedef struct __attribute__((aligned(4))) { signed char x, y, z, w; } char4;
typedef struct { unsigned char x; } uchar1;
typedef struct __attribute__((aligned(2))) { unsigned char x, y; } uchar2;
typedef struct { unsigned char x, y, z; } uchar3;
typedef struct __attribute__((aligned(4))) { unsigned char x, y, z, w; } uchar4;
typedef struct { long long x; } longlong1;
typedef struct __attribute__((aligned(16))) { long long x, y; } longlong2;
typedef struct { long long x, y, z; } longlong3;
typedef struct __attribute__((aligned(16))) { long long x, y, z, w; } longlong4;
typedef struct { unsigned long long x; } ulonglong1;
typedef struct __attribute__((aligned(16))) { unsigned long long x, y; } ulonglong2;
typedef struct { unsigned long long x, y, z; } ulonglong3;
typedef struct __attribute__((aligned(16))) { unsigned long long x, y, z, w; } ulonglong4;
typedef struct { long x; } long1;
typedef struct __attribute__((aligned(2 * sizeof(long)))) { long x, y; } long2;
typedef struct { long x, y, z; } long3;
typedef struct __attribute__((aligned(16))) { long x, y, z, w; } long4;
typedef struct { unsigned long x; } ulong1;
typedef struct __attribute__((aligned(2 * sizeof(long)))) { unsigned long x, y; } ulong2;
typedef struct { unsigned long x, y, z; } ulong3;
typedef struct __attribute__((aligned(16))) { unsigned long x, y, z, w; } ulong4;
typedef struct { unsigned int x, y, z; } dim3;

#endif
