/* cu2sycl: C-compatible stand-in for CUDA's <host_defines.h>, for C sources that use CUDA's types
 * but no CUDA calls (those are translated as C++).  As in a host-only CUDA compile, the execution
 * space qualifiers expand to nothing and __align__ to the compiler's alignment attribute. */
#ifndef CU2SYCL_C_HOST_DEFINES_H
#define CU2SYCL_C_HOST_DEFINES_H

#ifndef __align__
#define __align__(n) __attribute__((aligned(n)))
#endif
#ifndef __builtin_align__
#define __builtin_align__(n) __align__(n)
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __global__
#define __global__
#endif
#ifndef __constant__
#define __constant__
#endif
#ifndef __shared__
#define __shared__
#endif
#ifndef __managed__
#define __managed__
#endif
#ifndef __forceinline__
#define __forceinline__ __inline__ __attribute__((always_inline))
#endif
#ifndef __noinline__
#define __noinline__ __attribute__((noinline))
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif
#ifndef __cudart_builtin__
#define __cudart_builtin__
#endif
#ifndef __device_builtin__
#define __device_builtin__
#endif
#ifndef CUDARTAPI
#define CUDARTAPI
#endif

#endif
