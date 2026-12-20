/* cu2sycl: C-compatible stand-in for CUDA's <driver_types.h>, for C sources that use CUDA's types
 * but no CUDA calls (those are translated as C++).  Same layout as cu2sycl's types. */

#ifndef CU2SYCL_C_DRIVER_TYPES_H
#define CU2SYCL_C_DRIVER_TYPES_H
#include "host_defines.h"
#include <stddef.h>

/* cudaError_t is an int in cu2sycl's C++ translation, as are these codes */
typedef int cudaError_t;
typedef int cudaError;
#define cudaSuccess 0
#define cudaErrorInvalidValue 1
#define cudaErrorMemoryAllocation 2
#define cudaErrorInitializationError 3
#define cudaErrorInvalidDevice 101
#define cudaErrorNotReady 600
#define cudaErrorIllegalAddress 700
#define cudaErrorNotSupported 801
#define cudaErrorUnknown 999

/* opaque handles: passed through C code, created and used by translated C++ */
typedef struct CUstream_st *cudaStream_t;
typedef struct CUevent_st *cudaEvent_t;
typedef struct CUgraph_st *cudaGraph_t;
typedef struct CUgraphExec_st *cudaGraphExec_t;
typedef unsigned long long cudaTextureObject_t;
typedef unsigned long long cudaSurfaceObject_t;

enum cudaMemcpyKind { cudaMemcpyHostToHost = 0, cudaMemcpyHostToDevice = 1,
  cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3, cudaMemcpyDefault = 4 };
#define cudaHostAllocDefault 0x00
#define cudaHostAllocPortable 0x01
#define cudaHostAllocMapped 0x02
#define cudaHostAllocWriteCombined 0x04
#define cudaStreamDefault 0x00
#define cudaStreamNonBlocking 0x01
#define cudaEventDefault 0x00
#define cudaEventBlockingSync 0x01
#define cudaEventDisableTiming 0x02

#endif
