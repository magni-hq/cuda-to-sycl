/* cu2sycl-cc: the CUDA runtime as CMake's CUDA ABI probe (CMakeCUDACompilerABI.cu)
   sees it.  The probe is compiled for the host only; its device query reports
   no CUDA device, as nvcc's probe does on a build machine without a GPU. */
#ifndef CU2SYCL_CMAKE_PROBE_CUDA_RUNTIME_H
#define CU2SYCL_CMAKE_PROBE_CUDA_RUNTIME_H
typedef int cudaError_t;
enum { cudaSuccess = 0, cudaErrorNoDevice = 100 };
struct cudaDeviceProp { char name[256]; int major; int minor; };
static inline cudaError_t cudaGetDeviceCount(int* n) { *n = 0; return cudaErrorNoDevice; }
static inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) { p->major = p->minor = 0; return cudaErrorNoDevice; }
#endif
