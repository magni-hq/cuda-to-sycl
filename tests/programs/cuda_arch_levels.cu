// __CUDA_ARCH__ comparisons and value uses resolve to the --cuda-arch level
// (default 800) in device code and stay undefined (0 in #if) on the host; the
// reported compute capability matches; runtime error/occupancy helpers work.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

#define CC_VOLTA  700
#define CC_AMPERE 800
#define CC_HOPPER 900

#if __CUDA_ARCH__ >= CC_AMPERE
#define FAST_PATH_AVAILABLE
#endif

#ifdef __CUDA_ARCH__
#define ARCH_VALUE __CUDA_ARCH__
#else
#define ARCH_VALUE -1
#endif

#define CHECK_GEN(err, success, error_fn)                                   \
  do {                                                                      \
    auto e_ = (err);                                                        \
    if (e_ != (success)) { printf("error: %s\n", error_fn(e_)); bad++; }    \
  } while (0)
#define CHECK(err) CHECK_GEN(err, cudaSuccess, cudaGetErrorString)

__host__ __device__ int level() {
#if __CUDA_ARCH__ >= CC_HOPPER
  return 3;
#elif __CUDA_ARCH__ >= CC_AMPERE
  return 2;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= CC_VOLTA
  return 1;
#else
  return 0;   // host
#endif
}

__global__ void k(int *o) {
  o[0] = level();
  o[1] = ARCH_VALUE;
#ifdef FAST_PATH_AVAILABLE
  o[2] = 1;
#else
  o[2] = 0;
#endif
#if __CUDA_ARCH__ != 610
  o[3] = 1;
#else
  o[3] = 0;
#endif
}

int main() {
  int bad = 0;
  int *o;
  CHECK(cudaMalloc(&o, 4 * sizeof(int)));
  k<<<1, 1>>>(o);
  int h[4];
  CHECK(cudaMemcpy(h, o, sizeof(h), cudaMemcpyDeviceToHost));
  if (h[0] != 2) { printf("device level %d\n", h[0]); bad++; }
  if (h[1] != 800) { printf("device __CUDA_ARCH__ %d\n", h[1]); bad++; }
  if (h[2] != 1 || h[3] != 1) { printf("device feature macros %d %d\n", h[2], h[3]); bad++; }
  if (level() != 0) { printf("host level %d\n", level()); bad++; }
  if (ARCH_VALUE != -1) { printf("host sees __CUDA_ARCH__\n"); bad++; }
#ifdef FAST_PATH_AVAILABLE
  printf("host sees a device-only feature macro\n");
  bad++;
#endif
  cudaDeviceProp p;
  CHECK(cudaGetDeviceProperties(&p, 0));
  if (p.major * 100 + p.minor * 10 != 800) { printf("compute capability %d.%d\n", p.major, p.minor); bad++; }
  if (strlen(cudaGetErrorString(cudaSuccess)) == 0) { printf("empty error string\n"); bad++; }
  int nb = -1;
  CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, 256, 0));
  if (nb < 1 || nb > 32) { printf("occupancy %d\n", nb); bad++; }
  CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, 1 << 30, 0));
  if (nb != 0) { printf("occupancy for an impossible block %d\n", nb); bad++; }
#if !defined(CUDART_VERSION) || CUDART_VERSION < 11000
  printf("CUDART_VERSION missing\n");
  bad++;
#endif
#ifdef __CUDA_ARCH_LIST__
  if (__CUDA_ARCH_LIST__ != 800) { printf("__CUDA_ARCH_LIST__ %d\n", __CUDA_ARCH_LIST__); bad++; }
#else
  printf("__CUDA_ARCH_LIST__ undefined on the host\n");
  bad++;
#endif
  cudaStream_t st;
  CHECK(cudaStreamCreate(&st));
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusActive;
  CHECK(cudaStreamIsCapturing(st, &cs));
  if (cs != cudaStreamCaptureStatusNone) { printf("capturing\n"); bad++; }
  CHECK(cudaStreamDestroy(st));
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
