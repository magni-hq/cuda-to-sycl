// Constants, enumerations and flags of the CUDA runtime that programs use
// directly, and toolkit headers they include (math_constants.h, the atomic
// and intrinsic headers): they must exist with CUDA's values.
#include <cuda_runtime.h>
#include <device_atomic_functions.h>
#include <host_defines.h>
#include <math_constants.h>
#include <sm_20_intrinsics.h>
#include <cstdio>
#include <cmath>

__global__ void consts(float *f, double *d) {
  f[0] = CUDART_PI_F;
  f[1] = CUDART_INF_F;
  f[2] = CUDART_SQRT_HALF_F;
  f[3] = CUDART_NEG_ZERO_F;
  d[0] = CUDART_PI;
  d[1] = CUDART_NAN;
  d[2] = CUDART_LN2;
}

// CUDA builtins called with the global qualifier
__global__ void count(int *c) { ::atomicAdd(c, 1); ::atomicMax(c + 1, (int)threadIdx.x); }

int main() {
  int fails = 0;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)
  float *f;
  double *d;
  cudaMalloc(&f, 4 * sizeof(float));
  cudaMalloc(&d, 3 * sizeof(double));
  consts<<<1, 1>>>(f, d);
  float hf[4];
  double hd[3];
  cudaMemcpy(hf, f, sizeof hf, cudaMemcpyDeviceToHost);
  cudaMemcpy(hd, d, sizeof hd, cudaMemcpyDeviceToHost);
  CHECK(std::fabs(hf[0] - 3.14159265f) < 1e-6f);
  CHECK(std::isinf(hf[1]) && hf[1] > 0);
  CHECK(std::fabs(hf[2] - 0.70710678f) < 1e-6f);
  CHECK(hf[3] == 0.f && std::signbit(hf[3]));
  CHECK(std::fabs(hd[0] - 3.141592653589793) < 1e-15);
  CHECK(std::isnan(hd[1]));
  CHECK(std::fabs(hd[2] - 0.6931471805599453) < 1e-15);
  CHECK(CUDART_TWO_TO_23_F == 8388608.0f);

  // enumerations and error codes with CUDA's values
  cudaMemoryAdvise adv = cudaMemAdviseSetPreferredLocation;
  CHECK((int)adv == 3);
  cudaGraphNodeType nt = cudaGraphNodeTypeKernel;
  CHECK((int)nt == 0);
  CHECK((int)cudaErrorInvalidDevicePointer == 17);
  CHECK((int)cudaErrorIllegalAddress == 700);
  CHECK((int)cudaErrorNotSupported == 801);
  cudaChannelFormatKind ck = cudaChannelFormatKindUnsignedNormalized8X1;
  CHECK((int)ck == 5);
  CHECK(cudaHostAllocWriteCombined == 4 && cudaEventInterprocess == 4 && cudaArrayDefault == 0);
  CHECK(cudaInvalidDeviceId == -2 && cudaDeviceScheduleMask == 7);

  int *c;
  cudaMalloc(&c, 2 * sizeof(int));
  cudaMemset(c, 0, 2 * sizeof(int));
  count<<<2, 64>>>(c);
  int hc[2];
  cudaMemcpy(hc, c, sizeof hc, cudaMemcpyDeviceToHost);
  CHECK(hc[0] == 128 && hc[1] == 63);
  cudaFree(c);

  // a flag the runtime accepts
  float *hp;
  CHECK(cudaHostAlloc(&hp, 64, cudaHostAllocDefault | cudaHostAllocWriteCombined) == cudaSuccess);
  hp[0] = 1.f;
  CHECK(hp[0] == 1.f);
  cudaFreeHost(hp);
  cudaFree(f);
  cudaFree(d);
  if (fails) return 1;
  printf("OK\n");
  return 0;
}
