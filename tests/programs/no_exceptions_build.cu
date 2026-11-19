// cu2sycl-test: host-flags=-fno-exceptions
// A project built with -fno-exceptions (common in CUDA code bases): the
// translation and every runtime library it pulls in must compile without
// C++ exceptions, and work.  (CUDA's own Thrust does not build without
// exceptions, so the program does not use it.)
#include <cub/cub.cuh>
#include <cublas_v2.h>
#include <cufft.h>
#include <curand.h>
#include <cusolverDn.h>
#include <cusparse.h>
#include <cstdio>
#include <vector>

__global__ void fill(float *x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = (float)(i % 7);
}

int main() {
  int fails = 0;
  const int n = 1024;
  float *d;
  cudaMalloc(&d, n * sizeof(float));
  fill<<<(n + 255) / 256, 256>>>(d, n);
  if (cudaGetLastError() != cudaSuccess) ++fails;

  // cuBLAS: sum of |x|
  cublasHandle_t h;
  cublasCreate(&h);
  float asum = 0.f;
  cublasSasum(h, n, d, 1, &asum);
  float want = 0.f;
  for (int i = 0; i < n; ++i) want += (float)(i % 7);
  if (asum != want) { printf("FAIL cublasSasum %g vs %g\n", asum, want); ++fails; }
  cublasDestroy(h);

  // CUB reduction
  float *out;
  cudaMalloc(&out, sizeof(float));
  void *tmp = nullptr;
  size_t tb = 0;
  cub::DeviceReduce::Sum(tmp, tb, d, out, n);
  cudaMalloc(&tmp, tb);
  cub::DeviceReduce::Sum(tmp, tb, d, out, n);
  float cs = 0.f;
  cudaMemcpy(&cs, out, sizeof(float), cudaMemcpyDeviceToHost);
  if (cs != want) { printf("FAIL cub::DeviceReduce::Sum %g\n", cs); ++fails; }

  // cuRAND: uniform numbers in (0, 1]
  curandGenerator_t g;
  curandCreateGenerator(&g, CURAND_RNG_PSEUDO_DEFAULT);
  curandSetPseudoRandomGeneratorSeed(g, 1234ULL);
  curandGenerateUniform(g, d, n);
  std::vector<float> u(n);
  cudaMemcpy(u.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost);
  for (float x : u)
    if (!(x > 0.f && x <= 1.f)) { printf("FAIL curand %g\n", x); ++fails; break; }
  curandDestroyGenerator(g);

  // cuFFT: forward transform of a constant is n at bin 0
  cufftHandle plan;
  cufftComplex *c;
  cudaMalloc(&c, 64 * sizeof(cufftComplex));
  std::vector<cufftComplex> hc(64, cufftComplex{1.f, 0.f});
  cudaMemcpy(c, hc.data(), 64 * sizeof(cufftComplex), cudaMemcpyHostToDevice);
  cufftPlan1d(&plan, 64, CUFFT_C2C, 1);
  cufftExecC2C(plan, c, c, CUFFT_FORWARD);
  cudaMemcpy(hc.data(), c, 64 * sizeof(cufftComplex), cudaMemcpyDeviceToHost);
  if (hc[0].x < 63.9f || hc[0].x > 64.1f) { printf("FAIL cufft %g\n", hc[0].x); ++fails; }
  cufftDestroy(plan);

  // cuSPARSE and cuSOLVER handles (create / destroy)
  cusparseHandle_t sp;
  if (cusparseCreate(&sp) != CUSPARSE_STATUS_SUCCESS) { printf("FAIL cusparseCreate\n"); ++fails; }
  cusparseDestroy(sp);
  cusolverDnHandle_t so;
  if (cusolverDnCreate(&so) != CUSOLVER_STATUS_SUCCESS) { printf("FAIL cusolverDnCreate\n"); ++fails; }
  cusolverDnDestroy(so);

  // the runtime's error path: an invalid device is reported, not thrown
  if (cudaSetDevice(9999) == cudaSuccess) { printf("FAIL cudaSetDevice(9999)\n"); ++fails; }
  cudaGetLastError();

  cudaFree(d);
  cudaFree(out);
  cudaFree(tmp);
  cudaFree(c);
  if (fails) return 1;
  printf("OK\n");
  return 0;
}
