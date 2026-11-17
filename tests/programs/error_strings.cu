// cudaGetErrorString / cudaGetErrorName text for the status codes the
// runtime returns, and a failing allocation reported as an error code.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

int main() {
  int bad = 0;
  if (strcmp(cudaGetErrorString(cudaSuccess), "no error")) bad++;
  if (strcmp(cudaGetErrorString(cudaErrorMemoryAllocation), "out of memory")) bad++;
  if (strcmp(cudaGetErrorName(cudaErrorInvalidValue), "cudaErrorInvalidValue")) bad++;
  if (strcmp(cudaGetErrorString(cudaErrorInvalidDevice), "invalid device ordinal")) bad++;
  void *p = nullptr;
  cudaError_t e = cudaMalloc(&p, (size_t)1 << 62);   // more than any device has
  if (e != cudaErrorMemoryAllocation || p != nullptr) {
    printf("huge cudaMalloc: %d %s\n", (int)e, cudaGetErrorString(e));
    bad++;
  }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
