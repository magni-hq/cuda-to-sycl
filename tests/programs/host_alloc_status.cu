// Allocation status codes and memory info: a failing cudaMalloc reports
// cudaErrorMemoryAllocation (not success with a null pointer), zero-byte
// allocations succeed, and cudaMemGetInfo tracks a large allocation.
#include <cuda_runtime.h>
#include <cstdio>

#define EXPECT(c)                                              \
  do {                                                         \
    if (!(c)) { printf("check failed: %s\n", #c); bad++; }     \
  } while (0)

__global__ void fill(int *p, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = i;
}

static cudaError_t device_malloc(void **ptr, size_t size, int device) {
  cudaSetDevice(device);
  cudaError_t err = cudaMalloc(ptr, size);
  return err;
}

int main() {
  int bad = 0;
  const size_t absurd = (size_t)1 << 60;

  float *a = (float *)0x1;
  cudaError_t e = cudaMalloc(&a, absurd);
  EXPECT(e == cudaErrorMemoryAllocation);
  EXPECT(a == nullptr);
  if (cudaMalloc((void **)&a, absurd) != cudaSuccess) (void)cudaGetLastError();
  else { printf("absurd cudaMalloc succeeded\n"); bad++; }

  void *v = nullptr;
  EXPECT(device_malloc(&v, absurd, 0) == cudaErrorMemoryAllocation);
  EXPECT(cudaMalloc(&v, 0) == cudaSuccess);   // CUDA: success, null pointer

  double *h = nullptr;
  EXPECT(cudaMallocHost((void **)&h, 64 * sizeof(double)) == cudaSuccess && h != nullptr);
  EXPECT(cudaFreeHost(h) == cudaSuccess);

  size_t free0 = 0, total = 0;
  EXPECT(cudaMemGetInfo(&free0, &total) == cudaSuccess);
  EXPECT(total > 0 && free0 <= total);

  const size_t big = (size_t)128 << 20;
  int *d = nullptr;
  EXPECT(cudaMalloc(&d, big) == cudaSuccess && d != nullptr);
  const int n = (int)(big / sizeof(int));
  fill<<<(n + 255) / 256, 256>>>(d, n);   // touch it so lazily committing backends commit
  cudaDeviceSynchronize();
  size_t free1 = 0, total1 = 0;
  EXPECT(cudaMemGetInfo(&free1, &total1) == cudaSuccess);
  EXPECT(total1 == total && free1 <= total1);
  if (!(free1 + big / 2 <= free0))
    printf("free memory did not drop: %zu -> %zu\n", free0, free1), bad++;
  int last = 0;
  cudaMemcpy(&last, d + n - 1, sizeof(int), cudaMemcpyDeviceToHost);
  EXPECT(last == n - 1);
  EXPECT(cudaFree(d) == cudaSuccess);

  int *m = nullptr;
  EXPECT(cudaMallocManaged(&m, 16 * sizeof(int)) == cudaSuccess && m != nullptr);
  EXPECT(cudaFree(m) == cudaSuccess);
  EXPECT(cudaFree(nullptr) == cudaSuccess);

  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
