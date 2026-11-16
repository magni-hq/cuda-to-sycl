// Streams + events: work on s1 is made visible to s2 via cudaStreamWaitEvent;
// async copies on streams; event timing; cudaEventQuery after sync.
#include <cuda_runtime.h>
#include <cstdio>

__global__ void slow_fill(int *a, int n, int v) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    int acc = 0;
    for (int k = 0; k < 2000; ++k) acc += (k ^ i) & 1;
    a[i] = v + (acc & 0);
  }
}

__global__ void add_one(const int *a, int *b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) b[i] = a[i] + 1;
}

int main() {
  const int n = 1 << 14;
  int *a, *b, *hb;
  cudaMalloc(&a, n * sizeof(int));
  cudaMalloc(&b, n * sizeof(int));
  cudaMallocHost((void **)&hb, n * sizeof(int));
  cudaStream_t s1;
  cudaStream_t s2;
  cudaStreamCreate(&s1);
  cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking);
  cudaEvent_t start, done, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&done);
  cudaEventCreate(&stop);
  int bad = 0;
  for (int rep = 0; rep < 3; ++rep) {
    cudaEventRecord(start, s1);
    slow_fill<<<(n + 255) / 256, 256, 0, s1>>>(a, n, 41 + rep);
    cudaEventRecord(done, s1);
    cudaStreamWaitEvent(s2, done, 0);
    add_one<<<(n + 255) / 256, 256, 0, s2>>>(a, b, n);
    cudaMemcpyAsync(hb, b, n * sizeof(int), cudaMemcpyDeviceToHost, s2);
    cudaEventRecord(stop, s2);
    cudaStreamSynchronize(s2);
    for (int i = 0; i < n; ++i)
      if (hb[i] != 42 + rep) { if (bad < 5) printf("rep %d b[%d]=%d\n", rep, i, hb[i]); bad++; }
    float ms = -1.0f;
    cudaEventElapsedTime(&ms, start, stop);
    if (!(ms >= 0.0f)) { printf("elapsed %f\n", ms); bad++; }
    if (cudaEventQuery(stop) != cudaSuccess) { printf("event not complete\n"); bad++; }
  }
  cudaEventDestroy(start);
  cudaEventDestroy(done);
  cudaEventDestroy(stop);
  cudaStreamDestroy(s1);
  cudaStreamDestroy(s2);
  cudaFreeHost(hb);
  cudaFree(a);
  cudaFree(b);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
