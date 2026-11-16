// __device__ globals: an atomic counter (incremented from a device function
// and across launches), an array, and a scalar with an initializer.
#include <cuda_runtime.h>
#include <cstdio>

__device__ unsigned int counter = 0;
__device__ int slots[64];
__device__ int base_value = 7;

__device__ unsigned int take_ticket() { return atomicAdd(&counter, 1u); }

__global__ void tickets(int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    unsigned t = take_ticket();
    if (t < 64) slots[t] = base_value + 1;
  }
}

__global__ void bump() { atomicAdd(&counter, 100u); }

int main() {
  tickets<<<2, 32>>>(50);
  bump<<<1, 1>>>();
  cudaDeviceSynchronize();
  unsigned int c = 0;
  int s[64];
  cudaMemcpyFromSymbol(&c, counter, sizeof(c));
  cudaMemcpyFromSymbol(s, slots, sizeof(s));
  int bad = 0;
  if (c != 150) { printf("counter=%u\n", c); bad++; }
  for (int i = 0; i < 50; ++i)
    if (s[i] != 8) { printf("slot %d = %d\n", i, s[i]); bad++; }
  unsigned zero = 0;
  cudaMemcpyToSymbol(counter, &zero, sizeof(zero));
  tickets<<<1, 10>>>(10);
  cudaMemcpyFromSymbol(&c, counter, sizeof(c));
  if (c != 10) { printf("counter after reset=%u\n", c); bad++; }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
