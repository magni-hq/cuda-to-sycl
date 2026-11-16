// 64-bit atomics: double atomicAdd (global and shared), unsigned long long
// atomicAdd / atomicMax / atomicMin.
#include <cuda_runtime.h>
#include <cstdio>

__global__ void dbl(double *sum, unsigned long long *u) {
  __shared__ double block_sum;
  if (threadIdx.x == 0) block_sum = 0.0;
  __syncthreads();
  atomicAdd(&block_sum, 0.25);
  atomicAdd(sum, 0.5);
  unsigned long long i = blockIdx.x * blockDim.x + threadIdx.x;
  atomicAdd(&u[0], 1ull << 33);
  atomicMax(&u[1], i * 1000000000ull);
  atomicMin(&u[2], i + 5ull);
  __syncthreads();
  if (threadIdx.x == 0) atomicAdd(&sum[1], block_sum);
}

int main() {
  double *sum;
  unsigned long long *u;
  cudaMalloc(&sum, 2 * sizeof(double));
  cudaMalloc(&u, 3 * sizeof(unsigned long long));
  double z[2] = {0, 0};
  unsigned long long hu[3] = {0, 0, ~0ull};
  cudaMemcpy(sum, z, sizeof(z), cudaMemcpyHostToDevice);
  cudaMemcpy(u, hu, sizeof(hu), cudaMemcpyHostToDevice);
  dbl<<<4, 256>>>(sum, u);
  cudaMemcpy(z, sum, sizeof(z), cudaMemcpyDeviceToHost);
  cudaMemcpy(hu, u, sizeof(hu), cudaMemcpyDeviceToHost);
  int bad = 0;
  if (z[0] != 512.0) { printf("sum=%f\n", z[0]); bad++; }
  if (z[1] != 256.0) { printf("shared sum=%f\n", z[1]); bad++; }
  if (hu[0] != 1024ull << 33) { printf("u0=%llu\n", hu[0]); bad++; }
  if (hu[1] != 1023ull * 1000000000ull) { printf("u1=%llu\n", hu[1]); bad++; }
  if (hu[2] != 5ull) { printf("u2=%llu\n", hu[2]); bad++; }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
