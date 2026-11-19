// __shared__ arrays of pointers to volatile data (volatile qualifies the
// pointee, not the array)
#include <cstdio>
__global__ void k(unsigned *buf, unsigned *out) {
  __shared__ volatile unsigned *rows[4];
  __shared__ volatile unsigned counter;
  if (threadIdx.x < 4) rows[threadIdx.x] = buf + threadIdx.x * 32;
  if (threadIdx.x == 0) counter = 0;
  __syncthreads();
  rows[threadIdx.x / 32][threadIdx.x % 32] = threadIdx.x;
  atomicAdd((unsigned *)&counter, 1u);
  __syncthreads();
  if (threadIdx.x == 0) out[0] = counter + rows[3][31];
}
int main() {
  unsigned *buf, *out, h = 0;
  cudaMalloc(&buf, 128 * sizeof(unsigned));
  cudaMalloc(&out, sizeof(unsigned));
  k<<<1, 128>>>(buf, out);
  cudaMemcpy(&h, out, sizeof h, cudaMemcpyDeviceToHost);
  cudaFree(buf);
  cudaFree(out);
  if (h != 128u + 127u) { printf("FAIL %u\n", h); return 1; }
  printf("OK\n");
  return 0;
}
