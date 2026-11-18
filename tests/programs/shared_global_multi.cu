// A namespace-scope __shared__ array used by several device functions (a
// per-block generator state written by one helper and read by another): each
// block has its own copy, as in CUDA.
#include <cstdio>
#define N 64
__device__ __shared__ unsigned state[N];
__device__ __shared__ int total;

__device__ void seed(unsigned s) {
  state[threadIdx.x] = s * 1664525u + threadIdx.x;
  if (threadIdx.x == 0) total = 0;
}
__device__ unsigned next(int i) { return state[(threadIdx.x + i) % N] ^ (state[threadIdx.x] >> 3); }
__device__ void accumulate(int v) { atomicAdd(&total, v & 7); }

__global__ void k(unsigned *out, int *sums) {
  seed(blockIdx.x + 1);
  __syncthreads();
  const unsigned r = next(1);
  accumulate((int)r);
  __syncthreads();
  out[blockIdx.x * N + threadIdx.x] = r;
  if (threadIdx.x == 0) sums[blockIdx.x] = total;
}

int main() {
  const int B = 8;
  unsigned *d, h[B * N];
  int *ds, hs[B];
  cudaMalloc(&d, sizeof h);
  cudaMalloc(&ds, sizeof hs);
  k<<<B, N>>>(d, ds);
  cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
  cudaMemcpy(hs, ds, sizeof hs, cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int b = 0; b < B; ++b) {
    unsigned st[N];
    int sum = 0;
    for (int t = 0; t < N; ++t) st[t] = (b + 1) * 1664525u + t;
    for (int t = 0; t < N; ++t) {
      const unsigned r = st[(t + 1) % N] ^ (st[t] >> 3);
      bad += h[b * N + t] != r;
      sum += r & 7;
    }
    bad += hs[b] != sum;
  }
  printf(bad ? "FAIL (%d)\n" : "OK\n", bad);
  return bad ? 1 : 0;
}
