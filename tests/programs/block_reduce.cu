// Classic two-level block reduction: warp shuffles + shared partials,
// with volatile shared, multiple blocks, and a final atomicAdd.
#include <cuda_runtime.h>
#include <cstdio>

__inline__ __device__ int warp_reduce(int v) {
  for (int off = warpSize / 2; off > 0; off /= 2) v += __shfl_down_sync(0xffffffff, v, off);
  return v;
}

__device__ int block_reduce(int v) {
  __shared__ int partial[32];
  int lane = threadIdx.x % warpSize, wid = threadIdx.x / warpSize;
  v = warp_reduce(v);
  if (lane == 0) partial[wid] = v;
  __syncthreads();
  v = (threadIdx.x < blockDim.x / warpSize) ? partial[lane] : 0;
  if (wid == 0) v = warp_reduce(v);
  return v;
}

__global__ void reduce(const int *in, int *out, int n) {
  volatile __shared__ int flag[1];
  int sum = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) sum += in[i];
  sum = block_reduce(sum);
  if (threadIdx.x == 0) { flag[0] = 1; atomicAdd(out, sum + flag[0] - 1); }
}

int main() {
  const int n = 100000;
  int *h = new int[n];
  long long want = 0;
  for (int i = 0; i < n; ++i) { h[i] = (i % 13) - 6; want += h[i]; }
  int *din, *dout;
  cudaMalloc(&din, n * sizeof(int));
  cudaMalloc(&dout, sizeof(int));
  cudaMemcpy(din, h, n * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemset(dout, 0, sizeof(int));
  reduce<<<16, 256>>>(din, dout, n);
  int got = 0;
  cudaMemcpy(&got, dout, sizeof(int), cudaMemcpyDeviceToHost);
  delete[] h;
  int bad = got != (int)want;
  if (bad) printf("sum=%d want %lld\n", got, want);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
