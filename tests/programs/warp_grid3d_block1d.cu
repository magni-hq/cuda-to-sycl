// Warp reductions in a kernel launched on a 3-D grid with 1-D blocks
// (ggml's rms_norm / quantize_q8_1 shape): the translation keeps a plain
// nd_item<3>, and sub-groups must still be the block's 32-thread x slices.
#include <cuda_runtime.h>
#include <cstdio>

__global__ void rowsum(const float *x, float *y, int n) {
  const int row = blockIdx.z * gridDim.y + blockIdx.y;
  float v = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) v += x[row * n + i];
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o, 32);
  __shared__ float part[32];
  if (threadIdx.x % 32 == 0) part[threadIdx.x / 32] = v;
  __syncthreads();
  if (threadIdx.x < 32) {
    v = threadIdx.x < blockDim.x / 32 ? part[threadIdx.x] : 0.f;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o, 32);
    if (threadIdx.x == 0) y[row] = v + blockIdx.x;
  }
}

int main() {
  const int rows = 3 * 5, n = 300;
  static float hx[rows * n], hy[rows];
  for (int i = 0; i < rows * n; ++i) hx[i] = (float)(i % 7);
  float *x, *y;
  cudaMalloc(&x, sizeof(hx));
  cudaMalloc(&y, sizeof(hy));
  cudaMemcpy(x, hx, sizeof(hx), cudaMemcpyHostToDevice);
  const dim3 grid(1, 5, 3), block(128, 1, 1);
  rowsum<<<grid, block>>>(x, y, n);
  cudaMemcpy(hy, y, sizeof(hy), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int r = 0; r < rows; ++r) {
    float want = 0.f;
    for (int i = 0; i < n; ++i) want += hx[r * n + i];
    if (hy[r] != want) { printf("row %d: %f want %f\n", r, hy[r], want); bad++; }
  }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
