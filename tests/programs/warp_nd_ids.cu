// Warp operations with 2-D and 3-D blocks of odd extents (a kernel launched
// linearised): every thread's threadIdx / blockIdx / blockDim / gridDim must
// be CUDA's, and warps must be 32 consecutive linear thread ids.
#include <cstdio>

__global__ void ids3(int *out) {
  const int t = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  const int b = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  const int nt = blockDim.x * blockDim.y * blockDim.z;
  int *o = out + 8 * (b * nt + t);
  o[0] = threadIdx.x;
  o[1] = threadIdx.y;
  o[2] = threadIdx.z;
  o[3] = blockIdx.x;
  o[4] = blockIdx.y;
  o[5] = blockIdx.z;
  o[6] = gridDim.x * 10000 + gridDim.y * 100 + gridDim.z;
  // lane 0 of the thread's warp (warps are 32 consecutive linear ids)
  o[7] = __shfl_sync(0xffffffff, t, 0);
}

__global__ void ids2(int *out) {
  const int t = threadIdx.x + blockDim.x * threadIdx.y;
  const int b = blockIdx.x + gridDim.x * blockIdx.y;
  int *o = out + 3 * (b * blockDim.x * blockDim.y + t);
  o[0] = threadIdx.x + 1000 * threadIdx.y;
  o[1] = blockIdx.x + 1000 * blockIdx.y;
  o[2] = __shfl_xor_sync(0xffffffff, t, 1);
}

int main() {
  bool ok = true;
  {
    const dim3 block(12, 4, 2), grid(7, 3, 5);  // 96 threads, 105 blocks
    const int nt = 96, nb = 105, n = 8 * nt * nb;
    int *d, *h = new int[n];
    cudaMalloc(&d, n * sizeof(int));
    ids3<<<grid, block>>>(d);
    cudaMemcpy(h, d, n * sizeof(int), cudaMemcpyDeviceToHost);
    for (int bz = 0; bz < 5; ++bz)
      for (int by = 0; by < 3; ++by)
        for (int bx = 0; bx < 7; ++bx)
          for (int tz = 0; tz < 2; ++tz)
            for (int ty = 0; ty < 4; ++ty)
              for (int tx = 0; tx < 12; ++tx) {
                const int t = tx + 12 * (ty + 4 * tz), b = bx + 7 * (by + 3 * bz);
                const int *o = h + 8 * (b * nt + t);
                ok &= o[0] == tx && o[1] == ty && o[2] == tz && o[3] == bx && o[4] == by && o[5] == bz &&
                      o[6] == 70305 && o[7] == (t / 32) * 32;
              }
    cudaFree(d);
    delete[] h;
  }
  {
    const dim3 block(32, 3), grid(5, 6);
    const int nt = 96, nb = 30, n = 3 * nt * nb;
    int *d, *h = new int[n];
    cudaMalloc(&d, n * sizeof(int));
    ids2<<<grid, block>>>(d);
    cudaMemcpy(h, d, n * sizeof(int), cudaMemcpyDeviceToHost);
    for (int by = 0; by < 6; ++by)
      for (int bx = 0; bx < 5; ++bx)
        for (int ty = 0; ty < 3; ++ty)
          for (int tx = 0; tx < 32; ++tx) {
            const int t = tx + 32 * ty, b = bx + 5 * by;
            const int *o = h + 3 * (b * nt + t);
            ok &= o[0] == tx + 1000 * ty && o[1] == bx + 1000 * by && o[2] == (t ^ 1);
          }
    cudaFree(d);
    delete[] h;
  }
  std::printf(ok ? "OK\n" : "FAIL\n");
  return ok ? 0 : 1;
}
