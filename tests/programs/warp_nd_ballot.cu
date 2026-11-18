// Warp votes and butterfly reductions in 2-D / 3-D blocks whose x extent is
// not a multiple of 32 (so warps span rows): each warp must be 32 consecutive
// linear thread ids, x fastest, as in CUDA, whether the block is launched N-D
// or linearised; thread and block ids feed shared-memory addressing.
#include <cstdio>

__global__ void votes(int *out) {
  __shared__ int tile[512];
  const int t = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  const int nt = blockDim.x * blockDim.y * blockDim.z;
  const int b = blockIdx.x + gridDim.x * blockIdx.y;
  tile[t] = t * 3 + b;
  __syncthreads();
  const int mine = tile[(t + 1) % nt];                    // neighbour through shared memory
  const unsigned odd = __ballot_sync(0xffffffffu, (t & 1) != 0);
  int s = t;
  for (int m = 16; m > 0; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
  int *o = out + 4 * (b * nt + t);
  o[0] = mine;
  o[1] = (int)odd;
  o[2] = s;                                               // sum of the warp's linear ids
  o[3] = threadIdx.z * 10000 + threadIdx.y * 100 + threadIdx.x;
}

static int check(dim3 grid, dim3 block) {
  const int nt = block.x * block.y * block.z, nb = grid.x * grid.y, n = 4 * nt * nb;
  int *d = nullptr;
  cudaMalloc(&d, n * sizeof(int));
  votes<<<grid, block>>>(d);
  int *h = new int[n];
  cudaMemcpy(h, d, n * sizeof(int), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int b = 0; b < nb && !bad; ++b)
    for (int t = 0; t < nt; ++t) {
      const int *o = h + 4 * (b * nt + t);
      const int w0 = t & ~31;
      int sum = 0;
      for (int k = w0; k < w0 + 32; ++k) sum += k;
      const int x = t % block.x, y = t / block.x % block.y, z = t / (block.x * block.y);
      if (o[0] != ((t + 1) % nt) * 3 + b || o[1] != (int)0xaaaaaaaau || o[2] != sum ||
          o[3] != z * 10000 + y * 100 + x) {
        printf("block (%u,%u,%u) b %d t %d: %d %x %d %d\n", block.x, block.y, block.z, b, t, o[0], o[1], o[2], o[3]);
        bad = 1;
        break;
      }
    }
  delete[] h;
  cudaFree(d);
  return bad;
}

int main() {
  int bad = 0;
  bad += check(dim3(3, 2), dim3(48, 4));      // 192 threads: warps straddle rows
  bad += check(dim3(2, 1), dim3(8, 4, 4));    // 128 threads, 3-D
  bad += check(dim3(5, 1), dim3(32, 2, 3));   // one warp per row
  printf(bad ? "FAIL\n" : "OK\n");
  return bad;
}
