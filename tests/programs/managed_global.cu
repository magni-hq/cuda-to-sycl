// __managed__ globals read and written directly by host code (a loop flag, a
// counter array, a host pointer into one) and by kernels, a managed value
// passed as a kernel argument, and __device__ const globals initialized from
// each other.
#include <cstdio>

#define MANAGED __managed__
MANAGED __device__ bool again;
__managed__ int counts[4];
__managed__ int total = 5;
static __device__ const unsigned char mask = 15;
static __device__ const unsigned char high_mask = mask << 4;

__global__ void step(int n) {
  if (threadIdx.x < 4) atomicAdd(&counts[threadIdx.x], n);
  if (threadIdx.x == 0) {
    total += n;
    again = counts[0] + n < 20;
  }
}

__global__ void masks(int *o) { o[0] = mask; o[1] = high_mask; }

int main() {
  int rounds = 0;
  do {
    again = false;
    step<<<1, 32>>>(total % 7 + 1);
    cudaDeviceSynchronize();
    ++rounds;
  } while (again && rounds < 100);
  // host reference
  int t = 5, c = 0, r = 0;
  bool a;
  do {
    const int n = t % 7 + 1;
    c += n;
    t += n;
    a = c + n < 20;
    ++r;
  } while (a && r < 100);
  int bad = 0;
  int *p = &counts[3];
  for (int i = 0; i < 4; ++i) bad += counts[i] != c;
  bad += *p != c;
  bad += total != t || rounds != r || again != a;
  int sym = 0;
  cudaMemcpyFromSymbol(&sym, total, sizeof(int));
  bad += sym != t;
  int *o;
  cudaMalloc(&o, 2 * sizeof(int));
  masks<<<1, 1>>>(o);
  int h[2];
  cudaMemcpy(h, o, sizeof h, cudaMemcpyDeviceToHost);
  bad += h[0] != 15 || h[1] != 240;
  cudaFree(o);
  if (bad) printf("total %d/%d counts %d/%d rounds %d/%d masks %d %d\n", total, t, counts[0], c, rounds, r, h[0], h[1]);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
