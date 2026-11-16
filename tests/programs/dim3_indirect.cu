// dim3 launch configurations that do not come from a 'dim3 name' declaration
// in the launching function: const references, 'auto', struct members (by
// value and through a pointer), a member of a type declared elsewhere, and a
// 2-D grid passed by reference.  Synthetic reproduction of the bug class
// "dim3 used where a sycl::range is expected".
#include <cuda_runtime.h>
#include <cstdio>

__global__ void fill(int *a, int n, int v) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] += v;
}

__global__ void fill2d(int *a, int w, int h) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < w && y < h) a[y * w + x] += 1000 + y * w + x;
}

struct Cfg {
  dim3 grid;
  dim3 block;
};
struct Sizes {
  int nblk;
  int nthr;
};

void by_ref(int *a, int n, const dim3 &g, const dim3 &b) { fill<<<g, b>>>(a, n, 1); }
void by_auto(int *a, int n) {
  auto g = dim3((n + 63) / 64);
  auto b = dim3(64);
  fill<<<g, b>>>(a, n, 2);
}
void by_member(int *a, int n, Cfg c) { fill<<<c.grid, c.block>>>(a, n, 4); }
void by_ptr(int *a, int n, const Cfg *c) { fill<<<c->grid, c->block>>>(a, n, 8); }
void by_int_member(int *a, int n, const Sizes *s) { fill<<<s->nblk, s->nthr>>>(a, n, 16); }
void grid2d(int *a, int w, int h, const dim3 &g, const dim3 &b) { fill2d<<<g, b>>>(a, w, h); }

int main() {
  const int n = 1000, w = 40, h = 30;
  int *d, *e;
  cudaMalloc(&d, n * sizeof(int));
  cudaMalloc(&e, w * h * sizeof(int));
  cudaMemset(d, 0, n * sizeof(int));
  cudaMemset(e, 0, w * h * sizeof(int));
  by_ref(d, n, dim3((n + 127) / 128), dim3(128));
  by_auto(d, n);
  Cfg c{dim3((n + 255) / 256), dim3(256)};
  by_member(d, n, c);
  by_ptr(d, n, &c);
  Sizes s{(n + 31) / 32, 32};
  by_int_member(d, n, &s);
  grid2d(e, w, h, dim3((w + 7) / 8, (h + 7) / 8), dim3(8, 8));
  int a[n], b[w * h];
  cudaMemcpy(a, d, sizeof(a), cudaMemcpyDeviceToHost);
  cudaMemcpy(b, e, sizeof(b), cudaMemcpyDeviceToHost);
  bool ok = true;
  for (int i = 0; i < n; i++) ok &= a[i] == 31;
  for (int i = 0; i < w * h; i++) ok &= b[i] == 1000 + i;
  cudaFree(d);
  cudaFree(e);
  printf("%s\n", ok ? "OK" : "FAIL");
  return ok ? 0 : 1;
}
