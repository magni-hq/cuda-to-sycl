// cub::BlockLoad from a 'volatile int *' (a histogram shared between blocks)
#include <cstdio>
#include <cub/cub.cuh>

#define BT 64
#define IPT 4

__global__ void k(volatile int *hist, int *out) {
  using BL = cub::BlockLoad<int, BT, IPT, cub::BLOCK_LOAD_DIRECT>;
  __shared__ typename BL::TempStorage ts;
  int v[IPT];
  BL(ts).Load(hist, v);
  int s = 0;
  for (int i = 0; i < IPT; ++i) s += v[i];
  out[threadIdx.x] = s;
}

int main() {
  int h[BT * IPT], *d, *o, r[BT];
  for (int i = 0; i < BT * IPT; ++i) h[i] = i * 3 - 7;
  cudaMalloc(&d, sizeof h);
  cudaMalloc(&o, sizeof r);
  cudaMemcpy(d, h, sizeof h, cudaMemcpyHostToDevice);
  k<<<1, BT>>>(d, o);
  cudaMemcpy(r, o, sizeof r, cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int t = 0; t < BT; ++t) {
    int e = 0;
    for (int i = 0; i < IPT; ++i) e += h[t * IPT + i];
    bad += r[t] != e;
  }
  printf(bad ? "FAIL (%d)\n" : "OK\n", bad);
  return bad ? 1 : 0;
}
