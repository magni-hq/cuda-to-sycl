// CUB BlockLoad / BlockStore with the warp-transposed algorithms on full tiles
// (the overloads without num_valid, which do no bounds checks) and on partial
// tiles (guarded, out-of-bounds default), for one-warp and multi-warp blocks,
// a block that is not whole warps, and 16-byte vector items (uint4 holding 8
// halves, as kernels load packed fp16): items come back in blocked order and
// the store writes exactly the valid prefix.
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cstdio>
#include <vector>

static int failures = 0;

template <class T, int B, int N>
__global__ void roundtrip(const T *in, T *blocked, T *out, int valid) {
  using Load = cub::BlockLoad<T, B, N, cub::BLOCK_LOAD_WARP_TRANSPOSE>;
  using Store = cub::BlockStore<T, B, N, cub::BLOCK_STORE_WARP_TRANSPOSE>;
  __shared__ union {
    typename Load::TempStorage load;
    typename Store::TempStorage store;
  } ts;
  const T *tile_in = in + (size_t)blockIdx.x * B * N;
  T *tile_out = out + (size_t)blockIdx.x * B * N;
  T items[N];
  if (valid < 0) {
    Load(ts.load).Load(tile_in, items);
  } else {
    for (int i = 0; i < N; ++i) items[i] = T();
    Load(ts.load).Load(tile_in, items, valid);
  }
  for (int i = 0; i < N; ++i) blocked[((size_t)blockIdx.x * B + threadIdx.x) * N + i] = items[i];
  __syncthreads();
  if (valid < 0) Store(ts.store).Store(tile_out, items);
  else Store(ts.store).Store(tile_out, items, valid);
}

static bool same(float a, float b) { return a == b; }
static bool same(uint4 a, uint4 b) { return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w; }
static float make(float, int i) { return (float)(i * 7 % 1009); }
static uint4 make(uint4, int i) { return make_uint4(i, i * 3 + 1, i ^ 0x5a5a, ~i); }

template <class T, int B, int N>
static void check(const char *name, int valid) {
  const int tiles = 3, n = tiles * B * N;
  std::vector<T> h(n), sentinel(n);
  for (int i = 0; i < n; ++i) h[i] = make(T(), i), sentinel[i] = make(T(), -1 - i);
  T *din, *dblk, *dout;
  cudaMalloc(&din, n * sizeof(T));
  cudaMalloc(&dblk, n * sizeof(T));
  cudaMalloc(&dout, n * sizeof(T));
  cudaMemcpy(din, h.data(), n * sizeof(T), cudaMemcpyHostToDevice);
  cudaMemcpy(dout, sentinel.data(), n * sizeof(T), cudaMemcpyHostToDevice);
  roundtrip<T, B, N><<<tiles, B>>>(din, dblk, dout, valid);
  std::vector<T> blk(n), out(n);
  cudaMemcpy(blk.data(), dblk, n * sizeof(T), cudaMemcpyDeviceToHost);
  cudaMemcpy(out.data(), dout, n * sizeof(T), cudaMemcpyDeviceToHost);
  const int lim = valid < 0 ? B * N : valid;
  for (int t = 0; t < tiles; ++t)
    for (int e = 0; e < B * N; ++e) {
      const int g = t * B * N + e;
      const T want_blk = e < lim ? h[g] : T();
      const T want_out = e < lim ? h[g] : sentinel[g];
      if (!same(blk[g], want_blk)) { printf("%s: blocked item %d of tile %d wrong\n", name, e, t); ++failures; return; }
      if (!same(out[g], want_out)) { printf("%s: stored item %d of tile %d wrong\n", name, e, t); ++failures; return; }
    }
  cudaFree(din); cudaFree(dblk); cudaFree(dout);
}

int main() {
  check<float, 32, 16>("float 32x16 full", -1);
  check<float, 128, 4>("float 128x4 full", -1);
  check<float, 128, 4>("float 128x4 valid 300", 300);
  check<float, 96, 3>("float 96x3 valid 100", 100);
  check<uint4, 128, 2>("uint4 128x2 full", -1);
  check<uint4, 64, 2>("uint4 64x2 valid 77", 77);
  check<uint4, 32, 1>("uint4 32x1 full", -1);
  printf(failures ? "FAIL\n" : "OK\n");
  return failures ? 1 : 0;
}
