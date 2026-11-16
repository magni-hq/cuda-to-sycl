// Device functions selected through compile-time function pointers:
//  * a non-type template parameter of function-pointer type,
//  * a constexpr table (struct of pointers built by a constexpr getter and
//    indexed by a compile-time enum), as in ggml's mmq util funcs,
//  * pointed-to functions that use threadIdx, warp shuffles and __shared__.
#include <cuda_runtime.h>
#include <cstdio>

typedef int (*load_t)(const int *x, int i);
typedef int (*reduce_t)(int v);
using scale_t = float (*)(float);

enum kind { K_PLAIN, K_SHIFT };

// uses threadIdx
__device__ int load_plain(const int *x, int i) { return x[i + threadIdx.x]; }

// uses a static __shared__ array and __syncthreads
__device__ int load_shift(const int *x, int i) {
  __shared__ int buf[64];
  buf[threadIdx.x] = x[i + threadIdx.x];
  __syncthreads();
  int r = buf[(threadIdx.x + 1) % blockDim.x];
  __syncthreads();
  return r;
}

// uses warp shuffles
__device__ int reduce_warp(int v) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}

__device__ int reduce_none(int v) { return v; }

__device__ float twice(float v) { return 2.0f * v; }

struct funcs {
  int bias;
  load_t load;
  reduce_t reduce;
  constexpr __host__ __device__ funcs(int bias, load_t load, reduce_t reduce)
      : bias(bias), load(load), reduce(reduce) {}
};

template <kind k>
static constexpr __device__ funcs get_funcs() {
  switch (k) {
    case K_PLAIN: return funcs(1, load_plain, reduce_warp);
    default:      return funcs(2, load_shift, reduce_none);
  }
}

template <kind k>
static constexpr __device__ load_t get_load() { return get_funcs<k>().load; }

template <kind k>
__device__ int process(const int *x) {
  constexpr load_t load = get_load<k>();
  constexpr reduce_t reduce = get_funcs<k>().reduce;
  constexpr int bias = get_funcs<k>().bias;
  return reduce(load(x, 0)) + bias;
}

template <kind k>
__global__ void table_kernel(const int *x, int *o) { o[threadIdx.x] = process<k>(x); }

template <reduce_t R, scale_t S>
__global__ void tparam_kernel(const int *x, float *o) {
  o[threadIdx.x] = S((float)R(x[threadIdx.x]));
}

int main() {
  const int n = 64;
  int hx[n], ho[n];
  float hf[n];
  for (int i = 0; i < n; ++i) hx[i] = i;
  int *x, *o;
  float *of;
  cudaMalloc(&x, sizeof(hx));
  cudaMalloc(&o, sizeof(ho));
  cudaMalloc(&of, sizeof(hf));
  cudaMemcpy(x, hx, sizeof(hx), cudaMemcpyHostToDevice);
  int bad = 0;

  table_kernel<K_PLAIN><<<1, n>>>(x, o);
  cudaMemcpy(ho, o, sizeof(ho), cudaMemcpyDeviceToHost);
  for (int t = 0; t < n; ++t) {
    int w = t / 32 * 32, want = 1;
    for (int l = 0; l < 32; ++l) want += w + l;
    if (ho[t] != want) { printf("plain[%d]=%d want %d\n", t, ho[t], want); bad++; }
  }

  table_kernel<K_SHIFT><<<1, n>>>(x, o);
  cudaMemcpy(ho, o, sizeof(ho), cudaMemcpyDeviceToHost);
  for (int t = 0; t < n; ++t)
    if (ho[t] != (t + 1) % n + 2) { printf("shift[%d]=%d\n", t, ho[t]); bad++; }

  tparam_kernel<reduce_warp, twice><<<1, n>>>(x, of);
  cudaMemcpy(hf, of, sizeof(hf), cudaMemcpyDeviceToHost);
  for (int t = 0; t < n; ++t) {
    int w = t / 32 * 32, want = 0;
    for (int l = 0; l < 32; ++l) want += w + l;
    if (hf[t] != 2.0f * want) { printf("tparam[%d]=%f\n", t, hf[t]); bad++; }
  }

  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
