// Variable-template __constant__ / __device__ symbols: 'v<T>' read in device
// code, filled with cudaMemcpyToSymbol(v<T>, ...), with deduced and explicit
// kernel template arguments, two instantiations in one kernel, a non-type
// template parameter and use through a device helper.
#include <cuda_runtime.h>
#include <cstdio>

#define TAPS 5

template <typename T>
__constant__ T weights[TAPS];

template <typename T>
__constant__ T bias;

template <int K>
__device__ int counter[4];

template <typename T>
__device__ T tap(int j) { return weights<T>[j]; }

// T deduced from the arguments at the launch
template <typename T>
__global__ void fir(const T *in, T *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  T s = bias<T>;
  for (int j = 0; j < TAPS; ++j)
    if (i + j < n) s += in[i + j] * weights<T>[j];
  out[i] = s;
}

// through a device helper; launched with explicit template arguments
template <typename T>
__global__ void fir_helper(const T *in, T *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  T s = 0;
  for (int j = 0; j < TAPS; ++j)
    if (i + j < n) s += in[i + j] * tap<T>(j);
  out[i] = s;
}

// a non-template kernel naming two concrete instantiations
__global__ void mixed(float *out) {
  int j = threadIdx.x;
  if (j < TAPS) out[j] = weights<float>[j] + (float)weights<int>[j];
}

// non-type template parameter, written from the device
template <int K>
__global__ void bump() {
  atomicAdd(&counter<K>[threadIdx.x % 4], K);
}

template <typename T>
static int run(int n) {
  T hw[TAPS], b = (T)1;
  for (int j = 0; j < TAPS; ++j) hw[j] = (T)(j + 1);
  cudaMemcpyToSymbol(weights<T>, hw, sizeof(hw));
  cudaMemcpyToSymbol(bias<T>, &b, sizeof(T));
  T *h = new T[n], *r = new T[n];
  for (int i = 0; i < n; ++i) h[i] = (T)(i % 7);
  T *din, *dout;
  cudaMalloc(&din, n * sizeof(T));
  cudaMalloc(&dout, n * sizeof(T));
  cudaMemcpy(din, h, n * sizeof(T), cudaMemcpyHostToDevice);
  int bad = 0;
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == 0)
      fir<<<(n + 63) / 64, 64>>>(din, dout, n);
    else
      fir_helper<T><<<(n + 63) / 64, 64>>>(din, dout, n);
    cudaMemcpy(r, dout, n * sizeof(T), cudaMemcpyDeviceToHost);
    for (int i = 0; i < n; ++i) {
      T s = pass == 0 ? b : (T)0;
      for (int j = 0; j < TAPS; ++j)
        if (i + j < n) s += h[i + j] * hw[j];
      if (r[i] != s) { if (bad < 4) printf("pass %d [%d] %f != %f\n", pass, i, (double)r[i], (double)s); bad++; }
    }
  }
  T back[TAPS];
  cudaMemcpyFromSymbol(back, weights<T>, sizeof(back));
  for (int j = 0; j < TAPS; ++j)
    if (back[j] != hw[j]) bad++;
  cudaFree(din);
  cudaFree(dout);
  delete[] h;
  delete[] r;
  return bad;
}

int main() {
  int bad = run<float>(300) + run<int>(257);
  float *d, o[TAPS];
  cudaMalloc(&d, sizeof(o));
  mixed<<<1, 32>>>(d);
  cudaMemcpy(o, d, sizeof(o), cudaMemcpyDeviceToHost);
  for (int j = 0; j < TAPS; ++j)
    if (o[j] != 2.0f * (j + 1)) { printf("mixed[%d] %f\n", j, o[j]); bad++; }
  int zero[4] = {0, 0, 0, 0}, c2[4], c3[4];
  cudaMemcpyToSymbol(counter<2>, zero, sizeof(zero));
  cudaMemcpyToSymbol(counter<3>, zero, sizeof(zero));
  bump<2><<<1, 64>>>();
  bump<3><<<2, 32>>>();
  cudaMemcpyFromSymbol(c2, counter<2>, sizeof(c2));
  cudaMemcpyFromSymbol(c3, counter<3>, sizeof(c3));
  for (int k = 0; k < 4; ++k)
    if (c2[k] != 16 * 2 || c3[k] != 16 * 3) { printf("counter[%d] %d %d\n", k, c2[k], c3[k]); bad++; }
  cudaFree(d);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
