// Template kernels: explicit value parameter sizing __shared__ (two
// instantiations), deduced type parameter with type-dependent __shared__,
// and a mixed <typename, int> template.
#include <cuda_runtime.h>
#include <cstdio>

template <int BS>
__global__ void block_sum(const int *in, int *out) {
  __shared__ int s[BS];
  int t = threadIdx.x;
  s[t] = in[blockIdx.x * BS + t];
  __syncthreads();
  for (int k = BS / 2; k > 0; k /= 2) {
    if (t < k) s[t] += s[t + k];
    __syncthreads();
  }
  if (t == 0) out[blockIdx.x] = s[0];
}

template <typename T>
__global__ void reverse(T *data) {
  __shared__ T tmp[128];
  int t = threadIdx.x;
  tmp[t] = data[t];
  __syncthreads();
  data[t] = tmp[blockDim.x - 1 - t];
}

template <typename T, int SCALE>
__global__ void scaled(T *data, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) data[i] = data[i] * (T)SCALE;
}

int main() {
  const int n = 256;
  int hin[n];
  for (int i = 0; i < n; ++i) hin[i] = i;
  int *din, *dout;
  cudaMalloc(&din, n * sizeof(int));
  cudaMalloc(&dout, 4 * sizeof(int));
  cudaMemcpy(din, hin, sizeof(hin), cudaMemcpyHostToDevice);
  int bad = 0, h[4];
  block_sum<64><<<4, 64>>>(din, dout);
  cudaMemcpy(h, dout, sizeof(h), cudaMemcpyDeviceToHost);
  for (int b = 0; b < 4; ++b) {
    int want = 0;
    for (int j = 0; j < 64; ++j) want += b * 64 + j;
    if (h[b] != want) { printf("bs64[%d]=%d want %d\n", b, h[b], want); bad++; }
  }
  block_sum<128><<<2, 128>>>(din, dout);
  cudaMemcpy(h, dout, 2 * sizeof(int), cudaMemcpyDeviceToHost);
  for (int b = 0; b < 2; ++b) {
    int want = 0;
    for (int j = 0; j < 128; ++j) want += b * 128 + j;
    if (h[b] != want) { printf("bs128[%d]=%d want %d\n", b, h[b], want); bad++; }
  }
  float hf[128], *df;
  for (int i = 0; i < 128; ++i) hf[i] = i * 0.25f;
  cudaMalloc(&df, sizeof(hf));
  cudaMemcpy(df, hf, sizeof(hf), cudaMemcpyHostToDevice);
  reverse<<<1, 128>>>(df);
  reverse<<<1, 128>>>(din);
  scaled<float, 4><<<1, 128>>>(df, 128);
  cudaMemcpy(hf, df, sizeof(hf), cudaMemcpyDeviceToHost);
  int hi[128];
  cudaMemcpy(hi, din, sizeof(hi), cudaMemcpyDeviceToHost);
  for (int i = 0; i < 128; ++i) {
    if (hf[i] != (127 - i) * 0.25f * 4) { printf("rev/scale f[%d]=%f\n", i, hf[i]); bad++; }
    if (hi[i] != 127 - i) { printf("rev i[%d]=%d\n", i, hi[i]); bad++; }
  }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
