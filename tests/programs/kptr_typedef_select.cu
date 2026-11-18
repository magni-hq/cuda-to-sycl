// Kernel pointers: a typedef'd kernel pointer type, a host selector that
// returns template kernel instantiations (or NULL), launches through the
// returned pointer, pointer comparisons, and a table of kernel pointers.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>

typedef void (*fp_kernel)(const half *, half *, int);

template <bool Neg, int M>
__global__ void scale(const half *a, half *c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = __half2float(a[i]) * M;
    c[i] = __float2half(Neg ? -v : v);
  }
}

__global__ void fill(const half *, half *c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = __float2half(7.0f);
}

fp_kernel pick(int m) {
  if (m == 1) return scale<false, 1>;
  if (m == 2) return scale<false, 2>;
  if (m == 3) return &scale<true, 3>;
  return NULL;
}

static const fp_kernel table[] = {fill, scale<true, 2>};

int run(fp_kernel kern, const half *a, half *c, int n, cudaStream_t stream) {
  if (kern == nullptr) return 1;
  kern<<<(n + 63) / 64, 64, 0, stream>>>(a, c, n);
  return 0;
}

int main() {
  const int n = 200;
  half h[n], *a, *c;
  for (int i = 0; i < n; ++i) h[i] = __float2half((float)(i % 10));
  cudaMalloc(&a, n * sizeof(half));
  cudaMalloc(&c, n * sizeof(half));
  cudaMemcpy(a, h, sizeof(h), cudaMemcpyHostToDevice);
  cudaStream_t stream;
  cudaStreamCreate(&stream);
  int bad = 0;
  if (pick(1) == pick(2) || pick(2) != scale<false, 2> || pick(4) != NULL) bad++;
  if (table[0] != fill || table[1] == pick(3)) bad++;
  const float expect_mul[] = {0, 1, 2, -3};
  for (int m = 1; m <= 4; ++m) {
    fp_kernel kern = pick(m);
    int r = run(kern, a, c, n, stream);
    if ((r != 0) != (m == 4)) bad++;
    if (r) continue;
    cudaStreamSynchronize(stream);
    cudaMemcpy(h, c, sizeof(h), cudaMemcpyDeviceToHost);
    for (int i = 0; i < n; ++i)
      if (__half2float(h[i]) != expect_mul[m] * (i % 10)) { if (bad < 5) printf("m=%d c[%d]=%f\n", m, i, __half2float(h[i])); bad++; }
  }
  for (int t = 0; t < 2; ++t) {
    table[t]<<<(n + 63) / 64, 64>>>(a, c, n);
    cudaMemcpy(h, c, sizeof(h), cudaMemcpyDeviceToHost);
    for (int i = 0; i < n; ++i) {
      float want = t == 0 ? 7.0f : -2.0f * (i % 10);
      if (__half2float(h[i]) != want) { if (bad < 10) printf("t=%d c[%d]=%f\n", t, i, __half2float(h[i])); bad++; }
    }
  }
  cudaStreamDestroy(stream);
  cudaFree(a);
  cudaFree(c);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
