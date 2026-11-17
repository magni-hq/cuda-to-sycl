// Reads of CUDA vector types through cast pointers (the "load 16 bytes into a
// local byte / half array" idiom of quantized GEMV kernels), which cu2sycl
// emits as single vector loads: indexed, dereferenced, int4 / float4 / int2 /
// float2, into byte and float arrays, with the store side and member reads
// left as written.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>

static int failures = 0;

__global__ void unpack(const unsigned char *packed, const float *a, int *out, int n16) {
  const int t = threadIdx.x;
  if (t >= n16) return;
  unsigned char bytes[16];
  float f[4];
  reinterpret_cast<int4(&)[1]>(bytes)[0] = reinterpret_cast<const int4 *>(packed)[t];
  reinterpret_cast<float4 &>(f) = *reinterpret_cast<const float4 *>(a + 4 * t);
  int2 half_pair = reinterpret_cast<const int2 *>(packed)[2 * t + 1];
  float2 fp = reinterpret_cast<const float2 *>(a)[2 * t];
  unsigned short shorts[8];
  reinterpret_cast<int4(&)[1]>(shorts)[0] = reinterpret_cast<const int4 *>(packed)[t];
  int s = 0;
  for (int i = 0; i < 16; ++i) s += (bytes[i] >> 4) * 3 + (bytes[i] & 15);
  for (int i = 0; i < 8; ++i) s += shorts[i] * (i + 1);
  out[t * 4 + 0] = s;
  out[t * 4 + 1] = (int)(f[0] + 2 * f[1] + 3 * f[2] + 4 * f[3]);
  out[t * 4 + 2] = half_pair.x ^ half_pair.y;
  out[t * 4 + 3] = (int)(fp.x * 10 + fp.y) + reinterpret_cast<const int4 *>(packed)[t].w;
}

int main() {
  const int n16 = 64;
  std::vector<unsigned char> p(16 * n16);
  std::vector<float> a(4 * n16);
  for (size_t i = 0; i < p.size(); ++i) p[i] = (unsigned char)((i * 73 + 11) & 255);
  for (size_t i = 0; i < a.size(); ++i) a[i] = (float)((i * 7) % 19);
  unsigned char *dp; float *da; int *dout;
  cudaMalloc(&dp, p.size()); cudaMalloc(&da, a.size() * sizeof(float)); cudaMalloc(&dout, 4 * n16 * sizeof(int));
  cudaMemcpy(dp, p.data(), p.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(da, a.data(), a.size() * sizeof(float), cudaMemcpyHostToDevice);
  unpack<<<1, 64>>>(dp, da, dout, n16);
  std::vector<int> o(4 * n16);
  cudaMemcpy(o.data(), dout, o.size() * sizeof(int), cudaMemcpyDeviceToHost);
  for (int t = 0; t < n16; ++t) {
    int s = 0;
    for (int i = 0; i < 16; ++i) s += (p[16 * t + i] >> 4) * 3 + (p[16 * t + i] & 15);
    for (int i = 0; i < 8; ++i) s += (p[16 * t + 2 * i] | (p[16 * t + 2 * i + 1] << 8)) * (i + 1);
    const float *f = &a[4 * t];
    const int *w = reinterpret_cast<const int *>(&p[16 * t]);
    const int *hp = reinterpret_cast<const int *>(&p[16 * t + 8]);
    const float *fp = &a[4 * t];
    const int want[4] = {s, (int)(f[0] + 2 * f[1] + 3 * f[2] + 4 * f[3]), hp[0] ^ hp[1],
                         (int)(fp[0] * 10 + fp[1]) + w[3]};
    for (int k = 0; k < 4; ++k)
      if (o[t * 4 + k] != want[k]) { printf("thread %d value %d: %d want %d\n", t, k, o[t * 4 + k], want[k]); ++failures; t = n16; break; }
  }
  cudaFree(dp); cudaFree(da); cudaFree(dout);
  printf(failures ? "FAIL\n" : "OK\n");
  return failures ? 1 : 0;
}
