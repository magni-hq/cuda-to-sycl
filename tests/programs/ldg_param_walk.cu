// Reads through local pointers that walk 'const T* __restrict__' kernel
// parameters (an exllamav2-style weight walk: base + offset, a 16-byte vector
// cast, '+=' strides, 'p[i]', '*(p + i)'), plus a kernel whose parameter is
// written through a cast (must still read the written values).  The buffer is
// rewritten between launches, so stale read-only-cache data would show up.
#include <cstdio>
#include <cuda_runtime.h>

__global__ void walk(const unsigned *__restrict__ w, const float *__restrict__ s, float *__restrict__ out,
                     int rows, int stride) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned *p = w + t * 4;
  const float *sp = s + t;
  float acc = 0.f;
  for (int r = 0; r < rows; ++r) {
    const uint4 *p4 = (const uint4 *)p;
    uint4 q = *p4;
    acc += (float)(q.x + 2u * q.y + 3u * q.z + 4u * q.w) * *sp;
    acc += (float)p[1] + (float)*(p + 3);
    p += stride;
    sp += stride / 4;
  }
  out[t] = acc;
}

// the parameter's data is modified through a cast inside the kernel: no
// read-only-cache loads may be used for it (a later read sees the store)
__global__ void cast_write(const float *__restrict__ x, float *__restrict__ out) {
  const int t = threadIdx.x;
  float *wx = (float *)x;
  wx[t] = wx[t] + 1.f;
  const float *p = x + t;
  out[t] = *p;
}

int main() {
  const int threads = 64, blocks = 2, n = threads * blocks, rows = 8, stride = n * 4;
  const int nw = rows * stride, ns = rows * stride / 4;
  static unsigned hw[8 * 128 * 4];
  static float hs[8 * 128];
  unsigned *dw; float *ds, *dout;
  cudaMalloc(&dw, nw * sizeof(unsigned)); cudaMalloc(&ds, ns * sizeof(float)); cudaMalloc(&dout, n * sizeof(float));
  int bad = 0;
  for (int round = 0; round < 2; ++round) {
    for (int i = 0; i < nw; ++i) hw[i] = (unsigned)((i * 7 + round * 13) % 11);
    for (int i = 0; i < ns; ++i) hs[i] = 0.25f * (float)((i + round) % 5);
    cudaMemcpy(dw, hw, nw * sizeof(unsigned), cudaMemcpyHostToDevice);
    cudaMemcpy(ds, hs, ns * sizeof(float), cudaMemcpyHostToDevice);
    walk<<<blocks, threads>>>(dw, ds, dout, rows, stride);
    float out[128];
    cudaMemcpy(out, dout, n * sizeof(float), cudaMemcpyDeviceToHost);
    for (int t = 0; t < n; ++t) {
      float acc = 0.f;
      for (int r = 0; r < rows; ++r) {
        const unsigned *p = hw + t * 4 + r * stride;
        acc += (float)(p[0] + 2u * p[1] + 3u * p[2] + 4u * p[3]) * hs[t + r * (stride / 4)];
        acc += (float)p[1] + (float)p[3];
      }
      if (out[t] != acc) {
        if (bad < 5) printf("walk round %d t=%d got %g want %g\n", round, t, out[t], acc);
        ++bad;
      }
    }
  }
  float hx[64];
  for (int i = 0; i < 64; ++i) hx[i] = (float)i;
  float *dx; cudaMalloc(&dx, sizeof(hx));
  cudaMemcpy(dx, hx, sizeof(hx), cudaMemcpyHostToDevice);
  cast_write<<<1, 64>>>(dx, dout);
  float o2[64];
  cudaMemcpy(o2, dout, sizeof(o2), cudaMemcpyDeviceToHost);
  for (int i = 0; i < 64; ++i)
    if (o2[i] != (float)i + 1.f) {
      if (bad < 10) printf("cast_write i=%d got %g\n", i, o2[i]);
      ++bad;
    }
  printf(bad ? "FAIL (%d)\n" : "OK\n", bad);
  return bad ? 1 : 0;
}
