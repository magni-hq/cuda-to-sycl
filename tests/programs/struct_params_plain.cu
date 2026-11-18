// By-value kernel structs without array members, below and above the size
// where the translation stages them in device memory, next to one with a
// run-time-indexed array; each is launched twice with different contents.
#include <cuda_runtime.h>
#include <cstdio>

struct Strides { long s0, s1, s2, s3; };
struct Mid : Strides {          // ~300 bytes: pointers, scalars and a nested struct
  float *in, *out;
  int n, pad;
  Strides a, b, c, d, e, f, g;
  double *p0, *p1, *p2, *p3, *p4, *p5, *p6, *p7;
};
struct Big {                    // > 1 KB of scalars
  float *out;
  long w00, w01, w02, w03, w04, w05, w06, w07, w08, w09, w10, w11, w12, w13, w14, w15;
  long x00, x01, x02, x03, x04, x05, x06, x07, x08, x09, x10, x11, x12, x13, x14, x15;
  long y00, y01, y02, y03, y04, y05, y06, y07, y08, y09, y10, y11, y12, y13, y14, y15;
  long z00, z01, z02, z03, z04, z05, z06, z07, z08, z09, z10, z11, z12, z13, z14, z15;
  long u00, u01, u02, u03, u04, u05, u06, u07, u08, u09, u10, u11, u12, u13, u14, u15;
  long v00, v01, v02, v03, v04, v05, v06, v07, v08, v09, v10, v11, v12, v13, v14, v15;
  long q00, q01, q02, q03, q04, q05, q06, q07, q08, q09, q10, q11, q12, q13, q14, q15;
  long r00, r01, r02, r03, r04, r05, r06, r07, r08, r09, r10, r11, r12, r13, r14, r15;
  long last;
};
struct Table { int lut[96]; float scale; };

__global__ void mid_k(Mid m) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float *o = m.out;
  if (i < m.n) o[i] = m.in[i] * (float)(m.s0 + m.s3);
}
__global__ void big_k(Big b) {
  int i = threadIdx.x;
  float *o = b.out;
  o[i] = (float)(b.w00 + b.x07 + b.r15 + b.last + i);
}
__global__ void table_k(Table t, float *o) {
  int i = threadIdx.x;
  o[i] = t.lut[(i * 7) % 96] * t.scale;
}

int main() {
  int bad = 0;
  const int n = 200;
  float *in, *out;
  cudaMallocManaged(&in, n * sizeof(float));
  cudaMallocManaged(&out, n * sizeof(float));
  for (int i = 0; i < n; ++i) in[i] = (float)i;
  for (int rep = 1; rep <= 2; ++rep) {
    Mid m{};
    m.s0 = rep; m.s3 = 2; m.in = in; m.out = out; m.n = n;
    mid_k<<<(n + 63) / 64, 64>>>(m);
    cudaDeviceSynchronize();
    for (int i = 0; i < n; ++i)
      if (out[i] != i * (float)(rep + 2)) { if (bad++ < 5) printf("mid %d %d: %f\n", rep, i, out[i]); }

    Big b{};
    b.out = out; b.w00 = rep; b.x07 = 10 * rep; b.r15 = 100; b.last = 1000 * rep;
    big_k<<<1, 64>>>(b);
    cudaDeviceSynchronize();
    for (int i = 0; i < 64; ++i)
      if (out[i] != (float)(rep + 10 * rep + 100 + 1000 * rep + i)) { if (bad++ < 5) printf("big %d %d: %f\n", rep, i, out[i]); }

    Table t;
    for (int k = 0; k < 96; ++k) t.lut[k] = k * rep;
    t.scale = 0.5f;
    table_k<<<1, 64>>>(t, out);
    cudaDeviceSynchronize();
    for (int i = 0; i < 64; ++i)
      if (out[i] != ((i * 7) % 96) * rep * 0.5f) { if (bad++ < 5) printf("table %d %d: %f\n", rep, i, out[i]); }
  }
  printf("sizes %zu %zu %zu\n", sizeof(Mid), sizeof(Big), sizeof(Table));
  cudaFree(in); cudaFree(out);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
