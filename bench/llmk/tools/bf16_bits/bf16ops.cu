// Exact-bits test of scalar __nv_bfloat16 arithmetic: every bf16 value a
// against a set of b values, each op's result bits written to out.bin.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdint>
#include <vector>

#define NOPS 24

__global__ void ops(const unsigned short *bv, int nb, unsigned short *out, size_t n) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned short ab = (unsigned short)(i & 0xffff);
  unsigned short bb = bv[i >> 16];
  __nv_bfloat16 a = __ushort_as_bfloat16(ab), b = __ushort_as_bfloat16(bb);
  unsigned short *o = out + i * NOPS;
  o[0] = __bfloat16_as_ushort(a + b);
  o[1] = __bfloat16_as_ushort(a - b);
  o[2] = __bfloat16_as_ushort(a * b);
  o[3] = __bfloat16_as_ushort(a / b);
  __nv_bfloat16 c = a;
  c += b; c *= b; c -= a; c /= b;
  o[4] = __bfloat16_as_ushort(c);
  o[5] = __bfloat16_as_ushort(-a);
  o[6] = __bfloat16_as_ushort(__hneg(a));
  o[7] = __bfloat16_as_ushort(__habs(a));
  o[8] = __bfloat16_as_ushort(__hmax(a, b));
  o[9] = __bfloat16_as_ushort(__hmin(a, b));
  o[10] = __bfloat16_as_ushort(__hmax_nan(a, b));
  o[11] = __bfloat16_as_ushort(__hmin_nan(a, b));
  o[12] = __bfloat16_as_ushort(__hfma(a, b, a));
  o[13] = (unsigned short)((a == b) | (a != b) << 1 | (a < b) << 2 | (a <= b) << 3 | (a > b) << 4 | (a >= b) << 5 |
                           __heq(a, b) << 6 | __hlt(a, b) << 7 | __hgeu(a, b) << 8 | __hisnan(a) << 9);
  o[14] = __bfloat16_as_ushort(__hadd(a, b));
  o[15] = __bfloat16_as_ushort(__hsub(a, b));
  o[16] = __bfloat16_as_ushort(__hmul(a, b));
  o[17] = __bfloat16_as_ushort(__hdiv(a, b));
  float fa = __bfloat162float(a);
  unsigned fb = __float_as_uint(fa);
  o[18] = (unsigned short)(fb >> 16);
  o[19] = __bfloat16_as_ushort(__float2bfloat16(fa * 1.37f + __bfloat162float(b)));
  __nv_bfloat162 p = __halves2bfloat162(a, b), q = __halves2bfloat162(b, a);
  __nv_bfloat162 r = __hfma2(p, q, p) * q + p;
  o[20] = __bfloat16_as_ushort(r.x);
  o[21] = __bfloat16_as_ushort(r.y);
  o[22] = __bfloat16_as_ushort(__hfma(a * b + a, b - a, a / (b + a)));
  o[23] = __bfloat16_as_ushort(__float2bfloat16_rz(fa * 3.1f));
}

int main(int argc, char **argv) {
  std::vector<unsigned short> bv = {0x0000, 0x8000, 0x3f80, 0xbf80, 0x7f80, 0xff80, 0x7fc0, 0xffff, 0x0001, 0x8001,
                                    0x007f, 0x0080, 0x7f7f, 0xff7f, 0x4000, 0x3f00, 0x4049, 0xc2f7, 0x3c00, 0x1234,
                                    0x7e80, 0x7e00, 0x0100, 0x00ff};
  uint32_t s = 12345;
  while (bv.size() < 64) {
    s = s * 1664525u + 1013904223u;
    bv.push_back((unsigned short)(s >> 16));
  }
  const size_t n = bv.size() * 65536;
  unsigned short *dbv, *dout;
  cudaMalloc(&dbv, bv.size() * 2);
  cudaMalloc(&dout, n * NOPS * 2);
  cudaMemcpy(dbv, bv.data(), bv.size() * 2, cudaMemcpyHostToDevice);
  ops<<<(unsigned)((n + 255) / 256), 256>>>(dbv, (int)bv.size(), dout, n);
  std::vector<unsigned short> out(n * NOPS);
  cudaMemcpy(out.data(), dout, out.size() * 2, cudaMemcpyDeviceToHost);
  FILE *f = fopen(argc > 1 ? argv[1] : "out.bin", "wb");
  fwrite(out.data(), 2, out.size(), f);
  fclose(f);
  for (int op = 0; op < NOPS; ++op) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ out[i * NOPS + op]) * 1099511628211ull;
    printf("op %2d hash %016llx\n", op, (unsigned long long)h);
  }
  return 0;
}
