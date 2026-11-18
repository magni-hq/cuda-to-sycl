// Integer -> half / bfloat16 round-to-nearest-even conversions in device code
// (__int2half_rn, __uint2half_rn, __short2half_rn, __int2bfloat16_rn, ...),
// checked against an exact host rounding, including ties, values beyond
// 2^24 (not exact in float) and half overflow to infinity.
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

// |v| rounded to nearest-even with `p` significand bits, as a double
static double round_ne(long long v, int p) {
  const bool neg = v < 0;
  unsigned long long a = neg ? 0ull - (unsigned long long)v : (unsigned long long)v;
  if (a == 0) return 0.0;
  int e = 63;
  while (!((a >> e) & 1)) --e;
  double r;
  if (e < p) {
    r = (double)a;
  } else {
    const int sh = e - (p - 1);
    unsigned long long q = a >> sh, rem = a & ((1ull << sh) - 1), hlf = 1ull << (sh - 1);
    if (rem > hlf || (rem == hlf && (q & 1))) ++q;
    r = std::ldexp((double)q, sh);
  }
  return neg ? -r : r;
}

__global__ void conv(const int *si, const unsigned *ui, const short *ss, float *h_s, float *h_u, float *h_h,
                     float *b_s, float *b_u, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  h_s[i] = __half2float(__int2half_rn(si[i]));
  h_u[i] = __half2float(__uint2half_rn(ui[i]));
  h_h[i] = __half2float(__short2half_rn(ss[i]));
  b_s[i] = __bfloat162float(__int2bfloat16_rn(si[i]));
  b_u[i] = __bfloat162float(__uint2bfloat16_rn(ui[i]));
}

int main() {
  const int n = 4096;
  static int si[n];
  static unsigned ui[n];
  static short ss[n];
  // edge values first, then a spread of magnitudes with low bits set (ties and
  // near-ties at every exponent)
  const long long edge[] = {0, 1, -1, 2047, 2048, 2049, 2050, 2051, 4097, 4099, 6143, 65504, 65505, 65519,
                            65520, 65521, 70000, -65520, -65519, 16777215, 16777216, 16777217, 16777219,
                            33554435, -33554435, 2147483647, -2147483647 - 1, 1073741825, 257, 258, 259,
                            -257, -259, 32767, -32768, 24, -64};
  const int ne = sizeof(edge) / sizeof(edge[0]);
  unsigned long long st = 0x9e3779b97f4a7c15ull;
  for (int i = 0; i < n; ++i) {
    long long v;
    if (i < ne) {
      v = edge[i];
    } else {
      st = st * 6364136223846793005ull + 1442695040888963407ull;
      const int bits = 1 + (int)((st >> 33) % 31);
      v = (long long)((st >> 11) & ((1ull << bits) - 1));
      if ((st >> 7) & 1) v = -v;
      if ((st >> 9) & 1) v = (v | 1) ^ ((st >> 13) & 2);  // odd / tie-ish low bits
    }
    si[i] = (int)v;
    ui[i] = (unsigned)(v < 0 ? -v : v) * (i % 3 == 0 ? 2u : 1u);
    ss[i] = (short)v;
  }
  int *d_si; unsigned *d_ui; short *d_ss; float *d_o;
  cudaMalloc(&d_si, sizeof(si)); cudaMalloc(&d_ui, sizeof(ui)); cudaMalloc(&d_ss, sizeof(ss));
  cudaMalloc(&d_o, 5 * n * sizeof(float));
  cudaMemcpy(d_si, si, sizeof(si), cudaMemcpyHostToDevice);
  cudaMemcpy(d_ui, ui, sizeof(ui), cudaMemcpyHostToDevice);
  cudaMemcpy(d_ss, ss, sizeof(ss), cudaMemcpyHostToDevice);
  conv<<<n / 128, 128>>>(d_si, d_ui, d_ss, d_o, d_o + n, d_o + 2 * n, d_o + 3 * n, d_o + 4 * n, n);
  static float o[5 * n];
  cudaMemcpy(o, d_o, sizeof(o), cudaMemcpyDeviceToHost);
  int bad = 0;
  auto ref_half = [](long long v) {
    const double r = round_ne(v, 11);
    return std::fabs(r) > 65504.0 ? (r < 0 ? -INFINITY : INFINITY) : r;
  };
  for (int i = 0; i < n; ++i) {
    const double want[5] = {ref_half(si[i]), ref_half(ui[i]), ref_half(ss[i]), round_ne(si[i], 8), round_ne(ui[i], 8)};
    for (int k = 0; k < 5; ++k) {
      if ((double)o[k * n + i] != want[k]) {
        if (bad < 10) printf("mismatch k=%d i=%d got %.9g want %.9g\n", k, i, o[k * n + i], want[k]);
        ++bad;
      }
    }
  }
  printf(bad ? "FAIL (%d)\n" : "OK\n", bad);
  return bad ? 1 : 0;
}
