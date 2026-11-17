// half2 +, -, *, +=, __hfma2 on device must equal per-element fp16 rounding
// of the exact result (CUDA's add/sub/mul/fma.rn.f16x2), checked against a
// host reference over many magnitudes, including subnormal and overflowing
// products.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>

__global__ void ops(const half2 *a, const half2 *b, const half2 *c, half2 *out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  half2 acc = c[i];
  acc += a[i] * b[i];
  out[5 * i + 0] = a[i] + b[i];
  out[5 * i + 1] = a[i] - b[i];
  out[5 * i + 2] = a[i] * b[i];
  out[5 * i + 3] = __hfma2(a[i], b[i], c[i]);
  out[5 * i + 4] = acc;
}

static float val(unsigned &s) {
  s = s * 1664525u + 1013904223u;
  const float m = ((s >> 8) & 0xffff) / 65536.0f + 0.5f;
  const int e = (int)((s >> 24) % 34) - 22;  // 2^-22 .. 2^11
  return ((s >> 7) & 1 ? -m : m) * std::ldexp(1.0f, e);
}

// round-to-nearest-even to half for the reference, done by hand: the host
// float -> half conversion is not exact near and below 2^-14 on every toolchain
static float to_half(double v) {
  if (v == 0 || std::isnan(v)) return (float)v;
  int e;
  std::frexp(v, &e);                          // |v| in [2^(e-1), 2^e)
  const int q = (e - 1 < -14 ? -14 : e - 1) - 10;  // exponent of one half ulp
  const double r = std::nearbyint(std::ldexp(v, -q)) * std::ldexp(1.0, q);
  return std::fabs(r) >= 65520.0 ? (float)std::copysign(INFINITY, v) : (float)r;
}

int main() {
  const int n = 4096;
  static half2 ha[n], hb[n], hc[n], ho[5 * n];
  unsigned s = 7;
  for (int i = 0; i < n; ++i) {
    ha[i] = __floats2half2_rn(val(s), val(s));
    hb[i] = __floats2half2_rn(val(s), val(s));
    hc[i] = __floats2half2_rn(val(s), val(s));
  }
  half2 *a, *b, *c, *o;
  cudaMalloc(&a, sizeof(ha)); cudaMalloc(&b, sizeof(hb)); cudaMalloc(&c, sizeof(hc)); cudaMalloc(&o, sizeof(ho));
  cudaMemcpy(a, ha, sizeof(ha), cudaMemcpyHostToDevice);
  cudaMemcpy(b, hb, sizeof(hb), cudaMemcpyHostToDevice);
  cudaMemcpy(c, hc, sizeof(hc), cudaMemcpyHostToDevice);
  ops<<<n / 128, 128>>>(a, b, c, o, n);
  cudaMemcpy(ho, o, sizeof(ho), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < n && bad < 10; ++i)
    for (int h = 0; h < 2; ++h) {
      const float x = h ? __high2float(ha[i]) : __low2float(ha[i]);
      const float y = h ? __high2float(hb[i]) : __low2float(hb[i]);
      const float z = h ? __high2float(hc[i]) : __low2float(hc[i]);
      const float p = to_half((double)x * y);
      const double want[5] = {(double)x + y, (double)x - y, (double)x * y, std::fma((double)x, (double)y, (double)z),
                              (double)z + p};
      for (int k = 0; k < 5; ++k) {
        const float got = h ? __high2float(ho[5 * i + k]) : __low2float(ho[5 * i + k]);
        const float w = to_half(want[k]);
        // acc += a * b may be contracted into an fma (nvcc does), so k == 4
        // also accepts the fused result
        const float wf = to_half(want[3]);
        if (!(got == w || (k == 4 && got == wf) || (std::isnan(got) && std::isnan(w)))) {
          printf("i=%d h=%d op=%d: %a %a %a -> %a want %a\n", i, h, k, x, y, z, got, w);
          ++bad;
        }
      }
    }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
