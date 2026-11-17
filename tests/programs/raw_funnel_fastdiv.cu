// __half_raw built from a __half (CUDA's conversion operator), nv_half,
// funnel shifts (wrap and clamp), cuda::fast_mod_div (<cuda/cmath>),
// cudaOccupancyMaxPotentialClusterSize and a guarded __brkpt.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda/cmath>
#include <cstdio>
#include <cstdint>

#define CHECK_OR_BREAK(x) \
  if (!(x)) __brkpt()

__global__ void kern(const uint32_t *n, uint32_t *q, uint32_t *r, unsigned short *bits, uint32_t *fs,
                     cuda::fast_mod_div<uint32_t> d, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  q[i] = n[i] / d;
  r[i] = n[i] % d;
  nv_half h = __float2half((float)(i % 64));
  __half_raw raw = __half_raw(h);
  bits[i] = raw.x;
  uint32_t lo = n[i], hi = 0x9e3779b9u ^ (uint32_t)i;
  unsigned s = (unsigned)i % 40u;
  fs[4 * i + 0] = __funnelshift_l(lo, hi, s);
  fs[4 * i + 1] = __funnelshift_lc(lo, hi, s);
  fs[4 * i + 2] = __funnelshift_r(lo, hi, s);
  fs[4 * i + 3] = __funnelshift_rc(lo, hi, s);
  CHECK_OR_BREAK(i < count);
}

static uint32_t fsl(uint32_t lo, uint32_t hi, unsigned s) { return (uint32_t)((((uint64_t)hi << 32 | lo) << s) >> 32); }
static uint32_t fsr(uint32_t lo, uint32_t hi, unsigned s) { return (uint32_t)(((uint64_t)hi << 32 | lo) >> s); }

int main() {
  const int count = 1000;
  uint32_t hn[count];
  for (int i = 0; i < count; ++i) hn[i] = (uint32_t)i * 2654435761u + (i & 7 ? 0u : 0xffffffffu - i);
  uint32_t *n, *q, *r, *fs;
  unsigned short *bits;
  cudaMalloc(&n, sizeof(hn));
  cudaMalloc(&q, sizeof(hn));
  cudaMalloc(&r, sizeof(hn));
  cudaMalloc(&fs, 4 * sizeof(hn));
  cudaMalloc(&bits, count * sizeof(unsigned short));
  cudaMemcpy(n, hn, sizeof(hn), cudaMemcpyHostToDevice);
  int bad = 0;
  const uint32_t divisors[] = {1u, 3u, 7u, 1000u, 65537u, 0x80000001u, 0xffffffffu};
  for (uint32_t dv : divisors) {
    cuda::fast_mod_div<uint32_t> d(dv);
    if ((uint32_t)d != dv) bad++;
    kern<<<(count + 127) / 128, 128>>>(n, q, r, bits, fs, d, count);
    uint32_t hq[count], hr[count], hfs[4 * count];
    unsigned short hb[count];
    cudaMemcpy(hq, q, sizeof(hq), cudaMemcpyDeviceToHost);
    cudaMemcpy(hr, r, sizeof(hr), cudaMemcpyDeviceToHost);
    cudaMemcpy(hfs, fs, sizeof(hfs), cudaMemcpyDeviceToHost);
    cudaMemcpy(hb, bits, sizeof(hb), cudaMemcpyDeviceToHost);
    for (int i = 0; i < count; ++i) {
      if (hq[i] != hn[i] / dv || hr[i] != hn[i] % dv) {
        if (bad < 5) printf("d=%u n=%u q=%u r=%u\n", dv, hn[i], hq[i], hr[i]);
        bad++;
      }
      uint32_t lo = hn[i], hi = 0x9e3779b9u ^ (uint32_t)i;
      unsigned s = (unsigned)i % 40u;
      unsigned c = s < 32u ? s : 32u;
      if (hfs[4 * i] != fsl(lo, hi, s & 31u) || hfs[4 * i + 1] != fsl(lo, hi, c) ||
          hfs[4 * i + 2] != fsr(lo, hi, s & 31u) || hfs[4 * i + 3] != fsr(lo, hi, c)) {
        if (bad < 5) printf("funnel i=%d\n", i);
        bad++;
      }
      // fp16 bits of small integers: exact
      float v = (float)(i % 64);
      unsigned short expect = 0;
      if (v != 0.f) {
        int e = 0;
        while ((1 << (e + 1)) <= (int)v) ++e;
        expect = (unsigned short)((e + 15) << 10 | (((int)v << (10 - e)) & 0x3ff));
      }
      if (hb[i] != expect) {
        if (bad < 5) printf("bits i=%d %04x %04x\n", i, hb[i], expect);
        bad++;
      }
    }
  }
  // nvcc's version macros select CUDA-11+ code paths in headers
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 11)
  const bool modern_nvcc = true;
#else
  const bool modern_nvcc = false;
#endif
  if (!modern_nvcc) bad++;
  int cluster = 0;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(8);
  cfg.blockDim = dim3(128);
  if (cudaOccupancyMaxPotentialClusterSize(&cluster, (const void *)kern, &cfg) != cudaSuccess || cluster < 1) bad++;
  cudaFree(n);
  cudaFree(q);
  cudaFree(r);
  cudaFree(fs);
  cudaFree(bits);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
