// Reductions on __half / __nv_bfloat16 (and their pairs): cooperative-groups
// cg::reduce with cg::plus / cg::greater / cg::less and a lambda, warp
// shuffles of 16-bit and paired types, and the constructors and conversions
// such code uses.  Values are small integers, exact in both formats.
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdio>

namespace cg = cooperative_groups;

struct MaxIdx {   // a user type reduced with a custom operator
  __nv_bfloat16 v;
  int i;
};

__global__ void reduce_kernel(const float *in, float *out, int n) {
  cg::thread_block block = cg::this_thread_block();
  cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
  cg::thread_block_tile<16> half_warp = cg::tiled_partition<16>(block);
  const int t = threadIdx.x;
  const float x = t < n ? in[t] : 0.f;

  const __half h = __float2half(x);
  const __nv_bfloat16 b = __float2bfloat16(x);
  const __half hs = cg::reduce(warp, h, cg::plus<__half>());
  const __nv_bfloat16 bs = cg::reduce(warp, b, cg::plus<__nv_bfloat16>());
  const __half hm = cg::reduce(warp, h, cg::greater<__half>());
  const __nv_bfloat16 bm = cg::reduce(half_warp, b, cg::less<__nv_bfloat16>());
  const __nv_bfloat16 bl = cg::reduce(warp, b, [](__nv_bfloat16 a, __nv_bfloat16 c) { return __hmax(a, c); });

  // paired types
  const __half2 h2 = __halves2half2(h, __float2half(2.f * x));
  // (CUDA's cg::reduce rejects __half2 / __nv_bfloat162, which are not
  // trivially copyable: programs reduce the halves)
  const __half2 h2s = __halves2half2(cg::reduce(warp, __low2half(h2), cg::plus<__half>()),
                                     cg::reduce(warp, __high2half(h2), cg::plus<__half>()));
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(x, -x);
  const __nv_bfloat162 b2s = __halves2bfloat162(cg::reduce(warp, __low2bfloat16(b2), cg::plus<__nv_bfloat16>()),
                                                cg::reduce(warp, __high2bfloat16(b2), cg::plus<__nv_bfloat16>()));

  // hand-written warp reductions
  __half hx = h;
  __nv_bfloat16 bx = b;
  __half2 h2x = h2;
  __nv_bfloat162 b2x = b2;
  for (int o = 16; o > 0; o >>= 1) {
    hx = __hadd(hx, __shfl_xor_sync(0xffffffffu, hx, o));
    bx = __hadd(bx, __shfl_down_sync(0xffffffffu, bx, o));
    h2x = __hadd2(h2x, __shfl_xor_sync(0xffffffffu, h2x, o));
    b2x = __hadd2(b2x, __shfl_xor_sync(0xffffffffu, b2x, o));
  }
  const __nv_bfloat16 bshfl = warp.shfl(b, 0);
  const __half hshfl = warp.shfl_down(h, 1);

  // constructors and conversions
  const __half c1(x);                 // from float
  const __nv_bfloat16 c2(3);          // from int
  const __nv_bfloat16 c3 = __int2bfloat16_rn(t);
  const __half c4 = __ushort2half_rn((unsigned short)t);
  const __half2 c5(c1, c1);
  const __nv_bfloat162 c6(c2, c3);
  const __half2 c7 = make_half2(c1, __float2half(1.f));
  const __nv_bfloat162 c8 = make_bfloat162(c2, c3);
  const __half c9 = __half(c3);       // bf16 -> float -> half
  MaxIdx mi{b, t};
  MaxIdx best = cg::reduce(warp, mi, [](MaxIdx a, MaxIdx c) {
    return __hgt(c.v, a.v) || (__heq(c.v, a.v) && c.i < a.i) ? c : a;   // first index of the maximum
  });

  if (t < 32) {
    float *o = out + t * 32;
    o[0] = __half2float(hs);
    o[1] = __bfloat162float(bs);
    o[2] = __half2float(hm);
    o[3] = __bfloat162float(bm);
    o[4] = __bfloat162float(bl);
    o[5] = __low2float(h2s);
    o[6] = __high2float(h2s);
    o[7] = __low2float(b2s);
    o[8] = __high2float(b2s);
    o[9] = __half2float(hx);
    o[10] = __bfloat162float(bx);
    o[11] = __low2float(h2x);
    o[12] = __high2float(h2x);
    o[13] = __low2float(b2x);
    o[14] = __high2float(b2x);
    o[15] = __bfloat162float(bshfl);
    o[16] = __half2float(hshfl);
    o[17] = __half2float(c1);
    o[18] = __bfloat162float(c2);
    o[19] = __bfloat162float(c3);
    o[20] = __half2float(c4);
    o[21] = __high2float(c5);
    o[22] = __low2float(c6) + __high2float(c6);
    o[23] = __high2float(c7);
    o[24] = __low2float(c8) + __high2float(c8);
    o[25] = __half2float(c9);
    o[26] = (float)best.i;
    o[27] = __bfloat162float(best.v);
  }
}

int main() {
  const int n = 32;
  float h_in[n];
  for (int i = 0; i < n; ++i) h_in[i] = (float)((i * 7) % 13);   // 0..12
  float *d_in, *d_out;
  cudaMalloc(&d_in, n * sizeof(float));
  cudaMalloc(&d_out, 32 * 32 * sizeof(float));
  cudaMemcpy(d_in, h_in, sizeof h_in, cudaMemcpyHostToDevice);
  cudaMemset(d_out, 0, 32 * 32 * sizeof(float));
  reduce_kernel<<<1, 32>>>(d_in, d_out, n);
  static float o[32 * 32];
  cudaMemcpy(o, d_out, sizeof o, cudaMemcpyDeviceToHost);

  float sum = 0, mx = -1, mn = 1e9, mn_lo = 1e9, mn_hi = 1e9;
  int arg = 0;
  for (int i = 0; i < n; ++i) {
    sum += h_in[i];
    if (h_in[i] > mx) { mx = h_in[i]; arg = i; }
    if (h_in[i] < mn) mn = h_in[i];
    if (i < 16 && h_in[i] < mn_lo) mn_lo = h_in[i];
    if (i >= 16 && h_in[i] < mn_hi) mn_hi = h_in[i];
  }
  int fails = 0;
  for (int t = 0; t < 32; ++t) {
    const float *r = o + t * 32;
    const float x = h_in[t];
    // bx (shfl_down) is the full sum only in lane 0
    const float want[28] = {sum, sum, mx, t < 16 ? mn_lo : mn_hi, mx, sum, 2 * sum, sum, -sum, sum,
                            t == 0 ? sum : r[10], sum, 2 * sum, sum, -sum, h_in[0],
                            t < 31 ? h_in[t + 1] : x, x, 3.f, (float)t, (float)t, x, 3.f + t, 1.f, 3.f + t,
                            (float)t, (float)arg, mx};
    for (int k = 0; k < 28; ++k)
      if (r[k] != want[k]) {
        if (fails < 20) printf("FAIL lane %d value %d: %g, expected %g\n", t, k, r[k], want[k]);
        ++fails;
      }
  }
  cudaFree(d_in);
  cudaFree(d_out);
  if (fails) return 1;
  printf("OK\n");
  return 0;
}
