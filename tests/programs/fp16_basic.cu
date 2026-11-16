// cuda_fp16.h / cuda_bf16.h storage, conversions, half2 arithmetic and a
// half2 warp reduction.
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

struct block_q { half d; signed char qs[4]; };

__global__ void k(const float *in, half *h, half2 *h2, float *out, block_q *bq, __nv_bfloat16 *bf) {
  int i = threadIdx.x;
  h[i] = __float2half(in[i]);
  half2 v = make_half2(in[i], 2.0f * in[i]);
  v = __hmul2(v, __floats2half2_rn(0.5f, 0.5f));
  v = __hadd2(v, __half2half2(__float2half(1.0f)));
  for (int off = 16; off > 0; off >>= 1) v = __hadd2(v, __shfl_xor_sync(0xffffffff, v, off, 32));
  h2[i] = v;
  float2 f = __half22float2(v);
  out[i] = __half2float(h[i]) + __low2float(v) - f.x;
  bf[i] = __float2bfloat16(in[i] * 3.0f);
  if (i == 0) { bq->d = __float2half(0.25f); for (int j = 0; j < 4; ++j) bq->qs[j] = (signed char)(j - 2); }
}

int main() {
  const int n = 32;
  float in[n];
  for (int i = 0; i < n; ++i) in[i] = 0.125f * i - 1.0f;
  float *d_in, *d_out; half *d_h; half2 *d_h2; block_q *d_bq; __nv_bfloat16 *d_bf;
  cudaMalloc(&d_in, sizeof(in)); cudaMalloc(&d_out, sizeof(in));
  cudaMalloc(&d_h, n * sizeof(half)); cudaMalloc(&d_h2, n * sizeof(half2));
  cudaMalloc(&d_bq, sizeof(block_q)); cudaMalloc(&d_bf, n * sizeof(__nv_bfloat16));
  cudaMemcpy(d_in, in, sizeof(in), cudaMemcpyHostToDevice);
  k<<<1, n>>>(d_in, d_h, d_h2, d_out, d_bq, d_bf);
  half h[n]; half2 h2[n]; float out[n]; block_q bq; __nv_bfloat16 bf[n];
  cudaMemcpy(h, d_h, sizeof(h), cudaMemcpyDeviceToHost);
  cudaMemcpy(h2, d_h2, sizeof(h2), cudaMemcpyDeviceToHost);
  cudaMemcpy(out, d_out, sizeof(out), cudaMemcpyDeviceToHost);
  cudaMemcpy(&bq, d_bq, sizeof(bq), cudaMemcpyDeviceToHost);
  cudaMemcpy(bf, d_bf, sizeof(bf), cudaMemcpyDeviceToHost);
  int bad = sizeof(half) != 2 || sizeof(half2) != 4 || sizeof(block_q) != 6;
  // sum over lanes of (0.5*x + 1, x + 1) with x = 0.125*i - 1
  float sx = 0, sy = 0;
  for (int i = 0; i < n; ++i) { sx += 0.5f * in[i] + 1.0f; sy += in[i] + 1.0f; }
  for (int i = 0; i < n; ++i) {
    if (__half2float(h[i]) != in[i]) ++bad;
    if (fabsf(__low2float(h2[i]) - sx) > 0.05f || fabsf(__high2float(h2[i]) - sy) > 0.05f) ++bad;
    if (out[i] != in[i]) ++bad;
    if (fabsf(__bfloat162float(bf[i]) - 3.0f * in[i]) > 0.02f) ++bad;
  }
  if (__half2float(bq.d) != 0.25f || bq.qs[0] != -2 || bq.qs[3] != 1) ++bad;
  printf(bad ? "FAIL (%d)\n" : "OK\n", bad);
  return bad ? 1 : 0;
}
