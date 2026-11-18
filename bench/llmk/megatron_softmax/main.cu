// Megatron fused softmax kernels from apex (csrc/megatron at apex@575968b), fp16:
//  - scaled_masked_softmax_warp_forward  (scaled_masked_softmax.h), the kernel of
//    dispatch_scaled_masked_softmax_forward (h:528-625), GPT-style (pad_batches=1,
//    shared causal mask) and BERT-style (per-batch padding mask) launches;
//  - scaled_upper_triang_masked_softmax_warp_forward (scaled_upper_triang_masked_softmax.h),
//    the kernel of dispatch_scaled_upper_triang_masked_softmax_forward (h:334-444).
// The host dispatchers (they use at::cuda::getCurrentCUDAStream and
// TORCH_INTERNAL_ASSERT) are cut; their grid/block/template choice is
// reproduced below with line references.
//
// Both headers define the same helpers (copy_vector, log2_ceil, warp_reduce,
// ...) in an anonymous namespace because upstream builds them as separate
// extension TUs; this single-TU driver includes each one inside its own named
// namespace.  All system/CUDA headers they include are pulled in first at
// global scope, so the nested #includes only contribute the kernel code.
#include <assert.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include <cfloat>
#include <limits>

#include "common/llmk.cuh"
// what the dropped <c10/macros/Macros.h> provided (C10_WARP_SIZE) and c10::Half
#include "torch/headeronly/macros/Macros.h"
#include "torch/headeronly/util/BFloat16.h"
#include "torch/headeronly/util/Half.h"

namespace masked {
#include "apex/csrc/megatron/scaled_masked_softmax.h"
}
namespace causal {
#include "apex/csrc/megatron/scaled_upper_triang_masked_softmax.h"
}

using Half = c10::Half;

// fused-softmax-specific copy of the upstream host helper (both headers, h:62 / h:85)
static int log2_ceil_host(int value) {
  int log2_value = 0;
  while ((1 << log2_value) < value) ++log2_value;
  return log2_value;
}

static void merge(llmk::Cmp &acc, const llmk::Cmp &c, size_t off) {
  if (c.worst > acc.worst) {
    acc.worst = c.worst;
    acc.bad_at = off + c.bad_at;
  }
  acc.max_abs = std::max(acc.max_abs, c.max_abs);
  acc.nan = acc.nan || c.nan;
  acc.n += c.n;
}

static std::vector<Half> rand_half(size_t n, uint64_t seed, float lo, float hi) {
  llmk::Rng r(seed);
  std::vector<Half> v(n);
  for (auto &x : v) x = Half(r.uniform(lo, hi));
  return v;
}

// softmax over row[0..len) of x*scale with masked[k] excluded; zeros elsewhere
static void ref_row(const Half *x, const uint8_t *mask, int len, int n, double scale, float *out) {
  double mx = -1e300;
  for (int k = 0; k < len; ++k)
    if (!mask || mask[k] != 1) mx = std::max(mx, (double)static_cast<float>(x[k]) * scale);
  double s = 0;
  for (int k = 0; k < len; ++k)
    if (!mask || mask[k] != 1) s += std::exp((double)static_cast<float>(x[k]) * scale - mx);
  for (int k = 0; k < n; ++k) {
    bool on = k < len && (!mask || mask[k] != 1);
    out[k] = on ? (float)(std::exp((double)static_cast<float>(x[k]) * scale - mx) / s) : 0.f;
  }
}

static const double kAtol = 1e-5, kRtol = 2e-3;

// input [batches, heads, sq, sk]; mask [pad_batches, 1, sq, sk], 1 = masked
static void run_masked(int batches, int heads, int seq, bool bert) {
  const int sq = seq, sk = seq;
  const int pad_batches = bert ? batches : 1;
  const size_t n = (size_t)batches * heads * sq * sk;
  auto x = rand_half(n, 500 + batches * 7 + seq + bert, -40.f, 40.f);
  std::vector<uint8_t> mask((size_t)pad_batches * sq * sk);
  for (int b = 0; b < pad_batches; ++b) {
    const int len = sk - 37 * (b + 1);  // BERT: per-sequence padding length
    for (int q = 0; q < sq; ++q)
      for (int k = 0; k < sk; ++k)
        mask[((size_t)b * sq + q) * sk + k] = bert ? (k >= len) : (k > q);  // GPT: causal
  }
  const Half scale = Half(1.f / std::sqrt(128.f));  // dispatch takes `const input_t scale`

  Half *dx = llmk::to_device(x), *dout = llmk::dev_alloc<Half>(n);
  uint8_t *dmask = llmk::to_device(mask);
  LLMK_CHECK(cudaMemset(dout, 0xFF, n * sizeof(Half)));  // NaN: every output must be written

  // dispatch_scaled_masked_softmax_forward (scaled_masked_softmax.h:528-625)
  int log2_elements = log2_ceil_host(sk);
  const int next_power_of_two = 1 << log2_elements;
  int batch_count = batches * heads * sq;
  int warp_size = (next_power_of_two < C10_WARP_SIZE) ? next_power_of_two : C10_WARP_SIZE;
  int batches_per_warp = (next_power_of_two <= 128) ? 2 : 1;
  constexpr int threads_per_block = 128;
  int warps_per_block = (threads_per_block / warp_size);
  int batches_per_block = warps_per_block * batches_per_warp;
  if (sq % batches_per_block != 0) std::printf("bad shape\n");
  dim3 blocks(sq / batches_per_block, heads, batches);
  dim3 threads(warp_size, warps_per_block, 1);
  auto launch = [&] {
    switch (log2_elements) {
      case 9:  // 512
        masked::scaled_masked_softmax_warp_forward<Half, Half, float, 9>
            <<<blocks, threads, 0>>>(dout, dx, dmask, scale, batch_count, sk, pad_batches);
        break;
      case 11:  // 2048
        masked::scaled_masked_softmax_warp_forward<Half, Half, float, 11>
            <<<blocks, threads, 0>>>(dout, dx, dmask, scale, batch_count, sk, pad_batches);
        break;
      default:
        std::printf("unsupported key_seq_len %d in this driver\n", sk);
    }
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto got = llmk::to_host(dout, n);

  llmk::Cmp c;
  std::vector<float> ref(sk), g(sk);
  for (int b = 0; b < batches; ++b)
    for (int h = 0; h < heads; ++h)
      for (int q = 0; q < sq; ++q) {
        size_t off = (((size_t)b * heads + h) * sq + q) * sk;
        const uint8_t *mrow = &mask[((size_t)(bert ? b : 0) * sq + q) * sk];
        ref_row(&x[off], mrow, sk, sk, (double)static_cast<float>(scale), ref.data());
        for (int k = 0; k < sk; ++k) g[k] = static_cast<float>(got[off + k]);
        merge(c, llmk::compare(g, ref, kAtol, kRtol), off);
      }
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "scaled_masked_softmax_%s_f16_b%d_h%d_s%d", bert ? "pad" : "causal", batches,
                heads, seq);
  llmk::report(label, us, c);
  cudaFree(dx);
  cudaFree(dout);
  cudaFree(dmask);
}

// input [attn_batches, seq, seq], implicit causal mask
static void run_upper(int batches, int heads, int seq) {
  const int attn_batches = batches * heads;
  const size_t n = (size_t)attn_batches * seq * seq;
  auto x = rand_half(n, 900 + batches * 7 + seq, -40.f, 40.f);
  const Half scale = Half(1.f / std::sqrt(128.f));
  Half *dx = llmk::to_device(x), *dout = llmk::dev_alloc<Half>(n);
  LLMK_CHECK(cudaMemset(dout, 0xFF, n * sizeof(Half)));

  // fwd_cuda (scaled_upper_triang_masked_softmax_cuda.cu:46-50) calls the dispatcher with
  // softmax_elements = softmax_elements_stride = seq_len; dispatcher h:334-444:
  const int softmax_elements = seq, softmax_elements_stride = seq;
  int log2_elements = log2_ceil_host(softmax_elements);
  const int next_power_of_two = 1 << log2_elements;
  int seq_len = softmax_elements;
  int batch_count = attn_batches * seq_len;
  int warp_size = (next_power_of_two < C10_WARP_SIZE) ? next_power_of_two : C10_WARP_SIZE;
  int batches_per_warp = (next_power_of_two <= 128) ? 2 : 1;
  constexpr int threads_per_block = 128;
  int warps_per_block = (threads_per_block / warp_size);
  int batches_per_block = warps_per_block * batches_per_warp;
  if (attn_batches % batches_per_block != 0) std::printf("bad shape\n");
  int blocks_per_seq = attn_batches / batches_per_block;
  dim3 blocks(seq_len, blocks_per_seq, 1);
  dim3 threads(warp_size, warps_per_block, 1);
  auto launch = [&] {
    switch (log2_elements) {
      case 9:
        causal::scaled_upper_triang_masked_softmax_warp_forward<Half, Half, float, 9>
            <<<blocks, threads, 0>>>(dout, dx, scale, batch_count, softmax_elements_stride, softmax_elements);
        break;
      case 11:
        causal::scaled_upper_triang_masked_softmax_warp_forward<Half, Half, float, 11>
            <<<blocks, threads, 0>>>(dout, dx, scale, batch_count, softmax_elements_stride, softmax_elements);
        break;
      default:
        std::printf("unsupported seq_len %d in this driver\n", seq);
    }
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto got = llmk::to_host(dout, n);

  llmk::Cmp c;
  std::vector<float> ref(seq), g(seq);
  for (int a = 0; a < attn_batches; ++a)
    for (int q = 0; q < seq; ++q) {
      size_t off = ((size_t)a * seq + q) * seq;
      ref_row(&x[off], nullptr, q + 1, seq, (double)static_cast<float>(scale), ref.data());
      for (int k = 0; k < seq; ++k) g[k] = static_cast<float>(got[off + k]);
      merge(c, llmk::compare(g, ref, kAtol, kRtol), off);
    }
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "upper_triang_softmax_f16_b%d_h%d_s%d", batches, heads, seq);
  llmk::report(label, us, c);
  cudaFree(dx);
  cudaFree(dout);
}

int main() {
  // attention scores: batch x 32 heads x seq x seq
  run_masked(1, 32, 512, false);
  run_masked(4, 32, 512, false);
  run_masked(4, 32, 512, true);
  run_masked(1, 32, 2048, false);
  run_upper(1, 32, 512);
  run_upper(4, 32, 512);
  run_upper(1, 32, 2048);
  return llmk::finish();
}
