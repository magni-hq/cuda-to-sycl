// FlashAttention-2 forward (Dao-AILab flash-attention, csrc/flash_attn/src,
// CUTLASS/CuTe sm80 kernels) for head_dim 128, fp16, GQA 32/8 heads:
//  - prefill (causal and non-causal): flash_fwd_kernel via run_mha_fwd_hdim128
//  - decode (seqlen_q = 1, "flash-decoding"): q viewed as (b, ngroups, h_k, d)
//    as mha_fwd does, split-KV kernels + combine when the heuristic splits.
// Parameter setup mirrors flash_api.cpp (mha_fwd :369-525, set_params_fprop
// :45-178, set_params_splitkv :318-348, num_splits_heuristic :282-316,
// run_mha_fwd :262-274).  The upstream instantiation .cu files are included
// as is (unity build).
#include <cmath>

#include "common/llmk.cuh"
#include "flash_attn/src/flash_fwd_hdim128_fp16_causal_sm80.cu"
#include "flash_attn/src/flash_fwd_hdim128_fp16_sm80.cu"
#include "flash_attn/src/flash_fwd_split_hdim128_fp16_sm80.cu"
#include "flash_attn/src/flash_fwd_split_align_hdim128_fp16_sm80.cu"

using namespace FLASH_NAMESPACE;

// flash_api.cpp:282-316, verbatim logic
static int num_splits_heuristic(int batch_nheads_mblocks, int num_SMs, int num_n_blocks, int max_splits) {
  if (batch_nheads_mblocks >= 0.8f * num_SMs) return 1;
  max_splits = std::min({max_splits, num_SMs, num_n_blocks});
  float max_efficiency = 0.f;
  std::vector<float> efficiency;
  auto ceildiv = [](int a, int b) { return (a + b - 1) / b; };
  auto eligible = [&](int s) { return s == 1 || ceildiv(num_n_blocks, s) != ceildiv(num_n_blocks, s - 1); };
  for (int s = 1; s <= max_splits; s++) {
    if (!eligible(s)) {
      efficiency.push_back(0.f);
    } else {
      float n_waves = float(batch_nheads_mblocks * s) / num_SMs;
      float eff = n_waves / std::ceil(n_waves);
      max_efficiency = std::max(max_efficiency, eff);
      efficiency.push_back(eff);
    }
  }
  for (int s = 1; s <= max_splits; s++)
    if (eligible(s) && efficiency[s - 1] >= 0.85 * max_efficiency) return s;
  return 1;
}

struct Case {
  const char *name;
  int b, sq, sk, h, hk;
  bool causal;
  int check_rows;  // query rows checked per (batch, head) (spread over the sequence)
};

static void run_case(const Case &c) {
  const int d = 128;
  int b = c.b, seqlen_q = c.sq, seqlen_k = c.sk, h = c.h, hk = c.hk;
  bool causal = c.causal;
  const float scale = 1.f / std::sqrt((float)d);
  // tensors in their natural layouts: q/o (b, sq, h, d), k/v (b, sk, hk, d)
  auto q = llmk::round_half(llmk::rand_vec((size_t)b * seqlen_q * h * d, 101 + b + seqlen_q));
  auto k = llmk::round_half(llmk::rand_vec((size_t)b * seqlen_k * hk * d, 202 + b + seqlen_k));
  auto v = llmk::round_half(llmk::rand_vec((size_t)b * seqlen_k * hk * d, 303 + b + seqlen_k));
  half *dq = llmk::to_device(llmk::to_half(q)), *dk = llmk::to_device(llmk::to_half(k)),
       *dv = llmk::to_device(llmk::to_half(v));
  half *dout = llmk::dev_alloc<half>(q.size());

  // ---- mha_fwd (flash_api.cpp:369-525)
  if (seqlen_q == 1) causal = false;                                   // :426
  int window_left = -1, window_right = causal ? 0 : -1;                // :427
  const bool swapped = seqlen_q == 1 && h > hk && window_left < 0 && window_right < 0 && d % 8 == 0;  // :430
  const int ngroups = h / hk;
  // strides (elements) of q / out as passed to set_params_fprop
  int64_t q_batch = (int64_t)seqlen_q * h * d, q_row = (int64_t)h * d, q_head = d;
  int sq = seqlen_q, nh = h;
  if (swapped) {  // q.reshape({b, hk, ngroups, d}).transpose(1, 2): (b, ngroups, hk, d)
    q_batch = (int64_t)h * d;
    q_row = d;
    q_head = (int64_t)ngroups * d;
    sq = ngroups;
    nh = hk;
  }
  auto round_multiple = [](int x, int m) { return (x + m - 1) / m * m; };
  const int d_rounded = round_multiple(d, d <= 128 ? 32 : 64);
  float *lse = llmk::dev_alloc<float>((size_t)b * nh * sq);

  Flash_fwd_params params = {};  // set_params_fprop :45-178
  params.is_bf16 = false;
  params.q_ptr = dq;
  params.k_ptr = dk;
  params.v_ptr = dv;
  params.q_row_stride = q_row;
  params.k_row_stride = (int64_t)hk * d;
  params.v_row_stride = (int64_t)hk * d;
  params.q_head_stride = q_head;
  params.k_head_stride = d;
  params.v_head_stride = d;
  params.o_ptr = dout;
  params.o_row_stride = q_row;  // out = empty_like(q): same strides
  params.o_head_stride = q_head;
  params.q_batch_stride = q_batch;
  params.k_batch_stride = (int64_t)seqlen_k * hk * d;
  params.v_batch_stride = (int64_t)seqlen_k * hk * d;
  params.o_batch_stride = q_batch;
  params.softmax_lse_ptr = lse;
  params.b = b;
  params.h = nh;
  params.h_k = hk;
  params.h_h_k_ratio = nh / hk;
  params.seqlen_q = sq;
  params.seqlen_k = seqlen_k;
  params.seqlen_q_rounded = round_multiple(sq, 128);
  params.seqlen_k_rounded = round_multiple(seqlen_k, 128);
  params.d = d;
  params.d_rounded = d_rounded;
  params.softcap = 0.f;
  params.scale_softmax = scale;
  params.scale_softmax_log2 = scale * (float)M_LOG2E;
  params.p_dropout = 1.f;
  params.p_dropout_in_uint8_t = uint8_t(std::floor(params.p_dropout * 255.0));
  params.rp_dropout = 1.f / params.p_dropout;
  params.scale_softmax_rp_dropout = params.rp_dropout * params.scale_softmax;
  params.is_causal = window_left < 0 && window_right == 0;
  if (window_left < 0 && window_right >= 0) window_left = seqlen_k;
  if (window_left >= 0 && window_right < 0) window_right = seqlen_k;
  params.window_size_left = window_left;
  params.window_size_right = window_right;
  params.is_seqlens_k_cumulative = true;
  // set_params_splitkv :318-348 with num_splits = 0 (heuristic)
  const int block_n = d <= 64 ? 256 : (d <= 128 ? 128 : 64);
  const int num_n_blocks = (seqlen_k + block_n - 1) / block_n;
  const int num_m_blocks = (sq + 64 - 1) / 64;
  int num_sm = 0;
  LLMK_CHECK(cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, 0));
  params.num_splits = num_splits_heuristic(b * nh * num_m_blocks, num_sm * 2, num_n_blocks, 128);
  float *lse_accum = nullptr, *out_accum = nullptr;
  if (params.num_splits > 1) {
    lse_accum = llmk::dev_alloc<float>((size_t)params.num_splits * b * nh * sq);
    out_accum = llmk::dev_alloc<float>((size_t)params.num_splits * b * nh * sq * d_rounded);
    params.softmax_lseaccum_ptr = lse_accum;
    params.oaccum_ptr = out_accum;
  }
  uint64_t *rng_state = llmk::dev_alloc<uint64_t>(2);
  params.rng_state = rng_state;
  params.alibi_slopes_ptr = nullptr;

  auto launch = [&] {
    // run_mha_fwd :262-274 (fp16, hdim 128)
    if (params.is_causal) {
      if (params.num_splits <= 1)
        run_mha_fwd_<cutlass::half_t, 128, true>(params, 0);
      else
        run_mha_fwd_splitkv_dispatch<cutlass::half_t, 128, true>(params, 0);
    } else {
      if (params.num_splits <= 1)
        run_mha_fwd_<cutlass::half_t, 128, false>(params, 0);
      else
        run_mha_fwd_splitkv_dispatch<cutlass::half_t, 128, false>(params, 0);
    }
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto out = llmk::from_half(llmk::to_host(dout, q.size()));

  // ---- CPU reference on a subset of query rows (original (b, sq, h, d) layout)
  std::vector<float> got, ref;
  std::vector<double> p(seqlen_k);
  for (int bi = 0; bi < b; ++bi)
    for (int hi = 0; hi < h; hi += (h > 8 ? 5 : 1)) {
      const int kh = hi / (h / hk);
      for (int r = 0; r < c.check_rows; ++r) {
        const int i = c.check_rows >= seqlen_q ? r : (int)((int64_t)r * (seqlen_q - 1) / (c.check_rows - 1));
        if (i >= seqlen_q) break;
        const int kmax = causal ? std::min(seqlen_k, i + 1 + (seqlen_k - seqlen_q)) : seqlen_k;
        const float *qr = &q[(((size_t)bi * seqlen_q + i) * h + hi) * d];
        double mx = -1e300;
        for (int j = 0; j < kmax; ++j) {
          const float *kr = &k[(((size_t)bi * seqlen_k + j) * hk + kh) * d];
          double s = 0;
          for (int e = 0; e < d; ++e) s += (double)qr[e] * kr[e];
          p[j] = s * scale;
          mx = std::max(mx, p[j]);
        }
        double den = 0;
        for (int j = 0; j < kmax; ++j) den += (p[j] = std::exp(p[j] - mx));
        for (int e = 0; e < d; ++e) {
          double o = 0;
          for (int j = 0; j < kmax; ++j) o += p[j] * v[(((size_t)bi * seqlen_k + j) * hk + kh) * d + e];
          ref.push_back((float)(o / den));
          got.push_back(out[(((size_t)bi * seqlen_q + i) * h + hi) * d + e]);
        }
      }
    }
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "%s_b%d_q%d_k%d_splits%d", c.name, b, seqlen_q, seqlen_k, params.num_splits);
  llmk::report(label, us, llmk::compare(got, ref, 2e-3, 1e-2));
  cudaFree(dq);
  cudaFree(dk);
  cudaFree(dv);
  cudaFree(dout);
  cudaFree(lse);
  cudaFree(rng_state);
  if (lse_accum) cudaFree(lse_accum);
  if (out_accum) cudaFree(out_accum);
}

int main() {
  // Llama-3-8B attention: 32 query heads, 8 KV heads, head_dim 128
  const Case cases[] = {
      {"prefill_causal", 1, 2048, 2048, 32, 8, true, 6},
      {"prefill_causal", 4, 512, 512, 32, 8, true, 6},
      {"prefill_causal", 1, 4096, 4096, 32, 8, true, 4},
      {"prefill", 1, 2048, 2048, 32, 8, false, 6},
      {"decode", 1, 1, 4096, 32, 8, false, 1},
      {"decode", 8, 1, 2048, 32, 8, false, 1},
      {"decode", 16, 1, 4096, 32, 8, false, 1},
  };
  for (const auto &c : cases) run_case(c);
  return llmk::finish();
}
