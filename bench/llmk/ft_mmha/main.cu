// FasterTransformer decoder masked multi-head attention (MMHA), the decode-step attention
// kernel TensorRT-LLM's MMHA grew out of:
//   src/fastertransformer/kernels/decoder_masked_multihead_attention/
//     decoder_masked_multihead_attention_template.hpp  (masked_multihead_attention_kernel)
//     decoder_masked_multihead_attention_128.cu         (mmha_launch_kernel<T, 128, 128>, the host launcher)
// The upstream dispatcher masked_multihead_attention() (kernels/decoder_masked_multihead_attention.cu:28-49)
// switches on hidden_size_per_head and calls mmha_launch_kernel<T, 128, 128, ...> for head 128; the
// driver calls that launcher directly, so only the head-128 instantiation file is compiled.
//
// Parameters are filled as DecoderSelfAttentionLayer.cc:70-140 (fusedQKV_masked_attention_dispatch)
// does: one fused QKV buffer [B, 3*H*Dh] (stride 3*H*Dh) with a fused QKV bias, NeoX rotary over the
// whole head, no beams (cache_indir == nullptr), no prefix prompt, no padding, int8_mode 0.
// Shapes: 32 heads x 128 (Llama-2-7B / GPT-J-like MHA; FT has no grouped KV heads), one decode step
// with `t` tokens already in the cache, so the step attends over t + 1 positions.
//   key cache   [B, H, Dh/x, L, x], x = 16 / sizeof(T)   (template.hpp:1185)
//   value cache [B, H, L, Dh]                             (template.hpp, v_cache indexing)
#include <cmath>
#include <cstring>
#include <string>

#include "common/llmk.cuh"
#include "src/fastertransformer/kernels/decoder_masked_multihead_attention/decoder_masked_multihead_attention_128.cu"

constexpr int kHeads = 32, kDh = 128;

template <class T>
struct Dt;
template <>
struct Dt<uint16_t> {  // FT's fp16 storage type for MMHA (SATypeConverter<half>::Type)
  static uint16_t from(float f) {
    half h = __float2half(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
  }
  static float to(uint16_t u) {
    half h;
    std::memcpy(&h, &u, 2);
    return __half2float(h);
  }
  static float round(float f) { return to(from(f)); }
  static const char *name() { return "f16"; }
  // logits and the V accumulation run in fp16 (MMHA_USE_FP32_ACUM_FOR_LOGITS is off)
  static double atol() { return 2e-3; }
  static double rtol() { return 1e-2; }
};
template <>
struct Dt<__nv_bfloat16> {
  static __nv_bfloat16 from(float f) { return __float2bfloat16(f); }
  static float to(__nv_bfloat16 v) { return __bfloat162float(v); }
  static float round(float f) { return to(from(f)); }
  static const char *name() { return "bf16"; }
  static double atol() { return 1.5e-2; }
  static double rtol() { return 6e-2; }
};

template <class T>
static std::vector<T> rand_dev(size_t n, uint64_t seed, float lo, float hi) {
  llmk::Rng r(seed);
  std::vector<T> v(n);
  for (auto &x : v) x = Dt<T>::from(r.uniform(lo, hi));
  return v;
}

// NeoX rotary on one head vector (rotate_half pairs (i, i + dim/2)); coefficient as
// rotary_embedding_coefficient (utils.h:1325): theta = pos / 10000^(2i / dim)
static void rotary_neox(std::vector<double> &v, int dim, int pos) {
  const int half_dim = dim / 2;
  for (int i = 0; i < half_dim; ++i) {
    const double th = pos / std::pow(10000.0, (2.0 * i) / dim);
    const double c = std::cos(th), s = std::sin(th);
    const double x = v[i], y = v[i + half_dim];
    v[i] = c * x - s * y;
    v[i + half_dim] = s * x + c * y;
  }
}

template <class T>
void run_case(int batch, int t, int rotary_dim, uint64_t seed) {
  const int H = kHeads, Dh = kDh, hidden = H * Dh;
  const int L = t + 64;  // cache capacity (memory_max_len), larger than the step
  constexpr int x = 16 / sizeof(T);

  auto qkv = rand_dev<T>((size_t)batch * 3 * hidden, seed * 3 + 1, -1.f, 1.f);
  auto bias = rand_dev<T>((size_t)3 * hidden, seed * 5 + 2, -0.5f, 0.5f);
  const size_t cache_n = (size_t)batch * H * L * Dh;
  auto kc = rand_dev<T>(cache_n, seed * 7 + 3, -1.f, 1.f);
  auto vc = rand_dev<T>(cache_n, seed * 11 + 4, -1.f, 1.f);
  std::vector<int> seq_lens(batch, t);

  T *d_qkv = llmk::to_device(qkv), *d_bias = llmk::to_device(bias);
  T *d_k = llmk::to_device(kc), *d_v = llmk::to_device(vc);
  int *d_len = llmk::to_device(seq_lens);
  T *d_out = llmk::dev_alloc<T>((size_t)batch * hidden);

  // DecoderSelfAttentionLayer.cc:70-140
  Masked_multihead_attention_params<T> params;
  std::memset(&params, 0, sizeof(params));
  params.q_bias = d_bias;
  params.k_bias = d_bias + hidden;
  params.v_bias = d_bias + 2 * hidden;
  params.out = d_out;
  params.q = d_qkv;
  params.k = d_qkv + hidden;
  params.v = d_qkv + 2 * hidden;
  params.stride = 3 * hidden;
  params.finished = nullptr;
  params.k_cache = d_k;
  params.v_cache = d_v;
  params.cache_indir = nullptr;
  params.batch_size = batch;
  params.beam_width = 1;
  params.memory_max_len = L;
  params.prefix_prompt_lengths = nullptr;
  params.max_prefix_prompt_length = 0;
  params.length_per_sample = d_len;  // tokens already cached for each sequence
  params.timestep = t;               // step + max_prefix_prompt_length - 1 with step = t + 1
  params.num_heads = H;
  params.hidden_size_per_head = Dh;
  params.rotary_embedding_dim = rotary_dim;
  params.neox_rotary_style = true;
  params.inv_sqrt_dh = 1.f / std::sqrt((float)Dh);
  params.total_padding_tokens = nullptr;
  params.relative_attention_bias_stride = 0;
  params.masked_tokens = nullptr;
  params.max_input_length = 0;
  params.int8_mode = 0;

  auto launch = [&] { mmha_launch_kernel<T, kDh, kDh, Masked_multihead_attention_params<T>>(params, 0); };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto out = llmk::to_host(d_out, (size_t)batch * hidden);
  auto kc_after = llmk::to_host(d_k, cache_n);
  auto vc_after = llmk::to_host(d_v, cache_n);

  // CPU reference in double, from the fp16/bf16-rounded inputs; q and the new k/v are rounded to
  // the storage type after bias + rotary, as the kernel keeps them in that type.
  std::vector<int> check;
  if (batch <= 4) {
    for (int b = 0; b < batch; ++b) check.push_back(b);
  } else {
    check = {0, batch / 2, batch - 1};
  }
  std::vector<float> got, ref, got_cache, ref_cache;
  std::vector<double> q(Dh), kn(Dh), vn(Dh), p(t + 1), o(Dh);
  for (int b : check) {
    for (int h = 0; h < H; ++h) {
      const size_t base = (size_t)b * 3 * hidden + (size_t)h * Dh;
      for (int d = 0; d < Dh; ++d) {
        q[d] = Dt<T>::round(Dt<T>::to(qkv[base + d]) + Dt<T>::to(bias[h * Dh + d]));
        kn[d] = Dt<T>::round(Dt<T>::to(qkv[base + hidden + d]) + Dt<T>::to(bias[hidden + h * Dh + d]));
        vn[d] = Dt<T>::round(Dt<T>::to(qkv[base + 2 * hidden + d]) + Dt<T>::to(bias[2 * hidden + h * Dh + d]));
      }
      if (rotary_dim > 0) {
        rotary_neox(q, rotary_dim, t);
        rotary_neox(kn, rotary_dim, t);
        for (int d = 0; d < Dh; ++d) {
          q[d] = Dt<T>::round((float)q[d]);
          kn[d] = Dt<T>::round((float)kn[d]);
        }
      }
      const size_t bh = (size_t)b * H + h;
      double mx = -1e300;
      for (int ti = 0; ti <= t; ++ti) {
        double acc = 0;
        for (int d = 0; d < Dh; ++d) {
          const double kv = ti < t ? Dt<T>::to(kc[bh * L * Dh + (size_t)(d / x) * L * x + (size_t)ti * x + d % x])
                                   : kn[d];
          acc += q[d] * kv;
        }
        p[ti] = acc / std::sqrt((double)Dh);
        mx = std::max(mx, p[ti]);
      }
      double sum = 0;
      for (int ti = 0; ti <= t; ++ti) sum += (p[ti] = std::exp(p[ti] - mx));
      std::fill(o.begin(), o.end(), 0.0);
      for (int ti = 0; ti <= t; ++ti)
        for (int d = 0; d < Dh; ++d)
          o[d] += p[ti] * (ti < t ? Dt<T>::to(vc[bh * L * Dh + (size_t)ti * Dh + d]) : vn[d]);
      for (int d = 0; d < Dh; ++d) {
        ref.push_back((float)(o[d] / sum));
        got.push_back(Dt<T>::to(out[(size_t)b * hidden + (size_t)h * Dh + d]));
        // the step's new key and value are written to the caches at position t
        ref_cache.push_back((float)kn[d]);
        got_cache.push_back(Dt<T>::to(kc_after[bh * L * Dh + (size_t)(d / x) * L * x + (size_t)t * x + d % x]));
        ref_cache.push_back((float)vn[d]);
        got_cache.push_back(Dt<T>::to(vc_after[bh * L * Dh + (size_t)t * Dh + d]));
      }
    }
  }
  auto c = llmk::compare(got, ref, Dt<T>::atol(), Dt<T>::rtol());
  auto cc = llmk::compare(got_cache, ref_cache, Dt<T>::atol(), Dt<T>::rtol());
  if (c.worst > 1.0 || cc.worst > 1.0)
    std::printf("  attention score %.3g (at %zu, got %g ref %g), cache score %.3g (at %zu, got %g ref %g)\n", c.worst,
                c.bad_at, got[c.bad_at], ref[c.bad_at], cc.worst, cc.bad_at, got_cache[cc.bad_at],
                ref_cache[cc.bad_at]);
  if (cc.worst > c.worst) c = cc;
  double us = llmk::time_us(launch);
  char label[128];
  std::snprintf(label, sizeof label, "mmha_%s_b%d_t%d%s", Dt<T>::name(), batch, t, rotary_dim ? "_rope" : "");
  llmk::report(label, us, c);
  cudaFree(d_qkv);
  cudaFree(d_bias);
  cudaFree(d_k);
  cudaFree(d_v);
  cudaFree(d_len);
  cudaFree(d_out);
}

int main() {
  // the launcher picks 64/128/256 threads per block for t < 32 / < 2048 / >= 2048
  run_case<uint16_t>(1, 16, kDh, 1);
  run_case<uint16_t>(1, 1024, kDh, 2);
  run_case<uint16_t>(1, 4096, kDh, 3);
  run_case<uint16_t>(8, 2048, kDh, 4);
  run_case<uint16_t>(16, 1024, kDh, 5);
  run_case<uint16_t>(16, 4096, 0, 6);
  // bf16 without rotary: at the pinned commit the bf16 write_smem_transpose overloads
  // (decoder_masked_multihead_attention_utils.h:1725-1736) are empty, so NeoX rotary on bf16
  // leaves q/k unrotated and fails the reference in the nvcc build too
  run_case<__nv_bfloat16>(8, 2048, 0, 8);
  return llmk::finish();
}
