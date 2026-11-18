// vLLM rotary embedding (csrc/pos_encoding_kernels.cu): rotary_embedding_kernel
// for NeoX-style (is_neox=true, rotate halves) and GPT-J-style (is_neox=false,
// rotate interleaved pairs), applied in place to query and key, fp16 and bf16.
// Launch configuration mirrors the stripped host wrapper rotary_embedding()
// (pos_encoding_kernels.cu:103-201 at the pinned commit) for 1-D positions
// [num_tokens], flat query [num_tokens, num_heads * head_size] and key
// [num_tokens, num_kv_heads * head_size], cos_sin_cache in the query dtype.
#include "common/llmk.cuh"
#include "vllm/csrc/pos_encoding_kernels.cu"

using Half = torch::headeronly::Half;
using BF16 = torch::headeronly::BFloat16;

template <class T>
std::vector<T> conv(const std::vector<float> &v) {
  std::vector<T> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = T(v[i]);
  return o;
}
template <class T>
std::vector<float> back(const std::vector<T> &v) {
  std::vector<float> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = static_cast<float>(v[i]);
  return o;
}
template <class T>
std::vector<float> rounded(std::vector<float> v) {
  for (auto &x : v) x = static_cast<float>(T(x));
  return v;
}

constexpr int kHeadSize = 128, kRotDim = 128, kHeads = 32, kKvHeads = 8, kMaxPos = 8192;

// cos_sin_cache[pos] = [cos(pos * f_0..f_63), sin(pos * f_0..f_63)], Llama-3 base 500000,
// rounded to the model dtype as vLLM's RotaryEmbedding stores it.
template <class T>
std::vector<float> make_cache() {
  const int half = kRotDim / 2;
  std::vector<float> c((size_t)kMaxPos * kRotDim);
  for (int p = 0; p < kMaxPos; ++p)
    for (int i = 0; i < half; ++i) {
      double inv_freq = std::pow(500000.0, -2.0 * i / kRotDim);
      double a = p * inv_freq;
      c[(size_t)p * kRotDim + i] = static_cast<float>(T((float)std::cos(a)));
      c[(size_t)p * kRotDim + half + i] = static_cast<float>(T((float)std::sin(a)));
    }
  return c;
}

// in-place rotation of one [tokens, heads * head_size] tensor
static void ref_rope(std::vector<float> &x, const std::vector<int64_t> &pos, const std::vector<float> &cache,
                     int tokens, int heads, bool neox) {
  const int half = kRotDim / 2;
  for (int t = 0; t < tokens; ++t) {
    const float *cs = &cache[(size_t)pos[t] * kRotDim];
    for (int h = 0; h < heads; ++h) {
      float *a = &x[((size_t)t * heads + h) * kHeadSize];
      for (int i = 0; i < half; ++i) {
        int xi = neox ? i : 2 * i, yi = neox ? half + i : 2 * i + 1;
        double c = cs[i], s = cs[half + i];
        double xv = a[xi], yv = a[yi];
        a[xi] = (float)(xv * c - yv * s);
        a[yi] = (float)(yv * c + xv * s);
      }
    }
  }
}

template <class T, bool NEOX>
void run(const char *tname, int tokens, double tol) {
  static const std::vector<float> cache = make_cache<T>();
  const size_t nq = (size_t)tokens * kHeads * kHeadSize, nk = (size_t)tokens * kKvHeads * kHeadSize;
  auto q = rounded<T>(llmk::rand_vec(nq, 41 + tokens));
  auto k = rounded<T>(llmk::rand_vec(nk, 42 + tokens));
  std::vector<int64_t> pos(tokens);
  llmk::Rng r(43 + tokens);
  for (auto &p : pos) p = r.next() % kMaxPos;
  auto rq = q, rk = k;
  ref_rope(rq, pos, cache, tokens, kHeads, NEOX);
  ref_rope(rk, pos, cache, tokens, kKvHeads, NEOX);

  int64_t *dpos = llmk::to_device(pos);
  T *dcache = llmk::to_device(conv<T>(cache));
  T *dq = llmk::to_device(conv<T>(q)), *dk = llmk::to_device(conv<T>(k));
  T *dq0 = llmk::to_device(conv<T>(q)), *dk0 = llmk::to_device(conv<T>(k));  // timing scratch
  // rotary_embedding(): positions 1-D -> seq_dim_idx 0; query_stride = query.stride(0),
  // key_stride = key.stride(0); flat 2-D query -> head_stride = head_size (:155-165)
  const int64_t query_stride = (int64_t)kHeads * kHeadSize, key_stride = (int64_t)kKvHeads * kHeadSize;
  const int64_t head_stride = kHeadSize, rope_dim_offset = 0;
  dim3 grid(tokens);                                                    // :167
  dim3 block(std::min<int64_t>((int64_t)kHeads * kRotDim / 2, 512));    // :168
  auto launch_on = [&](T *qq, T *kk) {
    vllm::rotary_embedding_kernel<T, T, NEOX><<<grid, block, 0>>>(dpos, qq, kk, dcache, kRotDim, query_stride,
                                                                   key_stride, head_stride, kHeads, kKvHeads,
                                                                   kHeadSize, rope_dim_offset, false);
  };
  launch_on(dq, dk);
  LLMK_CHECK(cudaDeviceSynchronize());
  auto c = llmk::compare(back(llmk::to_host(dq, nq)), rq, tol, tol);
  auto c2 = llmk::compare(back(llmk::to_host(dk, nk)), rk, tol, tol);
  if (c2.worst > c.worst || c2.nan) c = c2;
  // in-place op: time on separate copies (a rotation keeps the values bounded)
  double us = llmk::time_us([&] { launch_on(dq0, dk0); });
  char label[96];
  std::snprintf(label, sizeof label, "rope_%s_%s_t%d_q%dkv%d_d%d", NEOX ? "neox" : "gptj", tname, tokens, kHeads,
                kKvHeads, kHeadSize);
  llmk::report(label, us, c);
  cudaFree(dpos);
  cudaFree(dcache);
  cudaFree(dq);
  cudaFree(dk);
  cudaFree(dq0);
  cudaFree(dk0);
}

int main() {
  // result is rounded once to the output dtype: <= 1 ulp (+ float rounding) from the double reference
  const double tf16 = 2e-3, tbf16 = 1e-2;
  for (int t : {1, 16, 512, 4096}) run<Half, true>("f16", t, tf16);
  for (int t : {16, 4096}) run<BF16, true>("bf16", t, tbf16);
  run<Half, false>("f16", 16, tf16);
  run<BF16, false>("bf16", 4096, tbf16);
  return llmk::finish();
}
