// FlashInfer single-request prefill attention (include/flashinfer/attention/prefill.cuh),
// the FA2 tensor-core path: SinglePrefillWithKVCacheKernel (mma.sync m16n8k16,
// ldmatrix, cp.async, permuted shared memory), plus MergeStates when the dispatcher
// splits the KV.  fp16 and bf16, Llama-3-8B GQA (32 q / 8 kv heads, head_dim 128).
//
// Entry point, called unchanged from the pinned header:
//   SinglePrefillWithKVCacheDispatched<HEAD_DIM_QK, HEAD_DIM_VO, POS_ENCODING_MODE,
//       USE_FP16_QK_REDUCTION, MASK_MODE, USE_TOKEN_HEAD_SF, AttentionVariant>
//     (attention/prefill.cuh:3101)
// with SinglePrefillParams (attention/default_prefill_params.cuh:28) and
// DefaultAttention<use_custom_mask = (MASK_MODE == kCustom), false, false, false>
// (attention/variants.cuh:31): the instantiation FlashInfer's JIT generates for
// csrc/single_prefill.cu with pos_encoding_mode=NONE, no sliding window / soft cap,
// fp16 QK reduction off, no per-token-head KV scale factors (the csrc/ tree is not part
// of the pinned clone).  The 32 MB tmp buffer matches python single_prefill_with_kv_cache.
//
// The CPU reference (double accumulation) covers every query row when qo_len <= 512
// and every 16th row plus the last 8 rows for longer sequences (all heads, all columns),
// to keep the reference under a few seconds.
#include "common/llmk.cuh"
#include "flashinfer/attention/default_prefill_params.cuh"
#include "flashinfer/attention/variants.cuh"
#include "flashinfer/attention/prefill.cuh"

using namespace flashinfer;

namespace {

constexpr uint32_t kHeadDim = 128, kQoHeads = 32, kKvHeads = 8;
constexpr uint32_t kGroup = kQoHeads / kKvHeads;

template <class T>
T f2t(float x);
template <>
half f2t<half>(float x) {
  return __float2half(x);
}
template <>
__nv_bfloat16 f2t<__nv_bfloat16>(float x) {
  return __float2bfloat16(x);
}
inline float t2f(half x) { return __half2float(x); }
inline float t2f(__nv_bfloat16 x) { return __bfloat162float(x); }

template <class T>
std::vector<T> to_t(const std::vector<float> &v) {
  std::vector<T> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = f2t<T>(v[i]);
  return o;
}
template <class T>
std::vector<float> to_f(const std::vector<T> &v) {
  std::vector<float> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = t2f(v[i]);
  return o;
}
template <class T>
std::vector<float> rnd(std::vector<float> v) {
  for (auto &x : v) x = t2f(f2t<T>(x));
  return v;
}

std::vector<int> checked_rows(int qo_len) {
  std::vector<int> r;
  for (int i = 0; i < qo_len; ++i)
    if (qo_len <= 512 || i % 16 == 0 || i >= qo_len - 8) r.push_back(i);
  return r;
}

// q [qo_len, Hq, D], k/v [kv_len, Hkv, D] (NHD); causal = bottom-right aligned
// (query i sees keys j <= i + kv_len - qo_len), FlashInfer's kCausal convention.
void ref_prefill(const std::vector<float> &q, const std::vector<float> &k, const std::vector<float> &v,
                 int qo_len, int kv_len, bool causal, double sm_scale, const std::vector<int> &rows,
                 std::vector<float> &out) {
  out.assign(rows.size() * kQoHeads * kHeadDim, 0.f);
  std::vector<double> s(kv_len), acc(kHeadDim);
  for (size_t ri = 0; ri < rows.size(); ++ri) {
    const int i = rows[ri];
    const int kv_end = causal ? std::min(kv_len, i + kv_len - qo_len + 1) : kv_len;
    for (uint32_t h = 0; h < kQoHeads; ++h) {
      const uint32_t kvh = h / kGroup;
      const float *qh = &q[((size_t)i * kQoHeads + h) * kHeadDim];
      double m = -1e300;
      for (int j = 0; j < kv_end; ++j) {
        const float *kr = &k[((size_t)j * kKvHeads + kvh) * kHeadDim];
        double d = 0;
        for (uint32_t c = 0; c < kHeadDim; ++c) d += (double)qh[c] * kr[c];
        s[j] = d * sm_scale;
        m = std::max(m, s[j]);
      }
      std::fill(acc.begin(), acc.end(), 0.0);
      double den = 0;
      for (int j = 0; j < kv_end; ++j) {
        const double p = std::exp(s[j] - m);
        den += p;
        const float *vr = &v[((size_t)j * kKvHeads + kvh) * kHeadDim];
        for (uint32_t c = 0; c < kHeadDim; ++c) acc[c] += p * vr[c];
      }
      float *o = &out[(ri * kQoHeads + h) * kHeadDim];
      for (uint32_t c = 0; c < kHeadDim; ++c) o[c] = (float)(acc[c] / den);
    }
  }
}

template <MaskMode MASK_MODE, class T>
void run(const char *tn, uint32_t qo_len, uint32_t kv_len, double atol, double rtol) {
  constexpr bool causal = MASK_MODE == MaskMode::kCausal;
  using Params = SinglePrefillParams<T, T, T>;
  using Variant = DefaultAttention<MASK_MODE == MaskMode::kCustom, false, false, false>;
  const float sm_scale = 1.f / std::sqrt((float)kHeadDim);
  const size_t q_n = (size_t)qo_len * kQoHeads * kHeadDim, kv_n = (size_t)kv_len * kKvHeads * kHeadDim;
  const uint64_t seed = qo_len * 3 + kv_len + (causal ? 1 : 0) + sizeof(T);
  auto q = rnd<T>(llmk::rand_vec(q_n, 1000 + seed, -4.f, 4.f));
  auto k = rnd<T>(llmk::rand_vec(kv_n, 2000 + seed));
  auto v = rnd<T>(llmk::rand_vec(kv_n, 3000 + seed));
  const auto rows = checked_rows(qo_len);
  std::vector<float> ref;
  ref_prefill(q, k, v, qo_len, kv_len, causal, sm_scale, rows, ref);

  T *dq = llmk::to_device(to_t<T>(q)), *dk = llmk::to_device(to_t<T>(k)), *dv = llmk::to_device(to_t<T>(v));
  T *dout = llmk::dev_alloc<T>(q_n);
  const size_t tmp_bytes = 32u << 20;
  T *tmp = llmk::dev_alloc<T>(tmp_bytes / sizeof(T));
  Params params(dq, dk, dv, /*maybe_custom_mask=*/nullptr, dout, /*lse=*/nullptr, /*maybe_alibi_slopes=*/nullptr,
                kQoHeads, kKvHeads, qo_len, kv_len, /*q_stride_n=*/kQoHeads * kHeadDim, /*q_stride_h=*/kHeadDim,
                /*kv_stride_n=*/kKvHeads * kHeadDim, /*kv_stride_h=*/kHeadDim, kHeadDim, /*window_left=*/-1,
                /*logits_soft_cap=*/0.f, sm_scale, /*rope_scale=*/1.f, /*rope_theta=*/1e4f);
  auto launch = [&] {
    cudaError_t st =
        SinglePrefillWithKVCacheDispatched<kHeadDim, kHeadDim, PosEncodingMode::kNone,
                                           /*USE_FP16_QK_REDUCTION=*/false, MASK_MODE,
                                           /*USE_TOKEN_HEAD_SF=*/false, Variant>(params, tmp, cudaStream_t(0));
    LLMK_CHECK(st);
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto all = to_f(llmk::to_host(dout, q_n));
  std::vector<float> got(ref.size());
  for (size_t ri = 0; ri < rows.size(); ++ri)
    std::copy(all.begin() + (size_t)rows[ri] * kQoHeads * kHeadDim,
              all.begin() + ((size_t)rows[ri] + 1) * kQoHeads * kHeadDim, got.begin() + ri * kQoHeads * kHeadDim);
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "single_prefill_%s_%s_q%u_kv%u", tn, causal ? "causal" : "full", qo_len,
                kv_len);
  llmk::report(label, us, llmk::compare(got, ref, atol, rtol));
  cudaFree(dq);
  cudaFree(dk);
  cudaFree(dv);
  cudaFree(dout);
  cudaFree(tmp);
}

}  // namespace

int main() {
  // fp32 accumulation; P is rounded to the input type for the PV mma
  const double f16_atol = 5e-4, f16_rtol = 1e-2;
  const double bf16_atol = 3e-3, bf16_rtol = 2e-2;
  run<MaskMode::kCausal, half>("f16", 512, 512, f16_atol, f16_rtol);
  run<MaskMode::kCausal, half>("f16", 2048, 2048, f16_atol, f16_rtol);
  run<MaskMode::kNone, half>("f16", 512, 512, f16_atol, f16_rtol);
  // chunked-prefill shape (kv_len > qo_len): few CTAs, the dispatcher splits the KV
  // and merges the partial states with MergeStates
  run<MaskMode::kCausal, half>("f16", 128, 2048, f16_atol, f16_rtol);
  run<MaskMode::kCausal, __nv_bfloat16>("bf16", 2048, 2048, bf16_atol, bf16_rtol);
  return llmk::finish();
}
