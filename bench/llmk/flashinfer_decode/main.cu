// FlashInfer decode attention (include/flashinfer/attention/decode.cuh), FA2-era
// CUDA-core path: SingleDecodeWithKVCacheKernel (+ MergeStates when the KV is
// split) and BatchDecodeWithPagedKVCacheKernel (+ VariableLengthMergeStates),
// fp16 and bf16, Llama-3-8B GQA (32 q / 8 kv heads, head_dim 128), page_size 16.
//
// The kernels are reached through FlashInfer's own host entry points, called
// unchanged from the pinned headers:
//   SingleDecodeWithKVCacheDispatched<HEAD_DIM, POS_ENCODING_MODE, AttentionVariant>
//     (attention/decode.cuh:674)
//   DecodePlanWorkspaceSize / DecodePlan + BatchDecodeWithPagedKVCacheWorkEstimationDispatched
//     (attention/scheduler.cuh:527 / :510 / :148)
//   BatchDecodeWithPagedKVCacheDispatched<HEAD_DIM, POS_ENCODING_MODE, AttentionVariant>
//     (attention/decode.cuh:759)
// with the header-provided params structs SingleDecodeParams / BatchDecodeParams
// (attention/default_decode_params.cuh:28 / :108) and DefaultAttention<false, false,
// false, false> (attention/variants.cuh:31), i.e. the instantiation FlashInfer's JIT
// generates for csrc/single_decode.cu and csrc/batch_decode.cu with
// pos_encoding_mode=NONE, no sliding window, no logits soft cap (the csrc/ tree is
// not part of the pinned clone; the plan / run sequence below follows the
// BatchDecodeWithPagedKVCachePlan / Run host code there: plan once on the host,
// then bind the int-workspace offsets into the params).
#include <numeric>

#include "common/llmk.cuh"
#include "flashinfer/attention/default_decode_params.cuh"
#include "flashinfer/attention/variants.cuh"
#include "flashinfer/attention/decode.cuh"
#include "flashinfer/attention/scheduler.cuh"

using namespace flashinfer;

// a named namespace: decode.cuh has an anonymous namespace inside flashinfer, and
// with 'using namespace flashinfer' nvcc's generated stub cannot tell the two apart
namespace llmk_driver {

constexpr uint32_t kHeadDim = 128, kQoHeads = 32, kKvHeads = 8, kPageSize = 16;
constexpr uint32_t kGroup = kQoHeads / kKvHeads;
// csrc AttentionVariant for decode: DefaultAttention<use_custom_mask=false,
// use_sliding_window, use_logits_soft_cap, use_alibi>
using Variant = DefaultAttention<false, false, false, false>;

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
// inputs exactly representable in T, so the CPU reference sees the GPU's inputs
template <class T>
std::vector<float> rnd(std::vector<float> v) {
  for (auto &x : v) x = t2f(f2t<T>(x));
  return v;
}

// o[b, h] = softmax(sm_scale * q[b, h] . K[b]^T) V[b], double accumulation.
// krow(b, t, kvh) / vrow(...) return the head_dim row of token t of request b.
template <class KF, class VF>
void ref_decode(const std::vector<float> &q, int batch, const std::vector<int> &kv_len, KF krow, VF vrow,
                double sm_scale, std::vector<float> &out) {
  out.assign((size_t)batch * kQoHeads * kHeadDim, 0.f);
  std::vector<double> s, acc(kHeadDim);
  for (int b = 0; b < batch; ++b) {
    for (uint32_t h = 0; h < kQoHeads; ++h) {
      const int kvh = h / kGroup;
      const float *qh = &q[((size_t)b * kQoHeads + h) * kHeadDim];
      const int L = kv_len[b];
      s.resize(L);
      double m = -1e300;
      for (int t = 0; t < L; ++t) {
        const float *kr = krow(b, t, kvh);
        double d = 0;
        for (uint32_t i = 0; i < kHeadDim; ++i) d += (double)qh[i] * kr[i];
        s[t] = d * sm_scale;
        m = std::max(m, s[t]);
      }
      std::fill(acc.begin(), acc.end(), 0.0);
      double den = 0;
      for (int t = 0; t < L; ++t) {
        const double p = std::exp(s[t] - m);
        den += p;
        const float *vr = vrow(b, t, kvh);
        for (uint32_t i = 0; i < kHeadDim; ++i) acc[i] += p * vr[i];
      }
      float *o = &out[((size_t)b * kQoHeads + h) * kHeadDim];
      for (uint32_t i = 0; i < kHeadDim; ++i) o[i] = (float)(acc[i] / den);
    }
  }
}

// ---------------------------------------------------------------------------
// single-request decode, NHD kv [kv_len, kv_heads, head_dim]
template <class T>
void run_single(const char *tn, uint32_t kv_len, double atol, double rtol) {
  const float sm_scale = 1.f / std::sqrt((float)kHeadDim);
  const size_t kv_n = (size_t)kv_len * kKvHeads * kHeadDim;
  auto q = rnd<T>(llmk::rand_vec((size_t)kQoHeads * kHeadDim, 100 + kv_len, -4.f, 4.f));
  auto k = rnd<T>(llmk::rand_vec(kv_n, 200 + kv_len));
  auto v = rnd<T>(llmk::rand_vec(kv_n, 300 + kv_len));
  std::vector<float> ref;
  ref_decode(
      q, 1, {(int)kv_len}, [&](int, int t, int h) { return &k[((size_t)t * kKvHeads + h) * kHeadDim]; },
      [&](int, int t, int h) { return &v[((size_t)t * kKvHeads + h) * kHeadDim]; }, sm_scale, ref);

  T *dq = llmk::to_device(to_t<T>(q)), *dk = llmk::to_device(to_t<T>(k)), *dv = llmk::to_device(to_t<T>(v));
  T *dout = llmk::dev_alloc<T>((size_t)kQoHeads * kHeadDim);
  // python single_decode_with_kv_cache: 32 MB tmp buffer -> partition-kv kernel + MergeStates
  // when kv_len > 256
  const size_t tmp_bytes = 32u << 20;
  T *tmp = llmk::dev_alloc<T>(tmp_bytes / sizeof(T));
  SingleDecodeParams<T, T, T> params(dq, dk, dv, dout, /*maybe_alibi_slopes=*/nullptr, kv_len, kQoHeads,
                                     kKvHeads, QKVLayout::kNHD, kHeadDim, /*window_left=*/-1,
                                     /*logits_soft_cap=*/0.f, sm_scale, /*rope_scale=*/1.f,
                                     /*rope_theta=*/1e4f);
  auto launch = [&] {
    cudaError_t st =
        SingleDecodeWithKVCacheDispatched<kHeadDim, PosEncodingMode::kNone, Variant>(params, tmp, cudaStream_t(0));
    LLMK_CHECK(st);
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto got = to_f(llmk::to_host(dout, ref.size()));
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "single_decode_%s_kv%u", tn, kv_len);
  llmk::report(label, us, llmk::compare(got, ref, atol, rtol));
  cudaFree(dq);
  cudaFree(dk);
  cudaFree(dv);
  cudaFree(dout);
  cudaFree(tmp);
}

// ---------------------------------------------------------------------------
// batch decode over a paged KV cache (NHD pages [num_pages, page_size, kv_heads, head_dim]),
// pages of each request scattered over the pool by a fixed permutation.  `ragged` trims
// request b by (7 b mod 16) tokens so the last pages are partially filled.
template <class T>
void run_batch(const char *tn, int batch, int kv_len_max, bool ragged, double atol, double rtol) {
  using Params = BatchDecodeParams<T, T, T, int32_t>;
  const float sm_scale = 1.f / std::sqrt((float)kHeadDim);
  std::vector<int> lens(batch);
  std::vector<int32_t> indptr(batch + 1, 0), last_page_len(batch);
  for (int b = 0; b < batch; ++b) {
    lens[b] = ragged ? kv_len_max - (b * 7) % 16 : kv_len_max;
    const int np = (lens[b] + kPageSize - 1) / kPageSize;
    indptr[b + 1] = indptr[b] + np;
    last_page_len[b] = lens[b] - (np - 1) * kPageSize;
  }
  const int total_pages = indptr[batch];
  std::vector<int32_t> indices(total_pages);
  std::iota(indices.begin(), indices.end(), 0);
  llmk::Rng prng(77 + batch + kv_len_max);
  for (int i = total_pages - 1; i > 0; --i) std::swap(indices[i], indices[prng.next() % (i + 1)]);

  const size_t pool_n = (size_t)total_pages * kPageSize * kKvHeads * kHeadDim;
  auto q = rnd<T>(llmk::rand_vec((size_t)batch * kQoHeads * kHeadDim, 400 + batch + kv_len_max, -4.f, 4.f));
  auto kp = rnd<T>(llmk::rand_vec(pool_n, 500 + batch + kv_len_max));
  auto vp = rnd<T>(llmk::rand_vec(pool_n, 600 + batch + kv_len_max));
  auto row = [&](const std::vector<float> &pool, int b, int t, int h) {
    const int page = indices[indptr[b] + t / kPageSize];
    return &pool[(((size_t)page * kPageSize + t % kPageSize) * kKvHeads + h) * kHeadDim];
  };
  std::vector<float> ref;
  ref_decode(
      q, batch, lens, [&](int b, int t, int h) { return row(kp, b, t, h); },
      [&](int b, int t, int h) { return row(vp, b, t, h); }, sm_scale, ref);

  T *dq = llmk::to_device(to_t<T>(q)), *dk = llmk::to_device(to_t<T>(kp)), *dv = llmk::to_device(to_t<T>(vp));
  T *dout = llmk::dev_alloc<T>(ref.size());
  int32_t *d_indices = llmk::to_device(indices), *d_indptr = llmk::to_device(indptr),
          *d_last = llmk::to_device(last_page_len);

  // plan (host work, once, outside the timed region)
  DecodePlanInfo plan_info;
  void *float_buf = nullptr, *int_buf = nullptr, *pinned_int_buf = nullptr;
  cudaError_t st = cudaErrorInvalidValue;
  DISPATCH_GQA_GROUP_SIZE(kQoHeads / kKvHeads, GROUP_SIZE, {
    auto work_estimation_func =
        BatchDecodeWithPagedKVCacheWorkEstimationDispatched<GROUP_SIZE, kHeadDim, PosEncodingMode::kNone, Variant,
                                                            Params>;
    size_t float_ws = 0, int_ws = 0;
    st = DecodePlanWorkspaceSize<kHeadDim, PosEncodingMode::kNone, Variant, Params>(
        float_ws, int_ws, indptr.data(), batch, kQoHeads, kPageSize, /*enable_cuda_graph=*/false,
        cudaStream_t(0), work_estimation_func);
    LLMK_CHECK(st);
    float_ws = std::max<size_t>(float_ws, 256);
    int_ws = std::max<size_t>(int_ws, 256);
    LLMK_CHECK(cudaMalloc(&float_buf, float_ws));
    LLMK_CHECK(cudaMalloc(&int_buf, int_ws));
    LLMK_CHECK(cudaMallocHost(&pinned_int_buf, int_ws));
    st = DecodePlan<kHeadDim, PosEncodingMode::kNone, Variant, Params>(
        float_buf, float_ws, int_buf, pinned_int_buf, int_ws, plan_info, indptr.data(), batch, kQoHeads,
        kPageSize, /*enable_cuda_graph=*/false, cudaStream_t(0), work_estimation_func);
    LLMK_CHECK(st);
  });
  LLMK_CHECK(st);
  LLMK_CHECK(cudaDeviceSynchronize());
  std::printf("# plan b=%d kv=%d split_kv=%d padded_batch_size=%lld\n", batch, kv_len_max, (int)plan_info.split_kv,
              (long long)plan_info.padded_batch_size);

  // run: bind the planned workspace into the params
  paged_kv_t<T, int32_t> paged_kv(kKvHeads, kPageSize, kHeadDim, batch, QKVLayout::kNHD, dk, dv, d_indices,
                                  d_indptr, d_last);
  Params params(dq, /*q_rope_offset=*/nullptr, paged_kv, dout, /*lse=*/nullptr, /*maybe_alibi_slopes=*/nullptr,
                kQoHeads, /*q_stride_n=*/kQoHeads * kHeadDim, /*q_stride_h=*/kHeadDim, /*window_left=*/-1,
                /*logits_soft_cap=*/0.f, sm_scale, /*rope_scale=*/1.f, /*rope_theta=*/1e4f);
  params.request_indices = GetPtrFromBaseOffset<int32_t>(int_buf, plan_info.request_indices_offset);
  params.kv_tile_indices = GetPtrFromBaseOffset<int32_t>(int_buf, plan_info.kv_tile_indices_offset);
  params.o_indptr = GetPtrFromBaseOffset<int32_t>(int_buf, plan_info.o_indptr_offset);
  params.kv_chunk_size_ptr = GetPtrFromBaseOffset<int32_t>(int_buf, plan_info.kv_chunk_size_ptr_offset);
  params.padded_batch_size = plan_info.padded_batch_size;
  T *tmp_v = nullptr;
  float *tmp_s = nullptr;
  if (plan_info.split_kv) {
    tmp_v = GetPtrFromBaseOffset<T>(float_buf, plan_info.v_offset);
    tmp_s = GetPtrFromBaseOffset<float>(float_buf, plan_info.s_offset);
  }
  auto launch = [&] {
    cudaError_t e = BatchDecodeWithPagedKVCacheDispatched<kHeadDim, PosEncodingMode::kNone, Variant>(
        params, tmp_v, tmp_s, /*enable_pdl=*/false, cudaStream_t(0));
    LLMK_CHECK(e);
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto got = to_f(llmk::to_host(dout, ref.size()));
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "batch_paged_decode_%s_b%d_kv%d%s", tn, batch, kv_len_max,
                ragged ? "_ragged" : "");
  llmk::report(label, us, llmk::compare(got, ref, atol, rtol));
  cudaFree(dq);
  cudaFree(dk);
  cudaFree(dv);
  cudaFree(dout);
  cudaFree(d_indices);
  cudaFree(d_indptr);
  cudaFree(d_last);
  cudaFree(float_buf);
  cudaFree(int_buf);
  cudaFreeHost(pinned_int_buf);
}

}  // namespace llmk_driver
using namespace llmk_driver;

int main() {
  // fp16 out: fp32 math, partial (split-kv) outputs stored in fp16 before the merge
  const double f16_atol = 5e-4, f16_rtol = 1e-2;
  // bf16 out: same, 8-bit mantissa for partials and output
  const double bf16_atol = 4e-3, bf16_rtol = 2e-2;
  run_single<half>("f16", 512, f16_atol, f16_rtol);
  run_single<half>("f16", 4096, f16_atol, f16_rtol);
  run_batch<half>("f16", 1, 512, false, f16_atol, f16_rtol);
  run_batch<half>("f16", 1, 4096, false, f16_atol, f16_rtol);
  run_batch<half>("f16", 16, 512, true, f16_atol, f16_rtol);
  run_batch<half>("f16", 16, 4096, true, f16_atol, f16_rtol);
  run_batch<__nv_bfloat16>("bf16", 16, 4096, true, bf16_atol, bf16_rtol);
  return llmk::finish();
}
