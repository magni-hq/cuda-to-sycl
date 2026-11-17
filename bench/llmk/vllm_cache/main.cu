// vLLM KV-cache writes (csrc/cache_kernels.cu): reshape_and_cache_flash_kernel
// (FlashAttention/FlashInfer NHD layout [num_blocks, block_size, kv_heads,
// head_size]) with kv_cache_dtype "auto" (fp16/bf16) and "fp8" (e4m3, per-tensor
// k/v scales), and reshape_and_cache_kernel (paged-attention layout: key
// [num_blocks, kv_heads, head_size/x, block_size, x], value [num_blocks,
// kv_heads, head_size, block_size]).  block_size 16, 8 KV heads x 128.
// K and V are views of a packed qkv projection [tokens, (32 + 8 + 8) * 128] as
// in vLLM's attention layers (row stride 6144).
// Launch configuration mirrors the stripped host wrappers reshape_and_cache()
// (cache_kernels.cu:862-892) and reshape_and_cache_flash() (:924-1016) with
// DISPATCH_BY_KV_CACHE_DTYPE (quantization/w8a8/fp8/nvidia/quant_utils.cuh:302):
// fp16 -> uint16_t, bf16 -> __nv_bfloat16, fp8 cache -> uint8_t + kFp8E4M3.
#include <cstring>

#include "common/llmk.cuh"
#include "vllm/csrc/cache_kernels.cu"

using Half = torch::headeronly::Half;
using BF16 = torch::headeronly::BFloat16;
using KvDt = vllm::Fp8KVCacheDataType;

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

// OCP e4m3fn, round to nearest even, saturating to +-448 (__nv_cvt_float_to_fp8(.., __NV_SATFINITE, __NV_E4M3))
static uint8_t e4m3_encode(float f) {
  if (std::isnan(f)) return 0x7F;
  uint8_t s = std::signbit(f) ? 0x80 : 0;
  double a = std::fabs((double)f);
  if (a >= 448.0) return s | 0x7E;
  if (a < 0.015625) {  // below 2^-6: subnormal step 2^-9 (code 8 is the min normal 2^-6)
    return s | (uint8_t)std::nearbyint(a * 512.0);
  }
  int ex;
  std::frexp(a, &ex);
  int e = ex - 1;                                      // a in [2^e, 2^(e+1))
  double r = std::nearbyint(std::ldexp(a, 3 - e));     // [8, 16], exact scaling, ties to even
  if (r == 16.0) {
    r = 8.0;
    ++e;
  }
  int code = ((e + 7) << 3) | ((int)r - 8);
  return s | (uint8_t)std::min(code, 0x7E);
}
static float e4m3_decode(uint8_t b) {
  int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  if (e == 15 && m == 7) return NAN;
  double v = e == 0 ? std::ldexp((double)m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
  return (float)(s ? -v : v);
}
static std::vector<float> decode_all(const std::vector<uint8_t> &v) {
  std::vector<float> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = e4m3_decode(v[i]);
  return o;
}

constexpr int kQHeads = 32, kKvHeads = 8, kHead = 128, kBlock = 16, kNumBlocks = 1024;
constexpr int kRow = (kQHeads + 2 * kKvHeads) * kHead;  // packed qkv row (6144)

// slot mapping: decode = each token is the next position of a different sequence (random block, random
// offset); prefill = one sequence filling randomly permuted blocks in order
static std::vector<int64_t> make_slots(int tokens, bool prefill, uint64_t seed) {
  llmk::Rng r(seed);
  std::vector<int> perm(kNumBlocks);
  for (int i = 0; i < kNumBlocks; ++i) perm[i] = i;
  for (int i = kNumBlocks - 1; i > 0; --i) std::swap(perm[i], perm[r.next() % (i + 1)]);
  std::vector<int64_t> s(tokens);
  for (int t = 0; t < tokens; ++t)
    s[t] = prefill ? (int64_t)perm[t / kBlock] * kBlock + t % kBlock : (int64_t)perm[t] * kBlock + r.next() % kBlock;
  return s;
}

struct Inputs {
  std::vector<float> qkv;  // rounded to the model dtype
  std::vector<int64_t> slots;
};
template <class T>
Inputs make_inputs(int tokens, uint64_t seed) {
  Inputs in;
  in.qkv = rounded<T>(llmk::rand_vec((size_t)tokens * kRow, seed));
  in.slots = make_slots(tokens, tokens > 16, seed + 1);
  return in;
}
static float kval(const Inputs &in, int t, int h, int d) { return in.qkv[(size_t)t * kRow + kQHeads * kHead + h * kHead + d]; }
static float vval(const Inputs &in, int t, int h, int d) {
  return in.qkv[(size_t)t * kRow + (kQHeads + kKvHeads) * kHead + h * kHead + d];
}

// T: host model dtype; KV: kernel scalar_t (DISPATCH_BY_KV_CACHE_DTYPE); FP8: kv_cache_dtype "fp8"
template <class T, class KV, bool FP8>
void run_flash(const char *tname, int tokens) {
  using cache_t = std::conditional_t<FP8, uint8_t, KV>;
  constexpr KvDt kv_dt = FP8 ? KvDt::kFp8E4M3 : KvDt::kAuto;
  const float k_scale = 0.0173f, v_scale = 0.0291f;
  Inputs in = make_inputs<T>(tokens, 61 + tokens + 3 * FP8);
  const size_t ncache = (size_t)kNumBlocks * kBlock * kKvHeads * kHead;
  // reference cache: zero-initialised, then each token's K/V row at its slot
  std::vector<float> rk(ncache, 0.f), rv(ncache, 0.f);
  for (int t = 0; t < tokens; ++t) {
    const int64_t s = in.slots[t];
    for (int h = 0; h < kKvHeads; ++h)
      for (int d = 0; d < kHead; ++d) {
        size_t o = (size_t)s * kKvHeads * kHead + h * kHead + d;
        float kx = kval(in, t, h, d), vx = vval(in, t, h, d);
        rk[o] = FP8 ? e4m3_decode(e4m3_encode(kx / k_scale)) : kx;
        rv[o] = FP8 ? e4m3_decode(e4m3_encode(vx / v_scale)) : vx;
      }
  }
  T *dqkv = llmk::to_device(conv<T>(in.qkv));
  int64_t *dslots = llmk::to_device(in.slots);
  cache_t *dkc = llmk::dev_alloc<cache_t>(ncache), *dvc = llmk::dev_alloc<cache_t>(ncache);
  float *dks = llmk::to_device(std::vector<float>{k_scale}), *dvs = llmk::to_device(std::vector<float>{v_scale});
  const KV *key = reinterpret_cast<const KV *>(dqkv + kQHeads * kHead);
  const KV *value = reinterpret_cast<const KV *>(dqkv + (kQHeads + kKvHeads) * kHead);
  // reshape_and_cache_flash(): strides of contiguous [num_blocks, block_size, heads, head_size] caches and
  // of the qkv views (:984-988); kv_scale_stride 0 for [1] scales (:995); v_head_size == head_size ->
  // grid(num_tokens), block(min(num_heads * head_size, 512)) (:997-1002)
  const int64_t block_stride = (int64_t)kBlock * kKvHeads * kHead, page_stride = kKvHeads * kHead,
                head_stride = kHead, key_stride = kRow, value_stride = kRow;
  dim3 grid(tokens), block(std::min(kKvHeads * kHead, 512));
  auto launch = [&] {
    vllm::reshape_and_cache_flash_kernel<KV, cache_t, kv_dt><<<grid, block, 0>>>(
        key, value, dkc, dvc, dslots, block_stride, page_stride, head_stride, key_stride, value_stride, kKvHeads,
        kHead, kBlock, dks, dvs, 0);
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  llmk::Cmp c, c2;
  if constexpr (FP8) {  // bit-exact e4m3 (atol ~0)
    c = llmk::compare(decode_all(llmk::to_host(dkc, ncache)), rk, 1e-12, 0);
    c2 = llmk::compare(decode_all(llmk::to_host(dvc, ncache)), rv, 1e-12, 0);
  } else {  // plain copy: exact
    c = llmk::compare(back(llmk::to_host(reinterpret_cast<T *>(dkc), ncache)), rk, 1e-12, 0);
    c2 = llmk::compare(back(llmk::to_host(reinterpret_cast<T *>(dvc), ncache)), rv, 1e-12, 0);
  }
  if (c2.worst > c.worst || c2.nan) c = c2;
  double us = llmk::time_us(launch);  // idempotent: rewrites the same slots
  char label[96];
  std::snprintf(label, sizeof label, "reshape_and_cache_flash_%s_%s_t%d_kv%dx%d_bs%d", tname, FP8 ? "fp8" : "auto",
                tokens, kKvHeads, kHead, kBlock);
  llmk::report(label, us, c);
  cudaFree(dqkv);
  cudaFree(dslots);
  cudaFree(dkc);
  cudaFree(dvc);
  cudaFree(dks);
  cudaFree(dvs);
}

// paged-attention layout, kv_cache_dtype "auto": x = 16 / element_size (vLLM's cache allocation)
template <class T, class KV>
void run_paged(const char *tname, int tokens) {
  const int x = 16 / (int)sizeof(KV);
  Inputs in = make_inputs<T>(tokens, 71 + tokens);
  const size_t ncache = (size_t)kNumBlocks * kKvHeads * kHead * kBlock;
  std::vector<float> rk(ncache, 0.f), rv(ncache, 0.f);
  for (int t = 0; t < tokens; ++t) {
    const int64_t b = in.slots[t] / kBlock, off = in.slots[t] % kBlock;
    for (int h = 0; h < kKvHeads; ++h)
      for (int d = 0; d < kHead; ++d) {
        rk[((((size_t)b * kKvHeads + h) * (kHead / x) + d / x) * kBlock + off) * x + d % x] = kval(in, t, h, d);
        rv[(((size_t)b * kKvHeads + h) * kHead + d) * kBlock + off] = vval(in, t, h, d);
      }
  }
  T *dqkv = llmk::to_device(conv<T>(in.qkv));
  int64_t *dslots = llmk::to_device(in.slots);
  KV *dkc = llmk::dev_alloc<KV>(ncache), *dvc = llmk::dev_alloc<KV>(ncache);
  float *dscale = llmk::to_device(std::vector<float>{1.f});
  const KV *key = reinterpret_cast<const KV *>(dqkv + kQHeads * kHead);
  const KV *value = reinterpret_cast<const KV *>(dqkv + (kQHeads + kKvHeads) * kHead);
  // reshape_and_cache(): grid(num_tokens), block(min(num_heads * head_size / x, 512)) (:883-884)
  dim3 grid(tokens), block(std::min(kKvHeads * (kHead / x), 512));
  auto launch = [&] {
    vllm::reshape_and_cache_kernel<KV, KV, KvDt::kAuto><<<grid, block, 0>>>(
        key, value, dkc, dvc, dslots, kRow, kRow, kKvHeads, kHead, kBlock, x, dscale, dscale, false);
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto c = llmk::compare(back(llmk::to_host(reinterpret_cast<T *>(dkc), ncache)), rk, 1e-12, 0);
  auto c2 = llmk::compare(back(llmk::to_host(reinterpret_cast<T *>(dvc), ncache)), rv, 1e-12, 0);
  if (c2.worst > c.worst || c2.nan) c = c2;
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "reshape_and_cache_paged_%s_auto_t%d_kv%dx%d_bs%d", tname, tokens, kKvHeads,
                kHead, kBlock);
  llmk::report(label, us, c);
  cudaFree(dqkv);
  cudaFree(dslots);
  cudaFree(dkc);
  cudaFree(dvc);
  cudaFree(dscale);
}

int main() {
  for (int t : {1, 16, 4096}) run_flash<Half, uint16_t, false>("f16", t);
  run_flash<BF16, __nv_bfloat16, false>("bf16", 512);
  for (int t : {16, 4096}) run_flash<Half, uint16_t, true>("f16", t);
  run_flash<BF16, __nv_bfloat16, true>("bf16", 512);
  for (int t : {16, 4096}) run_paged<Half, uint16_t>("f16", t);
  return llmk::finish();
}
