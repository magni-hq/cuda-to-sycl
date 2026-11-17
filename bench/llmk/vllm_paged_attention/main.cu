// vLLM v0.10.2 PagedAttention decode kernels (csrc/attention/attention_kernels.cuh):
// paged_attention_v1_kernel, and paged_attention_v2_kernel + paged_attention_v2_reduce_kernel
// (PARTITION_SIZE 512).  Llama-3-8B attention: 32 query heads / 8 KV heads (GQA), head 128,
// block_size 16, kv_cache_dtype "auto" (fp16 -> uint16_t storage, bf16 -> __nv_bfloat16), no
// ALiBi, no block sparsity.
//
// The host launchers paged_attention_v1_launcher / paged_attention_v2_launcher live in
// csrc/attention/paged_attention_v{1,2}.cu interleaved with torch::Tensor code, so the driver
// includes the kernels-only header and reproduces their launch logic (cited below).  The
// v1/v2 choice follows vllm/attention/ops/paged_attn.py:134 at v0.10.2:
//   use_v1 = max_seq_len <= 8192 && (max_num_partitions == 1 || num_seqs * num_heads > 512)
// One case additionally runs v1 where v2 is selected, to time both variants on one shape.
#include <functional>
#include <numeric>
#include <string>

#include "common/llmk.cuh"
#include "vllm/csrc/attention/attention_kernels.cuh"

// paged_attention_v{1,2}.cu:22-24 (the launcher files' own copies; the header defines the same)
#ifndef DIVIDE_ROUND_UP
#define DIVIDE_ROUND_UP(a, b) (((a) + (b) - 1) / (b))
#endif

constexpr int kNumHeads = 32, kNumKvHeads = 8, kHeadSize = 128, kBlockSize = 16;
constexpr int kNumThreads = 128;     // launcher default NUM_THREADS (paged_attention_v1.cu:45, v2.cu:45)
constexpr int kPartitionSize = 512;  // launcher default PARTITION_SIZE (v2.cu:45), paged_attn.py:21
constexpr auto kKvAuto = vllm::Fp8KVCacheDataType::kAuto;

// device element types chosen by DISPATCH_BY_KV_CACHE_DTYPE for kv_cache_dtype "auto"
// (quantization/fp8/nvidia/quant_utils.cuh:532-540): Half -> uint16_t, BFloat16 -> __nv_bfloat16
template <class T>
struct Dt;
template <>
struct Dt<uint16_t> {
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
  static const char *name() { return "f16"; }
  static double atol() { return 5e-4; }
  static double rtol() { return 5e-3; }
};
template <>
struct Dt<__nv_bfloat16> {
  static __nv_bfloat16 from(float f) { return __float2bfloat16(f); }
  static float to(__nv_bfloat16 v) { return __bfloat162float(v); }
  static const char *name() { return "bf16"; }
  static double atol() { return 4e-3; }
  static double rtol() { return 3e-2; }
};

template <class T>
static std::vector<T> rand_dev(size_t n, uint64_t seed, float lo, float hi) {
  llmk::Rng r(seed);
  std::vector<T> v(n);
  for (auto &x : v) x = Dt<T>::from(r.uniform(lo, hi));
  return v;
}

enum Variant { kAutoSelect = 0, kForceV1 = 1 };

template <class T>
void run_case(const char *tag, const std::vector<int> &seq_lens, Variant variant, uint64_t seed) {
  const int num_seqs = (int)seq_lens.size();
  const int num_heads = kNumHeads, num_kv_heads = kNumKvHeads, head_size = kHeadSize;
  const int max_seq_len = *std::max_element(seq_lens.begin(), seq_lens.end());
  const int max_num_blocks_per_seq = DIVIDE_ROUND_UP(max_seq_len, kBlockSize);
  const float scale = 1.0f / std::sqrt((float)head_size);

  // paged KV cache, layouts from paged_attention_v1.cu:164-166:
  //   key_cache   [num_blocks, num_kv_heads, head_size/x, block_size, x], x = 16 / sizeof(cache_t)
  //   value_cache [num_blocks, num_kv_heads, head_size, block_size]
  constexpr int x = 16 / sizeof(T);
  int num_blocks = 0;
  for (int l : seq_lens) num_blocks += DIVIDE_ROUND_UP(l, kBlockSize);
  std::vector<int> perm(num_blocks);
  std::iota(perm.begin(), perm.end(), 0);
  llmk::Rng pr(seed * 7 + 3);
  for (int i = num_blocks - 1; i > 0; --i) std::swap(perm[i], perm[pr.next() % (uint32_t)(i + 1)]);
  std::vector<int> block_tables((size_t)num_seqs * max_num_blocks_per_seq, 0);
  for (int s = 0, nxt = 0; s < num_seqs; ++s)
    for (int j = 0; j < DIVIDE_ROUND_UP(seq_lens[s], kBlockSize); ++j)
      block_tables[(size_t)s * max_num_blocks_per_seq + j] = perm[nxt++];

  const int kv_head_stride = head_size * kBlockSize;           // key_cache.stride(1)
  const int kv_block_stride = num_kv_heads * kv_head_stride;   // key_cache.stride(0)
  const int q_stride = num_heads * head_size;                  // query.stride(0)
  const size_t cache_n = (size_t)num_blocks * kv_block_stride;
  auto kc = rand_dev<T>(cache_n, seed * 11 + 1, -1.f, 1.f);
  auto vc = rand_dev<T>(cache_n, seed * 13 + 2, -1.f, 1.f);
  auto q = rand_dev<T>((size_t)num_seqs * q_stride, seed * 17 + 5, -3.f, 3.f);

  T *d_q = llmk::to_device(q), *d_k = llmk::to_device(kc), *d_v = llmk::to_device(vc);
  int *d_bt = llmk::to_device(block_tables), *d_sl = llmk::to_device(seq_lens);
  const std::vector<float> one{1.f};
  float *d_kscale = llmk::to_device(one), *d_vscale = llmk::to_device(one);
  T *d_out = llmk::dev_alloc<T>((size_t)num_seqs * q_stride);
  // python defaults of PagedAttention.forward_decode (paged_attn.py:108-112)
  const int tp_rank = 0, bs_local = 0, bs_vert = 0, bs_block = 64, bs_step = 0;
  const float *alibi_slopes_ptr = nullptr;

  const int max_num_partitions = DIVIDE_ROUND_UP(max_seq_len, kPartitionSize);  // paged_attn.py:125
  const bool use_v1 = variant == kForceV1 ||
                      (max_seq_len <= 8192 && (max_num_partitions == 1 || num_seqs * num_heads > 512));
  const int NUM_WARPS = kNumThreads / WARP_SIZE;

  float *d_exp_sums = nullptr, *d_max_logits = nullptr;
  T *d_tmp_out = nullptr;
  std::function<void()> launch;
  if (use_v1) {
    // paged_attention_v1_launcher (paged_attention_v1.cu:77-89, LAUNCH_PAGED_ATTENTION_V1 :26-40)
    int padded_max_seq_len = DIVIDE_ROUND_UP(max_seq_len, kBlockSize) * kBlockSize;
    int logits_size = padded_max_seq_len * sizeof(float);
    int outputs_size = (NUM_WARPS / 2) * head_size * sizeof(float);
    int shared_mem_size = std::max(logits_size, outputs_size);
    dim3 grid(num_heads, num_seqs, 1);
    dim3 block(kNumThreads);
    // the launcher sets this before every launch; the attribute persists, so it is set once here
    LLMK_CHECK(VLLM_DevFuncAttribute_SET_MaxDynamicSharedMemorySize(
        ((void *)vllm::paged_attention_v1_kernel<T, T, kHeadSize, kBlockSize, kNumThreads, kKvAuto, false>),
        shared_mem_size));
    launch = [=] {
      vllm::paged_attention_v1_kernel<T, T, kHeadSize, kBlockSize, kNumThreads, kKvAuto, false>
          <<<grid, block, shared_mem_size, 0>>>(d_out, d_q, d_k, d_v, num_kv_heads, scale, d_bt, d_sl,
                                                max_num_blocks_per_seq, alibi_slopes_ptr, q_stride,
                                                kv_block_stride, kv_head_stride, d_kscale, d_vscale, tp_rank,
                                                bs_local, bs_vert, bs_block, bs_step);
    };
  } else {
    // paged_attention_v2_launcher (paged_attention_v2.cu:81-95, LAUNCH_PAGED_ATTENTION_V2 :26-41);
    // workspaces sized as in paged_attn.py:163-171
    d_tmp_out = llmk::dev_alloc<T>((size_t)num_seqs * num_heads * max_num_partitions * head_size);
    d_exp_sums = llmk::dev_alloc<float>((size_t)num_seqs * num_heads * max_num_partitions);
    d_max_logits = llmk::dev_alloc<float>((size_t)num_seqs * num_heads * max_num_partitions);
    int logits_size = kPartitionSize * sizeof(float);
    int outputs_size = (NUM_WARPS / 2) * head_size * sizeof(float);
    dim3 grid(num_heads, num_seqs, max_num_partitions);
    int shared_mem_size = std::max(logits_size, outputs_size);
    dim3 reduce_grid(num_heads, num_seqs);
    int reduce_shared_mem_size = 2 * max_num_partitions * sizeof(float);
    dim3 block(kNumThreads);
    float *es = d_exp_sums, *ml = d_max_logits;
    T *tmp = d_tmp_out;
    launch = [=] {
      vllm::paged_attention_v2_kernel<T, T, kHeadSize, kBlockSize, kNumThreads, kKvAuto, false, kPartitionSize>
          <<<grid, block, shared_mem_size, 0>>>(es, ml, tmp, d_q, d_k, d_v, num_kv_heads, scale, d_bt, d_sl,
                                                max_num_blocks_per_seq, alibi_slopes_ptr, q_stride,
                                                kv_block_stride, kv_head_stride, d_kscale, d_vscale, tp_rank,
                                                bs_local, bs_vert, bs_block, bs_step);
      vllm::paged_attention_v2_reduce_kernel<T, kHeadSize, kNumThreads, kPartitionSize>
          <<<reduce_grid, block, reduce_shared_mem_size, 0>>>(d_out, es, ml, tmp, d_sl, max_num_partitions);
    };
  }
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto out = llmk::to_host(d_out, (size_t)num_seqs * q_stride);

  // CPU reference (double accumulation) on all sequences when the problem is small, else on 4
  long total_tokens = 0;
  for (int l : seq_lens) total_tokens += l;
  std::vector<int> check;
  if (total_tokens <= 32768) {
    for (int s = 0; s < num_seqs; ++s) check.push_back(s);
  } else {
    check = {0, 1, num_seqs / 2, num_seqs - 1};
  }
  std::vector<float> got, ref;
  const int qpk = num_heads / num_kv_heads;
  std::vector<float> kf, vf;
  std::vector<double> p;
  for (int s : check) {
    const int len = seq_lens[s];
    for (int kvh = 0; kvh < num_kv_heads; ++kvh) {
      kf.assign((size_t)len * head_size, 0.f);
      vf.assign((size_t)len * head_size, 0.f);
      for (int t = 0; t < len; ++t) {
        const size_t blk = (size_t)block_tables[(size_t)s * max_num_blocks_per_seq + t / kBlockSize];
        const int off = t % kBlockSize;
        const size_t base = blk * kv_block_stride + (size_t)kvh * kv_head_stride;
        for (int d = 0; d < head_size; ++d) {
          kf[(size_t)t * head_size + d] = Dt<T>::to(kc[base + (size_t)(d / x) * kBlockSize * x + off * x + d % x]);
          vf[(size_t)t * head_size + d] = Dt<T>::to(vc[base + (size_t)d * kBlockSize + off]);
        }
      }
      for (int h = kvh * qpk; h < (kvh + 1) * qpk; ++h) {
        const T *qh = &q[(size_t)s * q_stride + (size_t)h * head_size];
        std::vector<double> qd(head_size);
        for (int d = 0; d < head_size; ++d) qd[d] = Dt<T>::to(qh[d]);
        p.assign(len, 0.0);
        double mx = -1e300;
        for (int t = 0; t < len; ++t) {
          double acc = 0;
          for (int d = 0; d < head_size; ++d) acc += qd[d] * kf[(size_t)t * head_size + d];
          p[t] = acc * scale;
          mx = std::max(mx, p[t]);
        }
        double sum = 0;
        for (int t = 0; t < len; ++t) sum += (p[t] = std::exp(p[t] - mx));
        std::vector<double> o(head_size, 0.0);
        for (int t = 0; t < len; ++t)
          for (int d = 0; d < head_size; ++d) o[d] += p[t] * vf[(size_t)t * head_size + d];
        for (int d = 0; d < head_size; ++d) {
          ref.push_back((float)(o[d] / sum));
          got.push_back(Dt<T>::to(out[(size_t)s * q_stride + (size_t)h * head_size + d]));
        }
      }
    }
  }
  auto c = llmk::compare(got, ref, Dt<T>::atol(), Dt<T>::rtol());
  double us = llmk::time_us(launch);
  char label[128];
  std::snprintf(label, sizeof label, "paged_attn_%s_%s_%s", use_v1 ? "v1" : "v2", Dt<T>::name(), tag);
  llmk::report(label, us, c);
  cudaFree(d_q);
  cudaFree(d_k);
  cudaFree(d_v);
  cudaFree(d_bt);
  cudaFree(d_sl);
  cudaFree(d_kscale);
  cudaFree(d_vscale);
  cudaFree(d_out);
  if (d_tmp_out) cudaFree(d_tmp_out);
  if (d_exp_sums) cudaFree(d_exp_sums);
  if (d_max_logits) cudaFree(d_max_logits);
}

int main() {
  auto uniform = [](int b, int l) { return std::vector<int>(b, l); };
  run_case<uint16_t>("b1_l512", uniform(1, 512), kAutoSelect, 1);           // v1 (1 partition)
  run_case<uint16_t>("b16_l512", uniform(16, 512), kAutoSelect, 2);         // v1 (1 partition)
  run_case<uint16_t>("b1_l2048", uniform(1, 2048), kAutoSelect, 3);         // v2
  run_case<uint16_t>("b8_l2048", uniform(8, 2048), kAutoSelect, 4);         // v2 (8*32 <= 512)
  run_case<uint16_t>("b8_l2048", uniform(8, 2048), kForceV1, 4);            // same shape on v1
  run_case<uint16_t>("b16_l4096", uniform(16, 4096), kAutoSelect, 5);       // v2 (16*32 == 512)
  // mixed lengths in one batch: partition edges (512/513), partial blocks, 1-token context
  run_case<uint16_t>("b16_mixed", {4096, 37, 512, 513, 1000, 2048, 1, 3000, 17, 4095, 256, 1536, 700, 2500, 3333, 128},
                     kAutoSelect, 6);                                         // v2
  run_case<__nv_bfloat16>("b8_l2048", uniform(8, 2048), kAutoSelect, 7);    // v2
  return llmk::finish();
}
