// vLLM fused-MoE routing kernels (csrc/moe/):
//  * topk_softmax_kernels.cu: softmax + top-k gating (topkGating, fused warp-per-row path),
//    launched through the upstream pure-CUDA host launcher vllm::moe::topkGatingKernelLauncher
//    (the torch::stable wrappers dispatch_topk_launch / topk_softmax are cut).
//  * moe_align_sum_kernels.cu: moe_align_block_size (small-batch single-block kernel, and the
//    align + count_and_sort two-kernel path); launch logic of the cut host wrapper
//    moe_align_block_size() is reproduced below.
// Shapes: Mixtral (8 experts, top-2), Qwen2-57B-A14B (64, top-8), Qwen3-30B-A3B (128, top-8);
// 16 / 512 / 4096 tokens; block_size 64 for the alignment.
#include <functional>
#include <numeric>

#include "common/llmk.cuh"

// torch_utils.h (dropped binding header: it pulls in the torch stable ABI / AOTI shim) provides
// get_device_prop(), used by topkGatingLauncherHelper (topk_softmax_kernels.cu:631) to decide on
// programmatic dependent launch.  Same contract with the plain CUDA runtime: properties of the
// current device, queried once per device.
inline cudaDeviceProp *get_device_prop() {
  static cudaDeviceProp props[16];
  static bool init[16] = {};
  int dev = 0;
  LLMK_CHECK(cudaGetDevice(&dev));
  if (!init[dev]) {
    LLMK_CHECK(cudaGetDeviceProperties(&props[dev], dev));
    init[dev] = true;
  }
  return &props[dev];
}

#include "vllm/csrc/moe/topk_softmax_kernels.cu"
#include "vllm/csrc/moe/moe_align_sum_kernels.cu"

#ifndef CEILDIV
#define CEILDIV(x, y) (((x) + (y) - 1) / (y))
#endif

static std::vector<float> ints_f(const std::vector<int> &v) { return std::vector<float>(v.begin(), v.end()); }

static void worst_of(llmk::Cmp &a, const llmk::Cmp &b) {
  if (b.nan) a.nan = true;
  if (b.worst > a.worst) {
    a.worst = b.worst;
    a.bad_at = b.bad_at;
  }
  a.max_abs = std::max(a.max_abs, b.max_abs);
}

// ---------------------------------------------------------------- topk_softmax
template <class T>
struct Gate;
template <>
struct Gate<__nv_bfloat16> {
  static __nv_bfloat16 from(float f) { return __float2bfloat16(f); }
  static float to(__nv_bfloat16 v) { return __bfloat162float(v); }
  static const char *name() { return "bf16"; }
};
template <>
struct Gate<float> {
  static float from(float f) { return f; }
  static float to(float v) { return v; }
  static const char *name() { return "f32"; }
};

template <class T>
void run_topk(int num_tokens, int num_experts, int topk, bool renormalize, uint64_t seed) {
  // Router logits without ties: each row is offset + step * (a permutation of 0..E-1), with
  // step in {1/8, 1/16, 1/32} and offset a multiple of 1/4 in [-2, 2]; all values are exact in
  // bf16 (<= 8 significant bits), so the top-k order is unique.
  llmk::Rng r(seed);
  std::vector<T> logits((size_t)num_tokens * num_experts);
  std::vector<float> lf(logits.size());
  std::vector<int> perm(num_experts);
  for (int t = 0; t < num_tokens; ++t) {
    std::iota(perm.begin(), perm.end(), 0);
    for (int i = num_experts - 1; i > 0; --i) std::swap(perm[i], perm[r.next() % (uint32_t)(i + 1)]);
    const float step = 1.f / (float)(8 << (r.next() % 3));
    const float off = -2.f + 0.25f * (float)(r.next() % 17);
    for (int e = 0; e < num_experts; ++e) {
      const size_t i = (size_t)t * num_experts + e;
      logits[i] = Gate<T>::from(off + step * (float)perm[e]);
      lf[i] = Gate<T>::to(logits[i]);
    }
    std::vector<float> row(lf.begin() + (size_t)t * num_experts, lf.begin() + (size_t)(t + 1) * num_experts);
    std::sort(row.begin(), row.end());
    if (std::adjacent_find(row.begin(), row.end()) != row.end()) {
      std::printf("LLMK_ERROR tied router logits in row %d\n", t);
      std::exit(2);
    }
  }

  // reference: softmax (double), top-k descending, optional renormalisation, routed scale 1.0
  std::vector<float> ref_w((size_t)num_tokens * topk);
  std::vector<int> ref_i((size_t)num_tokens * topk), ref_src((size_t)num_tokens * topk);
  std::vector<double> p(num_experts);
  std::vector<int> order(num_experts);
  for (int t = 0; t < num_tokens; ++t) {
    double mx = -1e300, s = 0;
    for (int e = 0; e < num_experts; ++e) mx = std::max(mx, (double)lf[(size_t)t * num_experts + e]);
    for (int e = 0; e < num_experts; ++e) s += (p[e] = std::exp((double)lf[(size_t)t * num_experts + e] - mx));
    for (int e = 0; e < num_experts; ++e) p[e] /= s;
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + topk, order.end(), [&](int a, int b) { return p[a] > p[b]; });
    double sel = 0;
    for (int k = 0; k < topk; ++k) sel += p[order[k]];
    for (int k = 0; k < topk; ++k) {
      const size_t idx = (size_t)t * topk + k;
      ref_w[idx] = (float)(renormalize ? p[order[k]] / sel : p[order[k]]);
      ref_i[idx] = order[k];
      ref_src[idx] = k * num_tokens + t;  // token_expert_indices = k_idx * num_rows + row
    }
  }

  T *d_logits = llmk::to_device(logits);
  float *d_w = llmk::dev_alloc<float>((size_t)num_tokens * topk);
  int *d_idx = llmk::dev_alloc<int>((size_t)num_tokens * topk);
  int *d_src = llmk::dev_alloc<int>((size_t)num_tokens * topk);
  // topk_softmax() (topk_softmax_kernels.cu:881-924): power-of-two experts <= 256 with packed
  // rows need no workspace; dispatch_topk_launch (:851) with int32 topk_ids (vLLM's default
  // indices dtype), no bias, routed_scaling_factor 1.0, no padding mask.
  auto launch = [&] {
    vllm::moe::topkGatingKernelLauncher<int, T, vllm::moe::SCORING_SOFTMAX>(
        d_logits, d_w, d_idx, d_src, /*workspace*/ nullptr, num_tokens, num_experts,
        /*input_row_stride*/ (int64_t)num_experts, topk, renormalize, /*bias*/ nullptr, 1.0,
        /*stream*/ 0, /*is_padding*/ nullptr);
  };
  launch();
  LLMK_CHECK(cudaGetLastError());
  LLMK_CHECK(cudaDeviceSynchronize());
  auto w = llmk::to_host(d_w, ref_w.size());
  auto idx = llmk::to_host(d_idx, ref_i.size());
  auto src = llmk::to_host(d_src, ref_src.size());
  auto c = llmk::compare(w, ref_w, 1e-6, 1e-4);
  worst_of(c, llmk::compare(ints_f(idx), ints_f(ref_i), 0.5, 0));  // indices exact
  worst_of(c, llmk::compare(ints_f(src), ints_f(ref_src), 0.5, 0));
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "topk_softmax_%s_e%dk%d%s_t%d", Gate<T>::name(), num_experts, topk,
                renormalize ? "" : "_norenorm", num_tokens);
  llmk::report(label, us, c);
  cudaFree(d_logits);
  cudaFree(d_w);
  cudaFree(d_idx);
  cudaFree(d_src);
}

// ---------------------------------------------------------------- moe_align_block_size
void run_align(int num_tokens, int num_experts, int topk, int block_size, uint64_t seed) {
  using scalar_t = int32_t;  // topk_ids dtype produced by topk_softmax (int32)
  const int numel = num_tokens * topk;
  // routing: topk distinct experts per token, skewed (expert popularity ~ 1/(1+e/4)) so the
  // per-expert counts and paddings differ
  llmk::Rng r(seed);
  std::vector<double> wgt(num_experts);
  for (int e = 0; e < num_experts; ++e) wgt[e] = 1.0 / (1.0 + e / 4.0);
  std::vector<int> ids(numel);
  for (int t = 0; t < num_tokens; ++t) {
    std::vector<char> used(num_experts, 0);
    for (int k = 0; k < topk; ++k) {
      double tot = 0;
      for (int e = 0; e < num_experts; ++e) tot += used[e] ? 0 : wgt[e];
      double u = (r.next() & 0xFFFFFF) / 16777216.0 * tot;
      int pick = -1;
      for (int e = 0; e < num_experts; ++e) {
        if (used[e]) continue;
        pick = e;
        if ((u -= wgt[e]) < 0) break;
      }
      used[pick] = 1;
      ids[(size_t)t * topk + k] = pick;
    }
  }
  // output sizes: vllm/model_executor/layers/fused_moe/moe_align_block_size.py:137-151
  // (pad_sorted_ids=False, no expert_map)
  int max_num_tokens_padded = numel + num_experts * (block_size - 1);
  if (numel < num_experts) max_num_tokens_padded = std::min(numel * block_size, max_num_tokens_padded);
  const int max_num_m_blocks = CEILDIV(max_num_tokens_padded, block_size);

  // reference of the documented semantics: per-expert counts padded to block_size, expert
  // segments in expert order, padding slots = numel, expert_ids per block, -1 after the end
  std::vector<int> cnt(num_experts, 0), cumsum(num_experts + 1, 0);
  for (int e : ids) ++cnt[e];
  for (int e = 0; e < num_experts; ++e) cumsum[e + 1] = cumsum[e] + CEILDIV(cnt[e], block_size) * block_size;
  const int total = cumsum[num_experts];
  std::vector<int> ref_eid(max_num_m_blocks, -1);
  for (int e = 0; e < num_experts; ++e)
    for (int i = cumsum[e]; i < cumsum[e + 1]; i += block_size) ref_eid[i / block_size] = e;

  // wrapper launch configuration (moe_align_sum_kernels.cu:699-787)
  const int64_t padded_num_experts = ((num_experts + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE;
  const int experts_per_warp = WARP_SIZE;
  int threads = 1024;
  threads = ((threads + WARP_SIZE - 1) / WARP_SIZE) * WARP_SIZE;
  const bool small_batch_expert_mode = (numel < 1024) && (num_experts <= 64);  // :720
  const bool has_expert_map = false;
  int32_t *expert_map = nullptr;   // empty int32 tensor when no expert map is given
  int32_t *scatter_ptr = nullptr;  // scatter_idx not requested

  // Token order inside an expert segment: the small-batch kernel is deterministic (thread
  // tid = i % stride handles flat indices tid, tid + stride, ...; ranks are per-thread prefix
  // counts), the two-kernel path assigns ranks by atomicAdd, so only the set is defined there.
  const int small_stride = std::max(num_experts, WARP_SIZE);
  std::vector<int> ref_sorted(max_num_tokens_padded, numel);
  {
    std::vector<int> order(numel);
    std::iota(order.begin(), order.end(), 0);
    if (small_batch_expert_mode)
      std::stable_sort(order.begin(), order.end(),
                       [&](int a, int b) { return a % small_stride < b % small_stride; });
    std::vector<int> fill(cumsum.begin(), cumsum.end() - 1);
    for (int i : order) ref_sorted[fill[ids[i]]++] = i;
  }

  scalar_t *d_ids = llmk::to_device(ids);
  int32_t *d_sorted = llmk::dev_alloc<int32_t>(max_num_tokens_padded);
  int32_t *d_eid = llmk::dev_alloc<int32_t>(max_num_m_blocks);
  int32_t *d_ntpp = llmk::dev_alloc<int32_t>(1);
  int32_t *d_cumsum = llmk::dev_alloc<int32_t>(num_experts + 1);
  std::function<void()> launch;
  if (small_batch_expert_mode) {
    // :724-745
    const int32_t sthreads = std::max((int32_t)num_experts, (int32_t)WARP_SIZE);
    const int32_t shared_mem_size = ((sthreads + 1) * num_experts + (num_experts + 1)) * sizeof(int32_t);
    constexpr int32_t fill_threads = 256;
    launch = [=] {
      vllm::moe::moe_align_block_size_small_batch_expert_kernel<scalar_t, fill_threads>
          <<<1, fill_threads + sthreads, shared_mem_size, 0>>>(
              d_ids, d_sorted, d_eid, d_ntpp, expert_map, num_experts, block_size, numel,
              max_num_tokens_padded, topk, has_expert_map, scatter_ptr);
    };
  } else {
    // :747-786: align kernel (block 0 counts/aligns, block 1 fills sorted_token_ids), then
    // count_and_sort_expert_tokens_kernel
    const size_t num_warps = CEILDIV(padded_num_experts, experts_per_warp);
    const size_t shared_mem_size = num_warps * experts_per_warp * sizeof(int32_t);
    const int block_threads = std::min(256, (int)threads);
    const int num_blocks = (numel + block_threads - 1) / block_threads;
    const int max_blocks = 65535;
    const int actual_blocks = std::min(num_blocks, max_blocks);
    dim3 gridDims(1, actual_blocks);
    const int32_t pne = (int32_t)padded_num_experts;
    launch = [=] {
      vllm::moe::moe_align_block_size_kernel<scalar_t><<<2, threads, shared_mem_size, 0>>>(
          d_ids, d_sorted, d_eid, d_ntpp, expert_map, num_experts, pne, experts_per_warp, block_size,
          (size_t)numel, d_cumsum, max_num_tokens_padded, topk, has_expert_map);
      vllm::moe::count_and_sort_expert_tokens_kernel<scalar_t><<<gridDims, block_threads, 0, 0>>>(
          d_ids, d_sorted, d_cumsum, expert_map, (size_t)numel, num_experts, max_num_tokens_padded, topk,
          has_expert_map, scatter_ptr);
    };
  }
  launch();
  LLMK_CHECK(cudaGetLastError());
  LLMK_CHECK(cudaDeviceSynchronize());
  auto sorted = llmk::to_host(d_sorted, max_num_tokens_padded);
  auto eid = llmk::to_host(d_eid, max_num_m_blocks);
  auto ntpp = llmk::to_host(d_ntpp, 1);
  if (!small_batch_expert_mode)  // atomic ranks: compare each expert's token set
    for (int e = 0; e < num_experts; ++e) std::sort(sorted.begin() + cumsum[e], sorted.begin() + cumsum[e] + cnt[e]);
  auto c = llmk::compare(ints_f(ntpp), ints_f(std::vector<int>{total}), 0.5, 0);
  // expert_ids: blocks past total are written with -1 by the kernel up to max_num_m_blocks
  worst_of(c, llmk::compare(ints_f(eid), ints_f(ref_eid), 0.5, 0));
  worst_of(c, llmk::compare(ints_f(sorted), ints_f(ref_sorted), 0.5, 0));
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "moe_align_%s_e%dk%d_t%d_bs%d", small_batch_expert_mode ? "small" : "sort",
                num_experts, topk, num_tokens, block_size);
  llmk::report(label, us, c);
  cudaFree(d_ids);
  cudaFree(d_sorted);
  cudaFree(d_eid);
  cudaFree(d_ntpp);
  cudaFree(d_cumsum);
}

int main() {
  using BF16 = __nv_bfloat16;
  // Mixtral-8x7B: 8 experts, top-2, renormalised
  run_topk<BF16>(16, 8, 2, true, 1);
  run_topk<BF16>(512, 8, 2, true, 2);
  run_topk<BF16>(4096, 8, 2, true, 3);
  run_topk<float>(4096, 8, 2, true, 4);  // fp32 router logits
  // Qwen2-57B-A14B: 64 experts, top-8, norm_topk_prob = false
  run_topk<BF16>(512, 64, 8, false, 5);
  // Qwen3-30B-A3B: 128 experts, top-8, renormalised
  run_topk<BF16>(16, 128, 8, true, 6);
  run_topk<BF16>(4096, 128, 8, true, 7);

  // moe_align_block_size, block 64
  run_align(16, 8, 2, 64, 11);     // small-batch kernel (numel 32)
  run_align(16, 64, 8, 64, 12);    // small-batch kernel (numel 128)
  run_align(512, 8, 2, 64, 13);    // align + sort (numel 1024)
  run_align(4096, 8, 2, 64, 14);
  run_align(512, 64, 8, 64, 15);
  run_align(4096, 64, 8, 64, 16);
  return llmk::finish();
}
