// vLLM RMSNorm kernels (csrc/layernorm_kernels.cu): rms_norm_kernel (2-D
// hidden-state norm and 3-D per-head QK norm) and fused_add_rms_norm_kernel
// (residual add + norm, the packed width-8 path), fp16 and bf16.
// Launch configuration mirrors the stripped host wrappers rms_norm() and
// fused_add_rms_norm() at the pinned commit (non-batch-invariant mode).
#include <numeric>

#include "common/llmk.cuh"
#include "vllm/csrc/layernorm_kernels.cu"

using Half = torch::headeronly::Half;
using BF16 = torch::headeronly::BFloat16;

template <class T>
std::vector<T> conv(const std::vector<float> &v);
template <>
std::vector<Half> conv<Half>(const std::vector<float> &v) {
  std::vector<Half> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = Half(v[i]);
  return o;
}
template <>
std::vector<BF16> conv<BF16>(const std::vector<float> &v) {
  std::vector<BF16> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = BF16(v[i]);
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

// out[r] = x[r] / sqrt(mean(x[r]^2) + eps) * w
static void ref_rms(const std::vector<float> &x, const std::vector<float> &w, std::vector<float> &out, int rows,
                    int hidden, float eps) {
  out.resize(x.size());
  for (int r = 0; r < rows; ++r) {
    double s = 0;
    for (int i = 0; i < hidden; ++i) s += (double)x[r * hidden + i] * x[r * hidden + i];
    float inv = 1.f / std::sqrt((float)(s / hidden) + eps);
    for (int i = 0; i < hidden; ++i) out[r * hidden + i] = x[r * hidden + i] * inv * w[i];
  }
}

template <class T>
void run_rms(const char *tname, int num_tokens, int hidden) {
  const float eps = 1e-6f;
  auto x = rounded<T>(llmk::rand_vec((size_t)num_tokens * hidden, 11 + num_tokens));
  auto w = rounded<T>(llmk::rand_vec(hidden, 12, 0.5f, 1.5f));
  std::vector<float> ref;
  ref_rms(x, w, ref, num_tokens, hidden, eps);
  T *dx = llmk::to_device(conv<T>(x)), *dw = llmk::to_device(conv<T>(w));
  T *dout = llmk::dev_alloc<T>(x.size());
  // rms_norm(): 2-D input, vec = gcd(16 / sizeof(T), hidden)
  const int max_block = num_tokens < 256 ? 1024 : 256;
  const int vec = std::gcd(16 / (int)sizeof(T), hidden);
  const int block = std::min(hidden / vec, max_block);
  auto launch = [&] {
    vllm::rms_norm_kernel<T, 8, 2, true><<<num_tokens, block>>>(dout, dx, hidden, 0, 0, 0, 0, dw, 0, eps,
                                                                 num_tokens, hidden);
  };
  if (vec != 8) std::printf("unexpected vec size %d\n", vec);
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto got = back(llmk::to_host(dout, x.size()));
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "rms_norm_%s_t%d_h%d", tname, num_tokens, hidden);
  llmk::report(label, us, llmk::compare(got, ref, 2e-2, 2e-2));
  cudaFree(dx);
  cudaFree(dw);
  cudaFree(dout);
}

// per-head QK norm: input [tokens, heads, head_dim] viewed as 3-D
template <class T>
void run_qk(const char *tname, int num_tokens, int heads, int head_dim) {
  const float eps = 1e-6f;
  const int rows = num_tokens * heads;
  auto x = rounded<T>(llmk::rand_vec((size_t)rows * head_dim, 21 + num_tokens));
  auto w = rounded<T>(llmk::rand_vec(head_dim, 22, 0.5f, 1.5f));
  std::vector<float> ref;
  ref_rms(x, w, ref, rows, head_dim, eps);
  T *dx = llmk::to_device(conv<T>(x)), *dw = llmk::to_device(conv<T>(w));
  T *dout = llmk::dev_alloc<T>(x.size());
  const int max_block = rows < 256 ? 1024 : 256;
  const int vec = std::gcd(16 / (int)sizeof(T), head_dim);
  const int block = std::min(head_dim / vec, max_block);
  auto launch = [&] {
    // strides of a contiguous [tokens, heads, head_dim] tensor: d2 = head_dim, d3 = heads * head_dim
    vllm::rms_norm_kernel<T, 8, 3, true><<<rows, block>>>(dout, dx, head_dim, (int64_t)heads * head_dim, 0,
                                                           heads, 0, dw, 0, eps, rows, head_dim);
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto got = back(llmk::to_host(dout, x.size()));
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "qk_norm_%s_t%d_h%dx%d", tname, num_tokens, heads, head_dim);
  llmk::report(label, us, llmk::compare(got, ref, 2e-2, 2e-2));
  cudaFree(dx);
  cudaFree(dw);
  cudaFree(dout);
}

template <class T>
void run_fused_add(const char *tname, int num_tokens, int hidden) {
  const float eps = 1e-6f;
  const size_t n = (size_t)num_tokens * hidden;
  auto x = rounded<T>(llmk::rand_vec(n, 31 + num_tokens));
  auto res = rounded<T>(llmk::rand_vec(n, 32 + num_tokens));
  auto w = rounded<T>(llmk::rand_vec(hidden, 33, 0.5f, 1.5f));
  // reference: residual' = round(x + residual); out = rms(residual') * w
  std::vector<float> sum(n), ref;
  for (size_t i = 0; i < n; ++i) sum[i] = static_cast<float>(T(x[i] + res[i]));
  ref_rms(sum, w, ref, num_tokens, hidden, eps);
  T *dx = llmk::to_device(conv<T>(x)), *dr = llmk::to_device(conv<T>(res)), *dw = llmk::to_device(conv<T>(w));
  T *dx0 = llmk::to_device(conv<T>(x)), *dr0 = llmk::to_device(conv<T>(res));
  const int max_block = num_tokens < 256 ? 1024 : 256;
  dim3 block(std::min(hidden, max_block));
  auto launch = [&] {
    vllm::fused_add_rms_norm_kernel<T, 8, true><<<num_tokens, block>>>(dx, hidden, dr, dw, eps, num_tokens,
                                                                        hidden, hidden);
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto got = back(llmk::to_host(dx, n));
  auto got_res = back(llmk::to_host(dr, n));
  auto c = llmk::compare(got, ref, 2e-2, 2e-2);
  auto c2 = llmk::compare(got_res, sum, 1e-3, 1e-3);
  if (c2.worst > c.worst) c = c2;
  // in-place op: time on fresh copies so the values stay bounded
  auto launch_t = [&] {
    vllm::fused_add_rms_norm_kernel<T, 8, true><<<num_tokens, block>>>(dx0, hidden, dr0, dw, eps, num_tokens,
                                                                        hidden, hidden);
  };
  double us = llmk::time_us(launch_t);
  char label[96];
  std::snprintf(label, sizeof label, "fused_add_rms_norm_%s_t%d_h%d", tname, num_tokens, hidden);
  llmk::report(label, us, c);
  cudaFree(dx);
  cudaFree(dr);
  cudaFree(dw);
  cudaFree(dx0);
  cudaFree(dr0);
}

int main() {
  // Llama-3-8B hidden 4096 (decode batch 1/16, prefill 512/4096 tokens)
  for (int t : {1, 16, 512, 4096}) run_rms<Half>("f16", t, 4096);
  for (int t : {1, 512}) run_rms<BF16>("bf16", t, 4096);
  for (int t : {1, 16, 512, 4096}) run_fused_add<Half>("f16", t, 4096);
  for (int t : {16, 4096}) run_fused_add<BF16>("bf16", t, 4096);
  // Qwen3-8B style QK norm: 32 heads x 128
  for (int t : {16, 2048}) run_qk<BF16>("bf16", t, 32, 128);
  return llmk::finish();
}
