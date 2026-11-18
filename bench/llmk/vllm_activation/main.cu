// vLLM gated activations (csrc/activation_kernels.cu): act_and_mul_kernel for
// silu_and_mul (SwiGLU), gelu_and_mul (GeGLU, erf) and gelu_tanh_and_mul,
// fp16 and bf16, Llama-3-8B MLP width d = 14336 (input [tokens, 2 * d]).
// Launch configuration mirrors the stripped LAUNCH_ACTIVATION_GATE_KERNEL macro
// (activation_kernels.cu:244-297) used by silu_and_mul() / gelu_and_mul() /
// gelu_tanh_and_mul() (:299-339): ACT_FIRST=true, HAS_CLAMP=false, limit 0,
// alpha 1, beta 0.
#include "common/llmk.cuh"
#include "vllm/csrc/activation_kernels.cu"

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

enum Act { SILU, GELU, GELU_TANH };
static const char *act_name(Act a) { return a == SILU ? "silu" : a == GELU ? "gelu" : "gelu_tanh"; }
static double act_ref(Act a, double x) {
  if (a == SILU) return x / (1.0 + std::exp(-x));
  if (a == GELU) return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0)));
  const double k = std::sqrt(2.0 / M_PI);
  return 0.5 * x * (1.0 + std::tanh(k * (x + 0.044715 * x * x * x)));
}

template <class T, Act A>
struct Kern {
  using P = typename vllm::PackedTypeConverter<T>::Type;
  // act_and_mul_kernel<scalar_t, packed_t, KERNEL<scalar_t>, PACKED_KERNEL<packed_t>, ACT_FIRST=true,
  //                    use_vec=true, HAS_CLAMP=false, use_256b=false> (:278-284)
  static void launch(dim3 grid, dim3 block, T *out, const T *in, int d) {
    if constexpr (A == SILU) {
      vllm::act_and_mul_kernel<T, P, vllm::silu_kernel<T>, vllm::packed_silu_kernel<P>, true, true, false, false>
          <<<grid, block, 0>>>(out, in, d, 0.0f, 1.0f, 0.0f);
    } else if constexpr (A == GELU) {
      vllm::act_and_mul_kernel<T, P, vllm::gelu_kernel<T>, vllm::packed_gelu_kernel<P>, true, true, false, false>
          <<<grid, block, 0>>>(out, in, d, 0.0f, 1.0f, 0.0f);
    } else {
      vllm::act_and_mul_kernel<T, P, vllm::gelu_tanh_kernel<T>, vllm::packed_gelu_tanh_kernel<P>, true, true, false,
                               false><<<grid, block, 0>>>(out, in, d, 0.0f, 1.0f, 0.0f);
    }
  }
};

template <class T, Act A>
void run(const char *tname, int tokens, int d, double tol) {
  // gate half in [-4, 4] (covers the curved part of the activation), up half in [-1, 1]
  std::vector<float> in((size_t)tokens * 2 * d);
  {
    llmk::Rng r(51 + tokens + 7 * A);
    for (int t = 0; t < tokens; ++t)
      for (int j = 0; j < 2 * d; ++j)
        in[(size_t)t * 2 * d + j] = j < d ? r.uniform(-4.f, 4.f) : r.uniform(-1.f, 1.f);
  }
  in = rounded<T>(in);
  // packed path: act(gate) is rounded to the dtype (cast_to_packed of PACKED_ACT_FN), then multiplied
  // by up in float and rounded again (packed_compute, :79-83)
  std::vector<float> ref((size_t)tokens * d);
  for (int t = 0; t < tokens; ++t)
    for (int j = 0; j < d; ++j) {
      double g = in[(size_t)t * 2 * d + j], u = in[(size_t)t * 2 * d + d + j];
      float a = static_cast<float>(T((float)act_ref(A, g)));
      ref[(size_t)t * d + j] = (float)((double)a * u);
    }
  T *din = llmk::to_device(conv<T>(in));
  T *dout = llmk::dev_alloc<T>((size_t)tokens * d);
  // LAUNCH_ACTIVATION_GATE_KERNEL: grid(num_tokens); support_vec = VecTraits<false>::ARCH_MAX_VEC_SIZE
  // (16 bytes) unless CUDA >= 12.9 && cc_major >= 10 && num_tokens > 128 (SM100+ only, not an L4);
  // vec_size = support_vec / element_size; use_vec = d % vec_size == 0; block = min(d / vec_size, 1024)
  cudaDeviceProp prop;
  LLMK_CHECK(cudaGetDeviceProperties(&prop, 0));
  if (prop.major >= 10) std::printf("note: cc %d.x would take the 256-bit path upstream\n", prop.major);
  const int vec_size = vllm::VecTraits<false>::ARCH_MAX_VEC_SIZE / (int)sizeof(T);
  if (d % vec_size != 0) std::printf("unexpected: d %% vec_size != 0\n");
  dim3 grid(tokens), block(std::min(d / vec_size, 1024));
  auto launch = [&] { Kern<T, A>::launch(grid, block, dout, din, d); };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto got = back(llmk::to_host(dout, (size_t)tokens * d));
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "%s_and_mul_%s_t%d_d%d", act_name(A), tname, tokens, d);
  llmk::report(label, us, llmk::compare(got, ref, tol, tol));
  cudaFree(din);
  cudaFree(dout);
}

int main() {
  const int d = 14336;  // Llama-3-8B intermediate size
  // two roundings to the dtype (act, then product), the first emulated in the reference: a float-vs-double
  // tie flip there costs 1 ulp of act (rel 2^-10 f16 / 2^-7 bf16) plus 0.5 ulp final rounding
  const double tf16 = 2e-3, tbf16 = 1.6e-2;
  for (int t : {1, 16, 4096}) run<Half, SILU>("f16", t, d, tf16);
  for (int t : {16, 4096}) run<BF16, SILU>("bf16", t, d, tbf16);
  run<Half, GELU>("f16", 512, d, tf16);
  run<BF16, GELU>("bf16", 16, d, tbf16);
  run<Half, GELU_TANH>("f16", 16, d, tf16);
  run<BF16, GELU_TANH>("bf16", 512, d, tbf16);
  return llmk::finish();
}
