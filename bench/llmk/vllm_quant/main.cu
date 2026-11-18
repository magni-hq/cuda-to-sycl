// vLLM W8A8 activation quantization, hidden 4096, fp16/bf16 input:
//  csrc/quantization/w8a8/fp8/common.cu   -> FP8 e4m3: static per-tensor
//     (scaled_fp8_quant_kernel_strided_group_shape), dynamic per-tensor
//     (absmax_reduction_flat + scaled_fp8_quant_kernel_strided_dynamic) and
//     dynamic per-token (dynamic_per_token_scaled_fp8_quant_kernel_strided)
//  csrc/quantization/w8a8/int8/scaled_quant.cu -> INT8 static and dynamic
//     per-token, symmetric (no azp).
// Launch configuration mirrors the stripped host wrappers
// static_scaled_fp8_quant() (common.cu:263-415), dynamic_scaled_fp8_quant()
// (:417-479), dynamic_per_token_scaled_fp8_quant() (:481-520),
// static_scaled_int8_quant() (scaled_quant.cu:265-298) and
// dynamic_scaled_int8_quant() (:300-334).
// Outputs and scales are checked bit-exactly against a CPU emulation of the
// same float arithmetic (IEEE float mul/div, e4m3 round-to-nearest-even with
// SATFINITE, cvt.rni.sat.s8): every step is a correctly rounded IEEE op, so no
// rounding ambiguity remains and no ulp slack is allowed.
#include "common/llmk.cuh"
#include "vllm/csrc/quantization/w8a8/fp8/common.cu"
#include "vllm/csrc/quantization/w8a8/int8/scaled_quant.cu"

using Half = torch::headeronly::Half;
using BF16 = torch::headeronly::BFloat16;
using FP8 = torch::headeronly::Float8_e4m3fn;

template <class T>
std::vector<T> conv(const std::vector<float> &v) {
  std::vector<T> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = T(v[i]);
  return o;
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
  int e = ex - 1;                                   // a in [2^e, 2^(e+1))
  double r = std::nearbyint(std::ldexp(a, 3 - e));  // [8, 16], exact scaling, ties to even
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
// scaled_fp8_conversion (fp8/common.cuh:65-85): x = val * scale | val / scale, clamp to +-448, cvt
static float fp8_q(float x) { return e4m3_decode(e4m3_encode(std::fmax(-448.f, std::fmin(x, 448.f)))); }
// cvt.rni.sat.s8.f32
static float i8_q(float x) { return (float)std::min(127.0, std::max(-128.0, std::nearbyint((double)x))); }

static std::vector<float> decode_all(const std::vector<uint8_t> &v) {
  std::vector<float> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = e4m3_decode(v[i]);
  return o;
}
static std::vector<float> i8_all(const std::vector<int8_t> &v) { return std::vector<float>(v.begin(), v.end()); }
static llmk::Cmp exact(const std::vector<float> &got, const std::vector<float> &ref) {
  return llmk::compare(got, ref, 1e-30, 0);
}
static void worse(llmk::Cmp &a, const llmk::Cmp &b) {
  if (b.worst > a.worst || b.nan) a = b;
}

// LLM-like activations: per-row magnitude in [0.05, 8] and ~1/256 outlier channels x16, rounded to T
template <class T>
std::vector<float> make_input(int tokens, int hidden, uint64_t seed) {
  llmk::Rng r(seed);
  std::vector<float> v((size_t)tokens * hidden);
  for (int t = 0; t < tokens; ++t) {
    float row = r.uniform(0.05f, 8.f);
    for (int i = 0; i < hidden; ++i) {
      float x = r.uniform() * row;
      if ((r.next() & 255) == 0) x *= 16.f;
      v[(size_t)t * hidden + i] = static_cast<float>(T(x));
    }
  }
  return v;
}

static char label[128];

template <class T>
void run_fp8_static(const char *tname, int tokens, int hidden) {
  auto x = make_input<T>(tokens, hidden, 81 + tokens);
  const float scale = 0.0213f;  // calibrated per-tensor scale
  const float inv = 1.0f / scale;  // fp8_reciprocal_scale
  std::vector<float> ref(x.size());
  for (size_t i = 0; i < x.size(); ++i) ref[i] = fp8_q(x[i] * inv);
  T *dx = llmk::to_device(conv<T>(x));
  uint8_t *dout = llmk::dev_alloc<uint8_t>(x.size());
  float *dscale = llmk::to_device(std::vector<float>{scale});
  // 0-D scale -> group (num_tokens, hidden), strides 0/0 -> <S0_ZERO=true, S1_ZERO=true>; grid(num_tokens),
  // block(256); row strides = hidden for contiguous input/output (:284-289, :385-410)
  dim3 grid(tokens), block(256);
  auto launch = [&] {
    vllm::scaled_fp8_quant_kernel_strided_group_shape<T, FP8, true, true><<<grid, block, 0>>>(
        reinterpret_cast<FP8 *>(dout), dx, dscale, hidden, hidden, hidden, tokens, hidden, 0, 0);
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto c = exact(decode_all(llmk::to_host(dout, x.size())), ref);
  double us = llmk::time_us(launch);
  std::snprintf(label, sizeof label, "fp8_static_per_tensor_%s_t%d_h%d", tname, tokens, hidden);
  llmk::report(label, us, c);
  cudaFree(dx);
  cudaFree(dout);
  cudaFree(dscale);
}

template <class T>
void run_fp8_dynamic_tensor(const char *tname, int tokens, int hidden) {
  auto x = make_input<T>(tokens, hidden, 91 + tokens);
  float amax = 0.f;
  for (float v : x) amax = std::fmax(amax, std::fabs(v));
  const float s = amax / 448.f;  // atomicMaxFloat(block_max / 448) == max(|x|) / 448 (monotone rounding)
  const float inv = s == 0.f ? 0.f : 1.0f / s;
  std::vector<float> ref(x.size());
  for (size_t i = 0; i < x.size(); ++i) ref[i] = fp8_q(x[i] * inv);
  T *dx = llmk::to_device(conv<T>(x));
  uint8_t *dout = llmk::dev_alloc<uint8_t>(x.size());
  float *dscale = llmk::dev_alloc<float>(1);
  cudaDeviceProp prop;
  LLMK_CHECK(cudaGetDeviceProperties(&prop, 0));
  // dynamic_scaled_fp8_quant(): memset scale, contiguous aligned input -> flat absmax over numel/16 vectors
  // with min(SMs * 8, ceil(num_vecs / 256)) blocks of 256, then quantize with grid(num_tokens), block(256)
  // (:426-476)
  const int block_size = vllm::kFp8QuantBlockSize;
  const int64_t num_vecs = (int64_t)x.size() / vllm::kFp8QuantVecSize;
  const int64_t max_blocks = (int64_t)prop.multiProcessorCount * 8;
  const int64_t num_blocks = std::max<int64_t>(1, std::min<int64_t>(max_blocks, (num_vecs + block_size - 1) / block_size));
  if (!(hidden % vllm::kFp8QuantVecSize == 0 && vllm::ptr_vec_aligned(dx))) std::printf("unexpected: not flat\n");
  dim3 grid(tokens), block(block_size);
  auto launch = [&] {
    LLMK_CHECK(cudaMemsetAsync(dscale, 0, sizeof(float), 0));
    vllm::absmax_reduction_flat<T, FP8><<<num_blocks, block, 0>>>(dscale, dx, num_vecs);
    vllm::scaled_fp8_quant_kernel_strided_dynamic<T, FP8><<<grid, block, 0>>>(reinterpret_cast<FP8 *>(dout), dx,
                                                                               dscale, hidden, hidden, hidden);
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto c = exact(decode_all(llmk::to_host(dout, x.size())), ref);
  worse(c, exact(llmk::to_host(dscale, 1), {s}));
  double us = llmk::time_us(launch);
  std::snprintf(label, sizeof label, "fp8_dynamic_per_tensor_%s_t%d_h%d", tname, tokens, hidden);
  llmk::report(label, us, c);
  cudaFree(dx);
  cudaFree(dout);
  cudaFree(dscale);
}

template <class T>
void run_fp8_dynamic_token(const char *tname, int tokens, int hidden) {
  auto x = make_input<T>(tokens, hidden, 101 + tokens);
  std::vector<float> ref(x.size()), rs(tokens);
  for (int t = 0; t < tokens; ++t) {
    float amax = 0.f;
    for (int i = 0; i < hidden; ++i) amax = std::fmax(amax, std::fabs(x[(size_t)t * hidden + i]));
    // scale_ub null: max(amax / 448, min_scaling_factor = 1 / (448 * 512)) (:247-251, utils.cuh:50-54)
    float s = std::fmax(amax / 448.f, 1.0f / (448.f * 512.0f));
    rs[t] = s;
    for (int i = 0; i < hidden; ++i) ref[(size_t)t * hidden + i] = fp8_q(x[(size_t)t * hidden + i] / s);
  }
  T *dx = llmk::to_device(conv<T>(x));
  uint8_t *dout = llmk::dev_alloc<uint8_t>(x.size());
  float *dscales = llmk::dev_alloc<float>(tokens);
  // dynamic_per_token_scaled_fp8_quant(): grid(num_tokens), block(min(hidden, 256)) (:493-495)
  dim3 grid(tokens), block(std::min(hidden, 256));
  auto launch = [&] {
    vllm::dynamic_per_token_scaled_fp8_quant_kernel_strided<T, FP8><<<grid, block, 0>>>(
        reinterpret_cast<FP8 *>(dout), dscales, dx, nullptr, hidden, hidden, hidden);
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto c = exact(decode_all(llmk::to_host(dout, x.size())), ref);
  worse(c, exact(llmk::to_host(dscales, tokens), rs));
  double us = llmk::time_us(launch);
  std::snprintf(label, sizeof label, "fp8_dynamic_per_token_%s_t%d_h%d", tname, tokens, hidden);
  llmk::report(label, us, c);
  cudaFree(dx);
  cudaFree(dout);
  cudaFree(dscales);
}

template <class T>
void run_int8_static(const char *tname, int tokens, int hidden) {
  auto x = make_input<T>(tokens, hidden, 111 + tokens);
  const float scale = 0.0751f;
  std::vector<float> ref(x.size());
  for (size_t i = 0; i < x.size(); ++i) ref[i] = i8_q(x[i] / scale);  // src / scale (:115)
  T *dx = llmk::to_device(conv<T>(x));
  int8_t *dout = llmk::dev_alloc<int8_t>(x.size());
  float *dscale = llmk::to_device(std::vector<float>{scale});
  // static_scaled_int8_quant(), azp null: grid(num_tokens), block(min(hidden, 256)) (:276-290)
  dim3 grid(tokens), block(std::min(hidden, 256));
  auto launch = [&] {
    vllm::static_scaled_int8_quant_kernel<T, float><<<grid, block, 0>>>(dx, dout, dscale, hidden);
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto c = exact(i8_all(llmk::to_host(dout, x.size())), ref);
  double us = llmk::time_us(launch);
  std::snprintf(label, sizeof label, "int8_static_%s_t%d_h%d", tname, tokens, hidden);
  llmk::report(label, us, c);
  cudaFree(dx);
  cudaFree(dout);
  cudaFree(dscale);
}

template <class T>
void run_int8_dynamic(const char *tname, int tokens, int hidden) {
  auto x = make_input<T>(tokens, hidden, 121 + tokens);
  std::vector<float> ref(x.size()), rs(tokens);
  for (int t = 0; t < tokens; ++t) {
    float amax = 0.f;
    for (int i = 0; i < hidden; ++i) amax = std::fmax(amax, std::fabs(x[(size_t)t * hidden + i]));
    rs[t] = amax / 127.f;                                 // (:167)
    const float inv = amax == 0.f ? 0.f : 127.f / amax;  // (:171)
    for (int i = 0; i < hidden; ++i) ref[(size_t)t * hidden + i] = i8_q(x[(size_t)t * hidden + i] * inv);
  }
  T *dx = llmk::to_device(conv<T>(x));
  int8_t *dout = llmk::dev_alloc<int8_t>(x.size());
  float *dscales = llmk::dev_alloc<float>(tokens);
  // dynamic_scaled_int8_quant(), azp null: grid(num_tokens), block(min(hidden, 256)) (:311-325)
  dim3 grid(tokens), block(std::min(hidden, 256));
  auto launch = [&] {
    vllm::dynamic_scaled_int8_quant_kernel<T, float><<<grid, block, 0>>>(dx, dout, dscales, hidden);
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto c = exact(i8_all(llmk::to_host(dout, x.size())), ref);
  worse(c, exact(llmk::to_host(dscales, tokens), rs));
  double us = llmk::time_us(launch);
  std::snprintf(label, sizeof label, "int8_dynamic_per_token_%s_t%d_h%d", tname, tokens, hidden);
  llmk::report(label, us, c);
  cudaFree(dx);
  cudaFree(dout);
  cudaFree(dscales);
}

int main() {
  const int h = 4096;  // Llama-3-8B hidden size
  run_fp8_static<Half>("f16", 16, h);
  run_fp8_static<BF16>("bf16", 4096, h);
  run_fp8_dynamic_tensor<BF16>("bf16", 512, h);
  run_fp8_dynamic_token<Half>("f16", 1, h);
  run_fp8_dynamic_token<BF16>("bf16", 16, h);
  run_fp8_dynamic_token<Half>("f16", 512, h);
  run_fp8_dynamic_token<BF16>("bf16", 4096, h);
  run_int8_static<BF16>("bf16", 512, h);
  run_int8_dynamic<Half>("f16", 16, h);
  run_int8_dynamic<BF16>("bf16", 4096, h);
  return llmk::finish();
}
