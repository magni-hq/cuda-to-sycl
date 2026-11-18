// FlashInfer element-wise / row kernels, called through FlashInfer's own host
// launchers, unchanged from the pinned headers:
//   norm::RMSNorm<T>            (include/flashinfer/norm.cuh:146, RMSNormKernel)
//   norm::FusedAddRMSNorm<T>    (include/flashinfer/norm.cuh:523, FusedAddRMSNormKernel)
//   BatchQKApplyRotaryPosIds<T, int32_t>
//                               (include/flashinfer/pos_enc.cuh:1793, BatchQKApplyRotaryPosIds*Kernel)
//   sampling::TopPSamplingFromProb<float, int32_t>
//                               (include/flashinfer/sampling.cuh:1987, TopPSamplingFromProbKernel,
//                                cub BlockReduce/BlockScan/BlockAdjacentDifference, curand Philox)
// with the arguments the csrc/ wrappers pass (norm.cu rmsnorm / fused_add_rmsnorm,
// rope.cu apply_rope_pos_ids, sampling.cu top_p_sampling_from_probs; the csrc/ tree is
// not part of the pinned clone).  Llama-3-8B shapes: hidden 4096, 32 q / 8 kv heads x
// 128, rope_theta 5e5, vocab 128256.
//
// Top-p sampling check: the kernel draws u from curand Philox4x32-10
// (curand_init(seed, subsequence = row, offset)).  The driver re-implements that
// generator on the host (checked against the Random123 known-answer vectors) and
// replays the kernel's rejection loop in double precision on the same uniforms, so the
// sampled token must match exactly.  Where a uniform falls within 2e-5 of a CDF
// boundary (or an acceptance mass within 2e-5 of top_p) the float block sums of the
// kernel may legitimately round to the other side; for those rows only the nucleus
// property is required (valid flag set, p[token] > 0, mass of tokens with larger
// probability < top_p).  Repeated launches must return identical tokens.
#include <numeric>

#include "common/llmk.cuh"
#include "flashinfer/norm.cuh"
#include "flashinfer/pos_enc.cuh"
#include "flashinfer/sampling.cuh"

using namespace flashinfer;

namespace {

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

constexpr uint32_t kHidden = 4096, kQoHeads = 32, kKvHeads = 8, kHeadDim = 128;
constexpr float kEps = 1e-5f;

// ---------------------------------------------------------------------------
// RMSNorm: out = x / sqrt(mean(x^2) + eps) * w
void ref_rms(const std::vector<float> &x, const std::vector<float> &w, int rows, int d, std::vector<float> &out) {
  out.resize((size_t)rows * d);
  for (int r = 0; r < rows; ++r) {
    double s = 0;
    for (int i = 0; i < d; ++i) s += (double)x[(size_t)r * d + i] * x[(size_t)r * d + i];
    const double inv = 1.0 / std::sqrt(s / d + (double)kEps);
    for (int i = 0; i < d; ++i) out[(size_t)r * d + i] = (float)(x[(size_t)r * d + i] * inv * w[i]);
  }
}

template <class T>
void run_rmsnorm(const char *tn, uint32_t tokens, double atol, double rtol) {
  const size_t n = (size_t)tokens * kHidden;
  auto x = rnd<T>(llmk::rand_vec(n, 11 + tokens, -2.f, 2.f));
  auto w = rnd<T>(llmk::rand_vec(kHidden, 12, 0.5f, 1.5f));
  std::vector<float> ref;
  ref_rms(x, w, tokens, kHidden, ref);
  T *dx = llmk::to_device(to_t<T>(x)), *dw = llmk::to_device(to_t<T>(w));
  T *dout = llmk::dev_alloc<T>(n);
  auto launch = [&] {
    cudaError_t st = norm::RMSNorm<T>(dx, dw, dout, tokens, kHidden, /*stride_input=*/kHidden,
                                      /*stride_output=*/kHidden, kEps, /*enable_pdl=*/false, cudaStream_t(0));
    LLMK_CHECK(st);
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto got = to_f(llmk::to_host(dout, n));
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "rmsnorm_%s_t%u_h%u", tn, tokens, kHidden);
  llmk::report(label, us, llmk::compare(got, ref, atol, rtol));
  cudaFree(dx);
  cudaFree(dw);
  cudaFree(dout);
}

// FusedAddRMSNorm (in place): residual' = T(x + residual); x' = (x + residual) [fp32,
// unrounded] / rms * w
template <class T>
void run_fused_add(const char *tn, uint32_t tokens, double atol, double rtol) {
  const size_t n = (size_t)tokens * kHidden;
  auto x = rnd<T>(llmk::rand_vec(n, 31 + tokens, -2.f, 2.f));
  auto res = rnd<T>(llmk::rand_vec(n, 32 + tokens, -2.f, 2.f));
  auto w = rnd<T>(llmk::rand_vec(kHidden, 33, 0.5f, 1.5f));
  std::vector<float> sum(n), sum_rounded(n), ref;
  for (size_t i = 0; i < n; ++i) {
    sum[i] = x[i] + res[i];  // exact in fp32 for fp16/bf16 inputs
    sum_rounded[i] = t2f(f2t<T>(sum[i]));
  }
  ref_rms(sum, w, tokens, kHidden, ref);
  T *dx = llmk::to_device(to_t<T>(x)), *dr = llmk::to_device(to_t<T>(res)), *dw = llmk::to_device(to_t<T>(w));
  T *dx0 = llmk::to_device(to_t<T>(x)), *dr0 = llmk::to_device(to_t<T>(res));
  cudaError_t st = norm::FusedAddRMSNorm<T>(dx, dr, dw, tokens, kHidden, /*stride_input=*/kHidden,
                                            /*stride_residual=*/kHidden, kEps, /*enable_pdl=*/false,
                                            cudaStream_t(0));
  LLMK_CHECK(st);
  LLMK_CHECK(cudaDeviceSynchronize());
  auto got = to_f(llmk::to_host(dx, n));
  auto got_res = to_f(llmk::to_host(dr, n));
  auto c = llmk::compare(got, ref, atol, rtol);
  auto c2 = llmk::compare(got_res, sum_rounded, 1e-6, 1e-6);  // a single rounding of an exact sum
  if (c2.worst > c.worst) c = c2;
  // in-place op: time on separate copies so the checked buffers stay intact
  auto launch = [&] {
    cudaError_t e = norm::FusedAddRMSNorm<T>(dx0, dr0, dw, tokens, kHidden, kHidden, kHidden, kEps, false,
                                             cudaStream_t(0));
    LLMK_CHECK(e);
  };
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "fused_add_rmsnorm_%s_t%u_h%u", tn, tokens, kHidden);
  llmk::report(label, us, c);
  cudaFree(dx);
  cudaFree(dr);
  cudaFree(dw);
  cudaFree(dx0);
  cudaFree(dr0);
}

// ---------------------------------------------------------------------------
// RoPE (Llama, non-interleaved, rotary_dim = head_dim) on q [nnz, 32, 128] and
// k [nnz, 8, 128], out of place.  The reference follows the kernel's fp32 frequency /
// angle computation (freq = (1/theta)^(2 (i mod 64) / 128), angle = float(pos) * freq)
// and evaluates cos / sin and the rotation in double.
void ref_rope(const std::vector<float> &x, const std::vector<int32_t> &pos, int heads, float theta,
              std::vector<float> &out) {
  const int nnz = (int)pos.size(), half_d = kHeadDim / 2;
  const float rcp_theta = 1.0f / theta;
  std::vector<float> freq(kHeadDim);
  for (uint32_t i = 0; i < kHeadDim; ++i)
    freq[i] = std::pow(rcp_theta, float(2 * (i % half_d)) / float(kHeadDim));
  out.resize(x.size());
  for (int t = 0; t < nnz; ++t)
    for (int h = 0; h < heads; ++h) {
      const float *xi = &x[((size_t)t * heads + h) * kHeadDim];
      float *o = &out[((size_t)t * heads + h) * kHeadDim];
      for (uint32_t i = 0; i < kHeadDim; ++i) {
        const float ang = float(pos[t]) * freq[i];
        const double rot = (int)i < half_d ? -(double)xi[i + half_d] : (double)xi[i - half_d];
        o[i] = (float)(xi[i] * std::cos((double)ang) + rot * std::sin((double)ang));
      }
    }
}

template <class T>
void run_rope(const char *tn, uint32_t nnz, int32_t pos0, double atol, double rtol) {
  const float theta = 5e5f;  // Llama-3 rope_theta
  const size_t qn = (size_t)nnz * kQoHeads * kHeadDim, kn = (size_t)nnz * kKvHeads * kHeadDim;
  auto q = rnd<T>(llmk::rand_vec(qn, 41 + nnz));
  auto k = rnd<T>(llmk::rand_vec(kn, 42 + nnz));
  std::vector<int32_t> pos(nnz);
  for (uint32_t i = 0; i < nnz; ++i) pos[i] = pos0 + (int32_t)i;
  std::vector<float> ref_q, ref_k;
  ref_rope(q, pos, kQoHeads, theta, ref_q);
  ref_rope(k, pos, kKvHeads, theta, ref_k);
  T *dq = llmk::to_device(to_t<T>(q)), *dk = llmk::to_device(to_t<T>(k));
  T *dqr = llmk::dev_alloc<T>(qn), *dkr = llmk::dev_alloc<T>(kn);
  int32_t *dpos = llmk::to_device(pos);
  auto launch = [&] {
    cudaError_t st = BatchQKApplyRotaryPosIds<T, int32_t>(
        dq, dk, dqr, dkr, dpos, nnz, kQoHeads, kKvHeads, /*rotary_dim=*/kHeadDim, kHeadDim,
        /*q_stride_n=*/kQoHeads * kHeadDim, /*q_stride_h=*/kHeadDim, /*k_stride_n=*/kKvHeads * kHeadDim,
        /*k_stride_h=*/kHeadDim, /*q_rope_stride_n=*/kQoHeads * kHeadDim, /*q_rope_stride_h=*/kHeadDim,
        /*k_rope_stride_n=*/kKvHeads * kHeadDim, /*k_rope_stride_h=*/kHeadDim, /*interleave=*/false,
        /*rope_scale=*/1.f, theta, cudaStream_t(0));
    LLMK_CHECK(st);
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto c = llmk::compare(to_f(llmk::to_host(dqr, qn)), ref_q, atol, rtol);
  auto c2 = llmk::compare(to_f(llmk::to_host(dkr, kn)), ref_k, atol, rtol);
  if (c2.worst > c.worst) c = c2;
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "rope_pos_ids_%s_t%u_pos%d", tn, nnz, pos0);
  llmk::report(label, us, c);
  cudaFree(dq);
  cudaFree(dk);
  cudaFree(dqr);
  cudaFree(dkr);
  cudaFree(dpos);
}

// ---------------------------------------------------------------------------
// curand Philox4x32-10 (curand_philox4x32_x.h semantics) on the host
void philox10(const uint32_t c_in[4], const uint32_t k_in[2], uint32_t out[4]) {
  uint32_t c0 = c_in[0], c1 = c_in[1], c2 = c_in[2], c3 = c_in[3], k0 = k_in[0], k1 = k_in[1];
  for (int r = 0; r < 10; ++r) {
    if (r) {
      k0 += 0x9E3779B9u;
      k1 += 0xBB67AE85u;
    }
    const uint64_t p0 = (uint64_t)0xD2511F53u * c0, p1 = (uint64_t)0xCD9E8D57u * c2;
    const uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0, n1 = (uint32_t)p1, n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1,
                   n3 = (uint32_t)p0;
    c0 = n0;
    c1 = n1;
    c2 = n2;
    c3 = n3;
  }
  out[0] = c0;
  out[1] = c1;
  out[2] = c2;
  out[3] = c3;
}

struct HostPhilox {
  uint32_t ctr[4] = {0, 0, 0, 0}, key[2], out[4];
  uint32_t st = 0;
  // curand_init(seed, subsequence, offset)
  HostPhilox(uint64_t seed, uint64_t subsequence, uint64_t offset) {
    key[0] = (uint32_t)seed;
    key[1] = (uint32_t)(seed >> 32);
    incr_hi(subsequence);  // skipahead_sequence
    philox10(ctr, key, out);
    st += offset & 3;  // skipahead
    uint64_t n = offset / 4;
    if (st > 3) {
      n += 1;
      st -= 4;
    }
    incr(n);
    philox10(ctr, key, out);
  }
  void incr_hi(uint64_t n) {
    uint32_t nlo = (uint32_t)n, nhi = (uint32_t)(n >> 32);
    ctr[2] += nlo;
    if (ctr[2] < nlo) nhi++;
    ctr[3] += nhi;
  }
  void incr(uint64_t n) {
    uint32_t nlo = (uint32_t)n, nhi = (uint32_t)(n >> 32);
    ctr[0] += nlo;
    if (ctr[0] < nlo) nhi++;
    ctr[1] += nhi;
    if (nhi <= ctr[1]) return;
    if (++ctr[2]) return;
    ++ctr[3];
  }
  void incr1() {
    if (++ctr[0]) return;
    if (++ctr[1]) return;
    if (++ctr[2]) return;
    ++ctr[3];
  }
  uint32_t next() {
    const uint32_t r = out[st++];
    if (st == 4) {
      incr1();
      philox10(ctr, key, out);
      st = 0;
    }
    return r;
  }
  // curand_uniform: x * 2^-32 + 2^-33, in (0, 1]
  float uniform() { return (float)next() * 2.3283064e-10f + (2.3283064e-10f / 2.0f); }
};

bool philox_kat() {
  const uint32_t c0[4] = {0, 0, 0, 0}, k0[2] = {0, 0}, e0[4] = {0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u};
  const uint32_t c1[4] = {0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u}, k1[2] = {0xa4093822u, 0x299f31d0u},
                 e1[4] = {0xd16cfe09u, 0x94fdccebu, 0x5001e420u, 0x24126ea1u};
  uint32_t o[4];
  philox10(c0, k0, o);
  bool ok = std::equal(o, o + 4, e0);
  philox10(c1, k1, o);
  return ok && std::equal(o, o + 4, e1);
}

struct Emu {
  int token;
  double margin;  // distance of the closest float-sensitive decision
};

// TopPSamplingFromProbKernel's rejection loop (sampling.cuh:1000-1123) on the host
Emu emulate_top_p(const float *p, uint32_t d, float top_p, HostPhilox rng) {
  float low = 0.f, high = 1.f, q = 1.f;
  int sampled = -1;
  double margin = 1e9;
  do {
    const float u = rng.uniform() * q;
    double c = 0, c_prev = 0;
    int sel = -1, last = -1;
    for (uint32_t i = 0; i < d; ++i) {
      if (!(p[i] > low)) continue;
      c_prev = c;
      c += p[i];
      last = (int)i;
      if (c > u) {
        sel = (int)i;
        margin = std::min(margin, std::min(c - u, u - c_prev));
        break;
      }
    }
    if (sel < 0) {
      if (last < 0) return {-1, margin};
      sel = last;
      margin = std::min(margin, std::fabs(c - u));
    }
    sampled = sel;
    const float pivot0 = p[sel], pivot1 = (pivot0 + high) * 0.5f;
    double a0 = 0, a1 = 0;
    for (uint32_t i = 0; i < d; ++i) {
      if (p[i] > pivot0) a0 += p[i];
      if (p[i] > pivot1) a1 += p[i];
    }
    margin = std::min(margin, std::fabs(a0 - top_p));
    if (a0 < top_p) break;
    margin = std::min(margin, std::fabs(a1 - top_p));
    if (a1 < top_p) {
      low = pivot0;
      high = pivot1;
      q = (float)a0;
    } else {
      low = pivot1;
      q = (float)a1;
    }
  } while (low < high);
  return {sampled, margin};
}

// LLM-like next-token distribution: 48 head tokens (geometric decay, random positions)
// carry 97% of the mass, the rest of the vocabulary shares 3%.
std::vector<float> make_probs(uint32_t batch, uint32_t d) {
  std::vector<float> probs((size_t)batch * d);
  std::vector<double> w(d);
  for (uint32_t r = 0; r < batch; ++r) {
    llmk::Rng g(9000 + r);
    double tail = 0, head = 0;
    for (uint32_t i = 0; i < d; ++i) tail += (w[i] = g.uniform(0.f, 1.f));
    std::vector<char> is_head(d, 0);
    std::vector<uint32_t> head_idx;
    while (head_idx.size() < 48) {
      const uint32_t i = g.next() % d;
      if (is_head[i]) continue;
      is_head[i] = 1;
      tail -= w[i];
      w[i] = std::exp(-0.15 * head_idx.size()) * g.uniform(0.6f, 1.4f);
      head += w[i];
      head_idx.push_back(i);
    }
    for (uint32_t i = 0; i < d; ++i)
      probs[(size_t)r * d + i] = (float)(is_head[i] ? 0.97 * w[i] / head : 0.03 * w[i] / tail);
  }
  return probs;
}

void run_top_p(uint32_t batch, float top_p) {
  const uint32_t d = 128256;  // Llama-3 vocabulary
  const uint64_t seed = 1234 + batch, offset = 0;
  auto probs = make_probs(batch, d);
  float *dprobs = llmk::to_device(probs);
  int32_t *dout = llmk::dev_alloc<int32_t>(batch);
  bool *dvalid = llmk::dev_alloc<bool>(batch);
  auto launch = [&] {
    cudaError_t st = sampling::TopPSamplingFromProb<float, int32_t>(
        dprobs, dout, dvalid, /*indices=*/nullptr, /*top_p_arr=*/nullptr, batch, top_p, d,
        /*deterministic=*/true, /*seed_arr=*/nullptr, seed, /*offset_arr=*/nullptr, offset, cudaStream_t(0));
    LLMK_CHECK(st);
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto tok = llmk::to_host(dout, batch);
  std::vector<uint8_t> valid(batch);  // bool outputs (std::vector<bool> has no data())
  LLMK_CHECK(cudaMemcpy(valid.data(), dvalid, batch * sizeof(bool), cudaMemcpyDeviceToHost));
  double us = llmk::time_us(launch);
  auto tok2 = llmk::to_host(dout, batch);

  llmk::Cmp c;
  c.n = batch;
  int mismatches = 0, ambiguous = 0;
  for (uint32_t r = 0; r < batch; ++r) {
    const float *p = &probs[(size_t)r * d];
    const Emu e = emulate_top_p(p, d, top_p, HostPhilox(seed, r, offset));
    const bool amb = e.margin < 2e-5;
    ambiguous += amb;
    bool ok = valid[r] && tok[r] >= 0 && tok[r] < (int)d && tok[r] == tok2[r];
    if (ok) {
      double above = 0;
      for (uint32_t i = 0; i < d; ++i)
        if (p[i] > p[tok[r]]) above += p[i];
      ok = p[tok[r]] > 0.f && above < top_p;
    }
    if (ok && !amb) ok = tok[r] == e.token;
    if (!ok) {
      ++mismatches;
      c.worst = 1e30;
      c.bad_at = r;
      std::printf("  row %u: kernel token %d (valid %d), host replay %d (margin %.3g)\n", r, tok[r], (int)valid[r],
                  e.token, e.margin);
    }
  }
  c.max_abs = mismatches;
  if (ambiguous) std::printf("# top_p b=%u: %d row(s) within 2e-5 of a float decision, nucleus check only\n", batch,
                             ambiguous);
  char label[96];
  std::snprintf(label, sizeof label, "top_p_sampling_f32_b%u_v%u_p%.2f", batch, d, top_p);
  llmk::report(label, us, c);
  cudaFree(dprobs);
  cudaFree(dout);
  cudaFree(dvalid);
}

}  // namespace

int main() {
  std::printf("# host philox KAT ok=%d\n", (int)philox_kat());
  // fp32 math, one rounding of outputs up to ~3 in magnitude (fp16: 2^-11 relative,
  // bf16: 2^-8 relative)
  for (uint32_t t : {1u, 16u, 4096u}) run_rmsnorm<half>("f16", t, 1e-3, 4e-3);
  run_rmsnorm<__nv_bfloat16>("bf16", 4096, 4e-3, 8e-3);
  for (uint32_t t : {16u, 4096u}) run_fused_add<half>("f16", t, 1e-3, 4e-3);
  run_fused_add<__nv_bfloat16>("bf16", 4096, 4e-3, 8e-3);
  // RoPE: __sincosf / __powf in the kernel (angles up to ~4k rad), outputs |x| <= 1.42
  run_rope<half>("f16", 16, 4000, 4e-3, 4e-3);
  run_rope<half>("f16", 4096, 0, 4e-3, 4e-3);
  run_rope<__nv_bfloat16>("bf16", 4096, 0, 6e-3, 8e-3);
  run_top_p(1, 0.9f);
  run_top_p(16, 0.9f);
  run_top_p(16, 0.5f);
  return llmk::finish();
}
