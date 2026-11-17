// causal-conv1d (Dao-AILab/causal-conv1d@cd81f04), fp16 activations / fp16
// weight and bias, SiLU on, width 4, Mamba-2.8B-like dim 5120:
//  - causal_conv1d_fwd_kernel           (channel-first x [B, D, L], Mamba-1 path)
//  - causal_conv1d_channellast_fwd_kernel (x stored [B, L, D], Mamba-2 path)
//  - causal_conv1d_update_kernel        (decode step, conv_state [B, D, 4])
// The plain-CUDA launchers of the upstream .cu files (causal_conv1d_fwd_cuda,
// causal_conv1d_channellast_fwd_cuda, causal_conv1d_update_cuda) are kept and
// called as is; only the torch layer (causal_conv1d.cpp) is replaced: its
// set_conv_params_fwd (cpp:74-111) and the extra fields set by causal_conv1d_fwd
// (cpp:201-240) / causal_conv1d_update (cpp:506-542) are reproduced below, with
// strides of the contiguous tensors in elements.
#include "conv1d_compat.cuh"
#include "causal-conv1d/csrc/causal_conv1d_fwd.cu"
#include "causal-conv1d/csrc/causal_conv1d_update.cu"

using Half = c10::Half;
constexpr int kWidth = 4;

static std::vector<Half> rand_half(size_t n, uint64_t seed, float lo = -1.f, float hi = 1.f) {
  llmk::Rng r(seed);
  std::vector<Half> v(n);
  for (auto &x : v) x = Half(r.uniform(lo, hi));
  return v;
}
static std::vector<float> to_f(const std::vector<Half> &v) {
  std::vector<float> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = static_cast<float>(v[i]);
  return o;
}
static double silu(double v) { return v / (1.0 + std::exp(-v)); }

// set_conv_params_fwd (causal_conv1d.cpp:74-111)
static void set_params(ConvParamsBase &p, int batch, int dim, int seqlen, int width, void *x, void *w, void *out,
                       void *bias, bool silu_act, uint32_t xs0, uint32_t xs1, uint32_t xs2, uint32_t os0,
                       uint32_t os1, uint32_t os2) {
  memset(&p, 0, sizeof(p));
  p.batch = batch;
  p.dim = dim;
  p.seqlen = seqlen;
  p.width = width;
  p.silu_activation = silu_act;
  p.x_ptr = x;
  p.weight_ptr = w;
  p.bias_ptr = bias;
  p.out_ptr = out;
  p.x_batch_stride = xs0;
  p.x_c_stride = xs1;
  p.x_l_stride = xs2;
  p.weight_c_stride = width;  // weight [dim, width] contiguous
  p.weight_width_stride = 1;
  p.out_batch_stride = os0;
  p.out_c_stride = os1;
  p.out_l_stride = os2;
}

static const double kAtol = 1e-3, kRtol = 2e-3;

static void run_fwd(int batch, int dim, int seqlen, bool channel_last) {
  const size_t n = (size_t)batch * dim * seqlen;
  auto hx = rand_half(n, 7000 + batch * 13 + seqlen + channel_last);
  auto hw = rand_half((size_t)dim * kWidth, 7001, -0.5f, 0.5f);
  auto hb = rand_half(dim, 7002, -0.5f, 0.5f);
  auto x = to_f(hx), w = to_f(hw), b = to_f(hb);
  // logical x[b][c][l]; memory index
  auto idx = [&](int bb, int c, int l) -> size_t {
    return channel_last ? ((size_t)bb * seqlen + l) * dim + c : ((size_t)bb * dim + c) * seqlen + l;
  };
  std::vector<float> ref(n);
  for (int bb = 0; bb < batch; ++bb)
    for (int c = 0; c < dim; ++c)
      for (int l = 0; l < seqlen; ++l) {
        double acc = b[c];
        for (int k = 0; k < kWidth; ++k) {
          int src = l - (kWidth - 1) + k;
          if (src >= 0) acc += (double)w[c * kWidth + k] * x[idx(bb, c, src)];
        }
        ref[idx(bb, c, l)] = (float)silu(acc);
      }
  Half *dx = llmk::to_device(hx), *dw = llmk::to_device(hw), *db = llmk::to_device(hb);
  Half *dout = llmk::dev_alloc<Half>(n);
  LLMK_CHECK(cudaMemset(dout, 0xFF, n * sizeof(Half)));
  ConvParamsBase params;
  if (!channel_last)  // contiguous [B, D, L]: strides (D*L, L, 1)
    set_params(params, batch, dim, seqlen, kWidth, dx, dw, dout, db, true, dim * seqlen, seqlen, 1, dim * seqlen,
               seqlen, 1);
  else  // [B, L, D] viewed as [B, D, L]: strides (L*D, 1, D); out = torch::empty_like(x) keeps them
    set_params(params, batch, dim, seqlen, kWidth, dx, dw, dout, db, true, dim * seqlen, 1, dim, dim * seqlen, 1,
               dim);
  params.seq_idx_ptr = nullptr;  // cpp:209
  params.initial_states_ptr = nullptr;  // cpp:224
  params.final_states_ptr = nullptr;  // cpp:239
  cudaStream_t stream = 0;
  auto launch = [&] {
    // cpp:251-255
    if (!channel_last)
      causal_conv1d_fwd_cuda<Half, Half>(params, stream);
    else
      causal_conv1d_channellast_fwd_cuda<Half, Half>(params, stream);
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto got = to_f(llmk::to_host(dout, n));
  auto c = llmk::compare(got, ref, kAtol, kRtol);
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "conv1d_fwd_%s_f16_b%d_d%d_l%d_w4_silu", channel_last ? "chlast" : "chfirst",
                batch, dim, seqlen);
  llmk::report(label, us, c);
  cudaFree(dx);
  cudaFree(dw);
  cudaFree(db);
  cudaFree(dout);
}

// one decode token: x [B, D, 1], conv_state [B, D, state_len] (Mamba: state_len = d_conv = 4)
static void run_update(int batch, int dim) {
  const int seqlen = 1, state_len = kWidth;
  auto hx = rand_half((size_t)batch * dim, 8000 + batch);
  auto hs = rand_half((size_t)batch * dim * state_len, 8001 + batch);
  auto hw = rand_half((size_t)dim * kWidth, 8002, -0.5f, 0.5f);
  auto hb = rand_half(dim, 8003, -0.5f, 0.5f);
  auto x = to_f(hx), s = to_f(hs), w = to_f(hw), b = to_f(hb);
  std::vector<float> ref((size_t)batch * dim), ref_state(s.size());
  for (int bb = 0; bb < batch; ++bb)
    for (int c = 0; c < dim; ++c) {
      const float *st = &s[((size_t)bb * dim + c) * state_len];
      float win[kWidth];  // the last width-1 state entries, then the new token
      for (int k = 0; k < kWidth - 1; ++k) win[k] = st[state_len - (kWidth - 1) + k];
      win[kWidth - 1] = x[(size_t)bb * dim + c];
      double acc = b[c];
      for (int k = 0; k < kWidth; ++k) acc += (double)w[c * kWidth + k] * win[k];
      ref[(size_t)bb * dim + c] = (float)silu(acc);
      float *ns = &ref_state[((size_t)bb * dim + c) * state_len];  // state shifted left by one
      for (int k = 0; k < state_len - 1; ++k) ns[k] = st[k + 1];
      ns[state_len - 1] = win[kWidth - 1];
    }
  Half *dx = llmk::to_device(hx), *ds = llmk::to_device(hs), *dw = llmk::to_device(hw), *db = llmk::to_device(hb);
  Half *dout = llmk::dev_alloc<Half>((size_t)batch * dim);
  LLMK_CHECK(cudaMemset(dout, 0xFF, (size_t)batch * dim * sizeof(Half)));
  ConvParamsBase params;
  // x, out [B, D, 1] contiguous: strides (D, 1, 1)
  set_params(params, batch, dim, seqlen, kWidth, dx, dw, dout, db, true, dim, 1, 1, dim, 1, 1);
  params.conv_state_ptr = ds;  // cpp:510-515
  params.conv_state_len = state_len;
  params.conv_state_batch_stride = dim * state_len;
  params.conv_state_c_stride = state_len;
  params.conv_state_l_stride = 1;
  params.conv_state_indices_ptr = nullptr;  // cpp:530
  params.cache_seqlens = nullptr;           // cpp:541
  auto launch = [&] { causal_conv1d_update_cuda<Half, Half>(params, 0); };  // cpp:554
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto c = llmk::compare(to_f(llmk::to_host(dout, (size_t)batch * dim)), ref, kAtol, kRtol);
  auto cs = llmk::compare(to_f(llmk::to_host(ds, s.size())), ref_state, 1e-6, 0);  // exact copies
  if (cs.worst > c.worst) c = cs;
  // the update shifts conv_state in place: timing keeps rolling it (values stay copies of x / state)
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "conv1d_update_f16_b%d_d%d_w4_silu", batch, dim);
  llmk::report(label, us, c);
  cudaFree(dx);
  cudaFree(ds);
  cudaFree(dw);
  cudaFree(db);
  cudaFree(dout);
}

int main() {
  const int dim = 5120;  // Mamba-2.8B d_inner
  for (int b : {1, 8})
    for (int l : {512, 2048}) run_fwd(b, dim, l, false);
  run_fwd(1, dim, 2048, true);
  run_fwd(8, dim, 512, true);
  run_update(1, dim);
  run_update(64, dim);
  return llmk::finish();
}
