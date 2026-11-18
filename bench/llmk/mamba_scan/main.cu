// Mamba selective scan forward (state-spaces/mamba@e9594ce,
// csrc/selective_scan/selective_scan_fwd_kernel.cuh) as Mamba-1 calls it
// (mamba_inner_fn / selective_scan_fn): u, delta, z fp16 [B, D, L]; A fp32 [D, N]
// (real, A = -exp(A_log)); variable B, C fp16 [B, 1, N, L]; D and delta_bias fp32
// [D]; delta_softplus = true.  Mamba-2.8B-like d_inner 5120, d_state 16.
// The plain-CUDA launcher selective_scan_fwd_cuda<at::Half, float> (kernel.cuh:
// 351-376 -> selective_scan_fwd_launch, 300-349) is kept and called as is; the
// torch layer (selective_scan.cpp: selective_scan_fwd 226-336 and
// set_ssm_params_fwd 58-141) is reproduced below.
#include <thread>

#include "mamba_compat.cuh"
#include "mamba/csrc/selective_scan/selective_scan_fwd_kernel.cuh"

using Half = at::Half;
constexpr int kDState = 16;

static std::vector<Half> rand_half(size_t n, uint64_t seed, float lo, float hi) {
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

template <class F>
static void parallel_for(int n, F f) {
  int nt = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
  std::vector<std::thread> th;
  for (int t = 0; t < nt; ++t)
    th.emplace_back([=] {
      for (int i = t; i < n; i += nt) f(i);
    });
  for (auto &x : th) x.join();
}

static void run(int batch, int dim, int seqlen) {
  const int N = kDState, n_groups = 1;
  const size_t nBDL = (size_t)batch * dim * seqlen, nBNL = (size_t)batch * n_groups * N * seqlen;
  const uint64_t s = 31 * batch + seqlen;
  auto hu = rand_half(nBDL, s + 1, -1.f, 1.f);
  auto hdelta = rand_half(nBDL, s + 2, -0.5f, 0.5f);  // dt_proj(x) without its bias
  auto hz = rand_half(nBDL, s + 3, -2.f, 2.f);
  auto hB = rand_half(nBNL, s + 4, -1.f, 1.f);
  auto hC = rand_half(nBNL, s + 5, -1.f, 1.f);
  std::vector<float> A((size_t)dim * N), Dv(dim), dbias(dim);
  llmk::Rng r(s + 6);
  for (int d = 0; d < dim; ++d) {
    for (int n = 0; n < N; ++n) A[(size_t)d * N + n] = -(float)(n + 1);  // -exp(A_log), A_log = log(1..N)
    Dv[d] = r.uniform(0.5f, 1.5f);
    // dt_proj.bias = softplus^-1(dt), dt log-uniform in [1e-3, 1e-1] (mamba_simple.py init)
    double dt = std::exp(std::log(1e-3) + (std::log(1e-1) - std::log(1e-3)) * (0.5 + 0.5 * r.uniform()));
    dbias[d] = (float)(dt + std::log(-std::expm1(-dt)));
  }
  auto u = to_f(hu), delta = to_f(hdelta), z = to_f(hz), Bv = to_f(hB), Cv = to_f(hC);
  const int n_chunks = (seqlen + 2048 - 1) / 2048;  // selective_scan.cpp:307

  // reference: h_n = exp(dt * A_n) h_n + dt * u * B_n;  y = sum_n h_n C_n + D u;  out_z = y * silu(z)
  std::vector<float> ref_out(nBDL), ref_outz(nBDL), ref_h((size_t)batch * dim * N);
  parallel_for(batch * dim, [&](int bd) {
    const int b = bd / dim, d = bd % dim;
    double h[kDState] = {0};
    const size_t row = (size_t)bd * seqlen;
    const float *Bb = &Bv[(size_t)b * N * seqlen], *Cb = &Cv[(size_t)b * N * seqlen];
    for (int l = 0; l < seqlen; ++l) {
      double dt = (double)delta[row + l] + dbias[d];
      if (dt <= 20.0) dt = std::log1p(std::exp(dt));
      double uu = u[row + l], y = (double)Dv[d] * uu;
      for (int n = 0; n < N; ++n) {
        h[n] = std::exp(dt * A[(size_t)d * N + n]) * h[n] + dt * uu * Bb[(size_t)n * seqlen + l];
        y += h[n] * Cb[(size_t)n * seqlen + l];
      }
      double zz = z[row + l];
      ref_out[row + l] = (float)y;
      ref_outz[row + l] = (float)(y * zz / (1.0 + std::exp(-zz)));
    }
    for (int n = 0; n < N; ++n) ref_h[(size_t)bd * N + n] = (float)h[n];
  });

  Half *du = llmk::to_device(hu), *ddelta = llmk::to_device(hdelta), *dz = llmk::to_device(hz);
  Half *dB = llmk::to_device(hB), *dC = llmk::to_device(hC);
  float *dA = llmk::to_device(A), *dD = llmk::to_device(Dv), *ddb = llmk::to_device(dbias);
  Half *dout = llmk::dev_alloc<Half>(nBDL), *doutz = llmk::dev_alloc<Half>(nBDL);
  float *dx = llmk::dev_alloc<float>((size_t)batch * dim * n_chunks * N * 2);  // [B, D, n_chunks, 2N] fp32
  LLMK_CHECK(cudaMemset(dout, 0xFF, nBDL * sizeof(Half)));
  LLMK_CHECK(cudaMemset(doutz, 0xFF, nBDL * sizeof(Half)));

  // set_ssm_params_fwd (selective_scan.cpp:58-141), contiguous strides in elements
  SSMParamsBase params;
  memset(&params, 0, sizeof(params));
  params.batch = batch;
  params.dim = dim;
  params.seqlen = seqlen;
  params.dstate = N;
  params.n_groups = n_groups;
  params.n_chunks = n_chunks;
  params.dim_ngroups_ratio = dim / n_groups;
  params.delta_softplus = true;
  params.is_variable_B = true;  // B.dim() >= 3 (cpp:238)
  params.is_variable_C = true;
  params.u_ptr = du;
  params.delta_ptr = ddelta;
  params.A_ptr = dA;
  params.B_ptr = dB;
  params.C_ptr = dC;
  params.D_ptr = dD;
  params.delta_bias_ptr = ddb;
  params.out_ptr = dout;
  params.x_ptr = dx;
  params.z_ptr = dz;
  params.out_z_ptr = doutz;
  params.A_d_stride = N;
  params.A_dstate_stride = 1;
  params.B_batch_stride = (uint64_t)n_groups * N * seqlen;
  params.B_group_stride = (uint64_t)N * seqlen;
  params.B_dstate_stride = seqlen;
  params.C_batch_stride = (uint64_t)n_groups * N * seqlen;
  params.C_group_stride = (uint64_t)N * seqlen;
  params.C_dstate_stride = seqlen;
  params.u_batch_stride = params.delta_batch_stride = params.z_batch_stride = params.out_z_batch_stride =
      params.out_batch_stride = (uint64_t)dim * seqlen;
  params.u_d_stride = params.delta_d_stride = params.z_d_stride = params.out_z_d_stride = params.out_d_stride =
      seqlen;

  auto launch = [&] { selective_scan_fwd_cuda<Half, float>(params, 0); };  // cpp:330
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto c = llmk::compare(to_f(llmk::to_host(dout, nBDL)), ref_out, 2e-3, 4e-3);
  auto cz = llmk::compare(to_f(llmk::to_host(doutz, nBDL)), ref_outz, 2e-3, 4e-3);
  if (cz.worst > c.worst) c = cz;
  // x[b, d, last chunk, n] = (prod exp(dt A), h_n) as float2: check the final state h
  auto hx = llmk::to_host(dx, (size_t)batch * dim * n_chunks * N * 2);
  std::vector<float> got_h(ref_h.size());
  for (size_t bd = 0; bd < (size_t)batch * dim; ++bd)
    for (int n = 0; n < N; ++n) got_h[bd * N + n] = hx[((bd * n_chunks + (n_chunks - 1)) * N + n) * 2 + 1];
  auto ch = llmk::compare(got_h, ref_h, 1e-4, 1e-3);
  if (ch.worst > c.worst) c = ch;
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "selective_scan_fwd_f16_b%d_d%d_l%d_n%d_z_softplus", batch, dim, seqlen, N);
  llmk::report(label, us, c);
  for (void *p : {(void *)du, (void *)ddelta, (void *)dz, (void *)dB, (void *)dC, (void *)dA, (void *)dD,
                  (void *)ddb, (void *)dout, (void *)doutz, (void *)dx})
    cudaFree(p);
}

int main() {
  const int dim = 5120;  // Mamba-2.8B d_inner
  for (int b : {1, 8})
    for (int l : {512, 2048}) run(b, dim, l);
  return llmk::finish();
}
