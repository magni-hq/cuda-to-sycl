// Apex fused LayerNorm / RMSNorm forward (csrc/layer_norm_cuda_kernel.cu):
// cuApplyLayerNorm and cuApplyRMSNorm with fp16 (and one bf16) input/output and
// fp32 statistics (accscalar_t = float), as apex.normalization.FusedLayerNorm /
// FusedRMSNorm call them.  The fp16 input takes the at::Half specialization of
// cuWelfordMuSigma2 (half2 loads); bf16 takes the generic template.
// Launch configuration mirrors the stripped host wrappers HostApplyLayerNorm()
// and HostApplyRMSNorm() (layer_norm_cuda_kernel.cu:803-822 at apex@575968b):
//   threads(32, 4, 1), blocks(1, min(n1, maxGridSize[1]), 1),
//   nshared = threads.y * sizeof(U) + (threads.y / 2) * sizeof(U).
#include "common/llmk.cuh"
#include "apex_compat.cuh"
#include "apex/csrc/layer_norm_cuda_kernel.cu"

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
template <class T>
static float rnd(double x) {
  return static_cast<float>(T(static_cast<float>(x)));
}

static int max_grid_y() {
  int dev = 0, v = 0;
  LLMK_CHECK(cudaGetDevice(&dev));
  LLMK_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxGridDimY, dev));
  return v;
}

// rms=false: out = gamma * T(invvar * (x - mu)) + beta   (kernel line ~344)
// rms=true : out = gamma * T(invvar * x)                  (kernel line ~346)
// with each Half/BFloat16 operator rounding its result, as c10::Half does.
template <class T>
static void reference(const std::vector<float> &x, const std::vector<float> &g, const std::vector<float> &b,
                      int n1, int n2, double eps, bool rms, std::vector<float> &out, std::vector<float> &mean,
                      std::vector<float> &invvar) {
  out.resize(x.size());
  mean.assign(n1, 0.f);
  invvar.assign(n1, 0.f);
  for (int r = 0; r < n1; ++r) {
    const float *xr = &x[(size_t)r * n2];
    double mu = 0, s2 = 0;
    if (!rms) {
      for (int i = 0; i < n2; ++i) mu += xr[i];
      mu /= n2;
      for (int i = 0; i < n2; ++i) s2 += (xr[i] - mu) * (xr[i] - mu);
    } else {
      for (int i = 0; i < n2; ++i) s2 += (double)xr[i] * xr[i];
    }
    s2 /= n2;
    double inv = 1.0 / std::sqrt(s2 + eps);
    mean[r] = (float)mu;
    invvar[r] = (float)inv;
    for (int i = 0; i < n2; ++i) {
      float nrm = rnd<T>(inv * (rms ? xr[i] : xr[i] - mu));
      float y = rnd<T>((double)g[i] * nrm);
      if (!rms) y = rnd<T>((double)y + b[i]);
      out[(size_t)r * n2 + i] = y;
    }
  }
}

template <class T>
void run(const char *tname, bool rms, int n1, int n2) {
  using U = float;  // at::acc_type<Half|BFloat16, true> = float
  const double eps = 1e-5;
  const size_t n = (size_t)n1 * n2;
  auto x = rounded<T>(llmk::rand_vec(n, 101 + n1 + (rms ? 7 : 0), -2.f, 2.f));
  // a per-row offset so mean subtraction matters
  for (int r = 0; r < n1; ++r)
    for (int i = 0; i < n2; ++i) x[(size_t)r * n2 + i] = static_cast<float>(T(x[(size_t)r * n2 + i] + 0.25f * (r % 5)));
  auto g = rounded<T>(llmk::rand_vec(n2, 102, 0.5f, 1.5f));
  auto b = rounded<T>(llmk::rand_vec(n2, 103, -0.5f, 0.5f));
  std::vector<float> ref, rmean, rinv;
  reference<T>(x, g, b, n1, n2, eps, rms, ref, rmean, rinv);

  T *dx = llmk::to_device(conv<T>(x)), *dg = llmk::to_device(conv<T>(g)), *db = llmk::to_device(conv<T>(b));
  T *dout = llmk::dev_alloc<T>(n);
  U *dmean = llmk::dev_alloc<U>(n1), *dinv = llmk::dev_alloc<U>(n1);

  const dim3 threads(32, 4, 1);
  const uint64_t maxGridY = (uint64_t)max_grid_y();
  const dim3 blocks(1, std::min((uint64_t)n1, maxGridY), 1);
  int nshared = threads.y > 1 ? threads.y * sizeof(U) + (threads.y / 2) * sizeof(U) : 0;
  auto launch = [&] {
    if (!rms)
      cuApplyLayerNorm<T, U, T><<<blocks, threads, nshared>>>(dout, dmean, dinv, dx, n1, n2, U(eps), dg, db);
    else
      cuApplyRMSNorm<T, U, T><<<blocks, threads, nshared>>>(dout, dinv, dx, n1, n2, U(eps), dg);
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto got = back(llmk::to_host(dout, n));
  auto c = llmk::compare(got, ref, 1e-2, 1e-2);
  auto ci = llmk::compare(llmk::to_host(dinv, n1), rinv, 1e-5, 1e-4);
  if (ci.worst > c.worst) c = ci;
  if (!rms) {
    auto cm = llmk::compare(llmk::to_host(dmean, n1), rmean, 1e-5, 1e-4);
    if (cm.worst > c.worst) c = cm;
  }
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "%s_%s_t%d_h%d", rms ? "rms_norm" : "layer_norm", tname, n1, n2);
  llmk::report(label, us, c);
  cudaFree(dx);
  cudaFree(dg);
  cudaFree(db);
  cudaFree(dout);
  cudaFree(dmean);
  cudaFree(dinv);
}

int main() {
  // hidden 4096; decode batch 1/16, prefill 512/4096 tokens
  for (int t : {1, 16, 512, 4096}) run<at::Half>("f16", false, t, 4096);
  for (int t : {1, 512, 4096}) run<at::Half>("f16", true, t, 4096);
  run<at::BFloat16>("bf16", false, 512, 4096);
  return llmk::finish();
}
