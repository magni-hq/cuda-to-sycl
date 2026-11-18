// cuFFT against a host DFT (double): C2C / Z2Z, R2C / C2R / D2Z / Z2D, 1-D
// batched, 2-D and 3-D, power-of-two, mixed-radix and prime (Bluestein) sizes,
// in-place (padded R2C layout) and out-of-place, cufftPlanMany with strided
// input, cufftCreate + cufftMakePlan1d + cufftSetStream.  Errors are relative
// to the signal norm.
#include <cufft.h>
#include <cuda_runtime.h>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

typedef std::complex<double> cd;
static int bad = 0;

static void report(const char *what, double err, double tol) {
  if (!(err <= tol)) {
    if (bad < 20) printf("%s: rel err %g vs tol %g\n", what, err, tol);
    bad++;
  }
}
static void expect(const char *what, bool ok) {
  if (!ok) {
    if (bad < 20) printf("%s failed\n", what);
    bad++;
  }
}

// naive DFT along every axis of `batch` row-major arrays of dims n[0..rank-1]
static void ref_dft(std::vector<cd> &a, int rank, const int *n, int batch, int sign) {
  long N = 1;
  for (int d = 0; d < rank; ++d) N *= n[d];
  long s = 1;
  for (int ax = rank - 1; ax >= 0; --ax) {
    const long len = n[ax], count = batch * N / len;
    std::vector<cd> tmp(len);
    for (long t = 0; t < count; ++t) {
      const long base = (t / s) * len * s + t % s;
      for (long k = 0; k < len; ++k) {
        cd acc = 0;
        for (long j = 0; j < len; ++j)
          acc += a[base + j * s] * std::polar(1.0, sign * 2.0 * M_PI * (double)((j * k) % len) / (double)len);
        tmp[k] = acc;
      }
      for (long k = 0; k < len; ++k) a[base + k * s] = tmp[k];
    }
    s *= len;
  }
}

static double rel_err(const std::vector<double> &got, const std::vector<cd> &ref) {
  double e = 0, r = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    cd g(got[2 * i], got[2 * i + 1]);
    e += std::norm(g - ref[i]);
    r += std::norm(ref[i]);
  }
  return std::sqrt(e / (r > 0 ? r : 1));
}
static double rel_err_real(const std::vector<double> &got, const std::vector<double> &ref) {
  double e = 0, r = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    e += (got[i] - ref[i]) * (got[i] - ref[i]);
    r += ref[i] * ref[i];
  }
  return std::sqrt(e / (r > 0 ? r : 1));
}

template <class R>
static R *up(const std::vector<double> &h) {
  std::vector<R> t(h.begin(), h.end());
  R *d = nullptr;
  cudaMalloc((void **)&d, t.size() * sizeof(R));
  cudaMemcpy(d, t.data(), t.size() * sizeof(R), cudaMemcpyHostToDevice);
  return d;
}
template <class R>
static std::vector<double> down(const R *d, size_t n) {
  std::vector<R> t(n);
  cudaMemcpy(t.data(), d, n * sizeof(R), cudaMemcpyDeviceToHost);
  return std::vector<double>(t.begin(), t.end());
}

static double val(long i, int salt) { return std::sin(0.37 * i + salt) + 0.25 * std::cos(1.3 * i * i + 0.5 * salt); }

static std::vector<double> rand_cplx(long n, int salt) {
  std::vector<double> v(2 * n);
  for (long i = 0; i < 2 * n; ++i) v[i] = val(i, salt);
  return v;
}
static std::vector<cd> as_cd(const std::vector<double> &v) {
  std::vector<cd> c(v.size() / 2);
  for (size_t i = 0; i < c.size(); ++i) c[i] = cd(v[2 * i], v[2 * i + 1]);
  return c;
}
template <class R>
static double tol_of() { return sizeof(R) == 4 ? 3e-6 : 1e-12; }

// complex-to-complex, forward then inverse (in place), any rank
template <class R>
static void c2c(int rank, const int *n, int batch, const char *tag) {
  long N = 1;
  for (int d = 0; d < rank; ++d) N *= n[d];
  const bool dbl = sizeof(R) == 8;
  std::vector<double> x = rand_cplx(N * batch, rank + batch);
  R *din = up<R>(x), *dout = up<R>(std::vector<double>(2 * N * batch, 0.0));
  cufftHandle p;
  cufftResult r;
  const cufftType ty = dbl ? CUFFT_Z2Z : CUFFT_C2C;
  if (rank == 1) r = cufftPlan1d(&p, n[0], ty, batch);
  else if (rank == 2 && batch == 1) r = cufftPlan2d(&p, n[0], n[1], ty);
  else if (rank == 3 && batch == 1) r = cufftPlan3d(&p, n[0], n[1], n[2], ty);
  else r = cufftPlanMany(&p, rank, const_cast<int *>(n), nullptr, 1, 0, nullptr, 1, 0, ty, batch);
  expect(tag, r == CUFFT_SUCCESS);
  if (dbl) r = cufftExecZ2Z(p, (cufftDoubleComplex *)din, (cufftDoubleComplex *)dout, CUFFT_FORWARD);
  else r = cufftExecC2C(p, (cufftComplex *)din, (cufftComplex *)dout, CUFFT_FORWARD);
  expect(tag, r == CUFFT_SUCCESS);
  std::vector<cd> ref = as_cd(x);
  ref_dft(ref, rank, n, batch, -1);
  char buf[96];
  snprintf(buf, sizeof buf, "%s forward", tag);
  report(buf, rel_err(down<R>(dout, 2 * N * batch), ref), tol_of<R>());
  if (dbl) cufftExecZ2Z(p, (cufftDoubleComplex *)dout, (cufftDoubleComplex *)dout, CUFFT_INVERSE);
  else cufftExecC2C(p, (cufftComplex *)dout, (cufftComplex *)dout, CUFFT_INVERSE);
  std::vector<cd> sx = as_cd(x);
  for (auto &v : sx) v *= (double)N;
  snprintf(buf, sizeof buf, "%s inverse", tag);
  report(buf, rel_err(down<R>(dout, 2 * N * batch), sx), tol_of<R>());
  cufftDestroy(p);
  cudaFree(din);
  cudaFree(dout);
}

// real-to-complex then complex-to-real, out of place or in place (padded)
template <class R>
static void r2c(int rank, const int *n, int batch, bool inplace, const char *tag) {
  long N = 1, outer = 1;
  for (int d = 0; d < rank; ++d) N *= n[d];
  for (int d = 0; d < rank - 1; ++d) outer *= n[d];
  const int nl = n[rank - 1], nh = nl / 2 + 1;
  const long NH = outer * nh, rowr = inplace ? 2 * nh : nl;  // real row pitch
  const bool dbl = sizeof(R) == 8;
  std::vector<double> x(N * batch), xs(outer * rowr * batch, 0.0);
  for (long i = 0; i < N * batch; ++i) x[i] = val(i, 7 + rank);
  for (long b = 0; b < batch; ++b)
    for (long o = 0; o < outer; ++o)
      for (long j = 0; j < nl; ++j) xs[(b * outer + o) * rowr + j] = x[(b * outer + o) * nl + j];
  R *dr = up<R>(xs);
  R *dc = inplace ? dr : up<R>(std::vector<double>(2 * NH * batch, 0.0));
  cufftHandle pf, pi;
  int nn[3] = {n[0], rank > 1 ? n[1] : 0, rank > 2 ? n[2] : 0};
  cufftResult r1 = cufftPlanMany(&pf, rank, nn, nullptr, 1, 0, nullptr, 1, 0, dbl ? CUFFT_D2Z : CUFFT_R2C, batch);
  cufftResult r2 = cufftPlanMany(&pi, rank, nn, nullptr, 1, 0, nullptr, 1, 0, dbl ? CUFFT_Z2D : CUFFT_C2R, batch);
  expect(tag, r1 == CUFFT_SUCCESS && r2 == CUFFT_SUCCESS);
  if (dbl) cufftExecD2Z(pf, (cufftDoubleReal *)dr, (cufftDoubleComplex *)dc);
  else cufftExecR2C(pf, (cufftReal *)dr, (cufftComplex *)dc);
  std::vector<cd> full(N * batch), ref(NH * batch);
  for (long i = 0; i < N * batch; ++i) full[i] = x[i];
  ref_dft(full, rank, n, batch, -1);
  for (long b = 0; b < batch; ++b)
    for (long o = 0; o < outer; ++o)
      for (long k = 0; k < nh; ++k) ref[(b * outer + o) * nh + k] = full[(b * outer + o) * nl + k];
  char buf[96];
  snprintf(buf, sizeof buf, "%s r2c", tag);
  report(buf, rel_err(down<R>(dc, 2 * NH * batch), ref), tol_of<R>());
  if (dbl) cufftExecZ2D(pi, (cufftDoubleComplex *)dc, (cufftDoubleReal *)dr);
  else cufftExecC2R(pi, (cufftComplex *)dc, (cufftReal *)dr);
  std::vector<double> got = down<R>(dr, outer * rowr * batch), g2(N * batch), want(N * batch);
  for (long b = 0; b < batch; ++b)
    for (long o = 0; o < outer; ++o)
      for (long j = 0; j < nl; ++j) g2[(b * outer + o) * nl + j] = got[(b * outer + o) * rowr + j];
  for (long i = 0; i < N * batch; ++i) want[i] = x[i] * (double)N;
  snprintf(buf, sizeof buf, "%s c2r", tag);
  report(buf, rel_err_real(g2, want), tol_of<R>());
  cufftDestroy(pf);
  cufftDestroy(pi);
  cudaFree(dr);
  if (!inplace) cudaFree(dc);
}

int main() {
  // 1-D C2C: power of two, mixed radix, primes (Bluestein), single and double
  const int sizes[] = {64, 12, 100, 97, 384, 34, 1000, 2};
  for (int n : sizes) {
    char tag[64];
    snprintf(tag, sizeof tag, "c2c n=%d", n);
    c2c<float>(1, &n, 3, tag);
  }
  const int zsizes[] = {97, 210, 1024, 17};
  for (int n : zsizes) {
    char tag[64];
    snprintf(tag, sizeof tag, "z2z n=%d", n);
    c2c<double>(1, &n, 2, tag);
  }
  // 2-D / 3-D / batched multi-dimensional
  { int n[2] = {16, 12}; c2c<float>(2, n, 1, "c2c 16x12"); }
  { int n[2] = {30, 17}; c2c<double>(2, n, 1, "z2z 30x17"); }
  { int n[3] = {4, 6, 5}; c2c<float>(3, n, 1, "c2c 4x6x5"); }
  { int n[2] = {8, 19}; c2c<float>(2, n, 2, "c2c 8x19 batch 2"); }
  // real transforms
  const int rsizes[] = {100, 12, 97, 64, 2};
  for (int n : rsizes) {
    char tag[64];
    snprintf(tag, sizeof tag, "r2c n=%d", n);
    r2c<float>(1, &n, 2, false, tag);
  }
  { int n = 12; r2c<float>(1, &n, 2, true, "r2c in-place n=12"); }
  { int n = 97; r2c<double>(1, &n, 3, false, "d2z n=97"); }
  { int n = 50; r2c<double>(1, &n, 2, true, "d2z in-place n=50"); }
  { int n[2] = {8, 10}; r2c<float>(2, n, 1, false, "r2c 8x10"); }
  { int n[2] = {6, 8}; r2c<float>(2, n, 2, false, "r2c 6x8 batch 2"); }
  { int n[2] = {9, 14}; r2c<double>(2, n, 1, false, "d2z 9x14"); }
  { int n[2] = {5, 7}; r2c<float>(2, n, 1, true, "r2c in-place 5x7"); }
  { int n[3] = {4, 3, 6}; r2c<float>(3, n, 1, false, "r2c 4x3x6"); }

  // advanced layout: 3 interleaved signals of length 20 (istride 3, idist 1)
  // into contiguous output (ostride 1, odist 20)
  {
    const int n = 20, batch = 3;
    std::vector<double> x = rand_cplx(n * batch, 11);
    float *din = up<float>(x), *dout = up<float>(std::vector<double>(2 * n * batch, 0.0));
    int nn[1] = {n}, emb[1] = {n};
    cufftHandle p;
    expect("planmany strided", cufftPlanMany(&p, 1, nn, emb, batch, 1, emb, 1, n, CUFFT_C2C, batch) == CUFFT_SUCCESS);
    cufftExecC2C(p, (cufftComplex *)din, (cufftComplex *)dout, CUFFT_FORWARD);
    std::vector<cd> ref(n * batch);
    for (int b = 0; b < batch; ++b)
      for (int j = 0; j < n; ++j) ref[b * n + j] = cd(x[2 * (b + j * batch)], x[2 * (b + j * batch) + 1]);
    ref_dft(ref, 1, nn, batch, -1);
    report("planmany strided", rel_err(down<float>(dout, 2 * n * batch), ref), 3e-6);
    cufftDestroy(p);
    cudaFree(din);
    cudaFree(dout);
  }

  // cufftCreate + cufftMakePlan1d on a stream, size queries, version
  {
    const int n = 48, batch = 4;
    cudaStream_t s;
    cudaStreamCreate(&s);
    cufftHandle p;
    size_t ws = 0, ws2 = 0, est = 0;
    expect("create", cufftCreate(&p) == CUFFT_SUCCESS);
    expect("make1d", cufftMakePlan1d(p, n, CUFFT_C2C, batch, &ws) == CUFFT_SUCCESS);
    expect("getsize", cufftGetSize(p, &ws2) == CUFFT_SUCCESS);
    expect("estimate", cufftEstimate1d(n, CUFFT_C2C, batch, &est) == CUFFT_SUCCESS);
    expect("setstream", cufftSetStream(p, s) == CUFFT_SUCCESS);
    std::vector<double> x = rand_cplx(n * batch, 3);
    float *d = up<float>(x);
    cufftExecC2C(p, (cufftComplex *)d, (cufftComplex *)d, CUFFT_FORWARD);
    cudaStreamSynchronize(s);
    std::vector<cd> ref = as_cd(x);
    int nn = n;
    ref_dft(ref, 1, &nn, batch, -1);
    report("stream plan", rel_err(down<float>(d, 2 * n * batch), ref), 3e-6);
    int ver = 0;
    expect("version", cufftGetVersion(&ver) == CUFFT_SUCCESS && ver > 0);
    cufftDestroy(p);
    cudaStreamDestroy(s);
    cudaFree(d);
  }

  printf("%s\n", bad ? "FAIL" : "OK");
  return bad ? 1 : 0;
}
