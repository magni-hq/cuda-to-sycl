// cuSPARSE SpGEMM (two-phase protocol, sorted output, nnz through SpMatGetSize)
// and triangular solves: SpSM lower / non-unit (row major), upper / unit,
// op(A) = T, a deep bidiagonal chain, and SpSV (double).
#include <cuda_runtime.h>
#include <cusparse.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static int bad = 0;
static void check(const char *what, double got, double want, double tol = 1e-4) {
  if (!(std::fabs(got - want) <= tol * (1 + std::fabs(want)))) {
    if (bad < 10) printf("%s: %g vs %g\n", what, got, want);
    bad++;
  }
}
#define CK(x)                                                                      \
  do {                                                                             \
    cusparseStatus_t s_ = (x);                                                     \
    if (s_ != CUSPARSE_STATUS_SUCCESS) {                                           \
      printf("line %d: %s (%s)\n", __LINE__, cusparseGetErrorString(s_), #x);      \
      bad++;                                                                       \
    }                                                                              \
  } while (0)

static unsigned seed = 777u;
static float frand() {
  seed = seed * 1664525u + 1013904223u;
  return (float)((seed >> 8) % 1000) / 250.f - 2.f;
}
static std::vector<float> sparse_dense(int r, int c, int keep) {
  std::vector<float> a((size_t)r * c, 0.f);
  for (auto &v : a) {
    float x = frand();
    if (((seed >> 4) % keep) == 0) v = x == 0.f ? 1.f : x;
  }
  return a;
}
struct Csr { std::vector<int> off, idx; std::vector<float> val; };
static Csr to_csr(const std::vector<float> &a, int r, int c) {
  Csr m;
  m.off.push_back(0);
  for (int i = 0; i < r; ++i) {
    for (int j = 0; j < c; ++j)
      if (a[(size_t)i * c + j] != 0.f) { m.idx.push_back(j); m.val.push_back(a[(size_t)i * c + j]); }
    m.off.push_back((int)m.idx.size());
  }
  return m;
}
template <class T> static T *dev(const std::vector<T> &h) {
  T *p;
  cudaMalloc(&p, sizeof(T) * (h.size() ? h.size() : 1));
  if (h.size()) cudaMemcpy(p, h.data(), sizeof(T) * h.size(), cudaMemcpyHostToDevice);
  return p;
}
template <class T> static std::vector<T> host(const T *d, size_t n) {
  std::vector<T> h(n);
  cudaMemcpy(h.data(), d, sizeof(T) * n, cudaMemcpyDeviceToHost);
  return h;
}

// Solve op(L) X = alpha B on the host (L dense row-major n x n, X/B row-major n x r).
static std::vector<double> tri_ref(const std::vector<float> &L, int n, bool lower, bool unit, bool trans,
                                   const std::vector<float> &B, int r, double alpha) {
  std::vector<double> X((size_t)n * r);
  auto at = [&](int i, int j) -> double { return trans ? L[(size_t)j * n + i] : L[(size_t)i * n + j]; };
  const bool lo = lower != trans;  // op(L) lower?
  for (int c = 0; c < r; ++c)
    for (int s = 0; s < n; ++s) {
      const int i = lo ? s : n - 1 - s;
      double v = alpha * B[(size_t)i * r + c];
      for (int j = 0; j < n; ++j)
        if (lo ? j < i : j > i) v -= at(i, j) * X[(size_t)j * r + c];
      X[(size_t)i * r + c] = unit ? v : v / at(i, i);
    }
  return X;
}

static void spsm_case(cusparseHandle_t h, const char *name, int n, int r, bool lower, bool unit, bool trans,
                      bool deep) {
  // triangular matrix: dominant diagonal, random off-diagonal part (only the
  // referenced triangle is used; the other one is stored too, as noise)
  std::vector<float> L((size_t)n * n, 0.f);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      if (deep) {
        if (j == i) L[(size_t)i * n + j] = 2.f;
        else if (j == i - 1 || j == i + 1) L[(size_t)i * n + j] = 0.5f;
      } else {
        float x = frand();
        if (i == j) L[(size_t)i * n + j] = 4.f + std::fabs(x);
        else if (((seed >> 4) % 4) == 0) L[(size_t)i * n + j] = x * 0.25f;
      }
    }
  Csr c = to_csr(L, n, n);
  // the unit-diagonal case still stores a diagonal: it must be ignored
  std::vector<float> B((size_t)n * r);
  for (auto &v : B) v = frand();
  int *dO = dev(c.off), *dI = dev(c.idx);
  float *dV = dev(c.val), *dB = dev(B), *dC;
  cudaMalloc(&dC, sizeof(float) * n * r);
  cusparseSpMatDescr_t A;
  cusparseDnMatDescr_t mB, mC;
  CK(cusparseCreateCsr(&A, n, n, (int64_t)c.val.size(), dO, dI, dV, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                       CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
  CK(cusparseCreateDnMat(&mB, n, r, r, dB, CUDA_R_32F, CUSPARSE_ORDER_ROW));
  CK(cusparseCreateDnMat(&mC, n, r, r, dC, CUDA_R_32F, CUSPARSE_ORDER_ROW));
  cusparseFillMode_t fm = lower ? CUSPARSE_FILL_MODE_LOWER : CUSPARSE_FILL_MODE_UPPER;
  cusparseDiagType_t dt = unit ? CUSPARSE_DIAG_TYPE_UNIT : CUSPARSE_DIAG_TYPE_NON_UNIT;
  CK(cusparseSpMatSetAttribute(A, CUSPARSE_SPMAT_FILL_MODE, &fm, sizeof(fm)));
  CK(cusparseSpMatSetAttribute(A, CUSPARSE_SPMAT_DIAG_TYPE, &dt, sizeof(dt)));
  cusparseSpSMDescr_t d;
  CK(cusparseSpSM_createDescr(&d));
  const float alpha = 1.5f;
  const cusparseOperation_t op = trans ? CUSPARSE_OPERATION_TRANSPOSE : CUSPARSE_OPERATION_NON_TRANSPOSE;
  size_t bs = 0;
  void *buf = nullptr;
  CK(cusparseSpSM_bufferSize(h, op, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, A, mB, mC, CUDA_R_32F,
                             CUSPARSE_SPSM_ALG_DEFAULT, d, &bs));
  cudaMalloc(&buf, bs > 0 ? bs : 1);
  CK(cusparseSpSM_analysis(h, op, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, A, mB, mC, CUDA_R_32F,
                           CUSPARSE_SPSM_ALG_DEFAULT, d, buf));
  CK(cusparseSpSM_solve(h, op, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, A, mB, mC, CUDA_R_32F,
                        CUSPARSE_SPSM_ALG_DEFAULT, d));
  cudaDeviceSynchronize();
  std::vector<float> got = host(dC, (size_t)n * r);
  std::vector<double> want = tri_ref(L, n, lower, unit, trans, B, r, alpha);
  for (size_t i = 0; i < got.size(); ++i) check(name, got[i], want[i], 1e-3);
  CK(cusparseSpSM_destroyDescr(d));
  CK(cusparseDestroySpMat(A));
  CK(cusparseDestroyDnMat(mB));
  CK(cusparseDestroyDnMat(mC));
  cudaFree(dO); cudaFree(dI); cudaFree(dV); cudaFree(dB); cudaFree(dC); cudaFree(buf);
}

int main() {
  cusparseHandle_t h;
  CK(cusparseCreate(&h));

  // --- SpGEMM: C = A B, A (M x K), B (K x N)
  {
    const int M = 41, K = 23, N = 31;
    std::vector<float> A = sparse_dense(M, K, 4), B = sparse_dense(K, N, 3);
    Csr a = to_csr(A, M, K), b = to_csr(B, K, N);
    int *dAo = dev(a.off), *dAi = dev(a.idx), *dBo = dev(b.off), *dBi = dev(b.idx), *dCo, *dCi;
    float *dAv = dev(a.val), *dBv = dev(b.val), *dCv;
    cudaMalloc(&dCo, sizeof(int) * (M + 1));
    cusparseSpMatDescr_t mA, mB, mC;
    CK(cusparseCreateCsr(&mA, M, K, (int64_t)a.val.size(), dAo, dAi, dAv, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                         CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    CK(cusparseCreateCsr(&mB, K, N, (int64_t)b.val.size(), dBo, dBi, dBv, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                         CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    CK(cusparseCreateCsr(&mC, M, N, 0, NULL, NULL, NULL, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                         CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    const float alpha = 2.f, beta = 0.f;
    const cusparseOperation_t op = CUSPARSE_OPERATION_NON_TRANSPOSE;
    cusparseSpGEMMDescr_t sd;
    CK(cusparseSpGEMM_createDescr(&sd));
    size_t b1 = 0, b2 = 0;
    void *buf1 = nullptr, *buf2 = nullptr;
    CK(cusparseSpGEMM_workEstimation(h, op, op, &alpha, mA, mB, &beta, mC, CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, sd,
                                     &b1, NULL));
    cudaMalloc(&buf1, b1);
    CK(cusparseSpGEMM_workEstimation(h, op, op, &alpha, mA, mB, &beta, mC, CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, sd,
                                     &b1, buf1));
    CK(cusparseSpGEMM_compute(h, op, op, &alpha, mA, mB, &beta, mC, CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, sd, &b2,
                              NULL));
    cudaMalloc(&buf2, b2);
    CK(cusparseSpGEMM_compute(h, op, op, &alpha, mA, mB, &beta, mC, CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, sd, &b2,
                              buf2));
    int64_t cr, cc, cnnz;
    CK(cusparseSpMatGetSize(mC, &cr, &cc, &cnnz));
    cudaMalloc(&dCi, sizeof(int) * (cnnz ? cnnz : 1));
    cudaMalloc(&dCv, sizeof(float) * (cnnz ? cnnz : 1));
    CK(cusparseCsrSetPointers(mC, dCo, dCi, dCv));
    CK(cusparseSpGEMM_copy(h, op, op, &alpha, mA, mB, &beta, mC, CUDA_R_32F, CUSPARSE_SPGEMM_DEFAULT, sd));
    cudaDeviceSynchronize();
    // reference: structural product pattern (sorted), values 2 A B
    std::vector<int> ro(1, 0), ri;
    std::vector<double> rv;
    for (int i = 0; i < M; ++i) {
      std::vector<double> acc(N, 0.0);
      std::vector<char> hit(N, 0);
      for (int k = a.off[i]; k < a.off[i + 1]; ++k)
        for (int t = b.off[a.idx[k]]; t < b.off[a.idx[k] + 1]; ++t) {
          acc[b.idx[t]] += (double)a.val[k] * b.val[t];
          hit[b.idx[t]] = 1;
        }
      for (int j = 0; j < N; ++j)
        if (hit[j]) { ri.push_back(j); rv.push_back(2 * acc[j]); }
      ro.push_back((int)ri.size());
    }
    if (cr != M || cc != N || cnnz != (int64_t)ri.size()) {
      printf("spgemm size %lld %lld %lld vs %d %d %d\n", (long long)cr, (long long)cc, (long long)cnnz, M, N,
             (int)ri.size());
      bad++;
    } else {
      std::vector<int> go = host(dCo, M + 1), gi = host(dCi, cnnz);
      std::vector<float> gv = host(dCv, cnnz);
      for (int i = 0; i <= M; ++i) check("spgemm offsets", go[i], ro[i], 0);
      for (int64_t k = 0; k < cnnz; ++k) {
        check("spgemm columns", gi[k], ri[k], 0);
        check("spgemm values", gv[k], rv[k]);
      }
    }
    CK(cusparseSpGEMM_destroyDescr(sd));
    CK(cusparseDestroySpMat(mA));
    CK(cusparseDestroySpMat(mB));
    CK(cusparseDestroySpMat(mC));
    cudaFree(dAo); cudaFree(dAi); cudaFree(dAv); cudaFree(dBo); cudaFree(dBi); cudaFree(dBv);
    cudaFree(dCo); cudaFree(dCi); cudaFree(dCv); cudaFree(buf1); cudaFree(buf2);
  }

  // --- SpSM
  spsm_case(h, "spsm lower", 50, 7, true, false, false, false);
  spsm_case(h, "spsm upper unit", 45, 4, false, true, false, false);
  spsm_case(h, "spsm lower T", 40, 3, true, false, true, false);
  spsm_case(h, "spsm upper T", 33, 2, false, false, true, false);
  spsm_case(h, "spsm deep chain", 300, 5, true, false, false, true);

  // --- SpSV, double, lower non-unit: y = L^-1 (2 x)
  {
    const int n = 64;
    std::vector<int> off(1, 0), idx;
    std::vector<double> val, x(n);
    std::vector<double> Ld((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j <= i; ++j) {
        double v = j == i ? 3.0 + (i % 5) : (((i * 7 + j * 3) % 5) == 0 ? 0.3 * ((i + j) % 3 - 1) : 0.0);
        if (v != 0.0) { idx.push_back(j); val.push_back(v); Ld[(size_t)i * n + j] = v; }
      }
      off.push_back((int)idx.size());
      x[i] = std::sin(0.3 * i);
    }
    int *dO = dev(off), *dI = dev(idx);
    double *dV = dev(val), *dx = dev(x), *dy;
    cudaMalloc(&dy, sizeof(double) * n);
    cusparseSpMatDescr_t A;
    cusparseDnVecDescr_t vx, vy;
    CK(cusparseCreateCsr(&A, n, n, (int64_t)val.size(), dO, dI, dV, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                         CUSPARSE_INDEX_BASE_ZERO, CUDA_R_64F));
    CK(cusparseCreateDnVec(&vx, n, dx, CUDA_R_64F));
    CK(cusparseCreateDnVec(&vy, n, dy, CUDA_R_64F));
    cusparseFillMode_t fm = CUSPARSE_FILL_MODE_LOWER;
    CK(cusparseSpMatSetAttribute(A, CUSPARSE_SPMAT_FILL_MODE, &fm, sizeof(fm)));
    cusparseSpSVDescr_t d;
    CK(cusparseSpSV_createDescr(&d));
    const double alpha = 2.0;
    size_t bs = 0;
    void *buf = nullptr;
    CK(cusparseSpSV_bufferSize(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, A, vx, vy, CUDA_R_64F,
                               CUSPARSE_SPSV_ALG_DEFAULT, d, &bs));
    cudaMalloc(&buf, bs > 0 ? bs : 1);
    CK(cusparseSpSV_analysis(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, A, vx, vy, CUDA_R_64F,
                             CUSPARSE_SPSV_ALG_DEFAULT, d, buf));
    CK(cusparseSpSV_solve(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, A, vx, vy, CUDA_R_64F,
                          CUSPARSE_SPSV_ALG_DEFAULT, d));
    cudaDeviceSynchronize();
    std::vector<double> y = host(dy, n), ref(n);
    for (int i = 0; i < n; ++i) {
      double v = alpha * x[i];
      for (int j = 0; j < i; ++j) v -= Ld[(size_t)i * n + j] * ref[j];
      ref[i] = v / Ld[(size_t)i * n + i];
      check("spsv f64", y[i], ref[i], 1e-10);
    }
    CK(cusparseSpSV_destroyDescr(d));
    CK(cusparseDestroySpMat(A));
    CK(cusparseDestroyDnVec(vx));
    CK(cusparseDestroyDnVec(vy));
    cudaFree(dO); cudaFree(dI); cudaFree(dV); cudaFree(dx); cudaFree(dy); cudaFree(buf);
  }

  CK(cusparseDestroy(h));
  printf(bad ? "FAIL (%d)\n" : "OK\n", bad);
  return bad ? 1 : 0;
}
