// cuSPARSE generic API products against host references: SpMV (CSR N, CSR T
// double, COO, CSC, 64-bit one-based CSR, device pointer mode), SpMM (CSR row
// major, COO column major with beta, CSR with op(A) = T), strided-batch SDDMM,
// handle streams, error names, SpMatGetSize.
#include <cuda_runtime.h>
#include <cusparse.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

static unsigned seed = 12345u;
static float frand() {
  seed = seed * 1664525u + 1013904223u;
  return (float)((seed >> 8) % 1000) / 250.f - 2.f;
}
// row-major dense matrix with ~1/3 nonzeros
static std::vector<float> sparse_dense(int r, int c) {
  std::vector<float> a((size_t)r * c, 0.f);
  for (auto &v : a) {
    float x = frand();
    if (((seed >> 4) % 3) == 0) v = x == 0.f ? 1.f : x;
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

int main() {
  const int M = 37, K = 29, N = 5;
  std::vector<float> A = sparse_dense(M, K);
  Csr a = to_csr(A, M, K);
  const int nnz = (int)a.val.size();
  std::vector<int> coo_rows;
  for (int i = 0; i < M; ++i)
    for (int k = a.off[i]; k < a.off[i + 1]; ++k) coo_rows.push_back(i);
  // CSC of A
  Csr t = to_csr([&] { std::vector<float> At((size_t)K * M); for (int i = 0; i < M; ++i) for (int j = 0; j < K; ++j) At[(size_t)j * M + i] = A[(size_t)i * K + j]; return At; }(), K, M);

  std::vector<float> x(K), y(M), w(M);
  for (auto &v : x) v = frand();
  for (auto &v : y) v = frand();
  for (auto &v : w) v = frand();

  cusparseHandle_t h;
  CK(cusparseCreate(&h));
  cudaStream_t st;
  cudaStreamCreate(&st);
  CK(cusparseSetStream(h, st));
  cudaStream_t got = nullptr;
  CK(cusparseGetStream(h, &got));
  if (got != st) { printf("GetStream mismatch\n"); bad++; }
  if (strcmp(cusparseGetErrorName(CUSPARSE_STATUS_INVALID_VALUE), "CUSPARSE_STATUS_INVALID_VALUE") != 0 ||
      !cusparseGetErrorString(CUSPARSE_STATUS_NOT_SUPPORTED)) { printf("error names\n"); bad++; }

  int *dOff = dev(a.off), *dIdx = dev(a.idx), *dRows = dev(coo_rows), *dTOff = dev(t.off), *dTIdx = dev(t.idx);
  float *dVal = dev(a.val), *dTVal = dev(t.val), *dx = dev(x), *dy = dev(y);
  cusparseSpMatDescr_t csr, coo, csc;
  CK(cusparseCreateCsr(&csr, M, K, nnz, dOff, dIdx, dVal, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                       CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
  CK(cusparseCreateCoo(&coo, M, K, nnz, dRows, dIdx, dVal, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
  CK(cusparseCreateCsc(&csc, M, K, nnz, dTOff, dTIdx, dTVal, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                       CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
  int64_t r64, c64, n64;
  CK(cusparseSpMatGetSize(csr, &r64, &c64, &n64));
  if (r64 != M || c64 != K || n64 != nnz) { printf("SpMatGetSize\n"); bad++; }

  // --- SpMV CSR N: y = 2 A x + 0.5 y
  cusparseDnVecDescr_t vx, vy;
  CK(cusparseCreateDnVec(&vx, K, dx, CUDA_R_32F));
  CK(cusparseCreateDnVec(&vy, M, dy, CUDA_R_32F));
  float two = 2.f, half = 0.5f, one = 1.f, zero = 0.f;
  size_t bs = 0;
  void *buf = nullptr;
  CK(cusparseSpMV_bufferSize(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &two, csr, vx, &half, vy, CUDA_R_32F,
                             CUSPARSE_SPMV_ALG_DEFAULT, &bs));
  cudaMalloc(&buf, bs > 0 ? bs : 1);
  CK(cusparseSpMV(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &two, csr, vx, &half, vy, CUDA_R_32F,
                  CUSPARSE_SPMV_ALG_DEFAULT, buf));
  cudaStreamSynchronize(st);
  std::vector<float> r = host(dy, M);
  for (int i = 0; i < M; ++i) {
    double s = 0;
    for (int j = 0; j < K; ++j) s += A[(size_t)i * K + j] * x[j];
    check("spmv csr", r[i], 2 * s + 0.5 * y[i]);
  }
  // --- SpMV COO N: y = A x (beta 0)
  CK(cusparseSpMV(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, coo, vx, &zero, vy, CUDA_R_32F,
                  CUSPARSE_SPMV_ALG_DEFAULT, buf));
  cudaStreamSynchronize(st);
  r = host(dy, M);
  for (int i = 0; i < M; ++i) {
    double s = 0;
    for (int j = 0; j < K; ++j) s += A[(size_t)i * K + j] * x[j];
    check("spmv coo", r[i], s);
  }
  // --- SpMV COO with entries not sorted by row (reversed order): y = A x + 0.5 y
  {
    std::vector<int> rr(coo_rows.rbegin(), coo_rows.rend()), rc(a.idx.rbegin(), a.idx.rend());
    std::vector<float> rv(a.val.rbegin(), a.val.rend());
    int *dRr = dev(rr), *dRc = dev(rc);
    float *dRv = dev(rv);
    cusparseSpMatDescr_t ucoo;
    CK(cusparseCreateCoo(&ucoo, M, K, nnz, dRr, dRc, dRv, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    cudaMemcpy(dy, y.data(), sizeof(float) * M, cudaMemcpyHostToDevice);
    CK(cusparseSpMV(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, ucoo, vx, &half, vy, CUDA_R_32F,
                    CUSPARSE_SPMV_ALG_DEFAULT, buf));
    cudaStreamSynchronize(st);
    r = host(dy, M);
    for (int i = 0; i < M; ++i) {
      double s = 0;
      for (int j = 0; j < K; ++j) s += A[(size_t)i * K + j] * x[j];
      check("spmv coo unsorted", r[i], s + 0.5 * y[i]);
    }
    CK(cusparseDestroySpMat(ucoo));
    cudaFree(dRr); cudaFree(dRc); cudaFree(dRv);
  }
  // --- SpMV CSC N: y = A x + y
  cudaMemcpy(dy, y.data(), sizeof(float) * M, cudaMemcpyHostToDevice);
  CK(cusparseSpMV(h, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, csc, vx, &one, vy, CUDA_R_32F,
                  CUSPARSE_SPMV_ALG_DEFAULT, buf));
  cudaStreamSynchronize(st);
  r = host(dy, M);
  for (int i = 0; i < M; ++i) {
    double s = 0;
    for (int j = 0; j < K; ++j) s += A[(size_t)i * K + j] * x[j];
    check("spmv csc", r[i], s + y[i]);
  }
  // --- SpMV, device pointer mode: y = alpha A x with alpha = 2, beta = 0 on the device
  {
    float ab[2] = {2.f, 0.f};
    float *dab = dev(std::vector<float>(ab, ab + 2));
    CK(cusparseSetPointerMode(h, CUSPARSE_POINTER_MODE_DEVICE));
    CK(cusparseSpMV(h, CUSPARSE_OPERATION_NON_TRANSPOSE, dab, csr, vx, dab + 1, vy, CUDA_R_32F,
                    CUSPARSE_SPMV_ALG_DEFAULT, buf));
    CK(cusparseSetPointerMode(h, CUSPARSE_POINTER_MODE_HOST));
    cudaStreamSynchronize(st);
    r = host(dy, M);
    for (int i = 0; i < M; ++i) {
      double s = 0;
      for (int j = 0; j < K; ++j) s += A[(size_t)i * K + j] * x[j];
      check("spmv devptr", r[i], 2 * s);
    }
    cudaFree(dab);
  }
  // --- SpMV CSR T, double, 64-bit one-based indices: z = A^T w
  {
    std::vector<int64_t> off1(a.off.begin(), a.off.end()), idx1(a.idx.begin(), a.idx.end());
    for (auto &v : off1) v += 1;
    for (auto &v : idx1) v += 1;
    std::vector<double> vd(a.val.begin(), a.val.end()), wd(w.begin(), w.end()), zd(K, 7.0);
    int64_t *dO = dev(off1), *dI = dev(idx1);
    double *dV = dev(vd), *dw = dev(wd), *dz = dev(zd);
    cusparseSpMatDescr_t m64;
    cusparseDnVecDescr_t vw, vz;
    CK(cusparseCreateCsr(&m64, M, K, nnz, dO, dI, dV, CUSPARSE_INDEX_64I, CUSPARSE_INDEX_64I,
                         CUSPARSE_INDEX_BASE_ONE, CUDA_R_64F));
    CK(cusparseCreateDnVec(&vw, M, dw, CUDA_R_64F));
    CK(cusparseCreateDnVec(&vz, K, dz, CUDA_R_64F));
    double d1 = 1.0, d0 = 0.0;
    size_t bs2 = 0;
    void *buf2 = nullptr;
    CK(cusparseSpMV_bufferSize(h, CUSPARSE_OPERATION_TRANSPOSE, &d1, m64, vw, &d0, vz, CUDA_R_64F,
                               CUSPARSE_SPMV_ALG_DEFAULT, &bs2));
    cudaMalloc(&buf2, bs2 > 0 ? bs2 : 1);
    CK(cusparseSpMV(h, CUSPARSE_OPERATION_TRANSPOSE, &d1, m64, vw, &d0, vz, CUDA_R_64F, CUSPARSE_SPMV_ALG_DEFAULT,
                    buf2));
    cudaStreamSynchronize(st);
    std::vector<double> z = host(dz, K);
    for (int j = 0; j < K; ++j) {
      double s = 0;
      for (int i = 0; i < M; ++i) s += (double)A[(size_t)i * K + j] * wd[i];
      check("spmv csr T f64", z[j], s, 1e-10);
    }
    CK(cusparseDestroySpMat(m64));
    CK(cusparseDestroyDnVec(vw));
    CK(cusparseDestroyDnVec(vz));
    cudaFree(dO); cudaFree(dI); cudaFree(dV); cudaFree(dw); cudaFree(dz); cudaFree(buf2);
  }

  // --- SpMM CSR, row major: C = A B (B K x N, C M x N)
  std::vector<float> B((size_t)K * N), C0((size_t)M * N), B2((size_t)M * N);
  for (auto &v : B) v = frand();
  for (auto &v : C0) v = frand();
  for (auto &v : B2) v = frand();
  float *dB = dev(B), *dC = dev(C0), *dB2 = dev(B2), *dC2;
  cudaMalloc(&dC2, sizeof(float) * K * N);
  {
    cusparseDnMatDescr_t mB, mC;
    CK(cusparseCreateDnMat(&mB, K, N, N, dB, CUDA_R_32F, CUSPARSE_ORDER_ROW));
    CK(cusparseCreateDnMat(&mC, M, N, N, dC, CUDA_R_32F, CUSPARSE_ORDER_ROW));
    size_t b3 = 0;
    void *buf3 = nullptr;
    CK(cusparseSpMM_bufferSize(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, csr, mB,
                               &zero, mC, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, &b3));
    cudaMalloc(&buf3, b3 > 0 ? b3 : 1);
    CK(cusparseSpMM(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, csr, mB, &zero, mC,
                    CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, buf3));
    cudaStreamSynchronize(st);
    std::vector<float> c = host(dC, (size_t)M * N);
    for (int i = 0; i < M; ++i)
      for (int j = 0; j < N; ++j) {
        double s = 0;
        for (int k = 0; k < K; ++k) s += A[(size_t)i * K + k] * B[(size_t)k * N + j];
        check("spmm csr row", c[(size_t)i * N + j], s);
      }
    CK(cusparseDestroyDnMat(mB));
    CK(cusparseDestroyDnMat(mC));
    cudaFree(buf3);
  }
  // --- SpMM COO, column major: C = 2 A B + 0.5 C (B is reinterpreted column-major K x N, ld K)
  {
    cudaMemcpy(dC, C0.data(), sizeof(float) * M * N, cudaMemcpyHostToDevice);
    cusparseDnMatDescr_t mB, mC;
    CK(cusparseCreateDnMat(&mB, K, N, K, dB, CUDA_R_32F, CUSPARSE_ORDER_COL));
    CK(cusparseCreateDnMat(&mC, M, N, M, dC, CUDA_R_32F, CUSPARSE_ORDER_COL));
    size_t b3 = 0;
    void *buf3 = nullptr;
    CK(cusparseSpMM_bufferSize(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &two, coo, mB,
                               &half, mC, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, &b3));
    cudaMalloc(&buf3, b3 > 0 ? b3 : 1);
    CK(cusparseSpMM(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &two, coo, mB, &half, mC,
                    CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, buf3));
    cudaStreamSynchronize(st);
    std::vector<float> c = host(dC, (size_t)M * N);
    for (int i = 0; i < M; ++i)
      for (int j = 0; j < N; ++j) {
        double s = 0;
        for (int k = 0; k < K; ++k) s += A[(size_t)i * K + k] * B[(size_t)j * K + k];
        check("spmm coo col", c[(size_t)j * M + i], 2 * s + 0.5 * C0[(size_t)j * M + i]);
      }
    CK(cusparseDestroyDnMat(mB));
    CK(cusparseDestroyDnMat(mC));
    cudaFree(buf3);
  }
  // --- SpMM CSR, op(A) = T, column major: C2 (K x N) = A^T B2 (B2 M x N, ld M)
  {
    cusparseDnMatDescr_t mB, mC;
    CK(cusparseCreateDnMat(&mB, M, N, M, dB2, CUDA_R_32F, CUSPARSE_ORDER_COL));
    CK(cusparseCreateDnMat(&mC, K, N, K, dC2, CUDA_R_32F, CUSPARSE_ORDER_COL));
    size_t b3 = 0;
    void *buf3 = nullptr;
    CK(cusparseSpMM_bufferSize(h, CUSPARSE_OPERATION_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, csr, mB,
                               &zero, mC, CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, &b3));
    cudaMalloc(&buf3, b3 > 0 ? b3 : 1);
    CK(cusparseSpMM(h, CUSPARSE_OPERATION_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, csr, mB, &zero, mC,
                    CUDA_R_32F, CUSPARSE_SPMM_ALG_DEFAULT, buf3));
    cudaStreamSynchronize(st);
    std::vector<float> c = host(dC2, (size_t)K * N);
    for (int k = 0; k < K; ++k)
      for (int j = 0; j < N; ++j) {
        double s = 0;
        for (int i = 0; i < M; ++i) s += A[(size_t)i * K + k] * B2[(size_t)j * M + i];
        check("spmm csr T", c[(size_t)j * K + k], s);
      }
    CK(cusparseDestroyDnMat(mB));
    CK(cusparseDestroyDnMat(mC));
    cudaFree(buf3);
  }

  // --- SDDMM, strided batch of 2: C = 2 (A B) .* spy(C) + 0.5 C, A (Mb x Kb), B (Kb x Nb) row major
  {
    const int Mb = 13, Kb = 7, Nb = 11, nb = 2;
    std::vector<float> P = sparse_dense(Mb, Nb);
    Csr pc = to_csr(P, Mb, Nb);
    const int cn = (int)pc.val.size();
    std::vector<float> hA((size_t)nb * Mb * Kb), hB((size_t)nb * Kb * Nb), cv((size_t)nb * cn);
    std::vector<int> co, ci;
    for (auto &v : hA) v = frand();
    for (auto &v : hB) v = frand();
    for (auto &v : cv) v = frand();
    for (int b = 0; b < nb; ++b) {
      co.insert(co.end(), pc.off.begin(), pc.off.end());
      ci.insert(ci.end(), pc.idx.begin(), pc.idx.end());
    }
    float *dA = dev(hA), *dBb = dev(hB), *dCv = dev(cv);
    int *dCo = dev(co), *dCi = dev(ci);
    cusparseDnMatDescr_t mA, mB;
    cusparseSpMatDescr_t mC;
    CK(cusparseCreateDnMat(&mA, Mb, Kb, Kb, dA, CUDA_R_32F, CUSPARSE_ORDER_ROW));
    CK(cusparseDnMatSetStridedBatch(mA, nb, (int64_t)Mb * Kb));
    CK(cusparseCreateDnMat(&mB, Kb, Nb, Nb, dBb, CUDA_R_32F, CUSPARSE_ORDER_ROW));
    CK(cusparseDnMatSetStridedBatch(mB, nb, (int64_t)Kb * Nb));
    CK(cusparseCreateCsr(&mC, Mb, Nb, cn, dCo, dCi, dCv, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                         CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    CK(cusparseCsrSetStridedBatch(mC, nb, Mb + 1, cn));
    size_t b4 = 0;
    void *buf4 = nullptr;
    CK(cusparseSDDMM_bufferSize(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &two, mA, mB,
                                &half, mC, CUDA_R_32F, CUSPARSE_SDDMM_ALG_DEFAULT, &b4));
    cudaMalloc(&buf4, b4 > 0 ? b4 : 1);
    CK(cusparseSDDMM_preprocess(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &two, mA, mB,
                                &half, mC, CUDA_R_32F, CUSPARSE_SDDMM_ALG_DEFAULT, buf4));
    CK(cusparseSDDMM(h, CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &two, mA, mB, &half, mC,
                     CUDA_R_32F, CUSPARSE_SDDMM_ALG_DEFAULT, buf4));
    cudaStreamSynchronize(st);
    std::vector<float> res = host(dCv, (size_t)nb * cn);
    for (int b = 0; b < nb; ++b)
      for (int i = 0; i < Mb; ++i)
        for (int k = pc.off[i]; k < pc.off[i + 1]; ++k) {
          const int j = pc.idx[k];
          double s = 0;
          for (int q = 0; q < Kb; ++q)
            s += hA[(size_t)b * Mb * Kb + (size_t)i * Kb + q] * hB[(size_t)b * Kb * Nb + (size_t)q * Nb + j];
          check("sddmm batch", res[(size_t)b * cn + k], 2 * s + 0.5 * cv[(size_t)b * cn + k]);
        }
    CK(cusparseDestroyDnMat(mA));
    CK(cusparseDestroyDnMat(mB));
    CK(cusparseDestroySpMat(mC));
    cudaFree(dA); cudaFree(dBb); cudaFree(dCv); cudaFree(dCo); cudaFree(dCi); cudaFree(buf4);
  }

  CK(cusparseDestroyDnVec(vx));
  CK(cusparseDestroyDnVec(vy));
  CK(cusparseDestroySpMat(csr));
  CK(cusparseDestroySpMat(coo));
  CK(cusparseDestroySpMat(csc));
  CK(cusparseDestroy(h));
  cudaStreamDestroy(st);
  printf(bad ? "FAIL (%d)\n" : "OK\n", bad);
  return bad ? 1 : 0;
}
