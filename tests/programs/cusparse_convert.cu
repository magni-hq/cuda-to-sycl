// cuSPARSE format conversions and helpers: SparseToDense (CSR, COO), DenseToSparse
// (CSR 64-bit, CSC), Csr2cscEx2 (numeric, symbolic), Snnz / Dnnz (row, column,
// host and device total), Xcsrsort + CreateIdentityPermutation + Gather,
// Sgthr / Dgthr, Scatter, legacy matrix descriptors.
#include <cuda_runtime.h>
#include <cusparse.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

static int bad = 0;
static void check(const char *what, double got, double want, double tol = 0) {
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

static unsigned seed = 4242u;
static float frand() {
  seed = seed * 1664525u + 1013904223u;
  return (float)((seed >> 8) % 1000) / 250.f - 2.f;
}
static std::vector<float> sparse_dense(int r, int c) {
  std::vector<float> a((size_t)r * c, 0.f);
  for (auto &v : a) {
    float x = frand();
    if (((seed >> 4) % 3) == 0) v = x == 0.f ? 1.f : x;
  }
  return a;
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
  const int M = 33, N = 47;
  std::vector<float> D = sparse_dense(M, N);  // row major
  std::vector<int> off(1, 0), idx, rows;
  std::vector<float> val;
  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j)
      if (D[(size_t)i * N + j] != 0.f) { idx.push_back(j); rows.push_back(i); val.push_back(D[(size_t)i * N + j]); }
    off.push_back((int)idx.size());
  }
  const int nnz = (int)val.size();
  cusparseHandle_t h;
  CK(cusparseCreate(&h));
  int *dOff = dev(off), *dIdx = dev(idx), *dRows = dev(rows);
  float *dVal = dev(val), *dDense;
  cudaMalloc(&dDense, sizeof(float) * M * N);

  // --- SparseToDense: CSR -> row major, COO -> column major
  {
    cusparseSpMatDescr_t sp;
    cusparseDnMatDescr_t dn;
    CK(cusparseCreateCsr(&sp, M, N, nnz, dOff, dIdx, dVal, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                         CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    CK(cusparseCreateDnMat(&dn, M, N, N, dDense, CUDA_R_32F, CUSPARSE_ORDER_ROW));
    size_t bs = 0;
    void *buf = nullptr;
    CK(cusparseSparseToDense_bufferSize(h, sp, dn, CUSPARSE_SPARSETODENSE_ALG_DEFAULT, &bs));
    cudaMalloc(&buf, bs > 0 ? bs : 1);
    cudaMemset(dDense, 0x7f, sizeof(float) * M * N);
    CK(cusparseSparseToDense(h, sp, dn, CUSPARSE_SPARSETODENSE_ALG_DEFAULT, buf));
    std::vector<float> got = host(dDense, (size_t)M * N);
    for (size_t i = 0; i < got.size(); ++i) check("csr->dense", got[i], D[i]);
    CK(cusparseDestroySpMat(sp));
    CK(cusparseDestroyDnMat(dn));
    CK(cusparseCreateCoo(&sp, M, N, nnz, dRows, dIdx, dVal, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO,
                         CUDA_R_32F));
    CK(cusparseCreateDnMat(&dn, M, N, M, dDense, CUDA_R_32F, CUSPARSE_ORDER_COL));
    cudaMemset(dDense, 0x7f, sizeof(float) * M * N);
    CK(cusparseSparseToDense(h, sp, dn, CUSPARSE_SPARSETODENSE_ALG_DEFAULT, buf));
    got = host(dDense, (size_t)M * N);
    for (int i = 0; i < M; ++i)
      for (int j = 0; j < N; ++j) check("coo->dense col", got[(size_t)j * M + i], D[(size_t)i * N + j]);
    CK(cusparseDestroySpMat(sp));
    CK(cusparseDestroyDnMat(dn));
    cudaFree(buf);
  }

  // --- DenseToSparse: row major -> CSR (64-bit indices)
  cudaMemcpy(dDense, D.data(), sizeof(float) * M * N, cudaMemcpyHostToDevice);
  {
    int64_t *dO, *dI;
    float *dV;
    cudaMalloc(&dO, sizeof(int64_t) * (M + 1));
    cusparseDnMatDescr_t dn;
    cusparseSpMatDescr_t sp;
    CK(cusparseCreateDnMat(&dn, M, N, N, dDense, CUDA_R_32F, CUSPARSE_ORDER_ROW));
    CK(cusparseCreateCsr(&sp, M, N, 0, dO, NULL, NULL, CUSPARSE_INDEX_64I, CUSPARSE_INDEX_64I,
                         CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    size_t bs = 0;
    void *buf = nullptr;
    CK(cusparseDenseToSparse_bufferSize(h, dn, sp, CUSPARSE_DENSETOSPARSE_ALG_DEFAULT, &bs));
    cudaMalloc(&buf, bs > 0 ? bs : 1);
    CK(cusparseDenseToSparse_analysis(h, dn, sp, CUSPARSE_DENSETOSPARSE_ALG_DEFAULT, buf));
    int64_t r, c, n;
    CK(cusparseSpMatGetSize(sp, &r, &c, &n));
    check("d2s nnz", (double)n, nnz);
    cudaMalloc(&dI, sizeof(int64_t) * (n ? n : 1));
    cudaMalloc(&dV, sizeof(float) * (n ? n : 1));
    CK(cusparseCsrSetPointers(sp, dO, dI, dV));
    CK(cusparseDenseToSparse_convert(h, dn, sp, CUSPARSE_DENSETOSPARSE_ALG_DEFAULT, buf));
    if (n == nnz) {
      std::vector<int64_t> go = host(dO, M + 1), gi = host(dI, n);
      std::vector<float> gv = host(dV, n);
      for (int i = 0; i <= M; ++i) check("d2s offsets", (double)go[i], off[i]);
      for (int k = 0; k < nnz; ++k) {
        check("d2s columns", (double)gi[k], idx[k]);
        check("d2s values", gv[k], val[k]);
      }
    }
    CK(cusparseDestroyDnMat(dn));
    CK(cusparseDestroySpMat(sp));
    cudaFree(dO); cudaFree(dI); cudaFree(dV); cudaFree(buf);
  }
  // --- DenseToSparse: row major -> CSC (32-bit)
  std::vector<int> coff(1, 0), cidx;
  std::vector<float> cval;
  for (int j = 0; j < N; ++j) {
    for (int i = 0; i < M; ++i)
      if (D[(size_t)i * N + j] != 0.f) { cidx.push_back(i); cval.push_back(D[(size_t)i * N + j]); }
    coff.push_back((int)cidx.size());
  }
  {
    int *dO, *dI;
    float *dV;
    cudaMalloc(&dO, sizeof(int) * (N + 1));
    cusparseDnMatDescr_t dn;
    cusparseSpMatDescr_t sp;
    CK(cusparseCreateDnMat(&dn, M, N, N, dDense, CUDA_R_32F, CUSPARSE_ORDER_ROW));
    CK(cusparseCreateCsc(&sp, M, N, 0, dO, NULL, NULL, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                         CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    size_t bs = 0;
    void *buf = nullptr;
    CK(cusparseDenseToSparse_bufferSize(h, dn, sp, CUSPARSE_DENSETOSPARSE_ALG_DEFAULT, &bs));
    cudaMalloc(&buf, bs > 0 ? bs : 1);
    CK(cusparseDenseToSparse_analysis(h, dn, sp, CUSPARSE_DENSETOSPARSE_ALG_DEFAULT, buf));
    int64_t r, c, n;
    CK(cusparseSpMatGetSize(sp, &r, &c, &n));
    check("d2s csc nnz", (double)n, nnz);
    cudaMalloc(&dI, sizeof(int) * (n ? n : 1));
    cudaMalloc(&dV, sizeof(float) * (n ? n : 1));
    CK(cusparseCscSetPointers(sp, dO, dI, dV));
    CK(cusparseDenseToSparse_convert(h, dn, sp, CUSPARSE_DENSETOSPARSE_ALG_DEFAULT, buf));
    if (n == nnz) {
      std::vector<int> go = host(dO, N + 1), gi = host(dI, n);
      std::vector<float> gv = host(dV, n);
      for (int j = 0; j <= N; ++j) check("d2s csc offsets", go[j], coff[j]);
      // the row order inside a column is unspecified (cuSPARSE does not sort it)
      for (int j = 0; j < N; ++j) {
        std::vector<std::pair<int, float>> g, w;
        for (int k = coff[j]; k < coff[j + 1]; ++k) {
          g.push_back({gi[k], gv[k]});
          w.push_back({cidx[k], cval[k]});
        }
        std::sort(g.begin(), g.end());
        for (size_t k = 0; k < g.size(); ++k) {
          check("d2s csc rows", g[k].first, w[k].first);
          check("d2s csc values", g[k].second, w[k].second);
        }
      }
    }
    CK(cusparseDestroyDnMat(dn));
    CK(cusparseDestroySpMat(sp));
    cudaFree(dO); cudaFree(dI); cudaFree(dV); cudaFree(buf);
  }

  // --- Csr2cscEx2 (numeric, then symbolic)
  {
    int *dCo, *dCr;
    float *dCv;
    cudaMalloc(&dCo, sizeof(int) * (N + 1));
    cudaMalloc(&dCr, sizeof(int) * nnz);
    cudaMalloc(&dCv, sizeof(float) * nnz);
    size_t bs = 0;
    void *buf = nullptr;
    CK(cusparseCsr2cscEx2_bufferSize(h, M, N, nnz, dVal, dOff, dIdx, dCv, dCo, dCr, CUDA_R_32F,
                                     CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1, &bs));
    cudaMalloc(&buf, bs > 0 ? bs : 1);
    CK(cusparseCsr2cscEx2(h, M, N, nnz, dVal, dOff, dIdx, dCv, dCo, dCr, CUDA_R_32F, CUSPARSE_ACTION_NUMERIC,
                          CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1, buf));
    std::vector<int> go = host(dCo, N + 1), gr = host(dCr, nnz);
    std::vector<float> gv = host(dCv, nnz);
    for (int j = 0; j <= N; ++j) check("csr2csc offsets", go[j], coff[j]);
    for (int k = 0; k < nnz; ++k) {
      check("csr2csc rows", gr[k], cidx[k]);
      check("csr2csc values", gv[k], cval[k]);
    }
    cudaMemset(dCr, 0, sizeof(int) * nnz);
    CK(cusparseCsr2cscEx2(h, M, N, nnz, dVal, dOff, dIdx, dCv, dCo, dCr, CUDA_R_32F, CUSPARSE_ACTION_SYMBOLIC,
                          CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG_DEFAULT, buf));
    gr = host(dCr, nnz);
    for (int k = 0; k < nnz; ++k) check("csr2csc symbolic rows", gr[k], cidx[k]);
    cudaFree(dCo); cudaFree(dCr); cudaFree(dCv); cudaFree(buf);
  }

  // --- Csr2cscEx2 on a larger matrix (9000 columns: multi-block scans), one-based
  {
    const int m2 = 5000, n2 = 9000;
    std::vector<int> o2(1, 1), i2;
    std::vector<float> v2;
    for (int i = 0; i < m2; ++i) {
      int c[3] = {(i * 7) % n2, (i * 7 + 1237) % n2, (i * 13 + 4001) % n2};
      std::sort(c, c + 3);
      for (int k = 0; k < 3; ++k)
        if (k == 0 || c[k] != c[k - 1]) { i2.push_back(c[k] + 1); v2.push_back((float)(i % 97) + 0.25f * k); }
      o2.push_back((int)i2.size() + 1);
    }
    const int z2 = (int)v2.size();
    std::vector<int> ro(n2 + 1, 0), ri(z2);
    std::vector<float> rv(z2);
    for (int k = 0; k < z2; ++k) ro[i2[k]]++;  // i2 is one based: counts land at col+1
    for (int j = 0; j < n2; ++j) ro[j + 1] += ro[j];
    {
      std::vector<int> cur(ro.begin(), ro.end() - 1);
      for (int i = 0; i < m2; ++i)
        for (int k = o2[i] - 1; k < o2[i + 1] - 1; ++k) {
          const int p = cur[i2[k] - 1]++;
          ri[p] = i + 1;
          rv[p] = v2[k];
        }
    }
    int *dO2 = dev(o2), *dI2 = dev(i2), *dCo, *dCr;
    float *dV2 = dev(v2), *dCv;
    cudaMalloc(&dCo, sizeof(int) * (n2 + 1));
    cudaMalloc(&dCr, sizeof(int) * z2);
    cudaMalloc(&dCv, sizeof(float) * z2);
    size_t bs = 0;
    void *buf = nullptr;
    CK(cusparseCsr2cscEx2_bufferSize(h, m2, n2, z2, dV2, dO2, dI2, dCv, dCo, dCr, CUDA_R_32F,
                                     CUSPARSE_ACTION_NUMERIC, CUSPARSE_INDEX_BASE_ONE, CUSPARSE_CSR2CSC_ALG1, &bs));
    cudaMalloc(&buf, bs > 0 ? bs : 1);
    CK(cusparseCsr2cscEx2(h, m2, n2, z2, dV2, dO2, dI2, dCv, dCo, dCr, CUDA_R_32F, CUSPARSE_ACTION_NUMERIC,
                          CUSPARSE_INDEX_BASE_ONE, CUSPARSE_CSR2CSC_ALG1, buf));
    std::vector<int> go = host(dCo, n2 + 1), gr = host(dCr, z2);
    std::vector<float> gv = host(dCv, z2);
    for (int j = 0; j <= n2; ++j) check("csr2csc big offsets", go[j], ro[j] + 1);
    for (int k = 0; k < z2; ++k) {
      check("csr2csc big rows", gr[k], ri[k]);
      check("csr2csc big values", gv[k], rv[k]);
    }
    cudaFree(dO2); cudaFree(dI2); cudaFree(dV2); cudaFree(dCo); cudaFree(dCr); cudaFree(dCv); cudaFree(buf);
  }

  // --- Snnz / Dnnz: D read as column-major N x M (ld N), i.e. D^T
  {
    cusparseMatDescr_t descr;
    CK(cusparseCreateMatDescr(&descr));
    CK(cusparseSetMatType(descr, CUSPARSE_MATRIX_TYPE_GENERAL));
    CK(cusparseSetMatIndexBase(descr, CUSPARSE_INDEX_BASE_ZERO));
    CK(cusparseSetMatFillMode(descr, CUSPARSE_FILL_MODE_UPPER));
    CK(cusparseSetMatDiagType(descr, CUSPARSE_DIAG_TYPE_UNIT));
    if (cusparseGetMatType(descr) != CUSPARSE_MATRIX_TYPE_GENERAL ||
        cusparseGetMatIndexBase(descr) != CUSPARSE_INDEX_BASE_ZERO ||
        cusparseGetMatFillMode(descr) != CUSPARSE_FILL_MODE_UPPER ||
        cusparseGetMatDiagType(descr) != CUSPARSE_DIAG_TYPE_UNIT) { printf("mat descr\n"); bad++; }
    int *dCnt, total = -1;
    cudaMalloc(&dCnt, sizeof(int) * std::max(M, N));
    // rows of the N x M column-major view = columns of D
    CK(cusparseSnnz(h, CUSPARSE_DIRECTION_ROW, N, M, descr, dDense, N, dCnt, &total));
    check("snnz total", total, nnz);
    std::vector<int> g = host(dCnt, N);
    for (int j = 0; j < N; ++j) check("snnz row", g[j], coff[j + 1] - coff[j]);
    // columns of the view = rows of D, double, device total
    std::vector<double> Dd(D.begin(), D.end());
    double *dDd = dev(Dd);
    int *dTot;
    cudaMalloc(&dTot, sizeof(int));
    CK(cusparseSetPointerMode(h, CUSPARSE_POINTER_MODE_DEVICE));
    CK(cusparseDnnz(h, CUSPARSE_DIRECTION_COLUMN, N, M, descr, dDd, N, dCnt, dTot));
    CK(cusparseSetPointerMode(h, CUSPARSE_POINTER_MODE_HOST));
    g = host(dCnt, M);
    for (int i = 0; i < M; ++i) check("dnnz col", g[i], off[i + 1] - off[i]);
    check("dnnz total", host(dTot, 1)[0], nnz);
    CK(cusparseDestroyMatDescr(descr));
    cudaFree(dCnt); cudaFree(dDd); cudaFree(dTot);
  }

  // --- Xcsrsort + identity permutation + Gather; Sgthr / Dgthr; Scatter
  {
    // shuffle the column order within each row
    std::vector<int> sidx = idx;
    std::vector<float> sval = val;
    for (int i = 0; i < M; ++i) {
      const int s = off[i], n = off[i + 1] - off[i];
      for (int k = n - 1; k > 0; --k) {
        seed = seed * 1664525u + 1013904223u;
        const int t = (int)((seed >> 8) % (unsigned)(k + 1));
        std::swap(sidx[s + k], sidx[s + t]);
        std::swap(sval[s + k], sval[s + t]);
      }
    }
    int *dCol = dev(sidx), *dP;
    float *dSv = dev(sval), *dSorted;
    cudaMalloc(&dP, sizeof(int) * nnz);
    cudaMalloc(&dSorted, sizeof(float) * nnz);
    cusparseMatDescr_t descr;
    CK(cusparseCreateMatDescr(&descr));
    size_t bs = 0;
    void *buf = nullptr;
    CK(cusparseXcsrsort_bufferSizeExt(h, M, N, nnz, dOff, dCol, &bs));
    cudaMalloc(&buf, bs > 0 ? bs : 1);
    CK(cusparseCreateIdentityPermutation(h, nnz, dP));
    CK(cusparseXcsrsort(h, M, N, nnz, descr, dOff, dCol, dP, buf));
    cusparseSpVecDescr_t vp;
    cusparseDnVecDescr_t vv;
    CK(cusparseCreateSpVec(&vp, nnz, nnz, dP, dSorted, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
    CK(cusparseCreateDnVec(&vv, nnz, dSv, CUDA_R_32F));
    CK(cusparseGather(h, vv, vp));
    std::vector<int> gc = host(dCol, nnz);
    std::vector<float> gs = host(dSorted, nnz);
    for (int k = 0; k < nnz; ++k) {
      check("csrsort columns", gc[k], idx[k]);
      check("gather values", gs[k], val[k]);
    }
    // Sgthr / Dgthr were removed in CUDA 12: exercised on the SYCL side (and CUDA 11)
#if CUSPARSE_VER_MAJOR < 12 || defined(CU2SYCL_CUSPARSE)
    // Sgthr with the permutation: same result
    cudaMemset(dSorted, 0, sizeof(float) * nnz);
    CK(cusparseSgthr(h, nnz, dSv, dSorted, dP, CUSPARSE_INDEX_BASE_ZERO));
    gs = host(dSorted, nnz);
    for (int k = 0; k < nnz; ++k) check("sgthr", gs[k], val[k]);
    // Dgthr, one-based indices
    std::vector<double> sd(sval.begin(), sval.end());
    std::vector<int> p1 = host(dP, nnz);
    for (auto &v : p1) v += 1;
    double *dSd = dev(sd), *dOut;
    int *dP1 = dev(p1);
    cudaMalloc(&dOut, sizeof(double) * nnz);
    CK(cusparseDgthr(h, nnz, dSd, dOut, dP1, CUSPARSE_INDEX_BASE_ONE));
    std::vector<double> go = host(dOut, nnz);
    for (int k = 0; k < nnz; ++k) check("dgthr", go[k], val[k]);
    cudaFree(dSd); cudaFree(dOut); cudaFree(dP1);
#endif
    // Scatter the sorted values back through the permutation: recovers sval
    cudaMemset(dSv, 0, sizeof(float) * nnz);
    CK(cusparseScatter(h, vp, vv));
    gs = host(dSv, nnz);
    for (int k = 0; k < nnz; ++k) check("scatter", gs[k], sval[k]);
    CK(cusparseDestroySpVec(vp));
    CK(cusparseDestroyDnVec(vv));
    CK(cusparseDestroyMatDescr(descr));
    cudaFree(dCol); cudaFree(dP); cudaFree(dSv); cudaFree(dSorted); cudaFree(buf);
  }

  CK(cusparseDestroy(h));
  cudaFree(dOff); cudaFree(dIdx); cudaFree(dRows); cudaFree(dVal); cudaFree(dDense);
  printf(bad ? "FAIL (%d)\n" : "OK\n", bad);
  return bad ? 1 : 0;
}
