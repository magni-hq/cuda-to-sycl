// cuSPARSE csrilu02 (incomplete LU, zero fill-in) on a 2D 5-point Laplacian
// plus a random-looking perturbation, zero- and one-based, single and double,
// checked against the same IKJ factorization on the host; a missing diagonal
// and an exact zero pivot are reported by cusparseXcsrilu02_zeroPivot.
#include <cuda_runtime.h>
#include <cusparse.h>
#include <cmath>
#include <cstdio>
#include <vector>

static int bad = 0;
static void expect(const char *what, bool ok) {
  if (!ok) {
    if (bad < 20) printf("%s failed\n", what);
    bad++;
  }
}

struct Csr {
  int m = 0;
  std::vector<int> rp, ci;
  std::vector<double> v;
};

static Csr laplacian(int g) {  // g x g grid
  Csr A;
  A.m = g * g;
  A.rp.push_back(0);
  for (int y = 0; y < g; ++y)
    for (int x = 0; x < g; ++x) {
      const int i = y * g + x;
      auto put = [&](int j, double val) {
        A.ci.push_back(j);
        A.v.push_back(val);
      };
      if (y > 0) put(i - g, -1.0 - 0.01 * (i % 7));
      if (x > 0) put(i - 1, -1.0 + 0.02 * (i % 5));
      put(i, 4.5 + 0.1 * (i % 3));
      if (x < g - 1) put(i + 1, -1.0 - 0.03 * (i % 4));
      if (y < g - 1) put(i + g, -1.0 + 0.01 * (i % 6));
      A.rp.push_back((int)A.ci.size());
    }
  return A;
}

static std::vector<double> ilu0_host(const Csr &A) {
  std::vector<double> v = A.v;
  for (int i = 0; i < A.m; ++i)
    for (int p = A.rp[i]; p < A.rp[i + 1]; ++p) {
      const int k = A.ci[p];
      if (k >= i) break;
      int dk = -1;
      for (int q = A.rp[k]; q < A.rp[k + 1]; ++q)
        if (A.ci[q] == k) dk = q;
      v[p] /= v[dk];
      for (int pj = p + 1; pj < A.rp[i + 1]; ++pj)
        for (int q = dk + 1; q < A.rp[k + 1]; ++q)
          if (A.ci[q] == A.ci[pj]) v[pj] -= v[p] * v[q];
    }
  return v;
}

template <class T>
static void run(const Csr &A0, int base, const char *tag) {
  Csr A = A0;
  for (int &x : A.rp) x += base;
  for (int &x : A.ci) x += base;
  std::vector<T> hv(A.v.begin(), A.v.end());
  int *drp, *dci;
  T *dv;
  cudaMalloc(&drp, A.rp.size() * sizeof(int));
  cudaMalloc(&dci, A.ci.size() * sizeof(int));
  cudaMalloc(&dv, hv.size() * sizeof(T));
  cudaMemcpy(drp, A.rp.data(), A.rp.size() * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(dci, A.ci.data(), A.ci.size() * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(dv, hv.data(), hv.size() * sizeof(T), cudaMemcpyHostToDevice);
  cusparseHandle_t h;
  cusparseCreate(&h);
  cusparseMatDescr_t d;
  cusparseCreateMatDescr(&d);
  cusparseSetMatType(d, CUSPARSE_MATRIX_TYPE_GENERAL);
  cusparseSetMatIndexBase(d, base ? CUSPARSE_INDEX_BASE_ONE : CUSPARSE_INDEX_BASE_ZERO);
  csrilu02Info_t info;
  cusparseCreateCsrilu02Info(&info);
  const int nnz = (int)A.ci.size();
  int bs = 0;
  if (sizeof(T) == 4)
    cusparseScsrilu02_bufferSize(h, A.m, nnz, d, (float *)dv, drp, dci, info, &bs);
  else
    cusparseDcsrilu02_bufferSize(h, A.m, nnz, d, (double *)dv, drp, dci, info, &bs);
  void *buf;
  cudaMalloc(&buf, bs > 0 ? bs : 1);
  cusparseStatus_t st;
  if (sizeof(T) == 4)
    st = cusparseScsrilu02_analysis(h, A.m, nnz, d, (float *)dv, drp, dci, info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, buf);
  else
    st = cusparseDcsrilu02_analysis(h, A.m, nnz, d, (double *)dv, drp, dci, info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, buf);
  expect(tag, st == CUSPARSE_STATUS_SUCCESS);
  int pos = 0;
  expect(tag, cusparseXcsrilu02_zeroPivot(h, info, &pos) == CUSPARSE_STATUS_SUCCESS && pos == -1);
  if (sizeof(T) == 4)
    st = cusparseScsrilu02(h, A.m, nnz, d, (float *)dv, drp, dci, info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, buf);
  else
    st = cusparseDcsrilu02(h, A.m, nnz, d, (double *)dv, drp, dci, info, CUSPARSE_SOLVE_POLICY_USE_LEVEL, buf);
  expect(tag, st == CUSPARSE_STATUS_SUCCESS);
  expect(tag, cusparseXcsrilu02_zeroPivot(h, info, &pos) == CUSPARSE_STATUS_SUCCESS && pos == -1);
  cudaMemcpy(hv.data(), dv, hv.size() * sizeof(T), cudaMemcpyDeviceToHost);
  std::vector<double> ref = ilu0_host(A0);
  double err = 0;
  for (size_t i = 0; i < ref.size(); ++i) err = std::fmax(err, std::fabs(hv[i] - ref[i]) / (std::fabs(ref[i]) + 1e-3));
  if (!(err < (sizeof(T) == 4 ? 1e-4 : 1e-12))) {
    printf("%s: max rel err %g\n", tag, err);
    bad++;
  }
  cusparseDestroyCsrilu02Info(info);
  cusparseDestroyMatDescr(d);
  cusparseDestroy(h);
  cudaFree(drp); cudaFree(dci); cudaFree(dv); cudaFree(buf);
}

static void zero_pivots() {
  // 3 x 3: row 1 has no diagonal entry (structural); then an exact zero U(1,1)
  for (int structural = 1; structural >= 0; --structural) {
    std::vector<int> rp, ci;
    std::vector<double> v;
    if (structural) {
      rp = {0, 2, 4, 6};
      ci = {0, 1, 0, 2, 1, 2};
      v = {2, 1, 1, 1, 1, 3};
    } else {
      rp = {0, 2, 4, 6};
      ci = {0, 1, 0, 1, 1, 2};
      v = {2, 1, 4, 2, 1, 3};  // U(1,1) = 2 - (4/2)*1 = 0
    }
    int *drp, *dci;
    double *dv;
    cudaMalloc(&drp, rp.size() * sizeof(int));
    cudaMalloc(&dci, ci.size() * sizeof(int));
    cudaMalloc(&dv, v.size() * sizeof(double));
    cudaMemcpy(drp, rp.data(), rp.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dci, ci.data(), ci.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dv, v.data(), v.size() * sizeof(double), cudaMemcpyHostToDevice);
    cusparseHandle_t h;
    cusparseCreate(&h);
    cusparseMatDescr_t d;
    cusparseCreateMatDescr(&d);
    csrilu02Info_t info;
    cusparseCreateCsrilu02Info(&info);
    int bs = 0, pos = -5;
    cusparseDcsrilu02_bufferSize(h, 3, 6, d, dv, drp, dci, info, &bs);
    void *buf;
    cudaMalloc(&buf, bs > 0 ? bs : 1);
    cusparseDcsrilu02_analysis(h, 3, 6, d, dv, drp, dci, info, CUSPARSE_SOLVE_POLICY_NO_LEVEL, buf);
    cusparseStatus_t za = cusparseXcsrilu02_zeroPivot(h, info, &pos);
    if (structural) {
      expect("structural zero pivot", za == CUSPARSE_STATUS_ZERO_PIVOT && pos == 1);
    } else {
      expect("no structural zero", za == CUSPARSE_STATUS_SUCCESS && pos == -1);
      cusparseDcsrilu02(h, 3, 6, d, dv, drp, dci, info, CUSPARSE_SOLVE_POLICY_NO_LEVEL, buf);
      expect("numerical zero pivot", cusparseXcsrilu02_zeroPivot(h, info, &pos) == CUSPARSE_STATUS_ZERO_PIVOT && pos == 1);
    }
    cusparseDestroyCsrilu02Info(info);
    cusparseDestroyMatDescr(d);
    cusparseDestroy(h);
    cudaFree(drp); cudaFree(dci); cudaFree(dv); cudaFree(buf);
  }
}

int main() {
  Csr A = laplacian(23);
  run<double>(A, 0, "D base0");
  run<double>(A, 1, "D base1");
  run<float>(A, 0, "S base0");
  zero_pivots();
  if (bad) {
    printf("FAILED (%d)\n", bad);
    return 1;
  }
  printf("OK\n");
  return 0;
}
