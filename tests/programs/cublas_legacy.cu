// The legacy cuBLAS API (cublas.h): cublasInit/Shutdown, cublasAlloc/Free,
// Set/GetMatrix, handle-less Sgemm/Dgemm/Sgemv with scalars by value, Saxpy,
// Sdot/Snrm2/Isamax returning their results, and cublasGetError.
#include <cmath>
#include <cstdio>
#include "cublas.h"

static int bad = 0;
static void check(const char *what, double got, double want, double tol = 1e-4) {
  if (!(std::fabs(got - want) <= tol * (1 + std::fabs(want)))) {
    if (bad < 10) printf("%s: %g vs %g\n", what, got, want);
    bad++;
  }
}

int main() {
  const int m = 3, n = 2, k = 4;
  float A[m * k], B[k * n], C[m * n];
  double Ad[m * k], Bd[k * n], Cd[m * n];
  for (int i = 0; i < m * k; ++i) { A[i] = (float)(i % 5) - 2.f; Ad[i] = 0.5 * A[i]; }
  for (int i = 0; i < k * n; ++i) { B[i] = (float)(i % 3) + 1.f; Bd[i] = B[i]; }
  if (cublasInit() != CUBLAS_STATUS_SUCCESS) bad++;
  float *dA, *dB, *dC;
  double *dAd, *dBd, *dCd;
  cublasAlloc(m * k, sizeof(float), (void **)&dA);
  cublasAlloc(k * n, sizeof(float), (void **)&dB);
  cublasAlloc(m * n, sizeof(float), (void **)&dC);
  cublasAlloc(m * k, sizeof(double), (void **)&dAd);
  cublasAlloc(k * n, sizeof(double), (void **)&dBd);
  cublasAlloc(m * n, sizeof(double), (void **)&dCd);
  cublasSetMatrix(m, k, sizeof(float), A, m, dA, m);
  cublasSetMatrix(k, n, sizeof(float), B, k, dB, k);
  cublasSetMatrix(m, k, sizeof(double), Ad, m, dAd, m);
  cublasSetMatrix(k, n, sizeof(double), Bd, k, dBd, k);

  cublasSgemm('N', 'n', m, n, k, 2.0f, dA, m, dB, k, 0.0f, dC, m);   // C = 2 A B
  cublasDgemm('n', 'N', m, n, k, 1.0, dAd, m, dBd, k, 0.0, dCd, m);
  cublasGetMatrix(m, n, sizeof(float), dC, m, C, m);
  cublasGetMatrix(m, n, sizeof(double), dCd, m, Cd, m);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      double s = 0, sd = 0;
      for (int l = 0; l < k; ++l) { s += A[i + l * m] * B[l + j * k]; sd += Ad[i + l * m] * Bd[l + j * k]; }
      check("sgemm", C[i + j * m], 2 * s);
      check("dgemm", Cd[i + j * m], sd, 1e-12);
    }

  // y = A^T x (k entries) with x = first column of B... use a fresh x of m entries
  float x[m] = {1.f, -2.f, 3.f}, y[k];
  float *dx, *dy;
  cublasAlloc(m, sizeof(float), (void **)&dx);
  cublasAlloc(k, sizeof(float), (void **)&dy);
  cublasSetVector(m, sizeof(float), x, 1, dx, 1);
  cublasSgemv('T', m, k, 1.0f, dA, m, dx, 1, 0.0f, dy, 1);
  cublasGetVector(k, sizeof(float), dy, 1, y, 1);
  for (int j = 0; j < k; ++j) {
    double s = 0;
    for (int i = 0; i < m; ++i) s += A[i + j * m] * x[i];
    check("sgemv T", y[j], s);
  }
  cublasSaxpy(m, 2.0f, dx, 1, dx, 1);                  // x = 3 x
  const float dot = cublasSdot(m, dx, 1, dx, 1);       // 9 |x|^2 = 126
  const float nrm = cublasSnrm2(m, dx, 1);             // 3 sqrt(14)
  const int imax = cublasIsamax(m, dx, 1);             // |9| at index 2 -> 3
  check("saxpy+sdot", dot, 126.0);
  check("snrm2", nrm, 3 * std::sqrt(14.0));
  check("isamax", imax, 3);
  if (cublasGetError() != CUBLAS_STATUS_SUCCESS) bad++;

  cublasFree(dA); cublasFree(dB); cublasFree(dC);
  cublasFree(dAd); cublasFree(dBd); cublasFree(dCd);
  cublasFree(dx); cublasFree(dy);
  cublasShutdown();
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
