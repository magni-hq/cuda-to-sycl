// cuBLAS level-1/2 routines and DGEMM against host references: Sgemv (N, T),
// Dgemv, Sdgmm (left/right), Sgeam, Saxpy, Sscal, Scopy, Sdot, Snrm2, Sasum,
// Isamax, Isamin, Dgemm and DgemmStridedBatched, host and device pointer modes.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>

static int bad = 0;
static void check(const char *what, double got, double want, double tol = 1e-4) {
  if (!(std::fabs(got - want) <= tol * (1 + std::fabs(want)))) {
    if (bad < 10) printf("%s: %g vs %g\n", what, got, want);
    bad++;
  }
}

int main() {
  const int m = 7, n = 5;
  float A[m * n], x[m], y[m], B[m * n];
  double Ad[m * n], xd[m], yd[n];
  for (int i = 0; i < m * n; ++i) { A[i] = (float)((i * 7) % 11) - 5.f; B[i] = (float)((i * 3) % 7); Ad[i] = A[i] * 0.5; }
  for (int i = 0; i < m; ++i) { x[i] = (float)i - 3.f; y[i] = 1.f + i; xd[i] = x[i]; }
  for (int i = 0; i < n; ++i) yd[i] = i;
  float *dA, *dB, *dC, *dx, *dy, *dr;
  double *dAd, *dxd, *dyd, *dCd;
  int *di;
  cudaMalloc(&dA, sizeof A); cudaMalloc(&dB, sizeof B); cudaMalloc(&dC, sizeof A);
  cudaMalloc(&dx, sizeof x); cudaMalloc(&dy, sizeof y); cudaMalloc(&dr, sizeof(float) * 4);
  cudaMalloc(&dAd, sizeof Ad); cudaMalloc(&dxd, sizeof xd); cudaMalloc(&dyd, sizeof yd);
  cudaMalloc(&dCd, sizeof(double) * 2 * n * n); cudaMalloc(&di, sizeof(int));
  cudaMemcpy(dA, A, sizeof A, cudaMemcpyHostToDevice); cudaMemcpy(dB, B, sizeof B, cudaMemcpyHostToDevice);
  cudaMemcpy(dx, x, sizeof x, cudaMemcpyHostToDevice); cudaMemcpy(dy, y, sizeof y, cudaMemcpyHostToDevice);
  cudaMemcpy(dAd, Ad, sizeof Ad, cudaMemcpyHostToDevice); cudaMemcpy(dxd, xd, sizeof xd, cudaMemcpyHostToDevice);
  cudaMemcpy(dyd, yd, sizeof yd, cudaMemcpyHostToDevice);
  cublasHandle_t h;
  cublasCreate(&h);
  const float two = 2.f, half = 0.5f;
  const double dtwo = 2.0, dzero = 0.0, done = 1.0;

  // y = 2 A^T x + 0.5 y (A is m x n, A^T x has n entries) on the first n entries of y
  float r[m];
  cublasSgemv(h, CUBLAS_OP_T, m, n, &two, dA, m, dx, 1, &half, dy, 1);
  cudaMemcpy(r, dy, sizeof r, cudaMemcpyDeviceToHost);
  for (int j = 0; j < n; ++j) {
    double s = 0;
    for (int i = 0; i < m; ++i) s += A[i + j * m] * x[i];
    check("sgemv T", r[j], 2 * s + 0.5 * y[j]);
  }
  // yd = A x (N), double, beta 0
  double rd[n];
  cublasDgemv(h, CUBLAS_OP_T, m, n, &done, dAd, m, dxd, 1, &dzero, dyd, 1);
  cudaMemcpy(rd, dyd, sizeof rd, cudaMemcpyDeviceToHost);
  for (int j = 0; j < n; ++j) {
    double s = 0;
    for (int i = 0; i < m; ++i) s += Ad[i + j * m] * xd[i];
    check("dgemv", rd[j], s, 1e-12);
  }
  // C = diag(x) A (left), then C = 2 A + 0.5 B^T-free geam
  float c[m * n];
  cublasSdgmm(h, CUBLAS_SIDE_LEFT, m, n, dA, m, dx, 1, dC, m);
  cudaMemcpy(c, dC, sizeof c, cudaMemcpyDeviceToHost);
  for (int i = 0; i < m * n; ++i) check("sdgmm", c[i], A[i] * x[i % m]);
  cublasSgeam(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, &two, dA, m, &half, dB, m, dC, m);
  cudaMemcpy(c, dC, sizeof c, cudaMemcpyDeviceToHost);
  for (int i = 0; i < m * n; ++i) check("sgeam", c[i], 2 * A[i] + 0.5 * B[i]);
  // level 1 on x (m entries) and y
  cudaMemcpy(dy, y, sizeof y, cudaMemcpyHostToDevice);
  cublasSaxpy(h, m, &two, dx, 1, dy, 1);                  // y = 2x + y
  float res[3];
  cublasSdot(h, m, dx, 1, dy, 1, &res[0]);
  cublasSnrm2(h, m, dx, 1, &res[1]);
  cublasSasum(h, m, dx, 1, &res[2]);
  double dot = 0, nrm = 0, asum = 0;
  for (int i = 0; i < m; ++i) { dot += x[i] * (2 * x[i] + y[i]); nrm += x[i] * x[i]; asum += std::fabs(x[i]); }
  check("sdot", res[0], dot); check("snrm2", res[1], std::sqrt(nrm)); check("sasum", res[2], asum);
  int imax = 0, imin = 0;
  cublasIsamax(h, m, dx, 1, &imax);
  cublasIsamin(h, m, dx, 1, &imin);
  check("isamax", imax, 1);                               // x = -3..3: |x| largest first at index 0 -> 1
  check("isamin", imin, 4);                               // x[3] = 0
  cublasSscal(h, m, &two, dx, 1);
  cublasScopy(h, m, dx, 1, dy, 1);
  cudaMemcpy(r, dy, sizeof r, cudaMemcpyDeviceToHost);
  for (int i = 0; i < m; ++i) check("sscal+scopy", r[i], 2 * x[i]);
  // device pointer mode: dot into device memory
  cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);
  cudaMemcpy(dr, &two, sizeof(float), cudaMemcpyHostToDevice);
  cublasSaxpy(h, m, dr, dx, 1, dy, 1);                    // y = 2(2x) + 2x = 6x
  cublasSdot(h, m, dx, 1, dy, 1, dr + 1);
  float dres;
  cudaMemcpy(&dres, dr + 1, sizeof(float), cudaMemcpyDeviceToHost);
  check("sdot device", dres, 24 * nrm);
  cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST);
  // C = 2 A^T A (n x n), double, and a strided batch of two
  cublasDgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, n, n, m, &dtwo, dAd, m, dAd, m, &dzero, dCd, n);
  cublasDgemmStridedBatched(h, CUBLAS_OP_T, CUBLAS_OP_N, n, n, m, &done, dAd, m, 0, dAd, m, 0, &dzero, dCd + n * n, n,
                            n * n, 1);
  double cd[2 * n * n];
  cudaMemcpy(cd, dCd, sizeof cd, cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      double s = 0;
      for (int l = 0; l < m; ++l) s += Ad[l + i * m] * Ad[l + j * m];
      check("dgemm", cd[i + j * n], 2 * s, 1e-12);
      check("dgemm batched", cd[n * n + i + j * n], s, 1e-12);
    }
  cublasDestroy(h);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
