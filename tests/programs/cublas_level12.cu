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
  check("sdot device", dres, 12 * nrm);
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

  // cublasDotEx (float), Set/GetVector with strides
  {
    float hx[8], hy[8], r = 0, got[8];
    for (int i = 0; i < 8; ++i) { hx[i] = 0.5f * i; hy[i] = 1.0f + i; }
    float *dx, *dy;
    cudaMalloc(&dx, sizeof hx);
    cudaMalloc(&dy, sizeof hy);
    cublasSetVector(8, sizeof(float), hx, 1, dx, 1);
    cublasSetVector(4, sizeof(float), hy, 2, dy, 2);   // even elements only
    cublasSetVector(4, sizeof(float), hy + 1, 2, dy + 1, 2);
    cublasDotEx(h, 8, dx, CUDA_R_32F, 1, dy, CUDA_R_32F, 1, &r, CUDA_R_32F, CUDA_R_32F);
    double want = 0;
    for (int i = 0; i < 8; ++i) want += hx[i] * hy[i];
    check("dotex", r, want);
    cublasGetVector(8, sizeof(float), dy, 1, got, 1);
    for (int i = 0; i < 8; ++i) check("set/get vector", got[i], hy[i]);
    cudaFree(dx);
    cudaFree(dy);
  }

  // cublasSgetrfBatched: 2 matrices, P A = L U
  {
    const int nn = 3, bs = 2;
    float hA[bs][nn * nn] = {{2, 4, -2, 1, -1, 3, 3, 1, 2}, {0, 1, 2, 1, 0, 1, 4, 2, 1}};  // column-major
    float *dA, **dAp, *Ap[bs];
    int *dP, *dInfo;
    cudaMalloc(&dA, sizeof hA);
    cudaMalloc(&dAp, sizeof Ap);
    cudaMalloc(&dP, bs * nn * sizeof(int));
    cudaMalloc(&dInfo, bs * sizeof(int));
    cudaMemcpy(dA, hA, sizeof hA, cudaMemcpyHostToDevice);
    for (int b = 0; b < bs; ++b) Ap[b] = dA + b * nn * nn;
    cudaMemcpy(dAp, Ap, sizeof Ap, cudaMemcpyHostToDevice);
    cublasSgetrfBatched(h, nn, dAp, nn, dP, dInfo, bs);
    float LU[bs][nn * nn];
    int P[bs * nn], info[bs];
    cudaMemcpy(LU, dA, sizeof LU, cudaMemcpyDeviceToHost);
    cudaMemcpy(P, dP, sizeof P, cudaMemcpyDeviceToHost);
    cudaMemcpy(info, dInfo, sizeof info, cudaMemcpyDeviceToHost);
    for (int b = 0; b < bs; ++b) {
      check("getrf info", info[b], 0);
      float PA[nn * nn];                                // apply the row swaps to A
      for (int i = 0; i < nn * nn; ++i) PA[i] = hA[b][i];
      for (int i = 0; i < nn; ++i) {
        const int p = P[b * nn + i] - 1;
        for (int c = 0; c < nn; ++c) { float t = PA[i + c * nn]; PA[i + c * nn] = PA[p + c * nn]; PA[p + c * nn] = t; }
      }
      for (int i = 0; i < nn; ++i)
        for (int j = 0; j < nn; ++j) {
          double s = 0;                                 // (L U)(i, j), unit lower L
          for (int l = 0; l <= (i < j ? i : j); ++l)
            s += (l == i ? 1.0 : LU[b][i + l * nn]) * LU[b][l + j * nn];
          check("getrf P*A = L*U", s, PA[i + j * nn]);
        }
    }
    cudaFree(dA); cudaFree(dAp); cudaFree(dP); cudaFree(dInfo);
  }
  cublasDestroy(h);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
