// cuBLAS dense routines against host references: Dgemm (all transposes,
// padded leading dimensions, shapes that are not tile multiples, beta == 0 not
// reading C, device pointer mode), DgemmStridedBatched / DgemmBatched,
// GemmEx / GemmStridedBatchedEx / GemmBatchedEx with CUDA_R_64F and
// CUBLAS_COMPUTE_64F, S/D gemv (N and T, tall, wide, negative increments),
// S/D syrk (both triangles, both transposes), S/D trsm (every side / fill /
// transpose / diagonal combination, the unreferenced triangle filled with NaN)
// and S/D trmm (out of place and in place).
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

static int failures = 0;
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
  printf("line %d: status %d\n", __LINE__, (int)s_); ++failures; } } while (0)

static unsigned seed = 12345u;
static double drand() { seed = seed * 1664525u + 1013904223u; return ((seed >> 9) & 0xffff) / 32768.0 - 1.0; }

template <class T>
static T *to_dev(const std::vector<T> &h) {
  T *d = nullptr;
  cudaMalloc(&d, h.size() * sizeof(T) + 8);
  cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
  return d;
}
template <class T>
static std::vector<T> from_dev(const T *d, size_t n) {
  std::vector<T> h(n);
  cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
  return h;
}
template <class T>
static std::vector<T> rnd(size_t n) {
  std::vector<T> v(n);
  for (auto &x : v) x = (T)drand();
  return v;
}
template <class T> static double tol_of() { return sizeof(T) == 4 ? 2e-4 : 1e-11; }

// |got - want| <= tol (1 + scale): scale is the sum of |terms| of the entry
static bool near(double got, double want, double scale, double tol) {
  return std::fabs(got - want) <= tol * (1.0 + scale);
}
static int reported = 0;
static void fail(const char *what, int i, int j, double got, double want) {
  if (reported++ < 20) printf("%s: (%d,%d) got %.10g want %.10g\n", what, i, j, got, want);
  ++failures;
}

// overloads: S / D
static cublasStatus_t xgemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                            const double *al, const double *A, int lda, const double *B, int ldb, const double *be,
                            double *C, int ldc) {
  return cublasDgemm(h, ta, tb, m, n, k, al, A, lda, B, ldb, be, C, ldc);
}
static cublasStatus_t xgemv(cublasHandle_t h, cublasOperation_t t, int m, int n, const float *al, const float *A,
                            int lda, const float *x, int incx, const float *be, float *y, int incy) {
  return cublasSgemv(h, t, m, n, al, A, lda, x, incx, be, y, incy);
}
static cublasStatus_t xgemv(cublasHandle_t h, cublasOperation_t t, int m, int n, const double *al, const double *A,
                            int lda, const double *x, int incx, const double *be, double *y, int incy) {
  return cublasDgemv(h, t, m, n, al, A, lda, x, incx, be, y, incy);
}
static cublasStatus_t xsyrk(cublasHandle_t h, cublasFillMode_t u, cublasOperation_t t, int n, int k, const float *al,
                            const float *A, int lda, const float *be, float *C, int ldc) {
  return cublasSsyrk(h, u, t, n, k, al, A, lda, be, C, ldc);
}
static cublasStatus_t xsyrk(cublasHandle_t h, cublasFillMode_t u, cublasOperation_t t, int n, int k, const double *al,
                            const double *A, int lda, const double *be, double *C, int ldc) {
  return cublasDsyrk(h, u, t, n, k, al, A, lda, be, C, ldc);
}
static cublasStatus_t xtrsm(cublasHandle_t h, cublasSideMode_t s, cublasFillMode_t u, cublasOperation_t t,
                            cublasDiagType_t d, int m, int n, const float *al, const float *A, int lda, float *B,
                            int ldb) {
  return cublasStrsm(h, s, u, t, d, m, n, al, A, lda, B, ldb);
}
static cublasStatus_t xtrsm(cublasHandle_t h, cublasSideMode_t s, cublasFillMode_t u, cublasOperation_t t,
                            cublasDiagType_t d, int m, int n, const double *al, const double *A, int lda, double *B,
                            int ldb) {
  return cublasDtrsm(h, s, u, t, d, m, n, al, A, lda, B, ldb);
}
static cublasStatus_t xtrmm(cublasHandle_t h, cublasSideMode_t s, cublasFillMode_t u, cublasOperation_t t,
                            cublasDiagType_t d, int m, int n, const float *al, const float *A, int lda,
                            const float *B, int ldb, float *C, int ldc) {
  return cublasStrmm(h, s, u, t, d, m, n, al, A, lda, B, ldb, C, ldc);
}
static cublasStatus_t xtrmm(cublasHandle_t h, cublasSideMode_t s, cublasFillMode_t u, cublasOperation_t t,
                            cublasDiagType_t d, int m, int n, const double *al, const double *A, int lda,
                            const double *B, int ldb, double *C, int ldc) {
  return cublasDtrmm(h, s, u, t, d, m, n, al, A, lda, B, ldb, C, ldc);
}

// C = alpha op(A) op(B) + beta C (host, double); scale gets sum |alpha a b| + |beta c|
static void ref_gemm(bool ta, bool tb, int m, int n, int k, double alpha, const double *A, int lda, const double *B,
                     int ldb, double beta, const double *C0, int ldc, std::vector<double> &R, std::vector<double> &S) {
  R.assign((size_t)ldc * n, 0.0);
  S.assign((size_t)ldc * n, 0.0);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      double acc = 0, sc = 0;
      for (int l = 0; l < k; ++l) {
        const double a = ta ? A[l + (size_t)i * lda] : A[i + (size_t)l * lda];
        const double b = tb ? B[j + (size_t)l * ldb] : B[l + (size_t)j * ldb];
        acc += a * b;
        sc += std::fabs(a * b);
      }
      double c = alpha * acc, s = std::fabs(alpha) * sc;
      if (beta != 0) { c += beta * C0[i + (size_t)j * ldc]; s += std::fabs(beta * C0[i + (size_t)j * ldc]); }
      R[i + (size_t)j * ldc] = c;
      S[i + (size_t)j * ldc] = s;
    }
}

static void test_dgemm(cublasHandle_t h) {
  const int shapes[][3] = {{1, 1, 1}, {7, 5, 3}, {64, 64, 64}, {65, 130, 67}, {129, 33, 200}, {200, 190, 1}, {3, 70, 0}};
  const cublasOperation_t ops[2] = {CUBLAS_OP_N, CUBLAS_OP_T};
  for (auto &sh : shapes)
    for (int ta = 0; ta < 2; ++ta)
      for (int tb = 0; tb < 2; ++tb)
        for (int bz = 0; bz < 2; ++bz) {
          const int m = sh[0], n = sh[1], k = sh[2];
          const int ra = ta ? k : m, ca = ta ? m : k, rb = tb ? n : k, cb = tb ? k : n;
          const int lda = ra + 3, ldb = rb + 1, ldc = m + 2;
          auto A = rnd<double>((size_t)lda * (ca > 0 ? ca : 1)), B = rnd<double>((size_t)ldb * (cb > 0 ? cb : 1));
          auto C = rnd<double>((size_t)ldc * n);
          if (bz) for (auto &c : C) c = NAN;  // beta == 0: C must not be read
          const double alpha = 1.5, beta = bz ? 0.0 : -0.75;
          std::vector<double> R, S;
          ref_gemm(ta, tb, m, n, k, alpha, A.data(), lda, B.data(), ldb, beta, C.data(), ldc, R, S);
          double *dA = to_dev(A), *dB = to_dev(B), *dC = to_dev(C);
          CB(xgemm(h, ops[ta], ops[tb], m, n, k, &alpha, dA, lda, dB, ldb, &beta, dC, ldc));
          auto G = from_dev(dC, C.size());
          for (int j = 0; j < n; ++j)
            for (int i = 0; i < ldc; ++i) {
              const size_t e = i + (size_t)j * ldc;
              if (i >= m) {
                if (!(G[e] == C[e] || (std::isnan(G[e]) && std::isnan(C[e])))) fail("dgemm pad", i, j, G[e], C[e]);
              } else if (!near(G[e], R[e], S[e], 1e-12)) {
                fail("dgemm", i, j, G[e], R[e]);
              }
            }
          cudaFree(dA); cudaFree(dB); cudaFree(dC);
        }
}

// batched / Ex / device pointer mode on one shape
static void test_dgemm_batched(cublasHandle_t h) {
  const int m = 70, n = 45, k = 33, batch = 3;
  const int lda = k, ldb = n, ldc = m;  // A^T, B^T
  const long long sA = (long long)lda * m + 5, sB = (long long)ldb * k + 7, sC = (long long)ldc * n + 3;
  auto A = rnd<double>(sA * batch), B = rnd<double>(sB * batch), C = rnd<double>(sC * batch);
  const double alpha = 0.5, beta = 2.0;
  std::vector<std::vector<double>> R(batch), S(batch);
  for (int b = 0; b < batch; ++b)
    ref_gemm(true, true, m, n, k, alpha, A.data() + b * sA, lda, B.data() + b * sB, ldb, beta, C.data() + b * sC, ldc,
             R[b], S[b]);
  double *dA = to_dev(A), *dB = to_dev(B), *dC = to_dev(C);
  auto check = [&](const char *what) {
    auto G = from_dev(dC, C.size());
    for (int b = 0; b < batch; ++b)
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) {
          const size_t e = i + (size_t)j * ldc;
          if (!near(G[b * sC + e], R[b][e], S[b][e], 1e-12)) fail(what, i, j, G[b * sC + e], R[b][e]);
        }
    cudaMemcpy(dC, C.data(), C.size() * sizeof(double), cudaMemcpyHostToDevice);
  };
  CB(cublasDgemmStridedBatched(h, CUBLAS_OP_T, CUBLAS_OP_T, m, n, k, &alpha, dA, lda, sA, dB, ldb, sB, &beta, dC, ldc,
                               sC, batch));
  check("dgemm strided");
  CB(cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_T, m, n, k, &alpha, dA, CUDA_R_64F, lda, sA, dB, CUDA_R_64F,
                                ldb, sB, &beta, dC, CUDA_R_64F, ldc, sC, batch, CUBLAS_COMPUTE_64F,
                                CUBLAS_GEMM_DEFAULT));
  check("gemm strided ex 64f");
  const double *pa[batch], *pb[batch];
  double *pc[batch];
  for (int b = 0; b < batch; ++b) { pa[b] = dA + b * sA; pb[b] = dB + b * sB; pc[b] = dC + b * sC; }
  const double **dpa, **dpb;
  double **dpc;
  cudaMalloc(&dpa, sizeof pa); cudaMalloc(&dpb, sizeof pb); cudaMalloc(&dpc, sizeof pc);
  cudaMemcpy(dpa, pa, sizeof pa, cudaMemcpyHostToDevice);
  cudaMemcpy(dpb, pb, sizeof pb, cudaMemcpyHostToDevice);
  cudaMemcpy(dpc, pc, sizeof pc, cudaMemcpyHostToDevice);
  CB(cublasDgemmBatched(h, CUBLAS_OP_T, CUBLAS_OP_T, m, n, k, &alpha, dpa, lda, dpb, ldb, &beta, dpc, ldc, batch));
  check("dgemm batched");
  CB(cublasGemmBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_T, m, n, k, &alpha, (const void *const *)dpa, CUDA_R_64F, lda,
                         (const void *const *)dpb, CUDA_R_64F, ldb, &beta, (void *const *)dpc, CUDA_R_64F, ldc, batch,
                         CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT));
  check("gemm batched ex 64f");
  // single GemmEx and device pointer mode: batch 0 only
  CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_T, m, n, k, &alpha, dA, CUDA_R_64F, lda, dB, CUDA_R_64F, ldb, &beta, dC,
                  CUDA_R_64F, ldc, CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT));
  double *dsc;
  cudaMalloc(&dsc, 2 * sizeof(double));
  const double sc[2] = {alpha, beta};
  cudaMemcpy(dsc, sc, sizeof sc, cudaMemcpyHostToDevice);
  {
    auto G = from_dev(dC, (size_t)sC);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < m; ++i) {
        const size_t e = i + (size_t)j * ldc;
        if (!near(G[e], R[0][e], S[0][e], 1e-12)) fail("gemm ex 64f", i, j, G[e], R[0][e]);
      }
    cudaMemcpy(dC, C.data(), C.size() * sizeof(double), cudaMemcpyHostToDevice);
  }
  cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);
  CB(cublasDgemmStridedBatched(h, CUBLAS_OP_T, CUBLAS_OP_T, m, n, k, dsc, dA, lda, sA, dB, ldb, sB, dsc + 1, dC, ldc,
                               sC, batch));
  cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST);
  check("dgemm device scalars");
  cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dsc); cudaFree(dpa); cudaFree(dpb); cudaFree(dpc);
}

template <class T>
static void test_gemv(cublasHandle_t h) {
  const int shapes[][4] = {  // m, n, incx, incy
      {1, 1, 1, 1}, {5, 7, 1, 1}, {300, 257, 1, 1}, {20000, 3, 1, 1}, {3, 20000, 1, 1}, {1000, 900, -2, 3},
      {64, 9000, 2, -1}, {9000, 40, 1, 1}};
  for (auto &sh : shapes)
    for (int t = 0; t < 2; ++t)
      for (int bz = 0; bz < 2; ++bz) {
        const int m = sh[0], n = sh[1], incx = sh[2], incy = sh[3], lda = m + 1;
        const int lx = t ? m : n, ly = t ? n : m;
        const int aix = incx < 0 ? -incx : incx, aiy = incy < 0 ? -incy : incy;
        auto A = rnd<T>((size_t)lda * n), x = rnd<T>((size_t)lx * aix), y = rnd<T>((size_t)ly * aiy);
        if (bz) for (auto &v : y) v = NAN;
        const T alpha = (T)0.75, beta = bz ? (T)0 : (T)-1.25;
        auto xi = [&](int i) { return incx > 0 ? (size_t)i * incx : (size_t)(lx - 1 - i) * aix; };
        auto yi = [&](int i) { return incy > 0 ? (size_t)i * incy : (size_t)(ly - 1 - i) * aiy; };
        T *dA = to_dev(A), *dx = to_dev(x), *dy = to_dev(y);
        CB(xgemv(h, t ? CUBLAS_OP_T : CUBLAS_OP_N, m, n, &alpha, dA, lda, dx, incx, &beta, dy, incy));
        auto G = from_dev(dy, y.size());
        for (int r = 0; r < ly; ++r) {
          double s = 0, sc = 0;
          for (int c = 0; c < lx; ++c) {
            const double a = t ? A[c + (size_t)r * lda] : A[r + (size_t)c * lda];
            s += a * x[xi(c)];
            sc += std::fabs(a * x[xi(c)]);
          }
          double want = alpha * s, scale = std::fabs(alpha) * sc;
          if (!bz) { want += beta * y[yi(r)]; scale += std::fabs(beta * y[yi(r)]); }
          if (!near(G[yi(r)], want, scale, tol_of<T>())) fail(sizeof(T) == 4 ? "sgemv" : "dgemv", r, t, G[yi(r)], want);
        }
        cudaFree(dA); cudaFree(dx); cudaFree(dy);
      }
}

template <class T>
static void test_syrk(cublasHandle_t h) {
  const int shapes[][2] = {{1, 1}, {37, 50}, {64, 64}, {130, 70}, {70, 1}};
  for (auto &sh : shapes)
    for (int up = 0; up < 2; ++up)
      for (int t = 0; t < 2; ++t)
        for (int bz = 0; bz < 2; ++bz) {
          const int n = sh[0], k = sh[1];
          const int ra = t ? k : n, lda = ra + 2, ldc = n + 1;
          auto A = rnd<T>((size_t)lda * (t ? n : k)), C = rnd<T>((size_t)ldc * n);
          auto C0 = C;
          for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
              if (bz && (up ? i <= j : i >= j)) C[i + (size_t)j * ldc] = NAN;  // in the triangle: not read
          const T alpha = (T)0.7, beta = bz ? (T)0 : (T)0.3;
          T *dA = to_dev(A), *dC = to_dev(C);
          CB(xsyrk(h, up ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER, t ? CUBLAS_OP_T : CUBLAS_OP_N, n, k,
                   &alpha, dA, lda, &beta, dC, ldc));
          auto G = from_dev(dC, C.size());
          for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
              const size_t e = i + (size_t)j * ldc;
              if (!(up ? i <= j : i >= j)) {  // other triangle untouched
                if (G[e] != C[e]) fail("syrk untouched", i, j, G[e], C[e]);
                continue;
              }
              double s = 0, sc = 0;
              for (int l = 0; l < k; ++l) {
                const double a = t ? A[l + (size_t)i * lda] : A[i + (size_t)l * lda];
                const double b = t ? A[l + (size_t)j * lda] : A[j + (size_t)l * lda];
                s += a * b;
                sc += std::fabs(a * b);
              }
              double want = alpha * s, scale = std::fabs(alpha) * sc;
              if (!bz) { want += beta * C0[e]; scale += std::fabs(beta * C0[e]); }
              if (!near(G[e], want, scale, tol_of<T>())) fail(sizeof(T) == 4 ? "ssyrk" : "dsyrk", i, j, G[e], want);
            }
          cudaFree(dA); cudaFree(dC);
        }
}

// a well-conditioned triangular na x na matrix; the other triangle (and the
// diagonal when unit) is NaN, which cuBLAS must not reference
template <class T>
static std::vector<T> tri_matrix(int na, int lda, bool upper, bool unit) {
  std::vector<T> A((size_t)lda * na);
  for (int j = 0; j < na; ++j)
    for (int i = 0; i < lda; ++i) {
      T v = (T)(drand() / na);
      if (i == j) v = unit ? (T)NAN : (T)(1.5 + 0.5 * drand());
      else if (i < na && (upper ? i > j : i < j)) v = (T)NAN;
      A[i + (size_t)j * lda] = v;
    }
  return A;
}
// op(A)(r, c) of the triangular matrix with its stored triangle / unit diagonal
template <class T>
static double opA(const std::vector<T> &A, int lda, bool upper, bool tr, bool unit, int r, int c) {
  const int i = tr ? c : r, j = tr ? r : c;
  if (i == j) return unit ? 1.0 : (double)A[i + (size_t)j * lda];
  if (upper ? i > j : i < j) return 0.0;
  return A[i + (size_t)j * lda];
}

template <class T>
static void test_trsm_trmm(cublasHandle_t h) {
  const int shapes[][2] = {{1, 1}, {37, 50}, {130, 70}, {64, 129}, {200, 150}};
  for (auto &sh : shapes)
    for (int side = 0; side < 2; ++side)
      for (int up = 0; up < 2; ++up)
        for (int tr = 0; tr < 2; ++tr)
          for (int un = 0; un < 2; ++un) {
            const int m = sh[0], n = sh[1], na = side ? n : m, lda = na + 3, ldb = m + 2;
            auto A = tri_matrix<T>(na, lda, up, un);
            auto B = rnd<T>((size_t)ldb * n);
            const T alpha = (T)1.25;
            const cublasSideMode_t sm = side ? CUBLAS_SIDE_RIGHT : CUBLAS_SIDE_LEFT;
            const cublasFillMode_t fm = up ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
            const cublasOperation_t om = tr ? CUBLAS_OP_T : CUBLAS_OP_N;
            const cublasDiagType_t dm = un ? CUBLAS_DIAG_UNIT : CUBLAS_DIAG_NON_UNIT;
            auto op = [&](int r, int c) { return opA(A, lda, up, tr, un, r, c); };
            // trsm: compare op(A) X (or X op(A)) with alpha B
            T *dA = to_dev(A), *dB = to_dev(B);
            CB(xtrsm(h, sm, fm, om, dm, m, n, &alpha, dA, lda, dB, ldb));
            auto X = from_dev(dB, B.size());
            for (int j = 0; j < n; ++j)
              for (int i = 0; i < m; ++i) {
                double s = 0, sc = 0;
                for (int p = 0; p < na; ++p) {
                  const double v = side ? X[i + (size_t)p * ldb] * op(p, j) : op(i, p) * X[p + (size_t)j * ldb];
                  s += v;
                  sc += std::fabs(v);
                }
                const double want = alpha * B[i + (size_t)j * ldb];
                if (!near(s, want, sc, 20 * tol_of<T>())) fail(sizeof(T) == 4 ? "strsm" : "dtrsm", i, j, s, want);
              }
            // trmm out of place (ldc != ldb), then in place (C = B)
            const int ldc = m + 5;
            std::vector<double> R((size_t)m * n), S((size_t)m * n);
            for (int j = 0; j < n; ++j)
              for (int i = 0; i < m; ++i) {
                double s = 0, sc = 0;
                for (int p = 0; p < na; ++p) {
                  const double v = side ? B[i + (size_t)p * ldb] * op(p, j) : op(i, p) * B[p + (size_t)j * ldb];
                  s += v;
                  sc += std::fabs(v);
                }
                R[i + (size_t)j * m] = alpha * s;
                S[i + (size_t)j * m] = std::fabs(alpha) * sc;
              }
            cudaMemcpy(dB, B.data(), B.size() * sizeof(T), cudaMemcpyHostToDevice);
            std::vector<T> C((size_t)ldc * n, (T)NAN);
            T *dC = to_dev(C);
            CB(xtrmm(h, sm, fm, om, dm, m, n, &alpha, dA, lda, dB, ldb, dC, ldc));
            auto G = from_dev(dC, C.size());
            CB(xtrmm(h, sm, fm, om, dm, m, n, &alpha, dA, lda, dB, ldb, dB, ldb));
            auto G2 = from_dev(dB, B.size());
            for (int j = 0; j < n; ++j)
              for (int i = 0; i < m; ++i) {
                const double want = R[i + (size_t)j * m], scale = S[i + (size_t)j * m];
                if (!near(G[i + (size_t)j * ldc], want, scale, tol_of<T>()))
                  fail(sizeof(T) == 4 ? "strmm" : "dtrmm", i, j, G[i + (size_t)j * ldc], want);
                if (!near(G2[i + (size_t)j * ldb], want, scale, tol_of<T>()))
                  fail(sizeof(T) == 4 ? "strmm in place" : "dtrmm in place", i, j, G2[i + (size_t)j * ldb], want);
              }
            cudaFree(dA); cudaFree(dB); cudaFree(dC);
          }
}

// trsm with alpha in device memory
static void test_trsm_device_alpha(cublasHandle_t h) {
  const int m = 90, n = 20, lda = m, ldb = m;
  auto A = tri_matrix<double>(m, lda, false, false);
  auto B = rnd<double>((size_t)ldb * n);
  const double alpha = -2.0;
  double *dA = to_dev(A), *dB = to_dev(B), *dal;
  cudaMalloc(&dal, sizeof(double));
  cudaMemcpy(dal, &alpha, sizeof alpha, cudaMemcpyHostToDevice);
  cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);
  CB(cublasDtrsm(h, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, m, n, dal, dA, lda,
                 dB, ldb));
  cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST);
  auto X = from_dev(dB, B.size());
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i) {
      double s = 0, sc = 0;
      for (int p = 0; p <= i; ++p) {
        const double v = opA(A, lda, false, false, false, i, p) * X[p + (size_t)j * ldb];
        s += v;
        sc += std::fabs(v);
      }
      if (!near(s, alpha * B[i + (size_t)j * ldb], sc, 1e-10)) fail("dtrsm device alpha", i, j, s, alpha * B[i + (size_t)j * ldb]);
    }
  cudaFree(dA); cudaFree(dB); cudaFree(dal);
}

int main() {
  cublasHandle_t h;
  if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { printf("FAIL create\n"); return 1; }
  cudaStream_t s;
  cudaStreamCreate(&s);
  cublasSetStream(h, s);
  test_dgemm(h);
  test_dgemm_batched(h);
  test_gemv<float>(h);
  test_gemv<double>(h);
  test_syrk<float>(h);
  test_syrk<double>(h);
  test_trsm_trmm<float>(h);
  test_trsm_trmm<double>(h);
  test_trsm_device_alpha(h);
  cudaDeviceSynchronize();
  cublasDestroy(h);
  cudaStreamDestroy(s);
  if (failures) { printf("FAIL (%d)\n", failures); return 1; }
  printf("OK\n");
  return 0;
}
