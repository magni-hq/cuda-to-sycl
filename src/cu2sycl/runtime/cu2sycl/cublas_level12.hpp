// cuBLAS level-1 and level-2 routines and double-precision GEMM (real types),
// included by cu2sycl/cublas.hpp.  Straightforward SYCL kernels on the handle's
// stream, following cuBLAS semantics: column-major storage, 1-based index
// results, increments (negative ones walk the vector backwards), alpha/beta and
// results through the handle's pointer mode.
#pragma once
#include <limits>

namespace cu2sycl {
namespace blas {
namespace l12 {
inline sycl::queue &queue_of(const cublasContext *h) { return cu2sycl::stream(h->stream); }
/// A scalar argument: a value (host pointer mode) or a device pointer.
template <class T>
struct sarg {
  T v;
  const T *p;
  T get() const { return p ? *p : v; }
};
template <class T>
inline sarg<T> scalar_arg(const cublasContext *h, const T *x) {
  if (h->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) return {T(0), x};
  return {*x, nullptr};
}
/// element i of a strided vector of n elements (cuBLAS: incx < 0 starts at the far end)
inline long long vidx(long long i, long long n, int inc) { return inc >= 0 ? i * inc : (n - 1 - i) * (long long)(-inc); }
/// Write a reduction result through the pointer mode (host: the call returns with it).
template <class T, class R>
inline cublasStatus_t put_result(const cublasContext *h, sycl::queue &q, const T *dev_tmp, R *result) {
  (void)h;
  q.memcpy(result, dev_tmp, sizeof(R)).wait();   // host or device result alike
  sycl::free(const_cast<T *>(dev_tmp), q);
  return CUBLAS_STATUS_SUCCESS;
}

template <class T>
inline cublasStatus_t gemm(cublasContext *h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                           const T *alpha, const T *A, int lda, long long sA, const T *B, int ldb, long long sB,
                           const T *beta, T *C, int ldc, long long sC, int batch, const T *const *Aa = nullptr,
                           const T *const *Ba = nullptr, T *const *Ca = nullptr) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (m < 0 || n < 0 || k < 0 || batch < 0) return CUBLAS_STATUS_INVALID_VALUE;
  if (m == 0 || n == 0 || batch == 0) return CUBLAS_STATUS_SUCCESS;
  auto al = scalar_arg(h, alpha), be = scalar_arg(h, beta);
  const bool at = ta != CUBLAS_OP_N, bt = tb != CUBLAS_OP_N;
  queue_of(h).parallel_for(sycl::range<3>((size_t)batch, (size_t)n, (size_t)m), [=](sycl::item<3> it) {
    const long long b = it[0], j = it[1], i = it[2];
    const T *a = Aa ? Aa[b] : A + b * sA;
    const T *bb = Ba ? Ba[b] : B + b * sB;
    T *c = Ca ? Ca[b] : C + b * sC;
    T s = T(0);
    for (int l = 0; l < k; ++l)
      s += (at ? a[l + i * (long long)lda] : a[i + l * (long long)lda]) *
           (bt ? bb[j + l * (long long)ldb] : bb[l + j * (long long)ldb]);
    const T bv = be.get();
    T &cij = c[i + j * (long long)ldc];
    cij = bv == T(0) ? al.get() * s : al.get() * s + bv * cij;
  });
  return CUBLAS_STATUS_SUCCESS;
}

template <class T>
inline cublasStatus_t gemv(cublasContext *h, cublasOperation_t t, int m, int n, const T *alpha, const T *A, int lda,
                           const T *x, int incx, const T *beta, T *y, int incy) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (m < 0 || n < 0 || incx == 0 || incy == 0) return CUBLAS_STATUS_INVALID_VALUE;
  const bool tr = t != CUBLAS_OP_N;
  const int rows = tr ? n : m, cols = tr ? m : n;
  if (rows == 0) return CUBLAS_STATUS_SUCCESS;
  auto al = scalar_arg(h, alpha), be = scalar_arg(h, beta);
  queue_of(h).parallel_for(sycl::range<1>((size_t)rows), [=](sycl::id<1> id) {
    const long long r = id[0];
    T s = T(0);
    for (int c = 0; c < cols; ++c)
      s += (tr ? A[c + r * (long long)lda] : A[r + c * (long long)lda]) * x[vidx(c, cols, incx)];
    T &yr = y[vidx(r, rows, incy)];
    const T bv = be.get();
    yr = bv == T(0) ? al.get() * s : al.get() * s + bv * yr;
  });
  return CUBLAS_STATUS_SUCCESS;
}

template <class T>
inline cublasStatus_t dgmm(cublasContext *h, cublasSideMode_t side, int m, int n, const T *A, int lda, const T *x,
                           int incx, T *C, int ldc) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (m < 0 || n < 0) return CUBLAS_STATUS_INVALID_VALUE;
  if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
  const bool left = side == CUBLAS_SIDE_LEFT;
  queue_of(h).parallel_for(sycl::range<2>((size_t)n, (size_t)m), [=](sycl::id<2> id) {
    const long long j = id[0], i = id[1];
    const long long len = left ? m : n, e = left ? i : j;
    const T d = incx == 0 ? x[0] : x[vidx(e, len, incx)];
    C[i + j * (long long)ldc] = A[i + j * (long long)lda] * d;
  });
  return CUBLAS_STATUS_SUCCESS;
}

template <class T>
inline cublasStatus_t geam(cublasContext *h, cublasOperation_t ta, cublasOperation_t tb, int m, int n,
                           const T *alpha, const T *A, int lda, const T *beta, const T *B, int ldb, T *C, int ldc) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (m < 0 || n < 0) return CUBLAS_STATUS_INVALID_VALUE;
  if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
  auto al = scalar_arg(h, alpha), be = scalar_arg(h, beta);
  const bool at = ta != CUBLAS_OP_N, bt = tb != CUBLAS_OP_N;
  queue_of(h).parallel_for(sycl::range<2>((size_t)n, (size_t)m), [=](sycl::id<2> id) {
    const long long j = id[0], i = id[1];
    const T a = al.get(), b = be.get();
    T v = T(0);
    if (a != T(0)) v += a * (at ? A[j + i * (long long)lda] : A[i + j * (long long)lda]);
    if (b != T(0)) v += b * (bt ? B[j + i * (long long)ldb] : B[i + j * (long long)ldb]);
    C[i + j * (long long)ldc] = v;
  });
  return CUBLAS_STATUS_SUCCESS;
}

template <class T>
inline cublasStatus_t axpy(cublasContext *h, int n, const T *alpha, const T *x, int incx, T *y, int incy) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (n <= 0) return CUBLAS_STATUS_SUCCESS;
  auto al = scalar_arg(h, alpha);
  queue_of(h).parallel_for(sycl::range<1>((size_t)n), [=](sycl::id<1> i) {
    y[vidx(i[0], n, incy)] += al.get() * x[vidx(i[0], n, incx)];
  });
  return CUBLAS_STATUS_SUCCESS;
}
template <class T>
inline cublasStatus_t scal(cublasContext *h, int n, const T *alpha, T *x, int incx) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (n <= 0 || incx <= 0) return CUBLAS_STATUS_SUCCESS;
  auto al = scalar_arg(h, alpha);
  queue_of(h).parallel_for(sycl::range<1>((size_t)n), [=](sycl::id<1> i) { x[i[0] * incx] *= al.get(); });
  return CUBLAS_STATUS_SUCCESS;
}
template <class T>
inline cublasStatus_t copy(cublasContext *h, int n, const T *x, int incx, T *y, int incy) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (n <= 0) return CUBLAS_STATUS_SUCCESS;
  queue_of(h).parallel_for(sycl::range<1>((size_t)n), [=](sycl::id<1> i) {
    y[vidx(i[0], n, incy)] = x[vidx(i[0], n, incx)];
  });
  return CUBLAS_STATUS_SUCCESS;
}
template <class T>
inline cublasStatus_t swap(cublasContext *h, int n, T *x, int incx, T *y, int incy) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (n <= 0) return CUBLAS_STATUS_SUCCESS;
  queue_of(h).parallel_for(sycl::range<1>((size_t)n), [=](sycl::id<1> i) {
    T &a = x[vidx(i[0], n, incx)], &b = y[vidx(i[0], n, incy)];
    const T t = a;
    a = b;
    b = t;
  });
  return CUBLAS_STATUS_SUCCESS;
}

/// dot / nrm2 / asum: a SYCL reduction into device memory, then the result
/// through the pointer mode.
template <int KIND, class T>
inline cublasStatus_t reduce(cublasContext *h, int n, const T *x, int incx, const T *y, int incy, T *result) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (!result) return CUBLAS_STATUS_INVALID_VALUE;
  auto &q = queue_of(h);
  T *tmp = sycl::malloc_device<T>(1, q);
  q.memset(tmp, 0, sizeof(T));
  if (n > 0 && (KIND == 0 || incx > 0)) {
    q.submit([&](sycl::handler &cgh) {
      cgh.parallel_for(sycl::range<1>((size_t)n), sycl::reduction(tmp, sycl::plus<T>()), [=](sycl::id<1> i, auto &acc) {
        const T a = x[KIND == 0 ? vidx(i[0], n, incx) : i[0] * incx];
        if constexpr (KIND == 0) acc += a * y[vidx(i[0], n, incy)];
        else if constexpr (KIND == 1) acc += a * a;
        else acc += sycl::fabs(a);
      });
    });
  }
  if constexpr (KIND == 1) q.single_task([=] { *tmp = sycl::sqrt(*tmp); });
  return put_result(h, q, tmp, result);
}
/// iamax / iamin: 1-based index of the first element of largest / smallest |x|
template <bool MAX, class T>
inline cublasStatus_t iamaxmin(cublasContext *h, int n, const T *x, int incx, int *result) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (!result) return CUBLAS_STATUS_INVALID_VALUE;
  auto &q = queue_of(h);
  T *best = sycl::malloc_device<T>(1, q);
  int *idx = sycl::malloc_device<int>(1, q);
  const int zero = 0;
  q.memcpy(idx, &zero, sizeof(int)).wait();
  if (n > 0 && incx > 0) {
    const T init = MAX ? T(0) : std::numeric_limits<T>::infinity();
    q.memcpy(best, &init, sizeof(T)).wait();
    q.submit([&](sycl::handler &cgh) {
      if constexpr (MAX)
        cgh.parallel_for(sycl::range<1>((size_t)n), sycl::reduction(best, sycl::maximum<T>()),
                         [=](sycl::id<1> i, auto &acc) { acc.combine(sycl::fabs(x[i[0] * incx])); });
      else
        cgh.parallel_for(sycl::range<1>((size_t)n), sycl::reduction(best, sycl::minimum<T>()),
                         [=](sycl::id<1> i, auto &acc) { acc.combine(sycl::fabs(x[i[0] * incx])); });
    });
    const int big = n + 1;
    q.memcpy(idx, &big, sizeof(int)).wait();
    q.submit([&](sycl::handler &cgh) {
      cgh.parallel_for(sycl::range<1>((size_t)n), sycl::reduction(idx, sycl::minimum<int>()), [=](sycl::id<1> i, auto &acc) {
        if (sycl::fabs(x[i[0] * incx]) == *best) acc.combine((int)i[0] + 1);
      });
    });
  }
  q.memcpy(result, idx, sizeof(int)).wait();
  sycl::free(best, q);
  sycl::free(idx, q);
  return CUBLAS_STATUS_SUCCESS;
}
}  // namespace l12
}  // namespace blas
}  // namespace cu2sycl

#define CU2SYCL_BLAS_V2(NAME, ARGS, CALL)                                         \
  inline cublasStatus_t NAME ARGS { return CALL; }                                \
  inline cublasStatus_t NAME##_v2 ARGS { return CALL; }
#define CU2SYCL_BLAS_SD(PFX_S, PFX_D, REST, ARGS_T, CALL_T)                        \
  CU2SYCL_BLAS_V2(cublas##PFX_S##REST, ARGS_T(float), CALL_T)                     \
  CU2SYCL_BLAS_V2(cublas##PFX_D##REST, ARGS_T(double), CALL_T)

#define CU2SYCL_A_GEMM(T) (cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,    \
                           const T *alpha, const T *A, int lda, const T *B, int ldb, const T *beta, T *C, int ldc)
CU2SYCL_BLAS_V2(cublasDgemm, CU2SYCL_A_GEMM(double),
                cu2sycl::blas::l12::gemm(h, ta, tb, m, n, k, alpha, A, lda, 0, B, ldb, 0, beta, C, ldc, 0, 1))
inline cublasStatus_t cublasDgemmStridedBatched(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m,
                                                int n, int k, const double *alpha, const double *A, int lda,
                                                long long sA, const double *B, int ldb, long long sB,
                                                const double *beta, double *C, int ldc, long long sC, int batch) {
  return cu2sycl::blas::l12::gemm(h, ta, tb, m, n, k, alpha, A, lda, sA, B, ldb, sB, beta, C, ldc, sC, batch);
}
inline cublasStatus_t cublasDgemmBatched(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n,
                                         int k, const double *alpha, const double *const Aarray[], int lda,
                                         const double *const Barray[], int ldb, const double *beta,
                                         double *const Carray[], int ldc, int batch) {
  return cu2sycl::blas::l12::gemm<double>(h, ta, tb, m, n, k, alpha, nullptr, lda, 0, nullptr, ldb, 0, beta, nullptr,
                                          ldc, 0, batch, Aarray, Barray, Carray);
}
#define CU2SYCL_A_GEMV(T) (cublasHandle_t h, cublasOperation_t t, int m, int n, const T *alpha, const T *A, int lda, \
                           const T *x, int incx, const T *beta, T *y, int incy)
CU2SYCL_BLAS_SD(S, D, gemv, CU2SYCL_A_GEMV,
                cu2sycl::blas::l12::gemv(h, t, m, n, alpha, A, lda, x, incx, beta, y, incy))
#define CU2SYCL_A_DGMM(T) (cublasHandle_t h, cublasSideMode_t side, int m, int n, const T *A, int lda, const T *x, \
                           int incx, T *C, int ldc)
CU2SYCL_BLAS_SD(S, D, dgmm, CU2SYCL_A_DGMM, cu2sycl::blas::l12::dgmm(h, side, m, n, A, lda, x, incx, C, ldc))
#define CU2SYCL_A_GEAM(T) (cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n,             \
                           const T *alpha, const T *A, int lda, const T *beta, const T *B, int ldb, T *C, int ldc)
CU2SYCL_BLAS_SD(S, D, geam, CU2SYCL_A_GEAM,
                cu2sycl::blas::l12::geam(h, ta, tb, m, n, alpha, A, lda, beta, B, ldb, C, ldc))
#define CU2SYCL_A_AXPY(T) (cublasHandle_t h, int n, const T *alpha, const T *x, int incx, T *y, int incy)
CU2SYCL_BLAS_SD(S, D, axpy, CU2SYCL_A_AXPY, cu2sycl::blas::l12::axpy(h, n, alpha, x, incx, y, incy))
#define CU2SYCL_A_SCAL(T) (cublasHandle_t h, int n, const T *alpha, T *x, int incx)
CU2SYCL_BLAS_SD(S, D, scal, CU2SYCL_A_SCAL, cu2sycl::blas::l12::scal(h, n, alpha, x, incx))
#define CU2SYCL_A_COPY(T) (cublasHandle_t h, int n, const T *x, int incx, T *y, int incy)
CU2SYCL_BLAS_SD(S, D, copy, CU2SYCL_A_COPY, cu2sycl::blas::l12::copy(h, n, x, incx, y, incy))
#define CU2SYCL_A_SWAP(T) (cublasHandle_t h, int n, T *x, int incx, T *y, int incy)
CU2SYCL_BLAS_SD(S, D, swap, CU2SYCL_A_SWAP, cu2sycl::blas::l12::swap(h, n, x, incx, y, incy))
#define CU2SYCL_A_DOT(T) (cublasHandle_t h, int n, const T *x, int incx, const T *y, int incy, T *result)
CU2SYCL_BLAS_SD(S, D, dot, CU2SYCL_A_DOT, cu2sycl::blas::l12::reduce<0>(h, n, x, incx, y, incy, result))
#define CU2SYCL_A_NRM(T) (cublasHandle_t h, int n, const T *x, int incx, T *result)
CU2SYCL_BLAS_SD(S, D, nrm2, CU2SYCL_A_NRM, cu2sycl::blas::l12::reduce<1>(h, n, x, incx, x, incx, result))
CU2SYCL_BLAS_SD(S, D, asum, CU2SYCL_A_NRM, cu2sycl::blas::l12::reduce<2>(h, n, x, incx, x, incx, result))
#define CU2SYCL_A_IAM(T) (cublasHandle_t h, int n, const T *x, int incx, int *result)
CU2SYCL_BLAS_V2(cublasIsamax, CU2SYCL_A_IAM(float), cu2sycl::blas::l12::iamaxmin<true>(h, n, x, incx, result))
CU2SYCL_BLAS_V2(cublasIdamax, CU2SYCL_A_IAM(double), cu2sycl::blas::l12::iamaxmin<true>(h, n, x, incx, result))
CU2SYCL_BLAS_V2(cublasIsamin, CU2SYCL_A_IAM(float), cu2sycl::blas::l12::iamaxmin<false>(h, n, x, incx, result))
CU2SYCL_BLAS_V2(cublasIdamin, CU2SYCL_A_IAM(double), cu2sycl::blas::l12::iamaxmin<false>(h, n, x, incx, result))
#undef CU2SYCL_A_GEMM
#undef CU2SYCL_A_GEMV
#undef CU2SYCL_A_DGMM
#undef CU2SYCL_A_GEAM
#undef CU2SYCL_A_AXPY
#undef CU2SYCL_A_SCAL
#undef CU2SYCL_A_COPY
#undef CU2SYCL_A_SWAP
#undef CU2SYCL_A_DOT
#undef CU2SYCL_A_NRM
#undef CU2SYCL_A_IAM
#undef CU2SYCL_BLAS_SD
#undef CU2SYCL_BLAS_V2
