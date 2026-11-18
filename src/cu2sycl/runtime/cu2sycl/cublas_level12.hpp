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

// ---------------------------------------------------------------------------
// cublasDotEx: real 16F / 16BF / 32F / 64F vectors, accumulated in the
// execution type, stored as the result type.
// ---------------------------------------------------------------------------
namespace cu2sycl {
namespace blas {
namespace l12 {
template <class X, class E, class R>
inline cublasStatus_t dot_ex(cublasContext *h, int n, const void *xv, int incx, const void *yv, int incy, void *rv) {
  auto &q = queue_of(h);
  const X *x = static_cast<const X *>(xv);
  const X *y = static_cast<const X *>(yv);
  E *acc = sycl::malloc_device<E>(1, q);
  R *res = sycl::malloc_device<R>(1, q);
  q.memset(acc, 0, sizeof(E));
  if (n > 0) {
    q.submit([&](sycl::handler &cgh) {
      cgh.parallel_for(sycl::range<1>((size_t)n), sycl::reduction(acc, sycl::plus<E>()), [=](sycl::id<1> i, auto &a) {
        a += static_cast<E>(x[vidx(i[0], n, incx)]) * static_cast<E>(y[vidx(i[0], n, incy)]);
      });
    });
  }
  q.single_task([=] { *res = static_cast<R>(*acc); });
  q.wait();
  sycl::free(acc, q);
  return put_result(h, q, res, static_cast<R *>(rv));
}
}  // namespace l12
}  // namespace blas
}  // namespace cu2sycl

inline cublasStatus_t cublasDotEx(cublasHandle_t h, int n, const void *x, cudaDataType_t xType, int incx,
                                  const void *y, cudaDataType_t yType, int incy, void *result,
                                  cudaDataType_t resultType, cudaDataType_t executionType) {
  using namespace cu2sycl::blas::l12;
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (!x || !y || !result || xType != yType) return CUBLAS_STATUS_INVALID_VALUE;
  using H = sycl::half;
  using B = sycl::ext::oneapi::bfloat16;
  if (xType == CUDA_R_32F && executionType == CUDA_R_32F && resultType == CUDA_R_32F)
    return dot_ex<float, float, float>(h, n, x, incx, y, incy, result);
  if (xType == CUDA_R_64F && executionType == CUDA_R_64F && resultType == CUDA_R_64F)
    return dot_ex<double, double, double>(h, n, x, incx, y, incy, result);
  if (xType == CUDA_R_16F && executionType == CUDA_R_32F && resultType == CUDA_R_16F)
    return dot_ex<H, float, H>(h, n, x, incx, y, incy, result);
  if (xType == CUDA_R_16F && executionType == CUDA_R_32F && resultType == CUDA_R_32F)
    return dot_ex<H, float, float>(h, n, x, incx, y, incy, result);
  if (xType == CUDA_R_16BF && executionType == CUDA_R_32F && resultType == CUDA_R_16BF)
    return dot_ex<B, float, B>(h, n, x, incx, y, incy, result);
  if (xType == CUDA_R_16BF && executionType == CUDA_R_32F && resultType == CUDA_R_32F)
    return dot_ex<B, float, float>(h, n, x, incx, y, incy, result);
  return CUBLAS_STATUS_NOT_SUPPORTED;
}
inline cublasStatus_t cublasDotcEx(cublasHandle_t h, int n, const void *x, cudaDataType_t xType, int incx,
                                   const void *y, cudaDataType_t yType, int incy, void *result,
                                   cudaDataType_t resultType, cudaDataType_t executionType) {
  return cublasDotEx(h, n, x, xType, incx, y, yType, incy, result, resultType, executionType);  // real types
}

// ---------------------------------------------------------------------------
// cublasGemmGroupedBatchedEx: one batched GEMM per group (each group its own
// shapes, transposes and host scalars; the pointer arrays run across groups).
// ---------------------------------------------------------------------------
inline cublasStatus_t cublasGemmGroupedBatchedEx(
    cublasHandle_t h, const cublasOperation_t transa_array[], const cublasOperation_t transb_array[],
    const int m_array[], const int n_array[], const int k_array[], const void *alpha_array,
    const void *const Aarray[], cudaDataType_t Atype, const int lda_array[], const void *const Barray[],
    cudaDataType_t Btype, const int ldb_array[], const void *beta_array, void *const Carray[],
    cudaDataType_t Ctype, const int ldc_array[], int group_count, const int group_size[],
    cublasComputeType_t computeType) {
  using namespace cu2sycl::blas::detail;
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (group_count < 0) return CUBLAS_STATUS_INVALID_VALUE;
  const std::size_t sz = elem_size(scalar_type_of((int)computeType));
  long long off = 0;
  for (int g = 0; g < group_count; ++g) {
    const cublasStatus_t s = cublasGemmBatchedEx(
        h, transa_array[g], transb_array[g], m_array[g], n_array[g], k_array[g],
        static_cast<const char *>(alpha_array) + g * sz, Aarray + off, Atype, lda_array[g], Barray + off, Btype,
        ldb_array[g], static_cast<const char *>(beta_array) + g * sz, Carray + off, Ctype, ldc_array[g],
        group_size[g], computeType);
    if (s != CUBLAS_STATUS_SUCCESS) return s;
    off += group_size[g];
  }
  return CUBLAS_STATUS_SUCCESS;
}

// ---------------------------------------------------------------------------
// cublas{S,D}getrfBatched: LU with partial pivoting (LAPACK getrf: P[i] is the
// 1-based row swapped with row i, info = i + 1 at the first zero pivot), one
// work-item per n x n column-major matrix.  P == nullptr: no pivoting.
// ---------------------------------------------------------------------------
namespace cu2sycl {
namespace blas {
namespace l12 {
template <class T>
inline cublasStatus_t getrf_batched(cublasContext *h, int n, T *const A[], int lda, int *P, int *info, int batch) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (n < 0 || lda < (n > 1 ? n : 1) || batch < 0 || !info) return CUBLAS_STATUS_INVALID_VALUE;
  if (batch == 0) return CUBLAS_STATUS_SUCCESS;
  queue_of(h).parallel_for(sycl::range<1>((std::size_t)batch), [=](sycl::id<1> id) {
    const int b = (int)id[0];
    T *a = A[b];
    int *piv = P ? P + (long long)b * n : nullptr;
    int bad = 0;
    for (int j = 0; j < n; ++j) {
      int p = j;
      if (piv) {
        T best = sycl::fabs(a[j + (long long)j * lda]);
        for (int i = j + 1; i < n; ++i) {
          const T v = sycl::fabs(a[i + (long long)j * lda]);
          if (v > best) { best = v; p = i; }
        }
        piv[j] = p + 1;
        if (p != j)
          for (int c = 0; c < n; ++c) {
            const T t = a[j + (long long)c * lda];
            a[j + (long long)c * lda] = a[p + (long long)c * lda];
            a[p + (long long)c * lda] = t;
          }
      }
      const T d = a[j + (long long)j * lda];
      if (d == T(0)) {
        if (!bad) bad = j + 1;
        continue;
      }
      for (int i = j + 1; i < n; ++i) a[i + (long long)j * lda] /= d;
      for (int c = j + 1; c < n; ++c) {
        const T u = a[j + (long long)c * lda];
        if (u != T(0))
          for (int i = j + 1; i < n; ++i) a[i + (long long)c * lda] -= a[i + (long long)j * lda] * u;
      }
    }
    info[b] = bad;
  });
  return CUBLAS_STATUS_SUCCESS;
}
}  // namespace l12
}  // namespace blas
}  // namespace cu2sycl
inline cublasStatus_t cublasSgetrfBatched(cublasHandle_t h, int n, float *const A[], int lda, int *P, int *info,
                                          int batchSize) {
  return cu2sycl::blas::l12::getrf_batched(h, n, A, lda, P, info, batchSize);
}
inline cublasStatus_t cublasDgetrfBatched(cublasHandle_t h, int n, double *const A[], int lda, int *P, int *info,
                                          int batchSize) {
  return cu2sycl::blas::l12::getrf_batched(h, n, A, lda, P, info, batchSize);
}
