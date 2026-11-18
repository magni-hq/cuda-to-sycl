// cu2sycl/cublas_legacy.hpp — the legacy cuBLAS API (<cublas.h>).
//
// cublasInit / cublasShutdown / cublasGetError / cublasAlloc / cublasFree and
// the handle-less level-1/2/3 routines ('cublasSgemm('N', 'N', m, n, k, alpha,
// ...)', scalars by value, results returned) on top of the cublas_v2 subset.
// All of them use one process-wide handle on the default stream with host
// pointer mode, as the legacy API does; errors are kept for cublasGetError.
#pragma once

#include "cu2sycl/cublas.hpp"
#include "cu2sycl/cucomplex.hpp"   // cublas.h brings cuComplex.h along

typedef cublasStatus_t cublasStatus;

namespace cu2sycl {
namespace blas {
namespace legacy {
inline cublasHandle_t &handle_slot() {
  static cublasHandle_t h = nullptr;
  return h;
}
inline cublasStatus_t &last_error() {
  static thread_local cublasStatus_t s = CUBLAS_STATUS_SUCCESS;
  return s;
}
inline cublasHandle_t handle() {
  cublasHandle_t &h = handle_slot();
  if (!h) cublasCreate(&h);
  return h;
}
inline void note(cublasStatus_t s) {
  if (s != CUBLAS_STATUS_SUCCESS) last_error() = s;
}
inline cublasOperation_t op(char c) {
  switch (c) {
    case 't': case 'T': return CUBLAS_OP_T;
    case 'c': case 'C': return CUBLAS_OP_C;
    default: return CUBLAS_OP_N;
  }
}
}  // namespace legacy
}  // namespace blas
}  // namespace cu2sycl

inline cublasStatus_t cublasInit() {
  cu2sycl::blas::legacy::handle();
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasShutdown() {
  cublasHandle_t &h = cu2sycl::blas::legacy::handle_slot();
  if (h) {
    cu2sycl::default_queue().wait();
    cublasDestroy(h);
    h = nullptr;
  }
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasGetError() {
  const cublasStatus_t s = cu2sycl::blas::legacy::last_error();
  cu2sycl::blas::legacy::last_error() = CUBLAS_STATUS_SUCCESS;
  return s;
}
inline cublasStatus_t cublasAlloc(int n, int elemSize, void **devicePtr) {
  if (n <= 0 || elemSize <= 0) return CUBLAS_STATUS_INVALID_VALUE;
  return cu2sycl::malloc_device(reinterpret_cast<char **>(devicePtr),
                                static_cast<std::size_t>(n) * static_cast<std::size_t>(elemSize),
                                cu2sycl::default_queue()) == 0
             ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_ALLOC_FAILED;
}
inline cublasStatus_t cublasFree(void *devicePtr) {
  if (devicePtr) cu2sycl::usm_free(devicePtr, cu2sycl::default_queue());
  return CUBLAS_STATUS_SUCCESS;
}

#define CU2SYCL_LEGACY_SD(T, S, s)                                                                         \
  inline void cublas##S##gemm(char ta, char tb, int m, int n, int k, T alpha, const T *A, int lda,      \
                              const T *B, int ldb, T beta, T *C, int ldc) {                             \
    namespace L = cu2sycl::blas::legacy;                                                                \
    L::note(cublas##S##gemm(L::handle(), L::op(ta), L::op(tb), m, n, k, &alpha, A, lda, B, ldb, &beta,  \
                            C, ldc));                                                                   \
  }                                                                                                     \
  inline void cublas##S##gemv(char t, int m, int n, T alpha, const T *A, int lda, const T *x, int incx, \
                              T beta, T *y, int incy) {                                                 \
    namespace L = cu2sycl::blas::legacy;                                                                \
    L::note(cublas##S##gemv(L::handle(), L::op(t), m, n, &alpha, A, lda, x, incx, &beta, y, incy));     \
  }                                                                                                     \
  inline void cublas##S##axpy(int n, T alpha, const T *x, int incx, T *y, int incy) {                   \
    namespace L = cu2sycl::blas::legacy;                                                                \
    L::note(cublas##S##axpy(L::handle(), n, &alpha, x, incx, y, incy));                                 \
  }                                                                                                     \
  inline void cublas##S##scal(int n, T alpha, T *x, int incx) {                                         \
    namespace L = cu2sycl::blas::legacy;                                                                \
    L::note(cublas##S##scal(L::handle(), n, &alpha, x, incx));                                          \
  }                                                                                                     \
  inline void cublas##S##copy(int n, const T *x, int incx, T *y, int incy) {                            \
    namespace L = cu2sycl::blas::legacy;                                                                \
    L::note(cublas##S##copy(L::handle(), n, x, incx, y, incy));                                         \
  }                                                                                                     \
  inline void cublas##S##swap(int n, T *x, int incx, T *y, int incy) {                                  \
    namespace L = cu2sycl::blas::legacy;                                                                \
    L::note(cublas##S##swap(L::handle(), n, x, incx, y, incy));                                         \
  }                                                                                                     \
  inline T cublas##S##dot(int n, const T *x, int incx, const T *y, int incy) {                          \
    namespace L = cu2sycl::blas::legacy;                                                                \
    T r = 0;                                                                                            \
    L::note(cublas##S##dot(L::handle(), n, x, incx, y, incy, &r));                                      \
    return r;                                                                                           \
  }                                                                                                     \
  inline T cublas##S##nrm2(int n, const T *x, int incx) {                                               \
    namespace L = cu2sycl::blas::legacy;                                                                \
    T r = 0;                                                                                            \
    L::note(cublas##S##nrm2(L::handle(), n, x, incx, &r));                                              \
    return r;                                                                                           \
  }                                                                                                     \
  inline T cublas##S##asum(int n, const T *x, int incx) {                                               \
    namespace L = cu2sycl::blas::legacy;                                                                \
    T r = 0;                                                                                            \
    L::note(cublas##S##asum(L::handle(), n, x, incx, &r));                                              \
    return r;                                                                                           \
  }                                                                                                     \
  inline int cublasI##s##amax(int n, const T *x, int incx) {                                            \
    namespace L = cu2sycl::blas::legacy;                                                                \
    int r = 0;                                                                                          \
    L::note(cublasI##s##amax(L::handle(), n, x, incx, &r));                                             \
    return r;                                                                                           \
  }                                                                                                     \
  inline int cublasI##s##amin(int n, const T *x, int incx) {                                            \
    namespace L = cu2sycl::blas::legacy;                                                                \
    int r = 0;                                                                                          \
    L::note(cublasI##s##amin(L::handle(), n, x, incx, &r));                                             \
    return r;                                                                                           \
  }

CU2SYCL_LEGACY_SD(float, S, s)
CU2SYCL_LEGACY_SD(double, D, d)
#undef CU2SYCL_LEGACY_SD
