// cu2sycl/cusolver.hpp — dense cuSOLVER (cusolverDn*) subset in plain SYCL.
//
// Replaces <cusolverDn.h> and <cusolver_common.h>.  Like the real header it
// brings the cuBLAS enums along (cublasFillMode_t, cublasOperation_t,
// cublasSideMode_t) by including cu2sycl/cublas.hpp.
//
//   handles     cusolverDnCreate / Destroy / SetStream / GetStream
//   Cholesky    cusolverDn{S,D}potrf(_bufferSize), {S,D}potrs,
//               {S,D}potrfBatched, {S,D}potrsBatched
//   LU          cusolverDn{S,D}getrf(_bufferSize) (devIpiv may be NULL: no
//               pivoting), {S,D}getrs (CUBLAS_OP_N / T / C)
//   QR          cusolverDn{S,D}geqrf(_bufferSize), {S,D}orgqr(_bufferSize),
//               {S,D}ormqr(_bufferSize) (left / right, N / T)
//   eigen       cusolverDn{S,D}syevd(_bufferSize) (cyclic parallel Jacobi;
//               eigenvalues ascending, eigenvectors in A with
//               CUSOLVER_EIG_MODE_VECTOR)
//
// Semantics are LAPACK's: column-major storage, only the `uplo` triangle is
// read (potrf / syevd), devInfo / infoArray are written to device memory
// (0 = success, k = leading minor k not positive definite / U(k,k) exactly
// zero, < 0 = invalid argument -i), ipiv is 1-based.  Work is enqueued on
// the handle's stream without blocking the host.
//
// Implementation: one work-group per matrix runs an unblocked right-looking
// algorithm in global memory with work-group barriers between steps
// (reductions via sycl::reduce_over_group).  This targets the small and
// moderate sizes of typical programs (n up to a few hundred), not peak
// throughput for large single matrices.
#pragma once

#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "cu2sycl/runtime.hpp"
#include "cu2sycl/cublas.hpp"

#define CUSOLVER_VER_MAJOR 11
#define CUSOLVER_VER_MINOR 7
#define CUSOLVER_VER_PATCH 0
#define CUSOLVER_VER_BUILD 0
#define CUSOLVER_VERSION (CUSOLVER_VER_MAJOR * 1000 + CUSOLVER_VER_MINOR * 100 + CUSOLVER_VER_PATCH)

typedef enum {
  CUSOLVER_STATUS_SUCCESS = 0,
  CUSOLVER_STATUS_NOT_INITIALIZED = 1,
  CUSOLVER_STATUS_ALLOC_FAILED = 2,
  CUSOLVER_STATUS_INVALID_VALUE = 3,
  CUSOLVER_STATUS_ARCH_MISMATCH = 4,
  CUSOLVER_STATUS_MAPPING_ERROR = 5,
  CUSOLVER_STATUS_EXECUTION_FAILED = 6,
  CUSOLVER_STATUS_INTERNAL_ERROR = 7,
  CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED = 8,
  CUSOLVER_STATUS_NOT_SUPPORTED = 9,
  CUSOLVER_STATUS_ZERO_PIVOT = 10,
  CUSOLVER_STATUS_INVALID_LICENSE = 11,
  CUSOLVER_STATUS_IRS_PARAMS_NOT_INITIALIZED = 12,
  CUSOLVER_STATUS_IRS_PARAMS_INVALID = 13,
  CUSOLVER_STATUS_IRS_PARAMS_INVALID_PREC = 14,
  CUSOLVER_STATUS_IRS_PARAMS_INVALID_REFINE = 15,
  CUSOLVER_STATUS_IRS_PARAMS_INVALID_MAXITER = 16,
  CUSOLVER_STATUS_IRS_INTERNAL_ERROR = 20,
  CUSOLVER_STATUS_IRS_NOT_SUPPORTED = 21,
  CUSOLVER_STATUS_IRS_OUT_OF_RANGE = 22,
  CUSOLVER_STATUS_IRS_NRHS_NOT_SUPPORTED_FOR_REFINE_GMRES = 23,
  CUSOLVER_STATUS_IRS_INFOS_NOT_INITIALIZED = 25,
  CUSOLVER_STATUS_IRS_INFOS_NOT_DESTROYED = 26,
  CUSOLVER_STATUS_IRS_MATRIX_SINGULAR = 30,
  CUSOLVER_STATUS_INVALID_WORKSPACE = 31
} cusolverStatus_t;

typedef enum { CUSOLVER_EIG_TYPE_1 = 1, CUSOLVER_EIG_TYPE_2 = 2, CUSOLVER_EIG_TYPE_3 = 3 } cusolverEigType_t;
typedef enum { CUSOLVER_EIG_MODE_NOVECTOR = 0, CUSOLVER_EIG_MODE_VECTOR = 1 } cusolverEigMode_t;

struct cusolverDnContext {
  sycl::queue *stream = nullptr;  // nullptr: the default stream
};
typedef cusolverDnContext *cusolverDnHandle_t;

namespace cu2sycl {
namespace solver {

using i64 = long long;

inline sycl::queue &queue_of(cusolverDnHandle_t h) { return cu2sycl::stream(h->stream); }

inline int wg_size(sycl::queue &q, int want) {
  const std::size_t mx = q.get_device().get_info<sycl::info::device::max_work_group_size>();
  return (int)std::min<std::size_t>((std::size_t)want, mx);
}

template <class F>
inline cusolverStatus_t guarded(F &&f) {
  try {
    f();
  } catch (sycl::exception const &) {
    return CUSOLVER_STATUS_EXECUTION_FAILED;
  }
  return CUSOLVER_STATUS_SUCCESS;
}

/// launch `groups` work-groups of `wg` items, f(nd_item, group index)
template <class F>
inline void launch(sycl::queue &q, i64 groups, int wg, F f) {
  q.parallel_for(sycl::nd_range<1>(sycl::range<1>((std::size_t)(groups * wg)), sycl::range<1>((std::size_t)wg)),
                 [=](sycl::nd_item<1> it) { f(it, (i64)it.get_group(0)); });
}

inline void bar(sycl::nd_item<1> &it) { sycl::group_barrier(it.get_group()); }

// ---------------------------------------------------------------------------
// Cholesky.  The factor is addressed through its lower view L(i, j), i >= j:
// A(i, j) for uplo = lower, A(j, i) for uplo = upper (A = U^T U, L = U^T).
// ---------------------------------------------------------------------------
template <class T>
struct lview {
  T *A;
  i64 lda;
  bool upper;
  T &operator()(i64 i, i64 j) const { return upper ? A[j + i * lda] : A[i + j * lda]; }
};

template <class T>
inline void potrf_body(sycl::nd_item<1> &it, lview<T> L, int n, int *info) {
  const int lid = (int)it.get_local_id(0), ls = (int)it.get_local_range(0);
  int bad = 0;
  for (int k = 0; k < n; ++k) {
    const T d = L(k, k);
    bar(it);
    if (!(d > T(0))) {
      bad = k + 1;
      break;
    }
    const T r = sycl::sqrt(d);
    if (lid == 0) L(k, k) = r;
    for (int i = k + 1 + lid; i < n; i += ls) L(i, k) /= r;
    bar(it);
    const i64 m = n - k - 1;
    for (i64 e = lid; e < m * m; e += ls) {
      const i64 jj = e / m, ii = e - jj * m;
      if (ii >= jj) L(k + 1 + ii, k + 1 + jj) -= L(k + 1 + ii, k) * L(k + 1 + jj, k);
    }
    bar(it);
  }
  if (lid == 0 && info) *info = bad;
}

/// solve L L^T X = B in place (B n x nrhs, ldb)
template <class T>
inline void potrs_body(sycl::nd_item<1> &it, lview<T> L, int n, int nrhs, T *B, i64 ldb) {
  const int lid = (int)it.get_local_id(0), ls = (int)it.get_local_range(0);
  for (int k = 0; k < n; ++k) {  // L Y = B
    for (int c = lid; c < nrhs; c += ls) B[k + c * ldb] /= L(k, k);
    bar(it);
    const i64 m = n - k - 1;
    for (i64 e = lid; e < m * nrhs; e += ls) {
      const i64 c = e / m, i = k + 1 + (e - c * m);
      B[i + c * ldb] -= L(i, k) * B[k + c * ldb];
    }
    bar(it);
  }
  for (int k = n - 1; k >= 0; --k) {  // L^T X = Y
    for (int c = lid; c < nrhs; c += ls) B[k + c * ldb] /= L(k, k);
    bar(it);
    const i64 m = k;
    for (i64 e = lid; e < m * nrhs; e += ls) {
      const i64 c = e / m, i = e - c * m;
      B[i + c * ldb] -= L(k, i) * B[k + c * ldb];
    }
    bar(it);
  }
}

template <class T>
inline cusolverStatus_t potrf(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, T *A, int lda, int *info) {
  if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (n < 0 || lda < std::max(1, n) || (uplo != CUBLAS_FILL_MODE_LOWER && uplo != CUBLAS_FILL_MODE_UPPER))
    return CUSOLVER_STATUS_INVALID_VALUE;
  return guarded([&] {
    sycl::queue &q = queue_of(h);
    const int wg = wg_size(q, 512);
    lview<T> L{A, lda, uplo == CUBLAS_FILL_MODE_UPPER};
    launch(q, 1, wg, [=](sycl::nd_item<1> it, i64) { potrf_body(it, L, n, info); });
  });
}

template <class T>
inline cusolverStatus_t potrf_batched(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, T *const *Aarray, int lda,
                                      int *info, int batch) {
  if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (n < 0 || lda < std::max(1, n) || batch < 0 ||
      (uplo != CUBLAS_FILL_MODE_LOWER && uplo != CUBLAS_FILL_MODE_UPPER))
    return CUSOLVER_STATUS_INVALID_VALUE;
  if (batch == 0) return CUSOLVER_STATUS_SUCCESS;
  return guarded([&] {
    sycl::queue &q = queue_of(h);
    const int wg = wg_size(q, 256);
    const bool up = uplo == CUBLAS_FILL_MODE_UPPER;
    launch(q, batch, wg, [=](sycl::nd_item<1> it, i64 b) {
      lview<T> L{Aarray[b], lda, up};
      potrf_body(it, L, n, info ? info + b : nullptr);
    });
  });
}

template <class T>
inline cusolverStatus_t potrs(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, int nrhs, const T *A, int lda,
                              T *B, int ldb, int *info) {
  if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (n < 0 || nrhs < 0 || lda < std::max(1, n) || ldb < std::max(1, n) ||
      (uplo != CUBLAS_FILL_MODE_LOWER && uplo != CUBLAS_FILL_MODE_UPPER))
    return CUSOLVER_STATUS_INVALID_VALUE;
  return guarded([&] {
    sycl::queue &q = queue_of(h);
    const int wg = wg_size(q, 512);
    lview<T> L{const_cast<T *>(A), lda, uplo == CUBLAS_FILL_MODE_UPPER};
    launch(q, 1, wg, [=](sycl::nd_item<1> it, i64) {
      potrs_body(it, L, n, nrhs, B, ldb);
      if (it.get_local_id(0) == 0 && info) *info = 0;
    });
  });
}

template <class T>
inline cusolverStatus_t potrs_batched(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, int nrhs,
                                      T *const *Aarray, int lda, T *const *Barray, int ldb, int *info, int batch) {
  if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (n < 0 || nrhs < 0 || lda < std::max(1, n) || ldb < std::max(1, n) || batch < 0 ||
      (uplo != CUBLAS_FILL_MODE_LOWER && uplo != CUBLAS_FILL_MODE_UPPER))
    return CUSOLVER_STATUS_INVALID_VALUE;
  if (batch == 0) return CUSOLVER_STATUS_SUCCESS;
  return guarded([&] {
    sycl::queue &q = queue_of(h);
    const int wg = wg_size(q, 256);
    const bool up = uplo == CUBLAS_FILL_MODE_UPPER;
    launch(q, batch, wg, [=](sycl::nd_item<1> it, i64 b) {
      lview<T> L{Aarray[b], lda, up};
      potrs_body(it, L, n, nrhs, Barray[b], ldb);
      if (b == 0 && it.get_local_id(0) == 0 && info) *info = 0;
    });
  });
}

// ---------------------------------------------------------------------------
// LU with partial pivoting (LAPACK getf2 order)
// ---------------------------------------------------------------------------
template <class T>
inline void getrf_body(sycl::nd_item<1> &it, T *A, i64 lda, int m, int n, int *ipiv, int *info) {
  auto g = it.get_group();
  const int lid = (int)it.get_local_id(0), ls = (int)it.get_local_range(0);
  auto a = [=](i64 i, i64 j) -> T & { return A[i + j * lda]; };
  int bad = 0;
  const int mn = std::min(m, n);
  for (int k = 0; k < mn; ++k) {
    int p = k;
    if (ipiv) {
      T lmax = T(0);
      for (int i = k + lid; i < m; i += ls) lmax = sycl::fmax(lmax, sycl::fabs(a(i, k)));
      const T amax = sycl::reduce_over_group(g, lmax, sycl::maximum<T>());
      int li = m;
      for (int i = k + lid; i < m; i += ls)
        if (sycl::fabs(a(i, k)) == amax) li = std::min(li, i);
      p = sycl::reduce_over_group(g, li, sycl::minimum<int>());
      if (p >= m) p = k;  // NaN column
      if (lid == 0) ipiv[k] = p + 1;
    }
    const T piv = a(p, k);
    bar(it);
    if (piv == T(0)) {
      if (!bad) bad = k + 1;
      continue;
    }
    if (p != k)
      for (int j = lid; j < n; j += ls) {
        T t = a(k, j);
        a(k, j) = a(p, j);
        a(p, j) = t;
      }
    bar(it);
    for (int i = k + 1 + lid; i < m; i += ls) a(i, k) /= piv;
    bar(it);
    const i64 rm = m - k - 1, cn = n - k - 1;
    for (i64 e = lid; e < rm * cn; e += ls) {
      const i64 jj = e / rm, ii = e - jj * rm;
      a(k + 1 + ii, k + 1 + jj) -= a(k + 1 + ii, k) * a(k, k + 1 + jj);
    }
    bar(it);
  }
  if (lid == 0 && info) *info = bad;
}

template <class T>
inline void getrs_body(sycl::nd_item<1> &it, const T *A, i64 lda, int n, int nrhs, const int *ipiv, T *B, i64 ldb,
                       bool trans) {
  const int lid = (int)it.get_local_id(0), ls = (int)it.get_local_range(0);
  auto a = [=](i64 i, i64 j) { return A[i + j * lda]; };
  auto swap_rows = [&](int k) {
    const int p = ipiv[k] - 1;
    if (p != k)
      for (int c = lid; c < nrhs; c += ls) {
        T t = B[k + c * ldb];
        B[k + c * ldb] = B[p + c * ldb];
        B[p + c * ldb] = t;
      }
    bar(it);
  };
  if (!trans) {
    if (ipiv)
      for (int k = 0; k < n; ++k) swap_rows(k);
    for (int k = 0; k < n; ++k) {  // unit lower
      const i64 m = n - k - 1;
      for (i64 e = lid; e < m * nrhs; e += ls) {
        const i64 c = e / m, i = k + 1 + (e - c * m);
        B[i + c * ldb] -= a(i, k) * B[k + c * ldb];
      }
      bar(it);
    }
    for (int k = n - 1; k >= 0; --k) {  // upper
      for (int c = lid; c < nrhs; c += ls) B[k + c * ldb] /= a(k, k);
      bar(it);
      for (i64 e = lid; e < (i64)k * nrhs; e += ls) {
        const i64 c = e / k, i = e - c * k;
        B[i + c * ldb] -= a(i, k) * B[k + c * ldb];
      }
      bar(it);
    }
  } else {
    for (int k = 0; k < n; ++k) {  // U^T (lower)
      for (int c = lid; c < nrhs; c += ls) B[k + c * ldb] /= a(k, k);
      bar(it);
      const i64 m = n - k - 1;
      for (i64 e = lid; e < m * nrhs; e += ls) {
        const i64 c = e / m, i = k + 1 + (e - c * m);
        B[i + c * ldb] -= a(k, i) * B[k + c * ldb];
      }
      bar(it);
    }
    for (int k = n - 1; k >= 0; --k) {  // L^T (unit upper)
      for (i64 e = lid; e < (i64)k * nrhs; e += ls) {
        const i64 c = e / k, i = e - c * k;
        B[i + c * ldb] -= a(k, i) * B[k + c * ldb];
      }
      bar(it);
    }
    if (ipiv)
      for (int k = n - 1; k >= 0; --k) swap_rows(k);
  }
}

template <class T>
inline cusolverStatus_t getrf(cusolverDnHandle_t h, int m, int n, T *A, int lda, int *ipiv, int *info) {
  if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (m < 0 || n < 0 || lda < std::max(1, m)) return CUSOLVER_STATUS_INVALID_VALUE;
  return guarded([&] {
    sycl::queue &q = queue_of(h);
    const int wg = wg_size(q, 512);
    launch(q, 1, wg, [=](sycl::nd_item<1> it, i64) { getrf_body(it, A, lda, m, n, ipiv, info); });
  });
}

template <class T>
inline cusolverStatus_t getrs(cusolverDnHandle_t h, cublasOperation_t trans, int n, int nrhs, const T *A, int lda,
                              const int *ipiv, T *B, int ldb, int *info) {
  if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (n < 0 || nrhs < 0 || lda < std::max(1, n) || ldb < std::max(1, n) ||
      (trans != CUBLAS_OP_N && trans != CUBLAS_OP_T && trans != CUBLAS_OP_C))
    return CUSOLVER_STATUS_INVALID_VALUE;
  return guarded([&] {
    sycl::queue &q = queue_of(h);
    const int wg = wg_size(q, 512);
    const bool tr = trans != CUBLAS_OP_N;
    launch(q, 1, wg, [=](sycl::nd_item<1> it, i64) {
      getrs_body(it, A, lda, n, nrhs, ipiv, B, ldb, tr);
      if (it.get_local_id(0) == 0 && info) *info = 0;
    });
  });
}

// ---------------------------------------------------------------------------
// QR (Householder, LAPACK geqr2 / org2r / orm2r)
// ---------------------------------------------------------------------------
template <class T>
inline void geqrf_body(sycl::nd_item<1> &it, T *A, i64 lda, int m, int n, T *tau) {
  auto g = it.get_group();
  const int lid = (int)it.get_local_id(0), ls = (int)it.get_local_range(0);
  auto a = [=](i64 i, i64 j) -> T & { return A[i + j * lda]; };
  const int mn = std::min(m, n);
  for (int k = 0; k < mn; ++k) {
    const T alpha = a(k, k);
    T part = T(0);
    for (int i = k + 1 + lid; i < m; i += ls) part += a(i, k) * a(i, k);
    const T xn2 = sycl::reduce_over_group(g, part, sycl::plus<T>());
    T t = T(0), beta = alpha, scal = T(0);
    if (xn2 > T(0)) {
      beta = -sycl::copysign(sycl::hypot(alpha, sycl::sqrt(xn2)), alpha);
      t = (beta - alpha) / beta;
      scal = T(1) / (alpha - beta);
    }
    bar(it);
    if (t != T(0))
      for (int i = k + 1 + lid; i < m; i += ls) a(i, k) *= scal;
    if (lid == 0) {
      tau[k] = t;
      a(k, k) = beta;
    }
    bar(it);
    if (t != T(0)) {
      for (int j = k + 1 + lid; j < n; j += ls) {
        T w = a(k, j);
        for (int i = k + 1; i < m; ++i) w += a(i, k) * a(i, j);
        w *= t;
        a(k, j) -= w;
        for (int i = k + 1; i < m; ++i) a(i, j) -= w * a(i, k);
      }
    }
    bar(it);
  }
}

template <class T>
inline void orgqr_body(sycl::nd_item<1> &it, T *A, i64 lda, int m, int n, int k, const T *tau) {
  const int lid = (int)it.get_local_id(0), ls = (int)it.get_local_range(0);
  auto a = [=](i64 i, i64 j) -> T & { return A[i + j * lda]; };
  for (i64 e = lid; e < (i64)m * (n - k); e += ls) {
    const i64 j = k + e / m, i = e % m;
    a(i, j) = i == j ? T(1) : T(0);
  }
  bar(it);
  for (int i = k - 1; i >= 0; --i) {
    const T t = tau[i];
    if (i < n - 1) {
      if (lid == 0) a(i, i) = T(1);
      bar(it);
      for (int j = i + 1 + lid; j < n; j += ls) {
        T w = T(0);
        for (int r = i; r < m; ++r) w += a(r, i) * a(r, j);
        w *= t;
        for (int r = i; r < m; ++r) a(r, j) -= w * a(r, i);
      }
      bar(it);
    }
    for (int r = i + 1 + lid; r < m; r += ls) a(r, i) *= -t;
    for (int r = lid; r < i; r += ls) a(r, i) = T(0);
    if (lid == 0) a(i, i) = T(1) - t;
    bar(it);
  }
}

template <class T>
inline void ormqr_body(sycl::nd_item<1> &it, bool left, bool trans, int m, int n, int k, const T *A, i64 lda,
                       const T *tau, T *C, i64 ldc) {
  const int lid = (int)it.get_local_id(0), ls = (int)it.get_local_range(0);
  auto v = [=](int r, int i) { return r == i ? T(1) : (r < i ? T(0) : A[r + (i64)i * lda]); };
  const bool fwd = left == trans;  // Q^T C and C Q apply H(0) first
  for (int s = 0; s < k; ++s) {
    const int i = fwd ? s : k - 1 - s;
    const T t = tau[i];
    if (left) {
      for (int j = lid; j < n; j += ls) {
        T w = T(0);
        for (int r = i; r < m; ++r) w += v(r, i) * C[r + j * ldc];
        w *= t;
        for (int r = i; r < m; ++r) C[r + j * ldc] -= w * v(r, i);
      }
    } else {
      for (int r = lid; r < m; r += ls) {
        T w = T(0);
        for (int c = i; c < n; ++c) w += C[r + c * ldc] * v(c, i);
        w *= t;
        for (int c = i; c < n; ++c) C[r + c * ldc] -= w * v(c, i);
      }
    }
    bar(it);
  }
}

template <class T>
inline cusolverStatus_t geqrf(cusolverDnHandle_t h, int m, int n, T *A, int lda, T *tau, int *info) {
  if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (m < 0 || n < 0 || lda < std::max(1, m)) return CUSOLVER_STATUS_INVALID_VALUE;
  return guarded([&] {
    sycl::queue &q = queue_of(h);
    const int wg = wg_size(q, 256);
    launch(q, 1, wg, [=](sycl::nd_item<1> it, i64) {
      geqrf_body(it, A, lda, m, n, tau);
      if (it.get_local_id(0) == 0 && info) *info = 0;
    });
  });
}

template <class T>
inline cusolverStatus_t orgqr(cusolverDnHandle_t h, int m, int n, int k, T *A, int lda, const T *tau, int *info) {
  if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (m < 0 || n < 0 || n > m || k < 0 || k > n || lda < std::max(1, m)) return CUSOLVER_STATUS_INVALID_VALUE;
  return guarded([&] {
    sycl::queue &q = queue_of(h);
    const int wg = wg_size(q, 256);
    launch(q, 1, wg, [=](sycl::nd_item<1> it, i64) {
      orgqr_body(it, A, lda, m, n, k, tau);
      if (it.get_local_id(0) == 0 && info) *info = 0;
    });
  });
}

template <class T>
inline cusolverStatus_t ormqr(cusolverDnHandle_t h, cublasSideMode_t side, cublasOperation_t trans, int m, int n,
                              int k, const T *A, int lda, const T *tau, T *C, int ldc, int *info) {
  if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
  const bool left = side == CUBLAS_SIDE_LEFT;
  const int nq = left ? m : n;
  if (m < 0 || n < 0 || k < 0 || k > nq || lda < std::max(1, nq) || ldc < std::max(1, m) ||
      (trans != CUBLAS_OP_N && trans != CUBLAS_OP_T && trans != CUBLAS_OP_C))
    return CUSOLVER_STATUS_INVALID_VALUE;
  return guarded([&] {
    sycl::queue &q = queue_of(h);
    const int wg = wg_size(q, 256);
    const bool tr = trans != CUBLAS_OP_N;
    launch(q, 1, wg, [=](sycl::nd_item<1> it, i64) {
      ormqr_body(it, left, tr, m, n, k, A, lda, tau, C, ldc);
      if (it.get_local_id(0) == 0 && info) *info = 0;
    });
  });
}

// ---------------------------------------------------------------------------
// symmetric eigensolver: cyclic Jacobi with round-robin (parallel) ordering.
// work: Aw (n x n) | V (n x n)
// ---------------------------------------------------------------------------
inline int syevd_lwork(int n) { return std::max(1, 2 * n * n); }

template <class T>
inline cusolverStatus_t syevd(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t uplo, int n, T *A,
                              int lda, T *W, T *work, int lwork, int *info) {
  if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (n < 0 || lda < std::max(1, n) || (uplo != CUBLAS_FILL_MODE_LOWER && uplo != CUBLAS_FILL_MODE_UPPER) ||
      (jobz != CUSOLVER_EIG_MODE_NOVECTOR && jobz != CUSOLVER_EIG_MODE_VECTOR))
    return CUSOLVER_STATUS_INVALID_VALUE;
  if (!work || lwork < syevd_lwork(n)) return CUSOLVER_STATUS_INVALID_VALUE;
  if (n == 0) return CUSOLVER_STATUS_SUCCESS;
  return guarded([&] {
    sycl::queue &q = queue_of(h);
    const int wg = wg_size(q, 256);
    const bool lower = uplo == CUBLAS_FILL_MODE_LOWER, vec = jobz == CUSOLVER_EIG_MODE_VECTOR;
    const int Np = n + (n & 1), npairs = Np / 2;
    const T eps = std::numeric_limits<T>::epsilon();
    const int max_sweeps = sizeof(T) == 4 ? 20 : 30;
    q.submit([&](sycl::handler &cgh) {
      sycl::local_accessor<T, 1> cs(sycl::range<1>(2 * (std::size_t)npairs), cgh);
      cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>((std::size_t)wg), sycl::range<1>((std::size_t)wg)),
                       [=](sycl::nd_item<1> it) {
        auto g = it.get_group();
        const int lid = (int)it.get_local_id(0), ls = (int)it.get_local_range(0);
        T *Aw = work, *V = work + (i64)n * n;
        auto aw = [=](i64 i, i64 j) -> T & { return Aw[i + j * n]; };
        auto vv = [=](i64 i, i64 j) -> T & { return V[i + j * n]; };
        for (i64 e = lid; e < (i64)n * n; e += ls) {
          const i64 j = e / n, i = e - j * n;
          const bool mine = lower ? i >= j : i <= j;
          aw(i, j) = mine ? A[i + j * lda] : A[j + i * lda];
          vv(i, j) = i == j ? T(1) : T(0);
        }
        bar(it);
        T part = T(0);
        for (i64 e = lid; e < (i64)n * n; e += ls) part += Aw[e] * Aw[e];
        const T nrm = sycl::reduce_over_group(g, part, sycl::plus<T>());
        auto pair = [=](int pi, int r, int &p, int &qq) {
          auto idx = [=](int x) { return x == 0 ? 0 : ((x - 1 + r) % (Np - 1)) + 1; };
          p = idx(pi);
          qq = idx(Np - 1 - pi);
        };
        for (int sweep = 0; sweep < max_sweeps; ++sweep) {
          T op = T(0);
          for (i64 e = lid; e < (i64)n * n; e += ls) {
            const i64 j = e / n, i = e - j * n;
            if (i != j) op += Aw[e] * Aw[e];
          }
          const T off = sycl::reduce_over_group(g, op, sycl::plus<T>());
          if (!(off > eps * eps * nrm)) break;
          for (int r = 0; r < Np - 1; ++r) {
            for (int pi = lid; pi < npairs; pi += ls) {
              int p, qq;
              pair(pi, r, p, qq);
              T c = T(1), s = T(0);
              if (p < n && qq < n) {
                const T apq = aw(p, qq);
                if (apq != T(0)) {
                  const T app = aw(p, p), aqq = aw(qq, qq);
                  const T th = (aqq - app) / (T(2) * apq);
                  const T t = sycl::copysign(T(1), th) / (sycl::fabs(th) + sycl::hypot(th, T(1)));
                  c = T(1) / sycl::sqrt(t * t + T(1));
                  s = t * c;
                }
              }
              cs[2 * pi] = c;
              cs[2 * pi + 1] = s;
            }
            bar(it);
            for (i64 e = lid; e < (i64)npairs * n; e += ls) {  // A J and V J (columns p, q)
              const int pi = (int)(e / n), row = (int)(e - (i64)pi * n);
              const T s = cs[2 * pi + 1];
              if (s == T(0)) continue;
              const T c = cs[2 * pi];
              int p, qq;
              pair(pi, r, p, qq);
              T x = aw(row, p), y = aw(row, qq);
              aw(row, p) = c * x - s * y;
              aw(row, qq) = s * x + c * y;
              x = vv(row, p);
              y = vv(row, qq);
              vv(row, p) = c * x - s * y;
              vv(row, qq) = s * x + c * y;
            }
            bar(it);
            for (i64 e = lid; e < (i64)npairs * n; e += ls) {  // J^T (A J) (rows p, q)
              const int pi = (int)(e / n), col = (int)(e - (i64)pi * n);
              const T s = cs[2 * pi + 1];
              if (s == T(0)) continue;
              const T c = cs[2 * pi];
              int p, qq;
              pair(pi, r, p, qq);
              const T x = aw(p, col), y = aw(qq, col);
              aw(p, col) = c * x - s * y;
              aw(qq, col) = s * x + c * y;
            }
            bar(it);
          }
        }
        // ascending order by rank (ties broken by index)
        for (int i = lid; i < n; i += ls) {
          const T wi = aw(i, i);
          int rank = 0;
          for (int j = 0; j < n; ++j) {
            const T wj = aw(j, j);
            rank += (wj < wi) || (wj == wi && j < i);
          }
          W[rank] = wi;
          if (vec)
            for (int r = 0; r < n; ++r) A[r + (i64)rank * lda] = vv(r, i);
        }
        if (lid == 0 && info) *info = 0;
      });
    });
  });
}

}  // namespace solver
}  // namespace cu2sycl

// ---------------------------------------------------------------------------
// C API
// ---------------------------------------------------------------------------
inline cusolverStatus_t cusolverDnCreate(cusolverDnHandle_t *handle) {
  if (!handle) return CUSOLVER_STATUS_INVALID_VALUE;
  *handle = new cusolverDnContext();
  return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverDnDestroy(cusolverDnHandle_t handle) {
  if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
  delete handle;
  return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverDnSetStream(cusolverDnHandle_t handle, cu2sycl::stream_t stream) {
  if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
  handle->stream = stream;
  return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverDnGetStream(cusolverDnHandle_t handle, cu2sycl::stream_t *stream) {
  if (!handle) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (stream) *stream = handle->stream;
  return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverGetVersion(int *version) {
  if (!version) return CUSOLVER_STATUS_INVALID_VALUE;
  *version = CUSOLVER_VERSION;
  return CUSOLVER_STATUS_SUCCESS;
}

#define CU2SYCL_SOLVER_SD(X)  \
  X(S, float)                 \
  X(D, double)

#define CU2SYCL_SOLVER_DECL(P, T)                                                                                  \
  inline cusolverStatus_t cusolverDn##P##potrf_bufferSize(cusolverDnHandle_t h, cublasFillMode_t uplo, int n,     \
                                                          T *A, int lda, int *Lwork) {                             \
    (void)uplo; (void)A; (void)lda;                                                                                \
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                                \
    if (Lwork) *Lwork = std::max(1, n);                                                                            \
    return CUSOLVER_STATUS_SUCCESS;                                                                                \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##potrf(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, T *A, int lda,  \
                                               T *work, int lwork, int *devInfo) {                                 \
    (void)work; (void)lwork;                                                                                       \
    return cu2sycl::solver::potrf<T>(h, uplo, n, A, lda, devInfo);                                                 \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##potrs(cusolverDnHandle_t h, cublasFillMode_t uplo, int n, int nrhs,       \
                                               const T *A, int lda, T *B, int ldb, int *devInfo) {                 \
    return cu2sycl::solver::potrs<T>(h, uplo, n, nrhs, A, lda, B, ldb, devInfo);                                   \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##potrfBatched(cusolverDnHandle_t h, cublasFillMode_t uplo, int n,          \
                                                      T *Aarray[], int lda, int *infoArray, int batchSize) {       \
    return cu2sycl::solver::potrf_batched<T>(h, uplo, n, Aarray, lda, infoArray, batchSize);                       \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##potrsBatched(cusolverDnHandle_t h, cublasFillMode_t uplo, int n,          \
                                                      int nrhs, T *Aarray[], int lda, T *Barray[], int ldb,        \
                                                      int *info, int batchSize) {                                  \
    return cu2sycl::solver::potrs_batched<T>(h, uplo, n, nrhs, Aarray, lda, Barray, ldb, info, batchSize);         \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##getrf_bufferSize(cusolverDnHandle_t h, int m, int n, T *A, int lda,       \
                                                          int *Lwork) {                                            \
    (void)A; (void)lda; (void)m;                                                                                   \
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                                \
    if (Lwork) *Lwork = std::max(1, n);                                                                            \
    return CUSOLVER_STATUS_SUCCESS;                                                                                \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##getrf(cusolverDnHandle_t h, int m, int n, T *A, int lda, T *work,         \
                                               int *devIpiv, int *devInfo) {                                       \
    (void)work;                                                                                                    \
    return cu2sycl::solver::getrf<T>(h, m, n, A, lda, devIpiv, devInfo);                                           \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##getrs(cusolverDnHandle_t h, cublasOperation_t trans, int n, int nrhs,     \
                                               const T *A, int lda, const int *devIpiv, T *B, int ldb,             \
                                               int *devInfo) {                                                     \
    return cu2sycl::solver::getrs<T>(h, trans, n, nrhs, A, lda, devIpiv, B, ldb, devInfo);                         \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##geqrf_bufferSize(cusolverDnHandle_t h, int m, int n, T *A, int lda,       \
                                                          int *lwork) {                                            \
    (void)A; (void)lda; (void)m;                                                                                   \
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                                \
    if (lwork) *lwork = std::max(1, n);                                                                            \
    return CUSOLVER_STATUS_SUCCESS;                                                                                \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##geqrf(cusolverDnHandle_t h, int m, int n, T *A, int lda, T *TAU,          \
                                               T *work, int lwork, int *devInfo) {                                 \
    (void)work; (void)lwork;                                                                                       \
    return cu2sycl::solver::geqrf<T>(h, m, n, A, lda, TAU, devInfo);                                               \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##orgqr_bufferSize(cusolverDnHandle_t h, int m, int n, int k, const T *A,   \
                                                          int lda, const T *tau, int *lwork) {                     \
    (void)m; (void)k; (void)A; (void)lda; (void)tau;                                                               \
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                                \
    if (lwork) *lwork = std::max(1, n);                                                                            \
    return CUSOLVER_STATUS_SUCCESS;                                                                                \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##orgqr(cusolverDnHandle_t h, int m, int n, int k, T *A, int lda,           \
                                               const T *tau, T *work, int lwork, int *info) {                      \
    (void)work; (void)lwork;                                                                                       \
    return cu2sycl::solver::orgqr<T>(h, m, n, k, A, lda, tau, info);                                               \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##ormqr_bufferSize(cusolverDnHandle_t h, cublasSideMode_t side,             \
                                                          cublasOperation_t trans, int m, int n, int k,            \
                                                          const T *A, int lda, const T *tau, const T *C, int ldc,  \
                                                          int *lwork) {                                            \
    (void)side; (void)trans; (void)m; (void)k; (void)A; (void)lda; (void)tau; (void)C; (void)ldc;                  \
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                                \
    if (lwork) *lwork = std::max(1, n);                                                                            \
    return CUSOLVER_STATUS_SUCCESS;                                                                                \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##ormqr(cusolverDnHandle_t h, cublasSideMode_t side,                        \
                                               cublasOperation_t trans, int m, int n, int k, const T *A, int lda,  \
                                               const T *tau, T *C, int ldc, T *work, int lwork, int *devInfo) {    \
    (void)work; (void)lwork;                                                                                       \
    return cu2sycl::solver::ormqr<T>(h, side, trans, m, n, k, A, lda, tau, C, ldc, devInfo);                       \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##syevd_bufferSize(cusolverDnHandle_t h, cusolverEigMode_t jobz,            \
                                                          cublasFillMode_t uplo, int n, const T *A, int lda,       \
                                                          const T *W, int *lwork) {                                \
    (void)jobz; (void)uplo; (void)A; (void)lda; (void)W;                                                           \
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                                \
    if (lwork) *lwork = cu2sycl::solver::syevd_lwork(n);                                                           \
    return CUSOLVER_STATUS_SUCCESS;                                                                                \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##syevd(cusolverDnHandle_t h, cusolverEigMode_t jobz,                       \
                                               cublasFillMode_t uplo, int n, T *A, int lda, T *W, T *work,         \
                                               int lwork, int *devInfo) {                                          \
    return cu2sycl::solver::syevd<T>(h, jobz, uplo, n, A, lda, W, work, lwork, devInfo);                           \
  }

CU2SYCL_SOLVER_SD(CU2SYCL_SOLVER_DECL)
#undef CU2SYCL_SOLVER_DECL
#undef CU2SYCL_SOLVER_SD
