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

// ---------------------------------------------------------------------------
// Large matrices.  Cholesky and LU are blocked right-looking: one work-group
// factors a 32-column panel, then device-wide kernels apply it (row swaps,
// the triangular solve against the panel, and a rank-32 update of the
// trailing matrix in 32 x 32 tiles).  Householder QR and the Q routines take
// one column (reflector) at a time: one small launch forms the reflector and
// one device-wide launch applies it.  The host only enqueues; nothing waits.
// ---------------------------------------------------------------------------
constexpr int panel_nb = 32;
/// whether an m x n factorization takes the device-wide path
inline bool large_path(int m, int n) { return (i64)m * n >= 160 * 160 && std::min(m, n) >= 32; }

template <class T, class IP>
inline void getrf_body(sycl::nd_item<1> &it, T *A, i64 lda, int m, int n, IP *ipiv, int *info);

/// c(i, j) -= sum_{l < kb} a(i, l) b(l, j) for i < rows, j < cols (only
/// i >= j when `lower`); kb <= panel_nb.  32 x 32 tile per 256 items.
template <class T, class FA, class FB, class FC>
inline void tile_update(sycl::queue &q, int rows, int cols, int kb, FA a, FB b, FC c, bool lower) {
  if (rows <= 0 || cols <= 0 || kb <= 0) return;
  constexpr int TS = 32, TL = 16;
  const std::size_t gr = (std::size_t)(rows + TS - 1) / TS, gc = (std::size_t)(cols + TS - 1) / TS;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<T, 2> As(sycl::range<2>(TS, TS + 1), h), Bs(sycl::range<2>(TS, TS + 1), h);
    h.parallel_for(sycl::nd_range<2>(sycl::range<2>(gr * TL, gc * TL), sycl::range<2>(TL, TL)),
                   [=](sycl::nd_item<2> it) {
      const int ti = (int)it.get_group(0), tj = (int)it.get_group(1);
      if (lower && ti < tj) return;  // the whole tile lies above the diagonal
      const int li = (int)it.get_local_id(0), lj = (int)it.get_local_id(1);
      const int i0 = ti * TS, j0 = tj * TS;
      for (int e = li * TL + lj; e < TS * TS; e += TL * TL) {
        const int r = e % TS, l = e / TS;  // consecutive items walk down a column
        As[r][l] = (i0 + r < rows && l < kb) ? a(i0 + r, l) : T(0);
        Bs[r][l] = (r < kb && j0 + l < cols) ? b(r, j0 + l) : T(0);  // Bs[l][j]
      }
      sycl::group_barrier(it.get_group());
      T c00 = 0, c01 = 0, c10 = 0, c11 = 0;
      for (int l = 0; l < kb; ++l) {
        const T a0 = As[li][l], a1 = As[li + TL][l], b0 = Bs[l][lj], b1 = Bs[l][lj + TL];
        c00 += a0 * b0;
        c01 += a0 * b1;
        c10 += a1 * b0;
        c11 += a1 * b1;
      }
      const T acc[2][2] = {{c00, c01}, {c10, c11}};
      for (int di = 0; di < 2; ++di)
        for (int dj = 0; dj < 2; ++dj) {
          const int i = i0 + li + di * TL, j = j0 + lj + dj * TL;
          if (i < rows && j < cols && (!lower || i >= j)) c(i, j) -= acc[di][dj];
        }
    });
  });
}

/// two device ints (global info, panel info), zeroed; uses `info` itself when given
struct info_slot {
  sycl::queue *q;
  int *own = nullptr, *g = nullptr, *loc = nullptr;
  info_slot(sycl::queue &qq, int *info) : q(&qq) {
    own = sycl::malloc_device<int>(info ? 1 : 2, qq);
    if (!own) throw sycl::exception(sycl::make_error_code(sycl::errc::memory_allocation));
    g = info ? info : own;
    loc = info ? own : own + 1;
    qq.fill(g, 0, 1);
  }
  info_slot(const info_slot &) = delete;
  info_slot &operator=(const info_slot &) = delete;
  ~info_slot() {
    try {
      q->wait();
    } catch (...) {
    }
    sycl::free(own, *q);
  }
};

template <class T>
inline void potrf_large(sycl::queue &q, lview<T> L, int n, int *info) {
  info_slot is(q, info);
  int *g = is.g, *loc = is.loc;
  const int wg = wg_size(q, 256);
  for (int k = 0; k < n; k += panel_nb) {
    const int kb = std::min(panel_nb, n - k), rest = n - k - kb;
    lview<T> D{&L(k, k), L.lda, L.upper};
    launch(q, 1, wg, [=](sycl::nd_item<1> it, i64) {
      if (*g) return;  // an earlier minor was not positive definite (uniform)
      potrf_body(it, D, kb, loc);
      bar(it);
      if (it.get_local_id(0) == 0 && *loc) *g = k + *loc;
    });
    if (rest <= 0) break;
    q.parallel_for(sycl::range<1>((std::size_t)rest), [=](sycl::item<1> ix) {  // L21 = A21 L11^-T
      if (*g) return;
      const int i = k + kb + (int)ix[0];
      for (int c = 0; c < kb; ++c) {
        T x = L(i, k + c);
        for (int r = 0; r < c; ++r) x -= L(i, k + r) * L(k + c, k + r);
        L(i, k + c) = x / L(k + c, k + c);
      }
    });
    tile_update<T>(
        q, rest, rest, kb, [=](int i, int l) { return L(k + kb + i, k + l); },
        [=](int l, int j) { return L(k + kb + j, k + l); }, [=](int i, int j) -> T & { return L(k + kb + i, k + kb + j); },
        true);
  }
}

template <class T, class IP>
inline void getrf_large(sycl::queue &q, T *A, i64 lda, int m, int n, IP *ipiv, int *info) {
  info_slot is(q, info);
  int *g = is.g, *loc = is.loc;
  const int wg = wg_size(q, 512), mn = std::min(m, n);
  for (int k = 0; k < mn; k += panel_nb) {
    const int kb = std::min(panel_nb, mn - k), rest = n - k - kb;
    IP *pk = ipiv ? ipiv + k : nullptr;
    T *P = A + k + k * lda;
    launch(q, 1, wg, [=](sycl::nd_item<1> it, i64) {
      getrf_body(it, P, lda, m - k, kb, pk, loc);
      bar(it);
      if (it.get_local_id(0) == 0) {
        if (pk)
          for (int i = 0; i < kb; ++i) pk[i] += (IP)k;
        if (*loc && !*g) *g = k + *loc;
      }
    });
    if (ipiv && n > kb)
      q.parallel_for(sycl::range<1>((std::size_t)(n - kb)), [=](sycl::item<1> ix) {  // row swaps outside the panel
        const i64 j = (i64)ix[0] < k ? (i64)ix[0] : (i64)ix[0] + kb;
        for (int i = 0; i < kb; ++i) {
          const i64 p = (i64)pk[i] - 1;
          if (p != k + i) {
            const T t = A[k + i + j * lda];
            A[k + i + j * lda] = A[p + j * lda];
            A[p + j * lda] = t;
          }
        }
      });
    if (rest <= 0) continue;
    q.parallel_for(sycl::range<1>((std::size_t)rest), [=](sycl::item<1> ix) {  // A12 = L11^-1 A12 (unit lower)
      T *col = A + (k + kb + (i64)ix[0]) * lda;
      for (int r = 0; r < kb; ++r) {
        const T x = col[k + r];
        for (int i = r + 1; i < kb; ++i) col[k + i] -= A[k + i + (k + r) * lda] * x;
      }
    });
    tile_update<T>(
        q, m - k - kb, rest, kb, [=](int i, int l) { return A[(k + kb + i) + (k + l) * lda]; },
        [=](int l, int j) { return A[(k + l) + (k + kb + j) * lda]; },
        [=](int i, int j) -> T & { return A[(k + kb + i) + (k + kb + j) * lda]; }, false);
  }
}

/// sub-groups per 256-item work-group, conservatively (for pair/column mapping)
inline int sg_per_wg(sycl::queue &q) {
  int m = 1;
  for (auto s : q.get_device().get_info<sycl::info::device::sub_group_sizes>()) m = std::max(m, (int)s);
  return std::max(1, 256 / m);
}

/// f(sub_group, lane, lanes, j) for j in [0, count), one sub-group per j
template <class F>
inline void per_column(sycl::queue &q, int count, F f) {
  if (count <= 0) return;
  const int per = sg_per_wg(q);
  const std::size_t groups = (std::size_t)(count + per - 1) / per;
  q.parallel_for(sycl::nd_range<1>(sycl::range<1>(groups * 256), sycl::range<1>(256)), [=](sycl::nd_item<1> it) {
    auto sg = it.get_sub_group();
    const i64 j = (i64)it.get_group(0) * sg.get_group_linear_range() + sg.get_group_linear_id();
    if (j >= count) return;
    f(sg, (int)sg.get_local_linear_id(), (int)sg.get_local_linear_range(), (int)j);
  });
}

template <class T>
inline void geqrf_large(sycl::queue &q, T *A, i64 lda, int m, int n, T *tau) {
  const int wg = wg_size(q, 256), mn = std::min(m, n);
  auto a = [=](i64 i, i64 j) -> T & { return A[i + j * lda]; };
  for (int k = 0; k < mn; ++k) {
    launch(q, 1, wg, [=](sycl::nd_item<1> it, i64) {  // reflector for column k
      auto g = it.get_group();
      const int lid = (int)it.get_local_id(0), ls = (int)it.get_local_range(0);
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
      if (t != T(0))
        for (int i = k + 1 + lid; i < m; i += ls) a(i, k) *= scal;
      if (lid == 0) {
        tau[k] = t;
        a(k, k) = beta;
      }
    });
    per_column(q, n - k - 1, [=](auto sg, int l, int L, int jj) {  // apply H(k) to column k+1+jj
      const T t = tau[k];
      if (t == T(0)) return;
      const int j = k + 1 + jj;
      T w = l == 0 ? a(k, j) : T(0);
      for (int i = k + 1 + l; i < m; i += L) w += a(i, k) * a(i, j);
      w = sycl::reduce_over_group(sg, w, sycl::plus<T>()) * t;
      if (l == 0) a(k, j) -= w;
      for (int i = k + 1 + l; i < m; i += L) a(i, j) -= w * a(i, k);
    });
  }
}

template <class T>
inline void orgqr_large(sycl::queue &q, T *A, i64 lda, int m, int n, int k, const T *tau) {
  auto a = [=](i64 i, i64 j) -> T & { return A[i + j * lda]; };
  if (n > k)
    q.parallel_for(sycl::range<2>((std::size_t)(n - k), (std::size_t)m), [=](sycl::item<2> ix) {
      const i64 j = k + (i64)ix[0], i = (i64)ix[1];
      a(i, j) = i == j ? T(1) : T(0);
    });
  for (int i = k - 1; i >= 0; --i) {
    per_column(q, n - i - 1, [=](auto sg, int l, int L, int jj) {  // H(i) on columns i+1.. (v_i = 1 implied)
      const T t = tau[i];
      const int j = i + 1 + jj;
      T w = l == 0 ? a(i, j) : T(0);
      for (int r = i + 1 + l; r < m; r += L) w += a(r, i) * a(r, j);
      w = sycl::reduce_over_group(sg, w, sycl::plus<T>()) * t;
      if (l == 0) a(i, j) -= w;
      for (int r = i + 1 + l; r < m; r += L) a(r, j) -= w * a(r, i);
    });
    q.parallel_for(sycl::range<1>((std::size_t)m), [=](sycl::item<1> ix) {  // column i of Q
      const int r = (int)ix[0];
      const T t = tau[i];
      a(r, i) = r < i ? T(0) : (r == i ? T(1) - t : -t * a(r, i));
    });
  }
}

template <class T>
inline void ormqr_large(sycl::queue &q, bool left, bool trans, int m, int n, int k, const T *A, i64 lda,
                        const T *tau, T *C, i64 ldc) {
  const bool fwd = left == trans;  // Q^T C and C Q apply H(0) first
  for (int s = 0; s < k; ++s) {
    const int i = fwd ? s : k - 1 - s;
    if (left) {
      per_column(q, n, [=](auto sg, int l, int L, int j) {  // rows i.. of column j
        const T t = tau[i];
        T w = l == 0 ? C[i + (i64)j * ldc] : T(0);
        for (int r = i + 1 + l; r < m; r += L) w += A[r + (i64)i * lda] * C[r + (i64)j * ldc];
        w = sycl::reduce_over_group(sg, w, sycl::plus<T>()) * t;
        if (l == 0) C[i + (i64)j * ldc] -= w;
        for (int r = i + 1 + l; r < m; r += L) C[r + (i64)j * ldc] -= w * A[r + (i64)i * lda];
      });
    } else {
      q.parallel_for(sycl::range<1>((std::size_t)m), [=](sycl::item<1> ix) {  // columns i.. of row r
        const i64 r = (i64)ix[0];
        const T t = tau[i];
        T w = C[r + (i64)i * ldc];
        for (int c = i + 1; c < n; ++c) w += C[r + (i64)c * ldc] * A[c + (i64)i * lda];
        w *= t;
        C[r + (i64)i * ldc] -= w;
        for (int c = i + 1; c < n; ++c) C[r + (i64)c * ldc] -= w * A[c + (i64)i * lda];
      });
    }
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
    if (large_path(n, n)) return potrf_large(q, L, n, info);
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
    if (large_path(m, n)) {
      geqrf_large(q, A, (i64)lda, m, n, tau);
      if (info) q.fill(info, 0, 1);
      return;
    }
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
    if (large_path(m, n)) {
      orgqr_large(q, A, (i64)lda, m, n, k, tau);
      if (info) q.fill(info, 0, 1);
      return;
    }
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
    if (large_path(m, n)) {
      ormqr_large(q, left, tr, m, n, k, A, (i64)lda, tau, C, (i64)ldc);
      if (info) q.fill(info, 0, 1);
      return;
    }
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
