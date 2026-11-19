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
//               pivoting), {S,D}getrs (CUBLAS_OP_N / T / C); getrs / potrs
//               from n = 96 as blocked triangular solves (handle scratch)
//   QR          cusolverDn{S,D}geqrf(_bufferSize), {S,D}orgqr(_bufferSize),
//               {S,D}ormqr(_bufferSize) (left / right, N / T)
//   eigen       cusolverDn{S,D}syevd(_bufferSize), {S,D}syevj(_bufferSize),
//               {S,D}syevjBatched(_bufferSize), cusolverDnXsyevd(_bufferSize)
//               (eigenvalues ascending, eigenvectors in A with
//               CUSOLVER_EIG_MODE_VECTOR; syevd / Xsyevd: tridiagonalization
//               + divide and conquer, syevj: cyclic parallel Jacobi),
//               syevjInfo_t objects
//   SVD         cusolverDn{S,D}gesvd(_bufferSize), {S,D}gesvdj(_bufferSize),
//               {S,D}gesvdjBatched(_bufferSize), cusolverDnXgesvd(_bufferSize)
//               (gesvd / Xgesvd: one-work-group Jacobi for small sizes,
//               else bidiagonalization + Golub-Kahan divide and conquer, see
//               cusolver_gesvd.hpp; gesvdj*: one-sided Jacobi, see
//               cusolver_jacobi.hpp), gesvdjInfo_t
//   64-bit API  cusolverDnParams_t, cusolverDnX{potrf,potrs,getrf,getrs,geqrf}
//               (_bufferSize) for CUDA_R_32F / CUDA_R_64F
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
// throughput for large single matrices.  The Jacobi solvers (eigen, SVD)
// spread larger matrices over the whole device, one launch per round; they
// return after the factorization completes (the host checks convergence
// once per sweep).  All work runs on the device.
#pragma once
#include "cu2sycl/exceptions.hpp"

#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>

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
  // device scratch of the blocked solves (getrs / potrs), ordered on the
  // stream that last used it
  void *scratch = nullptr;
  std::size_t scratch_bytes = 0;
  std::optional<sycl::queue> scratch_q;
  cusolverDnContext() = default;
  cusolverDnContext(const cusolverDnContext &) = delete;
  cusolverDnContext &operator=(const cusolverDnContext &) = delete;
  ~cusolverDnContext() {
    if (!scratch) return;
    CU2SYCL_TRY {
      scratch_q->wait();
      sycl::free(scratch, *scratch_q);
    } CU2SYCL_CATCH_ALL {
    }
  }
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
  CU2SYCL_TRY {
    f();
  } CU2SYCL_CATCH(sycl::exception const & cu2sycl_unused_e_) {
    return CUSOLVER_STATUS_EXECUTION_FAILED;
  }
  return CUSOLVER_STATUS_SUCCESS;
}

/// launch `groups` work-groups of `wg` items, f(nd_item, group index)
template <class F>
inline void launch(sycl::queue &q, i64 groups, int wg, F f) {
  cu2sycl::launch(q, sycl::nd_range<1>(sycl::range<1>((std::size_t)(groups * wg)), sycl::range<1>((std::size_t)wg)),
                  [=](sycl::nd_item<1> it) { f(it, (i64)it.get_group(0)); });
}

/// f(i) for i in [0, n) (event-free nd_range launch, no range rounding)
template <class F>
inline void launch_n(sycl::queue &q, i64 n, F f) {
  if (n <= 0) return;
  const std::size_t g = (std::size_t)((n + 255) / 256) * 256;
  cu2sycl::launch(q, sycl::nd_range<1>(sycl::range<1>(g), sycl::range<1>(256)), [=](sycl::nd_item<1> it) {
    const i64 i = (i64)it.get_global_id(0);
    if (i < n) f(i);
  });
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
// factors a 32-column panel (LU: in leaves of 8 columns held in registers,
// each followed by a device-wide update of the rest of the panel), then
// device-wide kernels apply it (row swaps, the triangular solve against the
// panel, and a rank-32 update of the trailing matrix in 32 x 32 tiles).  Householder QR and the Q routines take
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
    if (!own) CU2SYCL_THROW(sycl::exception(sycl::make_error_code(sycl::errc::memory_allocation)));
    g = info ? info : own;
    loc = info ? own : own + 1;
    qq.fill(g, 0, 1);
  }
  info_slot(const info_slot &) = delete;
  info_slot &operator=(const info_slot &) = delete;
  ~info_slot() {
    CU2SYCL_TRY {
      q->wait();
    } CU2SYCL_CATCH_ALL {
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
    launch_n(q, (i64)rest, [=](i64 ix0_) {  // L21 = A21 L11^-T
      if (*g) return;
      const int i = k + kb + (int)ix0_;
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

// LU leaf: one work-group factors columns [c0, c0+w) (w <= lu_w) of rows
// [c0, m) with partial pivoting (getf2 order), then applies its row swaps to
// the other columns of the panel [k, kend) and the unit-lower solve to the
// panel columns right of the leaf.  R > 0: each of the L items keeps R rows of
// the leaf in registers (rows lid, lid + L, ...); R == 0: getrf_body in
// global memory (tall panels).  ipiv / info: 1-based global indices; `g` is
// the global info (first zero pivot).  W: the leaf's column capacity.
constexpr int lu_w = 8;

template <class T, class IP, int R, int W = lu_w>
inline void lu_leaf(sycl::queue &q, T *A, i64 lda, int m, int c0, int w, int k, int kend, IP *ipiv, int *g, int L) {
  const int mr = m - c0;
  cu2sycl::submit(q, [&](sycl::handler &h) {
    // per sub-group pivot candidates (value, row, the row itself), double buffered
    const int ns = std::max(1, L / 8);
    sycl::local_accessor<T, 1> cval(sycl::range<1>(2 * ns), h), crow(sycl::range<1>(2 * ns * W), h),
        krow(sycl::range<1>(2 * W), h), l11(sycl::range<1>(W * W), h);
    sycl::local_accessor<int, 1> cidx(sycl::range<1>(2 * ns), h), pv(sycl::range<1>(W + 1), h);
    cu2sycl::launch(h, sycl::nd_range<1>(sycl::range<1>((std::size_t)L), sycl::range<1>((std::size_t)L)),
                    [=](sycl::nd_item<1> it) {
      auto grp = it.get_group();
      const int lid = (int)it.get_local_id(0);
      auto at = [=](int r, int j) -> T & { return A[(c0 + r) + (i64)(c0 + j) * lda]; };
      if constexpr (R > 0) {
        auto sg = it.get_sub_group();
        const int sgl = (int)sg.get_local_linear_id(), sgn = (int)sg.get_local_linear_range();
        const int sid = (int)sg.get_group_linear_id(), nsg = (int)sg.get_group_linear_range();
        constexpr int none = std::numeric_limits<int>::max();
        T a[R][W];
#pragma unroll
        for (int t = 0; t < R; ++t)
#pragma unroll
          for (int j = 0; j < W; ++j) {
            const int r = lid + t * L;
            a[t][j] = (r < mr && j < w) ? at(r, j) : T(0);
          }
        // one barrier per column: each sub-group publishes its best candidate
        // row (butterfly argmax, first index on ties) and the owner of row jj
        // publishes that row; everybody then picks the winner from the slots
#pragma unroll
        for (int jj = 0; jj < W; ++jj) {
          if (jj >= w) break;
          const int bf = jj & 1;
          T bv = T(-1);
          int bi = none;
          if (ipiv) {
#pragma unroll
            for (int t = 0; t < R; ++t) {
              const int r = lid + t * L;
              const T v = sycl::fabs(a[t][jj]);
              if (r >= jj && r < mr && v > bv) {
                bv = v;
                bi = r;
              }
            }
            for (int off = 1; off < sgn; off <<= 1) {
              const T ov = sycl::permute_group_by_xor(sg, bv, off);
              const int oi = sycl::permute_group_by_xor(sg, bi, off);
              if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
              }
            }
          }  // no pivoting: no candidates, the winner below falls back to row jj
          if (sgl == 0) {
            cval[bf * ns + sid] = bv;
            cidx[bf * ns + sid] = bi;
          }
#pragma unroll
          for (int t = 0; t < R; ++t) {
            const int r = lid + t * L;
            if (r == bi)
#pragma unroll
              for (int j = 0; j < W; ++j) crow[(bf * ns + sid) * W + j] = a[t][j];
            if (r == jj)
#pragma unroll
              for (int j = 0; j < W; ++j) krow[bf * W + j] = a[t][j];
          }
          bar(it);
          T wv = T(-1);
          int p = none, ws = 0;
          for (int s2 = 0; s2 < nsg; ++s2) {
            const T v = cval[bf * ns + s2];
            const int i2 = cidx[bf * ns + s2];
            if (v > wv || (v == wv && i2 < p)) {
              wv = v;
              p = i2;
              ws = s2;
            }
          }
          T prow[W];
          const bool nan_col = p >= mr;  // no pivoting, or no comparable entry (NaN column): row jj
          if (nan_col) p = jj;
#pragma unroll
          for (int j = 0; j < W; ++j) prow[j] = nan_col ? krow[bf * W + j] : crow[(bf * ns + ws) * W + j];
          const T piv = prow[jj];
          if (lid == 0) {
            pv[jj] = p;
            if (ipiv) ipiv[c0 + jj] = (IP)(c0 + p + 1);
            if (piv == T(0) && !*g) *g = c0 + jj + 1;
          }
          if (piv != T(0)) {
            const T inv = T(1) / piv;
#pragma unroll
            for (int t = 0; t < R; ++t) {
              const int r = lid + t * L;
              if (p != jj && r == jj)
#pragma unroll
                for (int j = 0; j < W; ++j) a[t][j] = prow[j];
              else if (p != jj && r == p)
#pragma unroll
                for (int j = 0; j < W; ++j) a[t][j] = krow[bf * W + j];
              if (r > jj && r < mr) {
                const T l = a[t][jj] * inv;
                a[t][jj] = l;
#pragma unroll
                for (int j = jj + 1; j < W; ++j) a[t][j] -= l * prow[j];
              }
            }
          }
        }
#pragma unroll
        for (int t = 0; t < R; ++t) {
          const int r = lid + t * L;
          if (r < mr)
#pragma unroll
            for (int j = 0; j < W; ++j)
              if (j < w) at(r, j) = a[t][j];
          if (r < w)
#pragma unroll
            for (int j = 0; j < W; ++j) l11[r * W + j] = a[t][j];
        }
      } else {
        getrf_body(it, &at(0, 0), lda, mr, w, ipiv ? ipiv + c0 : (IP *)nullptr, &pv[W]);
        bar(it);
        if (lid == 0) {
          for (int i = 0; i < w; ++i) {
            pv[i] = ipiv ? (int)ipiv[c0 + i] - 1 : i;
            if (ipiv) ipiv[c0 + i] += (IP)c0;
          }
          if (pv[W] && !*g) *g = c0 + pv[W];
        }
        for (int e = lid; e < w * w; e += L) l11[(e % w) * W + e / w] = at(e % w, e / w);
      }
      bar(it);
      // the other panel columns: the leaf's row swaps, then L11^-1 on the right ones
      const int nleft = c0 - k, ncols = kend - k - w;
      for (int cc = lid; cc < ncols; cc += L) {
        const int j = cc < nleft ? cc - nleft : cc - nleft + w;  // relative to c0
        if (ipiv)
          for (int i = 0; i < w; ++i) {
            const int p = pv[i];
            if (p != i) {
              const T t = at(i, j);
              at(i, j) = at(p, j);
              at(p, j) = t;
            }
          }
        if (j > 0) {
          T x[W];
#pragma unroll
          for (int i = 0; i < W; ++i) x[i] = i < w ? at(i, j) : T(0);
#pragma unroll
          for (int r = 0; r < W; ++r)
#pragma unroll
            for (int i = r + 1; i < W; ++i) x[i] -= l11[i * W + r] * x[r];
#pragma unroll
          for (int i = 0; i < W; ++i)
            if (i < w) at(i, j) = x[i];
        }
      }
    });
  });
}

template <class T, class IP>
inline void getrf_large(sycl::queue &q, T *A, i64 lda, int m, int n, IP *ipiv, int *info) {
  info_slot is(q, info);
  int *g = is.g;
  // 256 items per leaf: the register-resident rows need up to ~200 registers per item
  const int mn = std::min(m, n), Lmax = wg_size(q, 256);
  for (int k = 0; k < mn; k += panel_nb) {
    const int kb = std::min(panel_nb, mn - k), rest = n - k - kb, kend = k + kb;
    IP *pk = ipiv ? ipiv + k : nullptr;
    // panel: leaves of lu_w columns, each followed by its update of the panel's remaining columns
    for (int c0 = k; c0 < kend; c0 += lu_w) {
      const int w = std::min(lu_w, kend - c0), mr = m - c0;
      const int L = std::min(Lmax, std::max(32, (std::min(mr, Lmax) + 31) / 32 * 32));
      if (mr <= L) lu_leaf<T, IP, 1>(q, A, lda, m, c0, w, k, kend, ipiv, g, L);
      else if (mr <= 2 * L) lu_leaf<T, IP, 2>(q, A, lda, m, c0, w, k, kend, ipiv, g, L);
      else if (mr <= 4 * L) lu_leaf<T, IP, 4>(q, A, lda, m, c0, w, k, kend, ipiv, g, L);
      else if (mr <= 8 * L && L >= 256) lu_leaf<T, IP, 8>(q, A, lda, m, c0, w, k, kend, ipiv, g, L);
      else lu_leaf<T, IP, 0>(q, A, lda, m, c0, w, k, kend, ipiv, g, L);
      const int c1 = c0 + w, pw = kend - c1;
      if (pw <= 0) continue;
      launch_n(q, (i64)(m - c1) * pw, [=](i64 x) {  // A(c1:, c1:kend) -= A(c1:, c0:c1) A(c0:c1, c1:kend)
        const i64 jj = x / (m - c1), r = c1 + (x - jj * (m - c1)), j = c1 + jj;
        T s = T(0);
#pragma unroll
        for (int l = 0; l < lu_w; ++l)
          if (l < w) s += A[r + (i64)(c0 + l) * lda] * A[(c0 + l) + j * lda];
        A[r + j * lda] -= s;
      });
    }
    // columns outside the panel: its row swaps, then A12 = L11^-1 A12 (unit lower);
    // 8 columns per work-group, L11 and the column tops in local memory
    if (n > kb && (ipiv || rest > 0)) {
      const int cols = n - kb, nl = k;
      const std::size_t groups = (std::size_t)(cols + 7) / 8;
      cu2sycl::submit(q, [&](sycl::handler &h) {
        sycl::local_accessor<T, 1> l11(sycl::range<1>(panel_nb * panel_nb), h), xb(sycl::range<1>(8 * panel_nb), h);
        cu2sycl::launch(h, sycl::nd_range<1>(sycl::range<1>(groups * 256), sycl::range<1>(256)),
                        [=](sycl::nd_item<1> it) {
          const int lid = (int)it.get_local_id(0), cl = lid / panel_nb, l = lid % panel_nb;
          const int cc = (int)it.get_group(0) * 8 + cl;
          const bool right = cc >= nl && cc < cols;
          bool any_right = false;
          for (int e = 0; e < 8; ++e) any_right |= ((int)it.get_group(0) * 8 + e >= nl);
          if (any_right)
            for (int e = lid; e < kb * kb; e += 256) l11[(e % kb) * panel_nb + e / kb] = A[(k + e % kb) + (i64)(k + e / kb) * lda];
          const i64 j = cc < nl ? cc : cc + kb;
          T *col = A + j * lda;
          if (cc < cols && l < kb) xb[cl * panel_nb + l] = col[k + l];
          bar(it);
          if (cc < cols && l == 0 && pk)
            for (int i = 0; i < kb; ++i) {  // sequential swaps (a row may be chosen twice)
              const i64 p = (i64)pk[i] - 1 - k;
              if (p == i) continue;
              const T t = xb[cl * panel_nb + i];
              if (p < kb) {
                xb[cl * panel_nb + i] = xb[cl * panel_nb + p];
                xb[cl * panel_nb + p] = t;
              } else {
                xb[cl * panel_nb + i] = col[k + p];
                col[k + p] = t;
              }
            }
          bar(it);
          if (any_right)  // uniform over the work-group
            for (int r = 0; r < kb - 1; ++r) {
              if (right && l > r && l < kb) xb[cl * panel_nb + l] -= l11[l * panel_nb + r] * xb[cl * panel_nb + r];
              bar(it);
            }
          if (cc < cols && l < kb) col[k + l] = xb[cl * panel_nb + l];
        });
      });
    }
    if (rest <= 0) continue;
    const int rows = m - k - kb;
    tile_update<T>(
        q, rows, rest, kb, [=](int i, int l) { return A[(k + kb + i) + (k + l) * lda]; },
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
  cu2sycl::launch(q, sycl::nd_range<1>(sycl::range<1>(groups * 256), sycl::range<1>(256)), [=](sycl::nd_item<1> it) {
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
    launch_n(q, (i64)(n - k) * (i64)m, [=](i64 x_) {
      const i64 ix0_ = x_ / (i64)m, ix1_ = x_ - ix0_ * (i64)m;
      const i64 j = k + (i64)ix0_, i = (i64)ix1_;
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
    launch_n(q, (i64)m, [=](i64 ix0_) {  // column i of Q
      const int r = (int)ix0_;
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
      launch_n(q, (i64)m, [=](i64 ix0_) {  // columns i.. of row r
        const i64 r = (i64)ix0_;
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

// ---------------------------------------------------------------------------
// Blocked triangular solves for getrs / potrs with larger n: per 32-row
// diagonal block one launch; every work-group solves the diagonal block for
// its 8 right-hand sides (in local memory) and applies it to its 32 rows of the
// rest, so no launch waits on a separate diagonal solve.  The block solution
// goes to `dst` (only the first row-group writes it) while `src` keeps the
// partially updated right-hand sides: no group overwrites rows another reads.
// ---------------------------------------------------------------------------
/// device scratch owned by the handle (grown on demand, ordered on its last stream)
inline void *handle_scratch(cusolverDnHandle_t h, sycl::queue &q, std::size_t bytes) {
  if (h->scratch_bytes < bytes) {
    if (h->scratch) {
      h->scratch_q->wait();
      sycl::free(h->scratch, *h->scratch_q);
      h->scratch = nullptr;
      h->scratch_bytes = 0;
    }
    h->scratch = sycl::malloc_device(bytes, q);
    if (!h->scratch) CU2SYCL_THROW(sycl::exception(sycl::make_error_code(sycl::errc::memory_allocation)));
    h->scratch_bytes = bytes;
  } else if (h->scratch_q && *h->scratch_q != q) {
    h->scratch_q->wait();
  }
  h->scratch_q = q;
  return h->scratch;
}

/// solve tri(X) = src for n x nrhs, tri(i, j) the triangular matrix
/// (lower: forward, upper: backward; unit: implied ones); X into dst, src
/// clobbered.  CB right-hand sides and 256 / CB rows per work-group.
template <int CB, class T, class TF>
inline void trsm_blocked_cb(sycl::queue &q, int n, int nrhs, TF tri, bool lower, bool unit, T *src, i64 lds, T *dst,
                            i64 ldd) {
  constexpr int NB = 32, RB = 256 / CB;  // diagonal block, rows per work-group
  const int nblk = (n + NB - 1) / NB, gcb = (nrhs + CB - 1) / CB;
  for (int s = 0; s < nblk; ++s) {
    const int bi = lower ? s : nblk - 1 - s, k0 = bi * NB, kb = std::min(NB, n - k0);
    const int r0 = lower ? k0 + kb : 0, rest = lower ? n - k0 - kb : k0;
    const int grb = std::max(1, (rest + RB - 1) / RB);
    cu2sycl::submit(q, [&](sycl::handler &h) {
      sycl::local_accessor<T, 2> Tl(sycl::range<2>(NB, NB + 1), h), Xl(sycl::range<2>(NB, CB), h);
      cu2sycl::launch(h, sycl::nd_range<1>(sycl::range<1>((std::size_t)grb * gcb * 256), sycl::range<1>(256)),
                      [=](sycl::nd_item<1> it) {
        const int g = (int)it.get_group(0), rb = g % grb, cb = g / grb, lid = (int)it.get_local_id(0);
        for (int e = lid; e < kb * kb; e += 256) Tl[e % kb][e / kb] = tri(k0 + e % kb, k0 + e / kb);
        // item (i, cl): row i of the block, right-hand side cb * CB + cl
        const int i = lid % NB, cl = lid / NB, c = cb * CB + cl;
        const bool mine = cl < CB;  // CB < 8: the items past the block's columns only help with the rows
        if (mine) Xl[i][cl] = (i < kb && c < nrhs) ? src[(k0 + i) + (i64)c * lds] : T(0);
        bar(it);
        // column-oriented substitution, one barrier per step; the diagonal
        // scaling of row j is folded into its use and applied at the end
        for (int st = 0; st < kb; ++st) {
          const int j = lower ? st : kb - 1 - st;
          if (mine && (lower ? (i > j && i < kb) : i < j))
            Xl[i][cl] -= Tl[i][j] * (unit ? Xl[j][cl] : Xl[j][cl] / Tl[j][j]);
          bar(it);
        }
        if (mine && !unit && i < kb) Xl[i][cl] /= Tl[i][i];
        bar(it);
        if (mine && rb == 0 && i < kb && c < nrhs) dst[(k0 + i) + (i64)c * ldd] = Xl[i][cl];
        const int rl = lid % RB, cr = lid / RB, r = r0 + rb * RB + rl, c2 = cb * CB + cr;
        if (r < r0 + rest && c2 < nrhs) {
          T acc = T(0);
          for (int l = 0; l < kb; ++l) acc += tri(r, k0 + l) * Xl[l][cr];
          src[r + (i64)c2 * lds] -= acc;
        }
      });
    });
  }
}
template <class T, class TF>
inline void trsm_blocked(sycl::queue &q, int n, int nrhs, TF tri, bool lower, bool unit, T *src, i64 lds, T *dst,
                         i64 ldd) {
  if (nrhs == 1) trsm_blocked_cb<1>(q, n, nrhs, tri, lower, unit, src, lds, dst, ldd);
  else trsm_blocked_cb<8>(q, n, nrhs, tri, lower, unit, src, lds, dst, ldd);
}

/// B <- P B (forward) or P^T B (inverse) for the row interchanges of ipiv
/// (k <-> ipiv[k] - 1, k = 0..n-1), one work-group with the composed
/// permutation in local memory
template <class T, class IP>
inline void permute_rows(sycl::queue &q, int n, int nrhs, const IP *ipiv, T *B, i64 ldb, bool inverse) {
  const int L = wg_size(q, 1024);
  cu2sycl::submit(q, [&](sycl::handler &h) {
    sycl::local_accessor<int, 1> perm(sycl::range<1>((std::size_t)n), h);
    sycl::local_accessor<T, 1> col(sycl::range<1>((std::size_t)n), h);
    cu2sycl::launch(h, sycl::nd_range<1>(sycl::range<1>((std::size_t)L), sycl::range<1>((std::size_t)L)),
                    [=](sycl::nd_item<1> it) {
      const int lid = (int)it.get_local_id(0);
      for (int i = lid; i < n; i += L) {
        perm[i] = i;
        col[i] = (T)(ipiv[i] - 1);  // stage the pivots for the serial pass
      }
      bar(it);
      if (lid == 0)
        for (int k = 0; k < n; ++k) {
          const int p = (int)col[k];
          const int t = perm[k];
          perm[k] = perm[p];
          perm[p] = t;
        }
      bar(it);
      for (int c = 0; c < nrhs; ++c) {
        T *b = B + (i64)c * ldb;
        for (int i = lid; i < n; i += L) col[i] = b[i];
        bar(it);
        for (int i = lid; i < n; i += L) {
          if (inverse) b[perm[i]] = col[i];
          else b[i] = col[perm[i]];
        }
        bar(it);
      }
    });
  });
}

/// whether getrs / potrs take the blocked path (and the permutation fits in local memory)
template <class T>
inline bool solve_blocked(sycl::queue &q, int n) {
  if (n < 96) return false;
  const std::size_t lm = q.get_device().get_info<sycl::info::device::local_mem_size>();
  return (std::size_t)n * (sizeof(int) + sizeof(T)) + 1024 <= lm;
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
    if (nrhs > 0 && n >= 96) {  // L Y = B (into the scratch), L^T X = Y (into B)
      T *S = (T *)handle_scratch(h, q, sizeof(T) * (std::size_t)n * nrhs);
      trsm_blocked(q, n, nrhs, [=](int i, int j) { return L(i, j); }, true, false, B, ldb, S, n);
      trsm_blocked(q, n, nrhs, [=](int i, int j) { return L(j, i); }, false, false, S, n, B, ldb);
      if (info) cu2sycl::memset(q, info, 0, sizeof(int));
      return;
    }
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
template <class T, class IP>
inline void getrf_body(sycl::nd_item<1> &it, T *A, i64 lda, int m, int n, IP *ipiv, int *info) {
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
      if (lid == 0) ipiv[k] = (IP)(p + 1);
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

template <class T, class IP>
inline void getrs_body(sycl::nd_item<1> &it, const T *A, i64 lda, int n, int nrhs, const IP *ipiv, T *B, i64 ldb,
                       bool trans) {
  const int lid = (int)it.get_local_id(0), ls = (int)it.get_local_range(0);
  auto a = [=](i64 i, i64 j) { return A[i + j * lda]; };
  auto swap_rows = [&](int k) {
    const int p = (int)ipiv[k] - 1;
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

template <class T, class IP = int>
inline cusolverStatus_t getrf(cusolverDnHandle_t h, int m, int n, T *A, int lda, IP *ipiv, int *info) {
  if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (m < 0 || n < 0 || lda < std::max(1, m)) return CUSOLVER_STATUS_INVALID_VALUE;
  return guarded([&] {
    sycl::queue &q = queue_of(h);
    if (std::min(m, n) >= 64)  // blocked: past ~64 columns the one-work-group getf2 is latency bound
      return getrf_large(q, A, (i64)lda, m, n, ipiv, info);
    const int wg = wg_size(q, 512);
    launch(q, 1, wg, [=](sycl::nd_item<1> it, i64) { getrf_body(it, A, lda, m, n, ipiv, info); });
  });
}

template <class T, class IP = int>
inline cusolverStatus_t getrs(cusolverDnHandle_t h, cublasOperation_t trans, int n, int nrhs, const T *A, int lda,
                              const IP *ipiv, T *B, int ldb, int *info) {
  if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (n < 0 || nrhs < 0 || lda < std::max(1, n) || ldb < std::max(1, n) ||
      (trans != CUBLAS_OP_N && trans != CUBLAS_OP_T && trans != CUBLAS_OP_C))
    return CUSOLVER_STATUS_INVALID_VALUE;
  return guarded([&] {
    sycl::queue &q = queue_of(h);
    const bool tr = trans != CUBLAS_OP_N;
    if (nrhs > 0 && solve_blocked<T>(q, n)) {
      T *S = (T *)handle_scratch(h, q, sizeof(T) * (std::size_t)n * nrhs);
      const i64 la = lda, ls = n;
      if (!tr) {  // L U X = P B: B <- P B, L Y = B (into S), U X = Y (into B)
        if (ipiv) permute_rows(q, n, nrhs, ipiv, B, ldb, false);
        trsm_blocked(q, n, nrhs, [=](int i, int j) { return A[i + j * la]; }, true, true, B, ldb, S, ls);
        trsm_blocked(q, n, nrhs, [=](int i, int j) { return A[i + j * la]; }, false, false, S, ls, B, ldb);
      } else {  // U^T L^T P X = B: U^T Y = B, L^T Z = Y, X = P^T Z
        trsm_blocked(q, n, nrhs, [=](int i, int j) { return A[j + i * la]; }, true, false, B, ldb, S, ls);
        trsm_blocked(q, n, nrhs, [=](int i, int j) { return A[j + i * la]; }, false, true, S, ls, B, ldb);
        if (ipiv) permute_rows(q, n, nrhs, ipiv, B, ldb, true);
      }
      if (info) cu2sycl::memset(q, info, 0, sizeof(int));
      return;
    }
    const int wg = wg_size(q, 512);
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
// symmetric eigensolver, single work-group: cyclic Jacobi with round-robin
// (parallel) ordering on Aw (n x n) with rotations accumulated in V (n x n);
// cs is 2 * npairs of local memory.  Stops when off(Aw)^2 <= tol^2 ||A||^2.
// Larger matrices go to eig_run (cusolver_jacobi.hpp).
// ---------------------------------------------------------------------------
template <class T, class CS>
inline void eig_group(sycl::nd_item<1> &it, CS cs, T *A, i64 lda, int n, bool lower, bool vec, T *W, T *Aw, T *V,
                      T tol, int max_sweeps, bool sort, int *info, int *sweeps_out, T *resid_out) {
  auto g = it.get_group();
  const int lid = (int)it.get_local_id(0), ls = (int)it.get_local_range(0);
  const int Np = n + (n & 1), npairs = Np / 2;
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
  int sweep = 0;
  T off = T(0);
  for (;;) {
    T op = T(0);
    for (i64 e = lid; e < (i64)n * n; e += ls) {
      const i64 j = e / n, i = e - j * n;
      if (i != j) op += Aw[e] * Aw[e];
    }
    off = sycl::reduce_over_group(g, op, sycl::plus<T>());
    if (!(off > tol * tol * nrm) || sweep == max_sweeps) break;
    ++sweep;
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
    int rank = i;
    if (sort) {
      rank = 0;
      for (int j = 0; j < n; ++j) {
        const T wj = aw(j, j);
        rank += (wj < wi) || (wj == wi && j < i);
      }
    }
    W[rank] = wi;
    if (vec)
      for (int r = 0; r < n; ++r) A[r + (i64)rank * lda] = vv(r, i);
  }
  if (lid == 0) {
    if (info) *info = 0;
    if (sweeps_out) *sweeps_out = sweep;
    if (resid_out) *resid_out = sycl::sqrt(off);
  }
}

}  // namespace solver
}  // namespace cu2sycl

#include "cu2sycl/cusolver_jacobi.hpp"
#include "cu2sycl/cusolver_syevd.hpp"
#include "cu2sycl/cusolver_gesvd.hpp"

namespace cu2sycl {
namespace solver {

/// largest n solved by one work-group (eig_group); larger n use eig_run
constexpr int eig_group_max = 32;

template <class T>
inline int syevd_lwork(int n) {
  std::size_t b = std::max<std::size_t>(eig_work_bytes<T>(n), 2 * (std::size_t)n * n * sizeof(T) + 512);
  if (n > eig_group_max) b = std::max(b, evd_bytes<T>(n, true));
  const std::size_t el = std::max<std::size_t>(1, (b + sizeof(T) - 1) / sizeof(T));
  return (int)std::min<std::size_t>(el, (std::size_t)std::numeric_limits<int>::max());
}

inline bool eig_args_ok(cusolverEigMode_t jobz, cublasFillMode_t uplo, int n, i64 lda) {
  return n >= 0 && lda >= std::max(1, n) && (uplo == CUBLAS_FILL_MODE_LOWER || uplo == CUBLAS_FILL_MODE_UPPER) &&
         (jobz == CUSOLVER_EIG_MODE_NOVECTOR || jobz == CUSOLVER_EIG_MODE_VECTOR);
}

/// syevd / syevj / Xsyevd: one work-group Jacobi for small n (asynchronous).
/// Larger n: syevd / Xsyevd (`tridiag`) reduce to tridiagonal form and use
/// divide and conquer (cusolver_syevd.hpp); syevj keeps the device-wide
/// Jacobi (returns when done).  `stats` (syevj) makes the small path wait
/// too, to report sweeps and residual.
template <class T>
inline cusolverStatus_t eig(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t uplo, int n, T *A,
                            i64 lda, T *W, void *work, std::size_t wbytes, int *info, const jacobi_opts &o,
                            jacobi_stats *stats, bool tridiag = false) {
  if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (!eig_args_ok(jobz, uplo, n, lda)) return CUSOLVER_STATUS_INVALID_VALUE;
  const bool lower = uplo == CUBLAS_FILL_MODE_LOWER, vec = jobz == CUSOLVER_EIG_MODE_VECTOR;
  if (n == 0) {
    if (info) queue_of(h).fill(info, 0, 1);
    return CUSOLVER_STATUS_SUCCESS;
  }
  return guarded([&] {
    sycl::queue &q = queue_of(h);
    if (n > eig_group_max && tridiag) return syevd_dev(q, vec, lower, n, A, lda, W, work, wbytes, info);
    if (n > eig_group_max) {
      jacobi_stats st = eig_run(q, vec, lower, n, A, lda, W, o, work, wbytes, info);
      if (stats) *stats = st;
      return;
    }
    scratch sc(q, work, wbytes, 2 * carve((std::size_t)n * n * sizeof(T)) + 2 * carve(sizeof(double)));
    T *Aw = sc.take<T>((std::size_t)n * n), *V = sc.take<T>((std::size_t)n * n);
    int *sw = stats ? sc.take<int>(1) : nullptr;
    T *rs = stats ? sc.take<T>(1) : nullptr;
    const int wg = wg_size(q, 256), npairs = (n + (n & 1)) / 2;
    // off(A) at the rounding level of n eps ||A|| is converged (eps ||A|| alone is
    // below what the rotations themselves leave behind)
    const T tol = std::max(jacobi_tol<T>(o), std::numeric_limits<T>::epsilon() * T(n));
    const int max_sweeps = o.max_sweeps > 0 ? o.max_sweeps : (sizeof(T) == 4 ? 20 : 30);
    const bool sort = o.sort;
    q.submit([&](sycl::handler &cgh) {
      sycl::local_accessor<T, 1> cs(sycl::range<1>(2 * (std::size_t)npairs), cgh);
      cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>((std::size_t)wg), sycl::range<1>((std::size_t)wg)),
                       [=](sycl::nd_item<1> it) {
        eig_group(it, cs, A, lda, n, lower, vec, W, Aw, V, tol, max_sweeps, sort, info, sw, rs);
      });
    });
    if (stats) {
      int s = 0;
      T r = 0;
      q.memcpy(&s, sw, sizeof s);
      q.memcpy(&r, rs, sizeof r);
      q.wait();
      stats->sweeps = s;
      stats->residual = (double)r;
    }
  });
}

template <class T>
inline cusolverStatus_t syevd(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t uplo, int n, T *A,
                              int lda, T *W, T *work, int lwork, int *info) {
  return eig<T>(h, jobz, uplo, n, A, lda, W, work, (std::size_t)std::max(lwork, 0) * sizeof(T), info, jacobi_opts{},
                nullptr, true);
}

/// syevjBatched: one work-group per matrix (cuSOLVER limits n to 32)
template <class T>
inline cusolverStatus_t syevj_batched(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t uplo, int n,
                                      T *A, int lda, T *W, void *work, std::size_t wbytes, int *info,
                                      const jacobi_opts &o, int batch) {
  if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (!eig_args_ok(jobz, uplo, n, lda) || batch < 0) return CUSOLVER_STATUS_INVALID_VALUE;
  if (n == 0 || batch == 0) return CUSOLVER_STATUS_SUCCESS;
  return guarded([&] {
    sycl::queue &q = queue_of(h);
    const std::size_t per = 2 * (std::size_t)n * n;
    scratch sc(q, work, wbytes, carve(per * batch * sizeof(T)));
    T *buf = sc.take<T>(per * batch);
    const bool lower = uplo == CUBLAS_FILL_MODE_LOWER, vec = jobz == CUSOLVER_EIG_MODE_VECTOR, sort = o.sort;
    const int wg = wg_size(q, 128), npairs = (n + (n & 1)) / 2;
    const T tol = std::max(jacobi_tol<T>(o), std::numeric_limits<T>::epsilon() * T(n));
    const int max_sweeps = o.max_sweeps > 0 ? o.max_sweeps : (sizeof(T) == 4 ? 20 : 30);
    const i64 ldA = lda;
    q.submit([&](sycl::handler &cgh) {
      sycl::local_accessor<T, 1> cs(sycl::range<1>(2 * (std::size_t)npairs), cgh);
      cgh.parallel_for(
          sycl::nd_range<1>(sycl::range<1>((std::size_t)batch * wg), sycl::range<1>((std::size_t)wg)),
          [=](sycl::nd_item<1> it) {
            const i64 b = it.get_group(0);
            T *Aw = buf + b * per;
            eig_group(it, cs, A + b * ldA * n, ldA, n, lower, vec, W + b * n, Aw, Aw + (i64)n * n, tol, max_sweeps,
                      sort, info ? info + b : nullptr, (int *)nullptr, (T *)nullptr);
          });
    });
  });
}

/// gesvd / gesvdj / Xgesvd: S (min(m, n)), U / V as requested, through
/// svd_run on A (m >= n) or A^T (m < n).
template <class T>
inline cusolverStatus_t svd(cusolverDnHandle_t h, int m, int n, const T *A, i64 lda, T *S, svd_dest<T> U, int ufull,
                            svd_dest<T> V, int vfull, const jacobi_opts &o, void *work, std::size_t wbytes, int *info,
                            jacobi_stats *stats) {
  if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (m < 0 || n < 0 || lda < std::max(1, m)) return CUSOLVER_STATUS_INVALID_VALUE;
  return guarded([&] {
    sycl::queue &q = queue_of(h);
    jacobi_stats st;
    if (m >= n)  // V is n x n: nothing to complete on the right
      st = svd_run(q, A, lda, false, m, n, S, U, ufull, V, o, work, wbytes, info);
    else
      st = svd_run(q, A, lda, true, n, m, S, V, vfull, U, o, work, wbytes, info);
    if (stats) *stats = st;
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
    if (lwork) *lwork = cu2sycl::solver::syevd_lwork<T>(n);                                                           \
    return CUSOLVER_STATUS_SUCCESS;                                                                                \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##syevd(cusolverDnHandle_t h, cusolverEigMode_t jobz,                       \
                                               cublasFillMode_t uplo, int n, T *A, int lda, T *W, T *work,         \
                                               int lwork, int *devInfo) {                                          \
    return cu2sycl::solver::syevd<T>(h, jobz, uplo, n, A, lda, W, work, lwork, devInfo);                           \
  }

CU2SYCL_SOLVER_SD(CU2SYCL_SOLVER_DECL)
#undef CU2SYCL_SOLVER_DECL

// ---------------------------------------------------------------------------
// Jacobi parameter objects, the 64-bit API's params object
// ---------------------------------------------------------------------------
struct cu2sycl_jacobi_info {
  double tol = 0;        // 0: machine epsilon
  int max_sweeps = 100;  // cuSOLVER's default
  int sort = 1;
  int sweeps = 0;        // results of the last call
  double residual = 0;
  cu2sycl::solver::jacobi_opts opts() const {
    cu2sycl::solver::jacobi_opts o;
    o.tol = tol;
    o.max_sweeps = max_sweeps;
    o.sort = sort != 0;
    return o;
  }
  void take(const cu2sycl::solver::jacobi_stats &s) {
    sweeps = s.sweeps;
    residual = s.residual;
  }
};
struct syevjInfo : cu2sycl_jacobi_info {};
struct gesvdjInfo : cu2sycl_jacobi_info {};
typedef syevjInfo *syevjInfo_t;
typedef gesvdjInfo *gesvdjInfo_t;

struct cusolverDnParams {
  int alg = 0;
};
typedef cusolverDnParams *cusolverDnParams_t;
typedef enum { CUSOLVERDN_GETRF = 0, CUSOLVERDN_POTRF = 1 } cusolverDnFunction_t;
typedef enum { CUSOLVER_ALG_0 = 0, CUSOLVER_ALG_1 = 1, CUSOLVER_ALG_2 = 2 } cusolverAlgMode_t;

#define CU2SYCL_JACOBI_INFO_API(K, k, I)                                                                              \
  inline cusolverStatus_t cusolverDnCreate##K##Info(I##_t *info) {                                                 \
    if (!info) return CUSOLVER_STATUS_INVALID_VALUE;                                                               \
    *info = new I();                                                                                               \
    return CUSOLVER_STATUS_SUCCESS;                                                                                \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDnDestroy##K##Info(I##_t info) {                                                 \
    delete info;                                                                                                   \
    return CUSOLVER_STATUS_SUCCESS;                                                                                \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDnX##k##SetTolerance(I##_t info, double tolerance) {                             \
    if (!info) return CUSOLVER_STATUS_INVALID_VALUE;                                                               \
    info->tol = tolerance;                                                                                         \
    return CUSOLVER_STATUS_SUCCESS;                                                                                \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDnX##k##SetMaxSweeps(I##_t info, int max_sweeps) {                               \
    if (!info) return CUSOLVER_STATUS_INVALID_VALUE;                                                               \
    info->max_sweeps = max_sweeps;                                                                                 \
    return CUSOLVER_STATUS_SUCCESS;                                                                                \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDnX##k##SetSortEig(I##_t info, int sort_eig) {                                   \
    if (!info) return CUSOLVER_STATUS_INVALID_VALUE;                                                               \
    info->sort = sort_eig;                                                                                         \
    return CUSOLVER_STATUS_SUCCESS;                                                                                \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDnX##k##GetResidual(cusolverDnHandle_t h, I##_t info, double *residual) {        \
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                                \
    if (!info || !residual) return CUSOLVER_STATUS_INVALID_VALUE;                                                  \
    *residual = info->residual;                                                                                    \
    return CUSOLVER_STATUS_SUCCESS;                                                                                \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDnX##k##GetSweeps(cusolverDnHandle_t h, I##_t info, int *executed_sweeps) {      \
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                                \
    if (!info || !executed_sweeps) return CUSOLVER_STATUS_INVALID_VALUE;                                           \
    *executed_sweeps = info->sweeps;                                                                               \
    return CUSOLVER_STATUS_SUCCESS;                                                                                \
  }
CU2SYCL_JACOBI_INFO_API(Syevj, syevj, syevjInfo)
CU2SYCL_JACOBI_INFO_API(Gesvdj, gesvdj, gesvdjInfo)
#undef CU2SYCL_JACOBI_INFO_API

inline cusolverStatus_t cusolverDnCreateParams(cusolverDnParams_t *params) {
  if (!params) return CUSOLVER_STATUS_INVALID_VALUE;
  *params = new cusolverDnParams();
  return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverDnDestroyParams(cusolverDnParams_t params) {
  delete params;
  return CUSOLVER_STATUS_SUCCESS;
}
inline cusolverStatus_t cusolverDnSetAdvOptions(cusolverDnParams_t params, cusolverDnFunction_t, cusolverAlgMode_t alg) {
  if (!params) return CUSOLVER_STATUS_INVALID_VALUE;
  params->alg = (int)alg;
  return CUSOLVER_STATUS_SUCCESS;
}

namespace cu2sycl {
namespace solver {
inline bool svd_job_ok(signed char j) { return j == 'A' || j == 'S' || j == 'O' || j == 'N'; }

/// gesvd (LAPACK semantics, m >= n): jobu / jobvt in A, S, O (overwrite A), N
template <class T>
inline cusolverStatus_t gesvd(cusolverDnHandle_t h, signed char jobu, signed char jobvt, int m, int n, T *A, i64 lda,
                              T *S, T *U, i64 ldu, T *VT, i64 ldvt, void *work, std::size_t wbytes, int *info) {
  if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (!svd_job_ok(jobu) || !svd_job_ok(jobvt) || (jobu == 'O' && jobvt == 'O') || m < n || n < 0 ||
      lda < std::max(1, m) || ((jobu == 'A' || jobu == 'S') && (!U || ldu < std::max(1, m))) ||
      ((jobvt == 'A' || jobvt == 'S') && (!VT || ldvt < std::max(1, n))))
    return CUSOLVER_STATUS_INVALID_VALUE;
  svd_dest<T> Ud, Vd;
  int ufull = n;
  if (jobu == 'A' || jobu == 'S') Ud = {U, ldu, false};
  if (jobu == 'A') ufull = m;
  if (jobu == 'O') Ud = {A, lda, false};
  if (jobvt == 'A' || jobvt == 'S') Vd = {VT, ldvt, true};
  if (jobvt == 'O') Vd = {A, lda, true};
  if (svd_small(m, n)) return svd<T>(h, m, n, A, lda, S, Ud, ufull, Vd, n, jacobi_opts{}, work, wbytes, info, nullptr);
  return guarded([&] { gesvd_dev(queue_of(h), A, lda, m, n, S, Ud, ufull, Vd, work, wbytes, info); });
}

/// gesvdj: U is m x min(m,n) (econ) or m x m, V is n x min(m,n) or n x n
template <class T>
inline cusolverStatus_t gesvdj(cusolverDnHandle_t h, cusolverEigMode_t jobz, int econ, int m, int n, T *A, i64 lda,
                               T *S, T *U, i64 ldu, T *V, i64 ldv, void *work, std::size_t wbytes, int *info,
                               cu2sycl_jacobi_info *p) {
  if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
  const bool vec = jobz == CUSOLVER_EIG_MODE_VECTOR;
  if ((jobz != CUSOLVER_EIG_MODE_VECTOR && jobz != CUSOLVER_EIG_MODE_NOVECTOR) || m < 0 || n < 0 ||
      lda < std::max(1, m) || (vec && (!U || !V || ldu < std::max(1, m) || ldv < std::max(1, n))))
    return CUSOLVER_STATUS_INVALID_VALUE;
  const int mn = std::min(m, n);
  svd_dest<T> Ud, Vd;
  if (vec) {
    Ud = {U, ldu, false};
    Vd = {V, ldv, false};
  }
  jacobi_stats st;
  jacobi_opts o = p ? p->opts() : jacobi_opts{};
  const cusolverStatus_t r =
      svd<T>(h, m, n, A, lda, S, Ud, econ ? mn : m, Vd, econ ? mn : n, o, work, wbytes, info, &st);
  if (p) p->take(st);
  return r;
}

template <class T>
inline cusolverStatus_t gesvdj_batched(cusolverDnHandle_t h, cusolverEigMode_t jobz, int m, int n, T *A, i64 lda,
                                       T *S, T *U, i64 ldu, T *V, i64 ldv, void *work, std::size_t wbytes, int *info,
                                       cu2sycl_jacobi_info *p, int batch) {
  if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
  const bool vec = jobz == CUSOLVER_EIG_MODE_VECTOR;
  if ((jobz != CUSOLVER_EIG_MODE_VECTOR && jobz != CUSOLVER_EIG_MODE_NOVECTOR) || m < 0 || n < 0 || batch < 0 ||
      lda < std::max(1, m) || (vec && (!U || !V || ldu < std::max(1, m) || ldv < std::max(1, n))))
    return CUSOLVER_STATUS_INVALID_VALUE;
  if (batch == 0 || m == 0 || n == 0) return CUSOLVER_STATUS_SUCCESS;
  return guarded([&] {
    sycl::queue &q = queue_of(h);
    const int mm = std::max(m, n), nn = std::min(m, n);
    const std::size_t per = svdb_elems(mm, nn);
    scratch sc(q, work, wbytes, carve(per * batch * sizeof(T)));
    T *buf = sc.take<T>(per * batch);
    jacobi_opts o = p ? p->opts() : jacobi_opts{};
    svd_batched(q, m, n, A, lda, S, U, ldu, V, ldv, vec, buf, info, jacobi_tol<T>(o), jacobi_sweeps<T>(o), o.sort,
                batch);
  });
}

template <class T>
inline std::size_t gesvdj_bytes(int m, int n) {
  return svd_work_bytes<T>(std::max(m, n), std::min(m, n));
}
/// gesvd (m >= n): Jacobi workspace for the single-work-group sizes, else gesvd_dev's
template <class T>
inline std::size_t gesvd_bytes(int m, int n) {
  if (m < n || n <= 0 || svd_small(m, n)) return gesvdj_bytes<T>(m, n);
  return gesvd_dev_bytes<T>(m, n);
}
template <class T>
inline int elems_of(std::size_t bytes) {
  return (int)std::min<std::size_t>((bytes + sizeof(T) - 1) / sizeof(T), (std::size_t)std::numeric_limits<int>::max());
}

/// 64-bit API: call f with a null T* for the data type, else NOT_SUPPORTED
template <class F>
inline cusolverStatus_t by_type(cudaDataType_t t, F &&f) {
  if (t == CUDA_R_32F) return f((float *)nullptr);
  if (t == CUDA_R_64F) return f((double *)nullptr);
  return CUSOLVER_STATUS_NOT_SUPPORTED;
}
inline bool fits_int(std::int64_t v) { return v >= 0 && v <= std::numeric_limits<int>::max(); }
}  // namespace solver
}  // namespace cu2sycl

#define CU2SYCL_SOLVER_DECL2(P, T)                                                                                 \
  inline cusolverStatus_t cusolverDn##P##gesvd_bufferSize(cusolverDnHandle_t h, int m, int n, int *lwork) {        \
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                                \
    if (lwork) *lwork = cu2sycl::solver::elems_of<T>(cu2sycl::solver::gesvd_bytes<T>(m, n));                       \
    return CUSOLVER_STATUS_SUCCESS;                                                                                \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##gesvd(cusolverDnHandle_t h, signed char jobu, signed char jobvt, int m,   \
                                               int n, T *A, int lda, T *S, T *U, int ldu, T *VT, int ldvt,         \
                                               T *work, int lwork, T *rwork, int *devInfo) {                       \
    (void)rwork;                                                                                                   \
    return cu2sycl::solver::gesvd<T>(h, jobu, jobvt, m, n, A, lda, S, U, ldu, VT, ldvt, work,                      \
                                     (std::size_t)std::max(lwork, 0) * sizeof(T), devInfo);                        \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##gesvdj_bufferSize(                                                        \
      cusolverDnHandle_t h, cusolverEigMode_t jobz, int econ, int m, int n, const T *A, int lda, const T *S,       \
      const T *U, int ldu, const T *V, int ldv, int *lwork, gesvdjInfo_t params) {                                 \
    (void)jobz; (void)econ; (void)A; (void)lda; (void)S; (void)U; (void)ldu; (void)V; (void)ldv; (void)params;     \
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                                \
    if (lwork) *lwork = cu2sycl::solver::elems_of<T>(cu2sycl::solver::gesvdj_bytes<T>(m, n));                       \
    return CUSOLVER_STATUS_SUCCESS;                                                                                \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##gesvdj(cusolverDnHandle_t h, cusolverEigMode_t jobz, int econ, int m,     \
                                                int n, T *A, int lda, T *S, T *U, int ldu, T *V, int ldv, T *work, \
                                                int lwork, int *info, gesvdjInfo_t params) {                       \
    return cu2sycl::solver::gesvdj<T>(h, jobz, econ, m, n, A, lda, S, U, ldu, V, ldv, work,                        \
                                      (std::size_t)std::max(lwork, 0) * sizeof(T), info, params);                  \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##gesvdjBatched_bufferSize(                                                 \
      cusolverDnHandle_t h, cusolverEigMode_t jobz, int m, int n, const T *A, int lda, const T *S, const T *U,     \
      int ldu, const T *V, int ldv, int *lwork, gesvdjInfo_t params, int batchSize) {                              \
    (void)jobz; (void)A; (void)lda; (void)S; (void)U; (void)ldu; (void)V; (void)ldv; (void)params;                 \
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                                \
    if (lwork)                                                                                                     \
      *lwork = cu2sycl::solver::elems_of<T>(                                                                       \
          cu2sycl::solver::carve(cu2sycl::solver::svdb_elems(std::max(m, n), std::min(m, n)) * sizeof(T) *         \
                                 (std::size_t)std::max(batchSize, 0)));                                            \
    return CUSOLVER_STATUS_SUCCESS;                                                                                \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##gesvdjBatched(cusolverDnHandle_t h, cusolverEigMode_t jobz, int m, int n, \
                                                       T *A, int lda, T *S, T *U, int ldu, T *V, int ldv, T *work, \
                                                       int lwork, int *info, gesvdjInfo_t params, int batchSize) { \
    return cu2sycl::solver::gesvdj_batched<T>(h, jobz, m, n, A, lda, S, U, ldu, V, ldv, work,                      \
                                              (std::size_t)std::max(lwork, 0) * sizeof(T), info, params,           \
                                              batchSize);                                                          \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##syevj_bufferSize(cusolverDnHandle_t h, cusolverEigMode_t jobz,            \
                                                          cublasFillMode_t uplo, int n, const T *A, int lda,       \
                                                          const T *W, int *lwork, syevjInfo_t params) {            \
    (void)jobz; (void)uplo; (void)A; (void)lda; (void)W; (void)params;                                             \
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                                \
    if (lwork) *lwork = cu2sycl::solver::syevd_lwork<T>(n);                                                        \
    return CUSOLVER_STATUS_SUCCESS;                                                                                \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##syevj(cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t uplo, \
                                               int n, T *A, int lda, T *W, T *work, int lwork, int *info,          \
                                               syevjInfo_t params) {                                               \
    cu2sycl::solver::jacobi_stats st;                                                                              \
    const cusolverStatus_t r = cu2sycl::solver::eig<T>(                                                            \
        h, jobz, uplo, n, A, lda, W, work, (std::size_t)std::max(lwork, 0) * sizeof(T), info,                      \
        params ? params->opts() : cu2sycl::solver::jacobi_opts{}, params ? &st : nullptr);                         \
    if (params) params->take(st);                                                                                  \
    return r;                                                                                                      \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##syevjBatched_bufferSize(                                                  \
      cusolverDnHandle_t h, cusolverEigMode_t jobz, cublasFillMode_t uplo, int n, const T *A, int lda, const T *W, \
      int *lwork, syevjInfo_t params, int batchSize) {                                                             \
    (void)jobz; (void)uplo; (void)A; (void)lda; (void)W; (void)params;                                             \
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                                \
    if (lwork)                                                                                                     \
      *lwork = cu2sycl::solver::elems_of<T>(                                                                       \
          cu2sycl::solver::carve(2 * (std::size_t)n * n * sizeof(T) * (std::size_t)std::max(batchSize, 0)));       \
    return CUSOLVER_STATUS_SUCCESS;                                                                                \
  }                                                                                                                \
  inline cusolverStatus_t cusolverDn##P##syevjBatched(cusolverDnHandle_t h, cusolverEigMode_t jobz,                \
                                                      cublasFillMode_t uplo, int n, T *A, int lda, T *W, T *work,  \
                                                      int lwork, int *info, syevjInfo_t params, int batchSize) {   \
    return cu2sycl::solver::syevj_batched<T>(h, jobz, uplo, n, A, lda, W, work,                                    \
                                             (std::size_t)std::max(lwork, 0) * sizeof(T), info,                    \
                                             params ? params->opts() : cu2sycl::solver::jacobi_opts{}, batchSize); \
  }

CU2SYCL_SOLVER_SD(CU2SYCL_SOLVER_DECL2)
#undef CU2SYCL_SOLVER_DECL2

// ---------------------------------------------------------------------------
// 64-bit API (cusolverDnX*): real single / double; host workspace size is 0
// ---------------------------------------------------------------------------
#define CU2SYCL_X_TYPED(DT, ...)                                    \
  cu2sycl::solver::by_type(DT, [&](auto *tp_) -> cusolverStatus_t { \
    using T = std::remove_pointer_t<decltype(tp_)>;                 \
    __VA_ARGS__                                                     \
  })
#define CU2SYCL_X_SIZES(BYTES)            \
  if (wsDevice) *wsDevice = (BYTES);      \
  if (wsHost) *wsHost = 0;                \
  return CUSOLVER_STATUS_SUCCESS;

inline cusolverStatus_t cusolverDnXsyevd_bufferSize(cusolverDnHandle_t h, cusolverDnParams_t params,
                                                    cusolverEigMode_t jobz, cublasFillMode_t uplo, std::int64_t n,
                                                    cudaDataType_t dataTypeA, const void *A, std::int64_t lda,
                                                    cudaDataType_t dataTypeW, const void *W,
                                                    cudaDataType_t computeType, std::size_t *wsDevice,
                                                    std::size_t *wsHost) {
  (void)params; (void)jobz; (void)uplo; (void)A; (void)lda; (void)dataTypeW; (void)W; (void)computeType;
  if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (!cu2sycl::solver::fits_int(n)) return CUSOLVER_STATUS_INVALID_VALUE;
  return CU2SYCL_X_TYPED(dataTypeA, CU2SYCL_X_SIZES((std::size_t)cu2sycl::solver::syevd_lwork<T>((int)n) * sizeof(T)));
}
inline cusolverStatus_t cusolverDnXsyevd(cusolverDnHandle_t h, cusolverDnParams_t params, cusolverEigMode_t jobz,
                                         cublasFillMode_t uplo, std::int64_t n, cudaDataType_t dataTypeA, void *A,
                                         std::int64_t lda, cudaDataType_t dataTypeW, void *W,
                                         cudaDataType_t computeType, void *bufferOnDevice,
                                         std::size_t workspaceInBytesOnDevice, void *bufferOnHost,
                                         std::size_t workspaceInBytesOnHost, int *info) {
  (void)params; (void)computeType; (void)bufferOnHost; (void)workspaceInBytesOnHost;
  if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (!cu2sycl::solver::fits_int(n) || dataTypeW != dataTypeA) return CUSOLVER_STATUS_INVALID_VALUE;
  return CU2SYCL_X_TYPED(dataTypeA, return cu2sycl::solver::eig<T>(h, jobz, uplo, (int)n, (T *)A, lda, (T *)W,
                                                                   bufferOnDevice, workspaceInBytesOnDevice, info,
                                                                   cu2sycl::solver::jacobi_opts{}, nullptr, true););
}

inline cusolverStatus_t cusolverDnXgesvd_bufferSize(cusolverDnHandle_t h, cusolverDnParams_t params, signed char jobu,
                                                    signed char jobvt, std::int64_t m, std::int64_t n,
                                                    cudaDataType_t dataTypeA, const void *A, std::int64_t lda,
                                                    cudaDataType_t dataTypeS, const void *S, cudaDataType_t dataTypeU,
                                                    const void *U, std::int64_t ldu, cudaDataType_t dataTypeVT,
                                                    const void *VT, std::int64_t ldvt, cudaDataType_t computeType,
                                                    std::size_t *wsDevice, std::size_t *wsHost) {
  (void)params; (void)jobu; (void)jobvt; (void)A; (void)lda; (void)dataTypeS; (void)S; (void)dataTypeU; (void)U;
  (void)ldu; (void)dataTypeVT; (void)VT; (void)ldvt; (void)computeType;
  if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (!cu2sycl::solver::fits_int(m) || !cu2sycl::solver::fits_int(n)) return CUSOLVER_STATUS_INVALID_VALUE;
  return CU2SYCL_X_TYPED(dataTypeA, CU2SYCL_X_SIZES(cu2sycl::solver::gesvd_bytes<T>((int)m, (int)n)));
}
inline cusolverStatus_t cusolverDnXgesvd(cusolverDnHandle_t h, cusolverDnParams_t params, signed char jobu,
                                         signed char jobvt, std::int64_t m, std::int64_t n, cudaDataType_t dataTypeA,
                                         void *A, std::int64_t lda, cudaDataType_t dataTypeS, void *S,
                                         cudaDataType_t dataTypeU, void *U, std::int64_t ldu,
                                         cudaDataType_t dataTypeVT, void *VT, std::int64_t ldvt,
                                         cudaDataType_t computeType, void *bufferOnDevice,
                                         std::size_t workspaceInBytesOnDevice, void *bufferOnHost,
                                         std::size_t workspaceInBytesOnHost, int *info) {
  (void)params; (void)dataTypeU; (void)dataTypeVT; (void)computeType; (void)bufferOnHost;
  (void)workspaceInBytesOnHost;
  if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;
  if (!cu2sycl::solver::fits_int(m) || !cu2sycl::solver::fits_int(n) || dataTypeS != dataTypeA)
    return CUSOLVER_STATUS_INVALID_VALUE;
  return CU2SYCL_X_TYPED(dataTypeA, return cu2sycl::solver::gesvd<T>(h, jobu, jobvt, (int)m, (int)n, (T *)A, lda,
                                                                     (T *)S, (T *)U, ldu, (T *)VT, ldvt,
                                                                     bufferOnDevice, workspaceInBytesOnDevice,
                                                                     info););
}

#define CU2SYCL_X_SIMPLE_SIZE(NAME, ...)                                                                           \
  inline cusolverStatus_t NAME(cusolverDnHandle_t h, cusolverDnParams_t, __VA_ARGS__, cudaDataType_t computeType, \
                               std::size_t *wsDevice, std::size_t *wsHost) {                                       \
    (void)computeType;                                                                                             \
    if (!h) return CUSOLVER_STATUS_NOT_INITIALIZED;                                                                \
    return CU2SYCL_X_TYPED(dataTypeA, CU2SYCL_X_SIZES((std::size_t)sizeof(T)));                                    \
  }
CU2SYCL_X_SIMPLE_SIZE(cusolverDnXpotrf_bufferSize, cublasFillMode_t, std::int64_t, cudaDataType_t dataTypeA,
                      const void *, std::int64_t)
CU2SYCL_X_SIMPLE_SIZE(cusolverDnXgetrf_bufferSize, std::int64_t, std::int64_t, cudaDataType_t dataTypeA, const void *,
                      std::int64_t)
CU2SYCL_X_SIMPLE_SIZE(cusolverDnXgeqrf_bufferSize, std::int64_t, std::int64_t, cudaDataType_t dataTypeA, const void *,
                      std::int64_t, cudaDataType_t, const void *)
#undef CU2SYCL_X_SIMPLE_SIZE

inline cusolverStatus_t cusolverDnXpotrf(cusolverDnHandle_t h, cusolverDnParams_t, cublasFillMode_t uplo,
                                         std::int64_t n, cudaDataType_t dataTypeA, void *A, std::int64_t lda,
                                         cudaDataType_t, void *, std::size_t, void *, std::size_t, int *info) {
  if (!cu2sycl::solver::fits_int(n) || !cu2sycl::solver::fits_int(lda)) return CUSOLVER_STATUS_INVALID_VALUE;
  return CU2SYCL_X_TYPED(dataTypeA, return cu2sycl::solver::potrf<T>(h, uplo, (int)n, (T *)A, (int)lda, info););
}
inline cusolverStatus_t cusolverDnXpotrs(cusolverDnHandle_t h, cusolverDnParams_t, cublasFillMode_t uplo,
                                         std::int64_t n, std::int64_t nrhs, cudaDataType_t dataTypeA, const void *A,
                                         std::int64_t lda, cudaDataType_t dataTypeB, void *B, std::int64_t ldb,
                                         int *info) {
  if (!cu2sycl::solver::fits_int(n) || !cu2sycl::solver::fits_int(nrhs) || !cu2sycl::solver::fits_int(lda) ||
      !cu2sycl::solver::fits_int(ldb) || dataTypeB != dataTypeA)
    return CUSOLVER_STATUS_INVALID_VALUE;
  return CU2SYCL_X_TYPED(dataTypeA, return cu2sycl::solver::potrs<T>(h, uplo, (int)n, (int)nrhs, (const T *)A,
                                                                     (int)lda, (T *)B, (int)ldb, info););
}
inline cusolverStatus_t cusolverDnXgetrf(cusolverDnHandle_t h, cusolverDnParams_t, std::int64_t m, std::int64_t n,
                                         cudaDataType_t dataTypeA, void *A, std::int64_t lda, std::int64_t *ipiv,
                                         cudaDataType_t, void *, std::size_t, void *, std::size_t, int *info) {
  if (!cu2sycl::solver::fits_int(m) || !cu2sycl::solver::fits_int(n) || !cu2sycl::solver::fits_int(lda))
    return CUSOLVER_STATUS_INVALID_VALUE;
  return CU2SYCL_X_TYPED(dataTypeA, return cu2sycl::solver::getrf<T, std::int64_t>(h, (int)m, (int)n, (T *)A,
                                                                                   (int)lda, ipiv, info););
}
inline cusolverStatus_t cusolverDnXgetrs(cusolverDnHandle_t h, cusolverDnParams_t, cublasOperation_t trans,
                                         std::int64_t n, std::int64_t nrhs, cudaDataType_t dataTypeA, const void *A,
                                         std::int64_t lda, const std::int64_t *ipiv, cudaDataType_t dataTypeB,
                                         void *B, std::int64_t ldb, int *info) {
  if (!cu2sycl::solver::fits_int(n) || !cu2sycl::solver::fits_int(nrhs) || !cu2sycl::solver::fits_int(lda) ||
      !cu2sycl::solver::fits_int(ldb) || dataTypeB != dataTypeA)
    return CUSOLVER_STATUS_INVALID_VALUE;
  return CU2SYCL_X_TYPED(dataTypeA, return cu2sycl::solver::getrs<T, std::int64_t>(
                                        h, trans, (int)n, (int)nrhs, (const T *)A, (int)lda, ipiv, (T *)B, (int)ldb,
                                        info););
}
inline cusolverStatus_t cusolverDnXgeqrf(cusolverDnHandle_t h, cusolverDnParams_t, std::int64_t m, std::int64_t n,
                                         cudaDataType_t dataTypeA, void *A, std::int64_t lda,
                                         cudaDataType_t dataTypeTau, void *tau, cudaDataType_t, void *, std::size_t,
                                         void *, std::size_t, int *info) {
  if (!cu2sycl::solver::fits_int(m) || !cu2sycl::solver::fits_int(n) || !cu2sycl::solver::fits_int(lda) ||
      dataTypeTau != dataTypeA)
    return CUSOLVER_STATUS_INVALID_VALUE;
  return CU2SYCL_X_TYPED(dataTypeA,
                         return cu2sycl::solver::geqrf<T>(h, (int)m, (int)n, (T *)A, (int)lda, (T *)tau, info););
}
#undef CU2SYCL_X_SIZES
#undef CU2SYCL_X_TYPED
#undef CU2SYCL_SOLVER_SD
