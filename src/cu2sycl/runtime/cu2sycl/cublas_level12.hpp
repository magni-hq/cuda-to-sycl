// cuBLAS level-1, level-2 and level-3 routines (real types), included by
// cu2sycl/cublas.hpp.  SYCL kernels on the handle's stream, following cuBLAS
// semantics: column-major storage, 1-based index results, increments
// (negative ones walk the vector backwards), alpha/beta and results through
// the handle's pointer mode, C not read when beta == 0.
//
//   level 3   cublasDgemm, cublasDgemmStridedBatched, cublasDgemmBatched (and
//             GemmEx / GemmStridedBatchedEx / GemmBatchedEx with CUDA_R_64F,
//             CUBLAS_COMPUTE_64F): tiled GEMM, 64x64 tile, 4x4 register block,
//             local-memory staging;
//             cublas{S,D}syrk, cublas{S,D}trsm (blocked: diagonal-block solves
//             plus GEMM updates), cublas{S,D}trmm (v2 out-of-place form, C may
//             alias B), cublas{S,D}geam, cublas{S,D}dgmm,
//             cublasGemmGroupedBatchedEx, cublas{S,D}getrfBatched,
//             cublas{S,D,C,Z}gelsBatched (Householder QR least squares)
//   level 2   cublas{S,D}gemv (per-output reductions, split for wide / tall
//             shapes)
//   level 1   axpy, scal, copy, swap, dot, nrm2, asum, I*amax, I*amin, rot,
//             rotg (S, D; C / Z where cuBLAS has them), cublasDotEx
//
// The level-1/2/3 routines also have their _v2 and _64 names (the batched
// LAPACK-style routines, DotEx and GemmGroupedBatchedEx only the plain ones).
#pragma once
#include "cu2sycl/exceptions.hpp"
#include <atomic>
#include <limits>

namespace cu2sycl {
namespace blas {
namespace l12 {
inline sycl::queue &queue_of(const cublasContext *h) { return cu2sycl::stream(h->stream); }
/// A kernel over a range, launched as an nd_range of 256-wide work-groups
/// with a bounds guard and without the sycl::event a cuBLAS call has no use
/// for (sycl_ext_oneapi_enqueue_functions).  Level-1/2 calls are short, so
/// the submission cost matters: a plain range launch also pays DPC++'s
/// range-rounding device queries on every call.
template <class K>
inline void launch(sycl::queue &q, const sycl::range<1> &r, const K &k) {
  const std::size_t n = r[0], g = (n + 255) / 256 * 256;
  if (n == 0) return;
  cu2sycl::launch(q, sycl::nd_range<1>(sycl::range<1>(g), sycl::range<1>(256)), [=](sycl::nd_item<1> it) {
    const std::size_t i = it.get_global_id(0);
    if (i < n) k(sycl::id<1>(i));
  });
}
template <class K>
inline void launch(sycl::queue &q, const sycl::range<2> &r, const K &k) {
  // linear: a 2-D nd_range would put n0 on CUDA's 65535-limited grid y
  const std::size_t n0 = r[0], n1 = r[1], n = n0 * n1, g = (n + 255) / 256 * 256;
  if (n == 0) return;
  cu2sycl::launch(q, sycl::nd_range<1>(sycl::range<1>(g), sycl::range<1>(256)), [=](sycl::nd_item<1> it) {
    const std::size_t e = it.get_global_id(0);
    if (e < n) k(sycl::id<2>(e / n1, e % n1));
  });
}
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

/// The handle's scratch buffer, at least `bytes` long, for work enqueued on q.
/// Earlier users on another stream are waited for first; nullptr if the
/// allocation fails.
inline void *scratch(cublasContext *h, sycl::queue &q, std::size_t bytes) {
  if (h->scratch_q && !(*h->scratch_q == q)) h->scratch_q->wait();
  if (bytes > h->scratch_bytes) {
    if (h->scratch) {
      h->scratch_q->wait();
      sycl::free(h->scratch, h->scratch_q->get_context());
      h->scratch = nullptr;
      h->scratch_bytes = 0;
    }
    const std::size_t want = bytes < (std::size_t(1) << 20) ? (std::size_t(1) << 20) : bytes;
    h->scratch = sycl::malloc_device(want, q);
    if (!h->scratch) return nullptr;
    h->scratch_bytes = want;
  }
  h->scratch_q = q;
  return h->scratch;
}
inline int compute_units(cublasContext *h, sycl::queue &q) {
  if (h->compute_units <= 0)
    h->compute_units = (int)q.get_device().get_info<sycl::info::device::max_compute_units>();
  return h->compute_units > 0 ? h->compute_units : 1;
}
inline int ceil_div(long long a, long long b) { return (int)((a + b - 1) / b); }
inline bool valid_op(cublasOperation_t t) { return t == CUBLAS_OP_N || t == CUBLAS_OP_T || t == CUBLAS_OP_C; }
inline bool valid_fill(cublasFillMode_t u) { return u == CUBLAS_FILL_MODE_LOWER || u == CUBLAS_FILL_MODE_UPPER; }

// ---------------------------------------------------------------------------
// Tiled GEMM for float and double, used by D/S gemm (and the 64F GemmEx path),
// syrk, trsm and trmm: C = alpha op(A) op(B) + beta C.  Same structure as the
// portable fp32 kernel in cublas.hpp: a 64x64 output tile per 256-item
// work-group (32x32 per 64 items for small problems), a 4x4 register block per
// item, 16-deep k slices of op(A) and
// op(B) staged through local memory (loads coalesced for both transposes),
// accumulation in T.  Options for the level-3 routines:
//   cmask  only the lower (1) / upper (2) triangle of C is computed and
//          written; tiles entirely outside it exit at once (syrk)
//   amask  op(A) is lower (1) / upper (2) triangular, entries outside the
//          triangle are not read and count as 0, aunit: unit diagonal (trmm)
//   bmask  the same for op(B) (trmm, right side)
// The k loop is clipped to the range the triangular masks leave non-zero.
// alpha == 0: A and B are not read; beta == 0: C is not read.
// ---------------------------------------------------------------------------
constexpr int GTM = 64, GTN = 64, GTK = 16, GRM = 4, GRN = 4;
constexpr int GWG = (GTM / GRM) * (GTN / GRN);  // 256

template <class T>
struct gemm_p {
  cublasOperation_t ta, tb;
  int m, n, k;
  sarg<T> alpha, beta;
  const T *A;
  long long lda, sA;
  const T *B;
  long long ldb, sB;
  T *C;
  long long ldc, sC;
  const T *const *Aa;
  const T *const *Ba;
  T *const *Ca;
  int batch;
  int cmask, amask, bmask;
  bool aunit, bunit;
};
template <class T>
inline gemm_p<T> gemm_params(cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, sarg<T> alpha,
                             const T *A, long long lda, const T *B, long long ldb, sarg<T> beta, T *C,
                             long long ldc) {
  return gemm_p<T>{ta, tb, m, n, k, alpha, beta, A, lda, 0, B, ldb, 0, C, ldc, 0,
                   nullptr, nullptr, nullptr, 1, 0, 0, 0, false, false};
}
template <class T>
inline sarg<T> sval(T v) { return sarg<T>{v, nullptr}; }

template <class T, int GTM, int GTN, int GWG = (GTM / GRM) * (GTN / GRN)>
inline void launch_tiled_t(sycl::queue &q, const gemm_p<T> &g) {
  static_assert((GTM * GTK) % GWG == 0 && (GTN * GTK) % GWG == 0, "tile shape");
  const int tiles_m = ceil_div(g.m, GTM), tiles_n = ceil_div(g.n, GTN);
  const std::size_t groups = (std::size_t)tiles_m * tiles_n * g.batch;
  const gemm_p<T> a = g;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<T, 2> As(sycl::range<2>(GTK, GTM + 1), h);
    sycl::local_accessor<T, 2> Bs(sycl::range<2>(GTK, GTN + 1), h);
    h.parallel_for(sycl::nd_range<1>(groups * GWG, GWG), [=](sycl::nd_item<1> it) {
      const std::size_t grp = it.get_group(0);
      const int tm = (int)(grp % tiles_m);
      const int tn = (int)((grp / tiles_m) % tiles_n);
      const int bi = (int)(grp / ((std::size_t)tiles_m * tiles_n));
      const int m0 = tm * GTM, n0 = tn * GTN;
      // a tile with no element in C's triangle has nothing to do (uniform: before any barrier)
      if (a.cmask == 1 && m0 + GTM - 1 < n0) return;
      if (a.cmask == 2 && n0 + GTN - 1 < m0) return;
      const int lid = (int)it.get_local_id(0);
      const int tx = lid % (GTM / GRM), ty = lid / (GTM / GRM);
      const T *A = a.Aa ? a.Aa[bi] : a.A + (long long)bi * a.sA;
      const T *B = a.Ba ? a.Ba[bi] : a.B + (long long)bi * a.sB;
      T *C = a.Ca ? a.Ca[bi] : a.C + (long long)bi * a.sC;
      const bool ta = a.ta != CUBLAS_OP_N, tb = a.tb != CUBLAS_OP_N;
      const T alpha = a.alpha.get();
      int kb = 0, ke = alpha == T(0) ? 0 : a.k;
      if (a.amask == 1) ke = sycl::min(ke, m0 + GTM);
      else if (a.amask == 2) kb = m0;
      if (a.bmask == 1) kb = sycl::max(kb, n0);
      else if (a.bmask == 2) ke = sycl::min(ke, n0 + GTN);
      T acc[GRM][GRN];
#pragma unroll
      for (int r = 0; r < GRM; ++r)
#pragma unroll
        for (int c = 0; c < GRN; ++c) acc[r][c] = T(0);

      for (int k0 = kb; k0 < ke; k0 += GTK) {
        // op(A)[m0:m0+TM, k0:k0+TK] -> As[l][i]
#pragma unroll
        for (int q4 = 0; q4 < (GTM * GTK) / GWG; ++q4) {
          const int e = lid + q4 * GWG;
          int il, ll;
          if (!ta) { il = e % GTM; ll = e / GTM; }
          else { ll = e % GTK; il = e / GTK; }
          const int i = m0 + il, l = k0 + ll;
          T v = T(0);
          if (i < a.m && l < ke) {
            bool rd = true;
            if (a.amask) {
              if (a.amask == 1 ? l > i : l < i) rd = false;
              else if (l == i && a.aunit) { rd = false; v = T(1); }
            }
            if (rd) v = ta ? A[l + (long long)i * a.lda] : A[i + (long long)l * a.lda];
          }
          As[ll][il] = v;
        }
        // op(B)[k0:k0+TK, n0:n0+TN] -> Bs[l][j]
#pragma unroll
        for (int q4 = 0; q4 < (GTN * GTK) / GWG; ++q4) {
          const int e = lid + q4 * GWG;
          int jl, ll;
          if (!tb) { ll = e % GTK; jl = e / GTK; }
          else { jl = e % GTN; ll = e / GTN; }
          const int j = n0 + jl, l = k0 + ll;
          T v = T(0);
          if (j < a.n && l < ke) {
            bool rd = true;
            if (a.bmask) {
              if (a.bmask == 1 ? l < j : l > j) rd = false;
              else if (l == j && a.bunit) { rd = false; v = T(1); }
            }
            if (rd) v = tb ? B[j + (long long)l * a.ldb] : B[l + (long long)j * a.ldb];
          }
          Bs[ll][jl] = v;
        }
        sycl::group_barrier(it.get_group());
#pragma unroll
        for (int l = 0; l < GTK; ++l) {
          T av[GRM], bv[GRN];
#pragma unroll
          for (int r = 0; r < GRM; ++r) av[r] = As[l][tx + r * (GTM / GRM)];
#pragma unroll
          for (int c = 0; c < GRN; ++c) bv[c] = Bs[l][ty + c * (GTN / GRN)];
#pragma unroll
          for (int r = 0; r < GRM; ++r)
#pragma unroll
            for (int c = 0; c < GRN; ++c) acc[r][c] = sycl::fma(av[r], bv[c], acc[r][c]);
        }
        sycl::group_barrier(it.get_group());
      }
      const T beta = a.beta.get();
#pragma unroll
      for (int c = 0; c < GRN; ++c) {
        const int j = n0 + ty + c * (GTN / GRN);
        if (j >= a.n) continue;
#pragma unroll
        for (int r = 0; r < GRM; ++r) {
          const int i = m0 + tx + r * (GTM / GRM);
          if (i >= a.m) continue;
          if (a.cmask == 1 ? i < j : (a.cmask == 2 && i > j)) continue;
          T &cij = C[i + (long long)j * a.ldc];
          T v = alpha * acc[r][c];
          if (beta != T(0)) v = sycl::fma(beta, cij, v);  // C is not read when beta == 0
          cij = v;
        }
      }
    });
  });
}

/// 64x64 tiles; 32x32 tiles (64-item work-groups) when 64x64 tiles would
/// leave the device under-occupied.
template <class T>
inline void launch_tiled(sycl::queue &q, const gemm_p<T> &g) {
  if (g.m <= 0 || g.n <= 0 || g.batch <= 0) return;
  static std::atomic<int> cus{0};
  int cu = cus.load(std::memory_order_relaxed);
  if (cu <= 0) {
    cu = (int)q.get_device().get_info<sycl::info::device::max_compute_units>();
    cus.store(cu > 0 ? cu : 1, std::memory_order_relaxed);
  }
  const long long tiles = (long long)ceil_div(g.m, GTM) * ceil_div(g.n, GTN) * g.batch;
  if (tiles < 2LL * cu) launch_tiled_t<T, 32, 32>(q, g);
  else launch_tiled_t<T, GTM, GTN>(q, g);
}

template <class T>
inline cublasStatus_t gemm(cublasContext *h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                           const T *alpha, const T *A, int lda, long long sA, const T *B, int ldb, long long sB,
                           const T *beta, T *C, int ldc, long long sC, int batch, const T *const *Aa = nullptr,
                           const T *const *Ba = nullptr, T *const *Ca = nullptr) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (!alpha || !beta || !valid_op(ta) || !valid_op(tb)) return CUBLAS_STATUS_INVALID_VALUE;
  if (m < 0 || n < 0 || k < 0 || batch < 0) return CUBLAS_STATUS_INVALID_VALUE;
  const int rows_a = ta == CUBLAS_OP_N ? m : k, rows_b = tb == CUBLAS_OP_N ? k : n;
  if (lda < (rows_a > 1 ? rows_a : 1) || ldb < (rows_b > 1 ? rows_b : 1) || ldc < (m > 1 ? m : 1))
    return CUBLAS_STATUS_INVALID_VALUE;
  if (m == 0 || n == 0 || batch == 0) return CUBLAS_STATUS_SUCCESS;
  gemm_p<T> g = gemm_params(ta, tb, m, n, k, scalar_arg(h, alpha), A, lda, B, ldb, scalar_arg(h, beta), C, ldc);
  g.sA = sA;
  g.sB = sB;
  g.sC = sC;
  g.Aa = Aa;
  g.Ba = Ba;
  g.Ca = Ca;
  g.batch = batch;
  CU2SYCL_TRY {
    const gemm_p<T> a = g;
    auto ga = [a](int bi) { return a.Aa ? a.Aa[bi] : a.A + (long long)bi * a.sA; };
    auto gb = [a](int bi) { return a.Ba ? a.Ba[bi] : a.B + (long long)bi * a.sB; };
    auto st = [a](int bi, int i, int j, T acc) {
      T *C = a.Ca ? a.Ca[bi] : a.C + (long long)bi * a.sC;
      T &cij = C[i + (long long)j * a.ldc];
      const T al = a.alpha.get(), be = a.beta.get();
      T v = al == T(0) ? T(0) : al * acc;  // alpha == 0: A and B are not read (as in the tiled kernel)
      if (be != T(0)) v = sycl::fma(be, cij, v);
      cij = v;
    };
    if (detail::skinny_gemm<T, T>(queue_of(h), ta, tb, m, n, k, lda, ldb, batch, ga, gb, st))
      return CUBLAS_STATUS_SUCCESS;
    launch_tiled(queue_of(h), g);
  } CU2SYCL_CATCH(const sycl::exception & cu2sycl_unused_e_) {
    return CUBLAS_STATUS_EXECUTION_FAILED;
  }
  return CUBLAS_STATUS_SUCCESS;
}

// ---------------------------------------------------------------------------
// gemv: y = alpha op(A) x + beta y.  Every output element is a reduction:
//   N  a work-group covers 32 rows x 8 column lanes (each warp-sized run of
//      items reads 32 consecutive rows of one column), partial sums combined
//      in local memory;
//   T  one sub-group per column (lanes read consecutive rows of the column),
//      reduced with reduce_over_group, 8 columns per work-group.
// When that gives too few work-groups to fill the device (wide N, tall T),
// the reduction dimension is split into segments whose partial sums go to the
// handle's scratch buffer and are combined (with alpha / beta) by a second
// kernel.  The result does not depend on timing (no atomics).
// ---------------------------------------------------------------------------
template <class T>
inline void gemv_finish(sycl::queue &q, const T *part, int segs, int len, sarg<T> al, sarg<T> be, T *y,
                        int incy) {
  launch(q, sycl::range<1>((std::size_t)len), [=](sycl::id<1> id) {
    const int j = (int)id[0];
    T s = T(0);
    for (int g = 0; g < segs; ++g) s += part[(long long)g * len + j];
    T &yj = y[vidx(j, len, incy)];
    const T bv = be.get();
    yj = bv == T(0) ? al.get() * s : al.get() * s + bv * yj;
  });
}

template <class T>
inline cublasStatus_t gemv(cublasContext *h, cublasOperation_t t, int m, int n, const T *alpha, const T *A, int lda,
                           const T *x, int incx, const T *beta, T *y, int incy) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (m < 0 || n < 0 || incx == 0 || incy == 0 || lda < (m > 1 ? m : 1) || !valid_op(t) || !alpha || !beta)
    return CUBLAS_STATUS_INVALID_VALUE;
  if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;  // reference BLAS: quick return, y untouched
  const bool tr = t != CUBLAS_OP_N;
  const int len = tr ? n : m;     // outputs
  const int red = tr ? m : n;     // reduction length
  auto al = scalar_arg(h, alpha), be = scalar_arg(h, beta);
  constexpr int RB = 32, CL = 8, WG = RB * CL;  // N: rows x column lanes; T: 8 columns per group
  CU2SYCL_TRY {
    sycl::queue &q = queue_of(h);
    const int base = ceil_div(len, tr ? CL : RB);
    const int target = 8 * compute_units(h, q);
    int segs = 1;
    if (base < target) {
      segs = ceil_div(target, base);
      const int most = ceil_div(red, tr ? 1024 : 256);  // keep every segment long enough
      if (segs > most) segs = most;
      if (segs < 1) segs = 1;
    }
    const int seglen = ceil_div(red, segs);
    segs = ceil_div(red, seglen);
    T *part = nullptr;
    if (segs > 1) {
      part = static_cast<T *>(scratch(h, q, (std::size_t)segs * len * sizeof(T)));
      if (!part) return CUBLAS_STATUS_ALLOC_FAILED;
    }
    const std::size_t groups = (std::size_t)base * segs;
    if (!tr) {
      q.submit([&](sycl::handler &cgh) {
        sycl::local_accessor<T, 1> ls(sycl::range<1>(WG), cgh);
        cgh.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) {
          const int grp = (int)it.get_group(0), rb = grp % base, sg = grp / base;
          const int lid = (int)it.get_local_id(0), r = lid % RB, c = lid / RB;
          const int i = rb * RB + r;
          const int j0 = sg * seglen, j1 = sycl::min(red, j0 + seglen);
          T s0 = T(0), s1 = T(0), s2 = T(0), s3 = T(0);
          if (i < m) {
            const T *Ai = A + i;
            int j = j0 + c;
            for (; j + 3 * CL < j1; j += 4 * CL) {
              s0 += Ai[(long long)j * lda] * x[vidx(j, n, incx)];
              s1 += Ai[(long long)(j + CL) * lda] * x[vidx(j + CL, n, incx)];
              s2 += Ai[(long long)(j + 2 * CL) * lda] * x[vidx(j + 2 * CL, n, incx)];
              s3 += Ai[(long long)(j + 3 * CL) * lda] * x[vidx(j + 3 * CL, n, incx)];
            }
            for (; j < j1; j += CL) s0 += Ai[(long long)j * lda] * x[vidx(j, n, incx)];
          }
          ls[lid] = (s0 + s1) + (s2 + s3);
          sycl::group_barrier(it.get_group());
          if (c == 0 && i < m) {
            T s = T(0);
#pragma unroll
            for (int cc = 0; cc < CL; ++cc) s += ls[r + cc * RB];
            if (part) {
              part[(long long)sg * m + i] = s;
            } else {
              T &yi = y[vidx(i, m, incy)];
              const T bv = be.get();
              yi = bv == T(0) ? al.get() * s : al.get() * s + bv * yi;
            }
          }
        });
      });
    } else {
      q.submit([&](sycl::handler &cgh) {
        cgh.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) {
          const int grp = (int)it.get_group(0), cb = grp % base, sgm = grp / base;
          const sycl::sub_group sg = it.get_sub_group();
          const int sgid = (int)sg.get_group_linear_id(), nsg = (int)sg.get_group_linear_range();
          const int lane = (int)sg.get_local_linear_id(), sgs = (int)sg.get_local_linear_range();
          const int i0 = sgm * seglen, i1 = sycl::min(red, i0 + seglen);
          for (int cl = sgid; cl < CL; cl += nsg) {  // uniform within the sub-group
            const int j = cb * CL + cl;
            T s0 = T(0), s1 = T(0), s2 = T(0), s3 = T(0);
            if (j < n) {
              const T *Aj = A + (long long)j * lda;
              int i = i0 + lane;
              for (; i + 3 * sgs < i1; i += 4 * sgs) {
                s0 += Aj[i] * x[vidx(i, m, incx)];
                s1 += Aj[i + sgs] * x[vidx(i + sgs, m, incx)];
                s2 += Aj[i + 2 * sgs] * x[vidx(i + 2 * sgs, m, incx)];
                s3 += Aj[i + 3 * sgs] * x[vidx(i + 3 * sgs, m, incx)];
              }
              for (; i < i1; i += sgs) s0 += Aj[i] * x[vidx(i, m, incx)];
            }
            const T s = sycl::reduce_over_group(sg, (s0 + s1) + (s2 + s3), sycl::plus<T>());
            if (lane == 0 && j < n) {
              if (part) {
                part[(long long)sgm * n + j] = s;
              } else {
                T &yj = y[vidx(j, n, incy)];
                const T bv = be.get();
                yj = bv == T(0) ? al.get() * s : al.get() * s + bv * yj;
              }
            }
          }
        });
      });
    }
    if (part) gemv_finish(q, (const T *)part, segs, len, al, be, y, incy);
  } CU2SYCL_CATCH(const sycl::exception & cu2sycl_unused_e_) {
    return CUBLAS_STATUS_EXECUTION_FAILED;
  }
  return CUBLAS_STATUS_SUCCESS;
}

// ---------------------------------------------------------------------------
// syrk: C = alpha op(A) op(A)^T + beta C on the uplo triangle of the n x n C
// (op(A) is n x k: A for CUBLAS_OP_N, A^T for T / C).  The tiled GEMM with
// B = A and a triangular output mask; tiles outside the triangle do no work.
// ---------------------------------------------------------------------------
template <class T>
inline cublasStatus_t syrk(cublasContext *h, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k,
                           const T *alpha, const T *A, int lda, const T *beta, T *C, int ldc) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (!valid_fill(uplo) || !valid_op(trans) || n < 0 || k < 0 || !alpha || !beta) return CUBLAS_STATUS_INVALID_VALUE;
  const bool tr = trans != CUBLAS_OP_N;
  const int rows_a = tr ? k : n;
  if (lda < (rows_a > 1 ? rows_a : 1) || ldc < (n > 1 ? n : 1)) return CUBLAS_STATUS_INVALID_VALUE;
  if (n == 0) return CUBLAS_STATUS_SUCCESS;
  gemm_p<T> g = gemm_params(tr ? CUBLAS_OP_T : CUBLAS_OP_N, tr ? CUBLAS_OP_N : CUBLAS_OP_T, n, n, k,
                            scalar_arg(h, alpha), A, lda, A, lda, scalar_arg(h, beta), C, ldc);
  g.cmask = uplo == CUBLAS_FILL_MODE_LOWER ? 1 : 2;
  CU2SYCL_TRY {
    launch_tiled(queue_of(h), g);
  } CU2SYCL_CATCH(const sycl::exception & cu2sycl_unused_e_) {
    return CUBLAS_STATUS_EXECUTION_FAILED;
  }
  return CUBLAS_STATUS_SUCCESS;
}

// ---------------------------------------------------------------------------
// trsm: op(A) X = alpha B (left) or X op(A) = alpha B (right); X overwrites B.
// Both sides are the same blocked solve M x = alpha b over "lines" of B
// (columns for the left side, rows for the right side) with M = op(A) (left)
// or op(A)^T (right).  M is processed in diagonal blocks of TRSM_NB: each
// block is solved by trsm_block (the block of M in local memory, one item per
// (row, line), one barrier per row) and the not-yet-solved part of B is then
// updated with tiled GEMMs: within an outer block of TRSM_OB after each
// diagonal block, and for the rest of B once per outer block (k = TRSM_OB).
// alpha is applied by the first block's solve and folded into the first
// inner and first outer update as their beta, so B is scaled exactly once.
// ---------------------------------------------------------------------------
constexpr int TRSM_NB = 64, TRSM_OB = 256;

/// Solve the nb x nb triangular block M (M(r,c) = D[c + r ld] if tre, else
/// D[r + c ld]; lower or upper; unit diagonal not read) for `lines`
/// right-hand sides; element p of line l lives at X[p ps + l ls].
template <class T>
inline void trsm_block(sycl::queue &q, const T *D, long long ld, int nb, bool tre, bool lower, bool unit, T *X,
                       long long ps, long long ls, int lines, sarg<T> al) {
  const int lpg = GWG / nb, wg = lpg * nb;
  const std::size_t groups = (std::size_t)ceil_div(lines, lpg);
  const bool pfast = ps == 1;  // consecutive items walk the contiguous direction of B
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<T, 1> Ms(sycl::range<1>((std::size_t)nb * nb), cgh);
    sycl::local_accessor<T, 1> Xs(sycl::range<1>((std::size_t)nb * lpg), cgh);
    cgh.parallel_for(sycl::nd_range<1>(groups * wg, wg), [=](sycl::nd_item<1> it) {
      const int lid = (int)it.get_local_id(0);
      const int p = pfast ? lid % nb : lid / lpg, l = pfast ? lid / nb : lid % lpg;
      const int line = (int)it.get_group(0) * lpg + l;
      const bool valid = line < lines;
      for (int e = lid; e < nb * nb; e += wg) {
        const int r = e % nb, c = e / nb;
        T v = T(0);
        if (r == c && unit) v = T(1);
        else if (lower ? r >= c : r <= c) v = tre ? D[c + (long long)r * ld] : D[r + (long long)c * ld];
        Ms[r + c * nb] = v;
      }
      T *xp = X + (long long)p * ps + (long long)line * ls;
      Xs[p + l * nb] = valid ? al.get() * *xp : T(0);
      sycl::group_barrier(it.get_group());
      for (int s = 0; s < nb; ++s) {
        const int r = lower ? s : nb - 1 - s;
        // Xs[r] is final here (only later rows are written in this step)
        const T xr = Xs[r + l * nb] / Ms[r + r * nb];
        if (lower ? p > r : p < r) Xs[p + l * nb] -= Ms[p + r * nb] * xr;
        sycl::group_barrier(it.get_group());
      }
      if (valid) *xp = Xs[p + l * nb] / Ms[p + p * nb];
    });
  });
}

template <class T>
inline cublasStatus_t trsm(cublasContext *h, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans,
                           cublasDiagType_t diag, int m, int n, const T *alpha, const T *A, int lda, T *B, int ldb) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if ((side != CUBLAS_SIDE_LEFT && side != CUBLAS_SIDE_RIGHT) || !valid_fill(uplo) || !valid_op(trans) ||
      (diag != CUBLAS_DIAG_UNIT && diag != CUBLAS_DIAG_NON_UNIT) || m < 0 || n < 0 || !alpha)
    return CUBLAS_STATUS_INVALID_VALUE;
  const bool left = side == CUBLAS_SIDE_LEFT, tr = trans != CUBLAS_OP_N, unit = diag == CUBLAS_DIAG_UNIT;
  const int na = left ? m : n;
  if (lda < (na > 1 ? na : 1) || ldb < (m > 1 ? m : 1)) return CUBLAS_STATUS_INVALID_VALUE;
  if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
  const bool tre = left ? tr : !tr;                         // M(r, c) = A[c + r lda] when tre
  const bool lower = (uplo == CUBLAS_FILL_MODE_LOWER) != tre;  // M lower: forward substitution
  const long long ps = left ? 1 : ldb, ls = left ? ldb : 1;
  const int lines = left ? n : m;
  const sarg<T> al = scalar_arg(h, alpha);
  const cublasOperation_t opA = tr ? CUBLAS_OP_T : CUBLAS_OP_N;
  // op(A)[i0.., j0..] as a GEMM operand with transpose opA
  auto sub = [&](int i0, int j0) { return tr ? A + j0 + (long long)i0 * lda : A + i0 + (long long)j0 * lda; };
  CU2SYCL_TRY {
    sycl::queue &q = queue_of(h);
    // B[t0:t1] = be B[t0:t1] - M[t0:t1, p0:p1] X[p0:p1] (positions along the solve)
    auto update = [&](int p0, int p1, int t0, int t1, sarg<T> be) {
      if (t1 <= t0) return;
      if (left)  // B[t0:t1, :] -= op(A)[t0:t1, p0:p1] X[p0:p1, :]
        launch_tiled(q, gemm_params(opA, CUBLAS_OP_N, t1 - t0, n, p1 - p0, sval(T(-1)), sub(t0, p0), (long long)lda,
                                    (const T *)(B + p0), (long long)ldb, be, B + t0, (long long)ldb));
      else  // B[:, t0:t1] -= X[:, p0:p1] op(A)[p0:p1, t0:t1]
        launch_tiled(q, gemm_params(CUBLAS_OP_N, opA, m, t1 - t0, p1 - p0, sval(T(-1)),
                                    (const T *)(B + (long long)p0 * ldb), (long long)ldb, sub(p0, t0),
                                    (long long)lda, be, B + (long long)t0 * ldb, (long long)ldb));
    };
    // outer blocks of TRSM_OB (deep GEMM updates of the rest of B), each solved
    // as inner blocks of TRSM_NB with updates confined to the outer block
    const int nob = ceil_div(na, TRSM_OB);
    for (int so = 0; so < nob; ++so) {
      const int ob = lower ? so : nob - 1 - so;
      const int o0 = ob * TRSM_OB, o1 = sycl::min(na, o0 + TRSM_OB);
      const int nib = ceil_div(o1 - o0, TRSM_NB);
      for (int si = 0; si < nib; ++si) {
        const int ib = lower ? si : nib - 1 - si;
        const int p0 = o0 + ib * TRSM_NB, p1 = sycl::min(o1, p0 + TRSM_NB);
        const bool first = so == 0 && si == 0;
        trsm_block(q, A + p0 + (long long)p0 * lda, lda, p1 - p0, tre, lower, unit, B + p0 * ps, ps, ls, lines,
                   first ? al : sval(T(1)));
        update(p0, p1, lower ? p1 : o0, lower ? o1 : p0, first ? al : sval(T(1)));
      }
      update(o0, o1, lower ? o1 : 0, lower ? na : o0, so == 0 ? al : sval(T(1)));
    }
  } CU2SYCL_CATCH(const sycl::exception & cu2sycl_unused_e_) {
    return CUBLAS_STATUS_EXECUTION_FAILED;
  }
  return CUBLAS_STATUS_SUCCESS;
}

// ---------------------------------------------------------------------------
// trmm (cuBLAS v2, out of place): C = alpha op(A) B (left) or alpha B op(A)
// (right).  One tiled GEMM with op(A) masked to its triangle (and its k loop
// clipped to the triangle).  C may be B (BLAS-style in place) or overlap it:
// the product then goes through the handle's scratch buffer.
// ---------------------------------------------------------------------------
template <class T>
inline cublasStatus_t trmm(cublasContext *h, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans,
                           cublasDiagType_t diag, int m, int n, const T *alpha, const T *A, int lda, const T *B,
                           int ldb, T *C, int ldc) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if ((side != CUBLAS_SIDE_LEFT && side != CUBLAS_SIDE_RIGHT) || !valid_fill(uplo) || !valid_op(trans) ||
      (diag != CUBLAS_DIAG_UNIT && diag != CUBLAS_DIAG_NON_UNIT) || m < 0 || n < 0 || !alpha)
    return CUBLAS_STATUS_INVALID_VALUE;
  const bool left = side == CUBLAS_SIDE_LEFT, tr = trans != CUBLAS_OP_N;
  const int na = left ? m : n;
  if (lda < (na > 1 ? na : 1) || ldb < (m > 1 ? m : 1) || ldc < (m > 1 ? m : 1))
    return CUBLAS_STATUS_INVALID_VALUE;
  if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
  const int tmask = ((uplo == CUBLAS_FILL_MODE_LOWER) != tr) ? 1 : 2;  // triangle of op(A)
  const bool unit = diag == CUBLAS_DIAG_UNIT;
  const cublasOperation_t opA = tr ? CUBLAS_OP_T : CUBLAS_OP_N;
  CU2SYCL_TRY {
    sycl::queue &q = queue_of(h);
    const T *bl = B, *bh = B + (long long)(n - 1) * ldb + m;
    T *cl = C, *ch = C + (long long)(n - 1) * ldc + m;
    const bool overlap = (const T *)cl < bh && bl < (const T *)ch;
    T *out = C;
    long long ldo = ldc;
    if (overlap) {
      out = static_cast<T *>(scratch(h, q, (std::size_t)m * n * sizeof(T)));
      if (!out) return CUBLAS_STATUS_ALLOC_FAILED;
      ldo = m;
    }
    gemm_p<T> g = left ? gemm_params(opA, CUBLAS_OP_N, m, n, m, scalar_arg(h, alpha), A, lda, B, ldb, sval(T(0)),
                                     out, ldo)
                       : gemm_params(CUBLAS_OP_N, opA, m, n, n, scalar_arg(h, alpha), B, ldb, A, lda, sval(T(0)),
                                     out, ldo);
    if (left) { g.amask = tmask; g.aunit = unit; }
    else { g.bmask = tmask; g.bunit = unit; }
    launch_tiled(q, g);
    if (overlap) {
      const T *src = out;
      launch(q, sycl::range<2>((std::size_t)n, (std::size_t)m), [=](sycl::id<2> id) {
        C[id[1] + (long long)id[0] * ldc] = src[id[1] + (long long)id[0] * m];
      });
    }
  } CU2SYCL_CATCH(const sycl::exception & cu2sycl_unused_e_) {
    return CUBLAS_STATUS_EXECUTION_FAILED;
  }
  return CUBLAS_STATUS_SUCCESS;
}

template <class T>
inline cublasStatus_t dgmm(cublasContext *h, cublasSideMode_t side, int m, int n, const T *A, int lda, const T *x,
                           int incx, T *C, int ldc) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (m < 0 || n < 0) return CUBLAS_STATUS_INVALID_VALUE;
  if (m == 0 || n == 0) return CUBLAS_STATUS_SUCCESS;
  const bool left = side == CUBLAS_SIDE_LEFT;
  launch(queue_of(h), sycl::range<2>((size_t)n, (size_t)m), [=](sycl::id<2> id) {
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
  launch(queue_of(h), sycl::range<2>((size_t)n, (size_t)m), [=](sycl::id<2> id) {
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
  launch(queue_of(h), sycl::range<1>((size_t)n), [=](sycl::id<1> i) {
    y[vidx(i[0], n, incy)] += al.get() * x[vidx(i[0], n, incx)];
  });
  return CUBLAS_STATUS_SUCCESS;
}
template <class T>
inline cublasStatus_t scal(cublasContext *h, int n, const T *alpha, T *x, int incx) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (n <= 0 || incx <= 0) return CUBLAS_STATUS_SUCCESS;
  auto al = scalar_arg(h, alpha);
  launch(queue_of(h), sycl::range<1>((size_t)n), [=](sycl::id<1> i) { x[i[0] * incx] *= al.get(); });
  return CUBLAS_STATUS_SUCCESS;
}
template <class T>
inline cublasStatus_t copy(cublasContext *h, int n, const T *x, int incx, T *y, int incy) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (n <= 0) return CUBLAS_STATUS_SUCCESS;
  launch(queue_of(h), sycl::range<1>((size_t)n), [=](sycl::id<1> i) {
    y[vidx(i[0], n, incy)] = x[vidx(i[0], n, incx)];
  });
  return CUBLAS_STATUS_SUCCESS;
}
template <class T>
inline cublasStatus_t swap(cublasContext *h, int n, T *x, int incx, T *y, int incy) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (n <= 0) return CUBLAS_STATUS_SUCCESS;
  launch(queue_of(h), sycl::range<1>((size_t)n), [=](sycl::id<1> i) {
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
  // Fixed partition, so the sum is deterministic: G work-groups write partial
  // sums to the handle's scratch, one work-group adds them up (G == 1: the
  // first kernel finishes).  No allocation, and in device pointer mode no
  // host synchronization, like cuBLAS.
  constexpr int WG = 256;
  const bool empty = n <= 0 || (KIND != 0 && incx <= 0);
  const long long nn = empty ? 0 : n;
  const int G = nn <= 8LL * WG ? 1 : (int)std::min<long long>(ceil_div(nn, 8LL * WG), 4LL * compute_units(h, q));
  const bool dev_result = h->pointer_mode == CUBLAS_POINTER_MODE_DEVICE;
  T *part = static_cast<T *>(scratch(h, q, (std::size_t)(G + 1) * sizeof(T)));
  if (!part) return CUBLAS_STATUS_ALLOC_FAILED;
  T *out = dev_result ? result : part + G;
  auto term = [=](long long i) -> T {
    const T a = x[KIND == 0 ? vidx(i, n, incx) : i * incx];
    if constexpr (KIND == 0) return a * y[vidx(i, n, incy)];
    else if constexpr (KIND == 1) return a * a;
    else return sycl::fabs(a);
  };
  q.parallel_for(sycl::nd_range<1>(sycl::range<1>((std::size_t)G * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
    const long long g = (long long)it.get_group(0), l = (long long)it.get_local_id(0);
    T acc = T(0);
    for (long long i = g * WG + l; i < nn; i += (long long)G * WG) acc += term(i);
    acc = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<T>());
    if (l == 0) {
      if (G > 1) part[g] = acc;
      else if constexpr (KIND == 1) *out = sycl::sqrt(acc);
      else *out = acc;
    }
  });
  if (G > 1)
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
      T acc = T(0);
      for (int i = (int)it.get_local_id(0); i < G; i += WG) acc += part[i];
      acc = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<T>());
      if (it.get_local_id(0) == 0) {
        if constexpr (KIND == 1) *out = sycl::sqrt(acc);
        else *out = acc;
      }
    });
  if (!dev_result) q.memcpy(result, out, sizeof(T)).wait();
  return CUBLAS_STATUS_SUCCESS;
}
/// iamax / iamin: 1-based index of the first element of largest / smallest |x|
/// (0 when n <= 0 or incx <= 0).  Work-groups find their best |x| and its first
/// index; one work-group combines them.  No allocation; in device pointer mode
/// no host synchronization.
template <bool MAX, class T>
inline cublasStatus_t iamaxmin(cublasContext *h, int n, const T *x, int incx, int *result) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (!result) return CUBLAS_STATUS_INVALID_VALUE;
  auto &q = queue_of(h);
  constexpr int WG = 256;
  const long long nn = (n > 0 && incx > 0) ? n : 0;
  const int G = nn <= 8LL * WG ? 1 : (int)std::min<long long>(ceil_div(nn, 8LL * WG), 4LL * compute_units(h, q));
  const bool dev_result = h->pointer_mode == CUBLAS_POINTER_MODE_DEVICE;
  const std::size_t vbytes = ((std::size_t)G * sizeof(T) + 15) / 16 * 16;
  char *ws = static_cast<char *>(scratch(h, q, vbytes + (std::size_t)(G + 1) * sizeof(int)));
  if (!ws) return CUBLAS_STATUS_ALLOC_FAILED;
  T *pv = reinterpret_cast<T *>(ws);
  int *pi = reinterpret_cast<int *>(ws + vbytes);
  int *out = dev_result ? result : pi + G;
  auto better = [](T a, T b) { return MAX ? a > b : a < b; };
  const T worst = MAX ? T(-1) : std::numeric_limits<T>::infinity();
  cu2sycl::launch(q, sycl::nd_range<1>(sycl::range<1>((std::size_t)G * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
    const long long g = (long long)it.get_group(0), l = (long long)it.get_local_id(0);
    T bv = worst;
    long long bi = nn;   // first index of the best value seen by this work-item
    for (long long i = g * WG + l; i < nn; i += (long long)G * WG) {
      const T v = sycl::fabs(x[i * incx]);
      if (better(v, bv)) { bv = v; bi = i; }
    }
    const T gv = MAX ? sycl::reduce_over_group(it.get_group(), bv, sycl::maximum<T>())
                     : sycl::reduce_over_group(it.get_group(), bv, sycl::minimum<T>());
    const long long gi = sycl::reduce_over_group(it.get_group(), bv == gv ? bi : nn, sycl::minimum<long long>());
    if (l == 0) {
      if (G > 1) {
        pv[g] = gv;
        pi[g] = (int)gi;
      } else {
        *out = nn == 0 ? 0 : (int)gi + 1;
      }
    }
  });
  if (G > 1)
    cu2sycl::launch(q, sycl::nd_range<1>(sycl::range<1>(WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
      T bv = worst;
      int bi = (int)nn;
      for (int k = (int)it.get_local_id(0); k < G; k += WG)
        if (better(pv[k], bv) || (pv[k] == bv && pi[k] < bi)) { bv = pv[k]; bi = pi[k]; }
      const T gv = MAX ? sycl::reduce_over_group(it.get_group(), bv, sycl::maximum<T>())
                       : sycl::reduce_over_group(it.get_group(), bv, sycl::minimum<T>());
      const int gi = sycl::reduce_over_group(it.get_group(), bv == gv ? bi : (int)nn, sycl::minimum<int>());
      if (it.get_local_id(0) == 0) *out = gi + 1;
    });
  if (!dev_result) q.memcpy(result, out, sizeof(int)).wait();
  return CUBLAS_STATUS_SUCCESS;
}
}  // namespace l12
}  // namespace blas
}  // namespace cu2sycl

// NAME, NAME_v2 and the 64-bit size API NAME_64 (sizes and strides passed as
// int64_t convert to the int parameters; sizes beyond 2^31 are not supported)
#define CU2SYCL_BLAS_V2(NAME, ARGS, CALL)                                         \
  inline cublasStatus_t NAME ARGS { return CALL; }                                \
  inline cublasStatus_t NAME##_v2 ARGS { return CALL; }                           \
  inline cublasStatus_t NAME##_64 ARGS { return CALL; }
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
namespace cu2sycl::blas::detail {
inline cublasStatus_t gemm_f64(cublasContext *h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                               const void *alpha, operand A, long long lda, operand B, long long ldb,
                               const void *beta, operand C, long long ldc, int batch) {
  if (lda > INT32_MAX || ldb > INT32_MAX || ldc > INT32_MAX) return CUBLAS_STATUS_NOT_SUPPORTED;
  if (batch > 0 && (A.ptrs || B.ptrs || C.ptrs) && !(A.ptrs && B.ptrs && C.ptrs)) return CUBLAS_STATUS_INVALID_VALUE;
  return cu2sycl::blas::l12::gemm<double>(
      h, ta, tb, m, n, k, static_cast<const double *>(alpha), static_cast<const double *>(A.base), (int)lda,
      A.stride, static_cast<const double *>(B.base), (int)ldb, B.stride, static_cast<const double *>(beta),
      static_cast<double *>(const_cast<void *>(C.base)), (int)ldc, C.stride, batch,
      reinterpret_cast<const double *const *>(A.ptrs), reinterpret_cast<const double *const *>(B.ptrs),
      reinterpret_cast<double *const *>(const_cast<void *const *>(C.ptrs)));
}
}  // namespace cu2sycl::blas::detail
#define CU2SYCL_A_GEMV(T) (cublasHandle_t h, cublasOperation_t t, int m, int n, const T *alpha, const T *A, int lda, \
                           const T *x, int incx, const T *beta, T *y, int incy)
CU2SYCL_BLAS_SD(S, D, gemv, CU2SYCL_A_GEMV,
                cu2sycl::blas::l12::gemv(h, t, m, n, alpha, A, lda, x, incx, beta, y, incy))
#define CU2SYCL_A_SYRK(T) (cublasHandle_t h, cublasFillMode_t uplo, cublasOperation_t trans, int n, int k,            \
                           const T *alpha, const T *A, int lda, const T *beta, T *C, int ldc)
CU2SYCL_BLAS_SD(S, D, syrk, CU2SYCL_A_SYRK,
                cu2sycl::blas::l12::syrk(h, uplo, trans, n, k, alpha, A, lda, beta, C, ldc))
#define CU2SYCL_A_TRSM(T) (cublasHandle_t h, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans,   \
                           cublasDiagType_t diag, int m, int n, const T *alpha, const T *A, int lda, T *B, int ldb)
CU2SYCL_BLAS_SD(S, D, trsm, CU2SYCL_A_TRSM,
                cu2sycl::blas::l12::trsm(h, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb))
#define CU2SYCL_A_TRMM(T) (cublasHandle_t h, cublasSideMode_t side, cublasFillMode_t uplo, cublasOperation_t trans,   \
                           cublasDiagType_t diag, int m, int n, const T *alpha, const T *A, int lda, const T *B,      \
                           int ldb, T *C, int ldc)
CU2SYCL_BLAS_SD(S, D, trmm, CU2SYCL_A_TRMM,
                cu2sycl::blas::l12::trmm(h, side, uplo, trans, diag, m, n, alpha, A, lda, B, ldb, C, ldc))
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
// 64-bit size API (CUDA 12): the same operations with int64_t sizes and strides
inline cublasStatus_t cublasDotEx_64(cublasHandle_t h, int64_t n, const void *x, cudaDataType_t xType, int64_t incx,
                                     const void *y, cudaDataType_t yType, int64_t incy, void *result,
                                     cudaDataType_t resultType, cudaDataType_t executionType) {
  if (n > INT32_MAX || incx > INT32_MAX || incy > INT32_MAX) return CUBLAS_STATUS_NOT_SUPPORTED;
  return cublasDotEx(h, (int)n, x, xType, (int)incx, y, yType, (int)incy, result, resultType, executionType);
}
inline cublasStatus_t cublasDotcEx_64(cublasHandle_t h, int64_t n, const void *x, cudaDataType_t xType, int64_t incx,
                                      const void *y, cudaDataType_t yType, int64_t incy, void *result,
                                      cudaDataType_t resultType, cudaDataType_t executionType) {
  return cublasDotEx_64(h, n, x, xType, incx, y, yType, incy, result, resultType, executionType);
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
  launch(queue_of(h), sycl::range<1>((std::size_t)batch), [=](sycl::id<1> id) {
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

// ---------------------------------------------------------------------------
// complex level 1 (C / Z), rot and rotg
// ---------------------------------------------------------------------------
#include "cu2sycl/cucomplex.hpp"

namespace cu2sycl {
namespace blas {
namespace l12 {
template <class C> struct real_of;
template <> struct real_of<float2> { using type = float; };
template <> struct real_of<double2> { using type = double; };
template <class C> inline C cmul(const C &a, const C &b) { return C{a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x}; }
/// scalar_arg for any value type (value-initialised instead of T(0))
template <class T>
inline sarg<T> any_scalar_arg(const cublasContext *h, const T *x) {
  if (h->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) return sarg<T>{T{}, x};
  return sarg<T>{*x, nullptr};
}

template <class C>
inline cublasStatus_t caxpy(cublasContext *h, int n, const C *alpha, const C *x, int incx, C *y, int incy) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (n <= 0) return CUBLAS_STATUS_SUCCESS;
  auto al = any_scalar_arg(h, alpha);
  launch(queue_of(h), sycl::range<1>((size_t)n), [=](sycl::id<1> i) {
    C &d = y[vidx(i[0], n, incy)];
    const C p = cmul(al.get(), x[vidx(i[0], n, incx)]);
    d.x += p.x;
    d.y += p.y;
  });
  return CUBLAS_STATUS_SUCCESS;
}
template <class C, class S>   // S = C (Cscal) or the real type (Csscal / Zdscal)
inline cublasStatus_t cscal(cublasContext *h, int n, const S *alpha, C *x, int incx) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (n <= 0 || incx <= 0) return CUBLAS_STATUS_SUCCESS;
  auto al = any_scalar_arg(h, alpha);
  launch(queue_of(h), sycl::range<1>((size_t)n), [=](sycl::id<1> i) {
    C &v = x[i[0] * incx];
    if constexpr (std::is_same_v<S, C>) v = cmul(al.get(), v);
    else { v.x *= al.get(); v.y *= al.get(); }
  });
  return CUBLAS_STATUS_SUCCESS;
}
/// dotu / dotc (CONJ: conj(x) . y), complex result through the pointer mode
template <bool CONJ, class C>
inline cublasStatus_t cdot(cublasContext *h, int n, const C *x, int incx, const C *y, int incy, C *result) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (!result) return CUBLAS_STATUS_INVALID_VALUE;
  using R = typename real_of<C>::type;
  auto &q = queue_of(h);
  R *tmp = sycl::malloc_device<R>(2, q);
  q.memset(tmp, 0, 2 * sizeof(R));
  if (n > 0) {
    q.submit([&](sycl::handler &cgh) {
      cgh.parallel_for(sycl::range<1>((size_t)n), sycl::reduction(tmp, sycl::plus<R>()),
                       sycl::reduction(tmp + 1, sycl::plus<R>()), [=](sycl::id<1> i, auto &re, auto &im) {
                         C a = x[vidx(i[0], n, incx)];
                         if (CONJ) a.y = -a.y;
                         const C p = cmul(a, y[vidx(i[0], n, incy)]);
                         re += p.x;
                         im += p.y;
                       });
    });
  }
  q.memcpy(result, tmp, 2 * sizeof(R)).wait();
  sycl::free(tmp, q);
  return CUBLAS_STATUS_SUCCESS;
}
/// Scnrm2 (KIND 1: sqrt(sum |x|^2)) / Scasum (KIND 2: sum |Re| + |Im|), real result
template <int KIND, class C>
inline cublasStatus_t creduce(cublasContext *h, int n, const C *x, int incx, typename real_of<C>::type *result) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (!result) return CUBLAS_STATUS_INVALID_VALUE;
  using R = typename real_of<C>::type;
  auto &q = queue_of(h);
  R *tmp = sycl::malloc_device<R>(1, q);
  q.memset(tmp, 0, sizeof(R));
  if (n > 0 && incx > 0) {
    q.submit([&](sycl::handler &cgh) {
      cgh.parallel_for(sycl::range<1>((size_t)n), sycl::reduction(tmp, sycl::plus<R>()), [=](sycl::id<1> i, auto &acc) {
        const C a = x[i[0] * incx];
        if constexpr (KIND == 1) acc += a.x * a.x + a.y * a.y;
        else acc += sycl::fabs(a.x) + sycl::fabs(a.y);
      });
    });
  }
  if constexpr (KIND == 1) q.single_task([=] { *tmp = sycl::sqrt(*tmp); });
  return put_result(h, q, tmp, result);
}
/// Icamax / Icamin: 1-based index of the first element of largest / smallest |Re| + |Im|
template <bool MAX, class C>
inline cublasStatus_t ciamaxmin(cublasContext *h, int n, const C *x, int incx, int *result) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (!result) return CUBLAS_STATUS_INVALID_VALUE;
  using R = typename real_of<C>::type;
  auto &q = queue_of(h);
  R *best = sycl::malloc_device<R>(1, q);
  int *idx = sycl::malloc_device<int>(1, q);
  const int zero = 0;
  q.memcpy(idx, &zero, sizeof(int)).wait();
  if (n > 0 && incx > 0) {
    const R init = MAX ? R(0) : std::numeric_limits<R>::infinity();
    q.memcpy(best, &init, sizeof(R)).wait();
    q.submit([&](sycl::handler &cgh) {
      if constexpr (MAX)
        cgh.parallel_for(sycl::range<1>((size_t)n), sycl::reduction(best, sycl::maximum<R>()), [=](sycl::id<1> i, auto &acc) {
          const C a = x[i[0] * incx];
          acc.combine(sycl::fabs(a.x) + sycl::fabs(a.y));
        });
      else
        cgh.parallel_for(sycl::range<1>((size_t)n), sycl::reduction(best, sycl::minimum<R>()), [=](sycl::id<1> i, auto &acc) {
          const C a = x[i[0] * incx];
          acc.combine(sycl::fabs(a.x) + sycl::fabs(a.y));
        });
    });
    const int big = n + 1;
    q.memcpy(idx, &big, sizeof(int)).wait();
    q.submit([&](sycl::handler &cgh) {
      cgh.parallel_for(sycl::range<1>((size_t)n), sycl::reduction(idx, sycl::minimum<int>()), [=](sycl::id<1> i, auto &acc) {
        const C a = x[i[0] * incx];
        if (sycl::fabs(a.x) + sycl::fabs(a.y) == *best) acc.combine((int)i[0] + 1);
      });
    });
  }
  q.memcpy(result, idx, sizeof(int)).wait();
  sycl::free(best, q);
  sycl::free(idx, q);
  return CUBLAS_STATUS_SUCCESS;
}
/// rot: x' = c x + s y, y' = c y - s x (real vectors)
template <class T>
inline cublasStatus_t rot(cublasContext *h, int n, T *x, int incx, T *y, int incy, const T *c, const T *s) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (n <= 0) return CUBLAS_STATUS_SUCCESS;
  auto cc = scalar_arg(h, c);
  auto ss = scalar_arg(h, s);
  launch(queue_of(h), sycl::range<1>((size_t)n), [=](sycl::id<1> i) {
    T &a = x[vidx(i[0], n, incx)];
    T &b = y[vidx(i[0], n, incy)];
    const T xa = a, yb = b, cv = cc.get(), sv = ss.get();
    a = cv * xa + sv * yb;
    b = cv * yb - sv * xa;
  });
  return CUBLAS_STATUS_SUCCESS;
}
/// rotg: the Givens rotation zeroing b (reference BLAS srotg / drotg)
template <class T>
inline void rotg_ref(T *a, T *b, T *c, T *s) {
  const T aa = *a, bb = *b;
  const T roe = sycl::fabs(aa) > sycl::fabs(bb) ? aa : bb;
  const T scale = sycl::fabs(aa) + sycl::fabs(bb);
  T r, z;
  if (scale == T(0)) {
    *c = T(1);
    *s = T(0);
    r = T(0);
    z = T(0);
  } else {
    r = scale * sycl::sqrt((aa / scale) * (aa / scale) + (bb / scale) * (bb / scale));
    r = (roe < T(0) ? T(-1) : T(1)) * r;
    *c = aa / r;
    *s = bb / r;
    z = T(1);
    if (sycl::fabs(aa) > sycl::fabs(bb)) z = *s;
    if (sycl::fabs(bb) >= sycl::fabs(aa) && *c != T(0)) z = T(1) / *c;
  }
  *a = r;
  *b = z;
}
template <class T>
inline cublasStatus_t rotg(cublasContext *h, T *a, T *b, T *c, T *s) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (h->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
    queue_of(h).single_task([=] { rotg_ref(a, b, c, s); }).wait();
  } else {
    rotg_ref(a, b, c, s);
  }
  return CUBLAS_STATUS_SUCCESS;
}
}  // namespace l12
}  // namespace blas
}  // namespace cu2sycl

#define CU2SYCL_BLAS_CZ(REST, ARGS_T, CALL_T)               \
  CU2SYCL_BLAS_V2(cublasC##REST, ARGS_T(cuComplex), CALL_T) \
  CU2SYCL_BLAS_V2(cublasZ##REST, ARGS_T(cuDoubleComplex), CALL_T)
CU2SYCL_BLAS_CZ(axpy, CU2SYCL_A_AXPY, cu2sycl::blas::l12::caxpy(h, n, alpha, x, incx, y, incy))
CU2SYCL_BLAS_CZ(scal, CU2SYCL_A_SCAL, cu2sycl::blas::l12::cscal(h, n, alpha, x, incx))
CU2SYCL_BLAS_CZ(copy, CU2SYCL_A_COPY, cu2sycl::blas::l12::copy(h, n, x, incx, y, incy))
CU2SYCL_BLAS_CZ(swap, CU2SYCL_A_SWAP, cu2sycl::blas::l12::swap(h, n, x, incx, y, incy))
CU2SYCL_BLAS_CZ(dotu, CU2SYCL_A_DOT, cu2sycl::blas::l12::cdot<false>(h, n, x, incx, y, incy, result))
CU2SYCL_BLAS_CZ(dotc, CU2SYCL_A_DOT, cu2sycl::blas::l12::cdot<true>(h, n, x, incx, y, incy, result))
#undef CU2SYCL_BLAS_CZ
CU2SYCL_BLAS_V2(cublasCsscal, (cublasHandle_t h, int n, const float *alpha, cuComplex *x, int incx),
                cu2sycl::blas::l12::cscal(h, n, alpha, x, incx))
CU2SYCL_BLAS_V2(cublasZdscal, (cublasHandle_t h, int n, const double *alpha, cuDoubleComplex *x, int incx),
                cu2sycl::blas::l12::cscal(h, n, alpha, x, incx))
CU2SYCL_BLAS_V2(cublasScnrm2, (cublasHandle_t h, int n, const cuComplex *x, int incx, float *result),
                cu2sycl::blas::l12::creduce<1>(h, n, x, incx, result))
CU2SYCL_BLAS_V2(cublasDznrm2, (cublasHandle_t h, int n, const cuDoubleComplex *x, int incx, double *result),
                cu2sycl::blas::l12::creduce<1>(h, n, x, incx, result))
CU2SYCL_BLAS_V2(cublasScasum, (cublasHandle_t h, int n, const cuComplex *x, int incx, float *result),
                cu2sycl::blas::l12::creduce<2>(h, n, x, incx, result))
CU2SYCL_BLAS_V2(cublasDzasum, (cublasHandle_t h, int n, const cuDoubleComplex *x, int incx, double *result),
                cu2sycl::blas::l12::creduce<2>(h, n, x, incx, result))
CU2SYCL_BLAS_V2(cublasIcamax, CU2SYCL_A_IAM(cuComplex), cu2sycl::blas::l12::ciamaxmin<true>(h, n, x, incx, result))
CU2SYCL_BLAS_V2(cublasIzamax, CU2SYCL_A_IAM(cuDoubleComplex), cu2sycl::blas::l12::ciamaxmin<true>(h, n, x, incx, result))
CU2SYCL_BLAS_V2(cublasIcamin, CU2SYCL_A_IAM(cuComplex), cu2sycl::blas::l12::ciamaxmin<false>(h, n, x, incx, result))
CU2SYCL_BLAS_V2(cublasIzamin, CU2SYCL_A_IAM(cuDoubleComplex), cu2sycl::blas::l12::ciamaxmin<false>(h, n, x, incx, result))
#define CU2SYCL_A_ROT(T) (cublasHandle_t h, int n, T *x, int incx, T *y, int incy, const T *c, const T *s)
CU2SYCL_BLAS_SD(S, D, rot, CU2SYCL_A_ROT, cu2sycl::blas::l12::rot(h, n, x, incx, y, incy, c, s))
#define CU2SYCL_A_ROTG(T) (cublasHandle_t h, T *a, T *b, T *c, T *s)
CU2SYCL_BLAS_SD(S, D, rotg, CU2SYCL_A_ROTG, cu2sycl::blas::l12::rotg(h, a, b, c, s))

// ---------------------------------------------------------------------------
// cublas{S,D,C,Z}gelsBatched (trans N, m >= n): least squares min ||A x - C||
// for every batch entry through Householder QR (LAPACK geqrf / larfg
// conventions: A is overwritten by R and the Householder vectors, C by
// Q^H C, then its first n rows by the solution of R x = (Q^H C)[0:n]).  One
// 256-item work-group per matrix: norms through work-group reductions, the
// reflector applied one column per sub-group, back substitution one barrier
// per row.  devInfoArray[b] = j > 0 when R(j, j) is zero (no solution is
// computed for that entry).
// ---------------------------------------------------------------------------
namespace cu2sycl {
namespace blas {
namespace l12 {
// scalar helpers for real (float, double) and complex (float2, double2) types
inline float g_re(float v) { return v; }
inline double g_re(double v) { return v; }
inline float g_re(float2 v) { return v.x; }
inline double g_re(double2 v) { return v.x; }
inline float g_im(float) { return 0.f; }
inline double g_im(double) { return 0.0; }
inline float g_im(float2 v) { return v.y; }
inline double g_im(double2 v) { return v.y; }
template <class T> struct g_cplx : std::false_type {};
template <> struct g_cplx<float2> : std::true_type {};
template <> struct g_cplx<double2> : std::true_type {};
template <class T, class R>
inline T g_make(R re, R im) {
  if constexpr (g_cplx<T>::value) return T{re, im};
  else { (void)im; return re; }
}
template <class T> inline T g_conj(T v) { return g_make<T>(g_re(v), -g_im(v)); }
template <class T> inline T g_mul(T a, T b) {
  if constexpr (g_cplx<T>::value) return T{a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
  else return a * b;
}
template <class T> inline T g_sub(T a, T b) { return g_make<T>(g_re(a) - g_re(b), g_im(a) - g_im(b)); }
template <class T> inline T g_div(T a, T b) {
  if constexpr (g_cplx<T>::value) {
    const auto d = b.x * b.x + b.y * b.y;
    return T{(a.x * b.x + a.y * b.y) / d, (a.y * b.x - a.x * b.y) / d};
  } else {
    return a / b;
  }
}

template <class T>
inline cublasStatus_t gels_batched(cublasContext *h, cublasOperation_t trans, int m, int n, int nrhs,
                                   T *const Aarray[], int lda, T *const Carray[], int ldc, int *info, int *dev_info,
                                   int batch) {
  if (info) *info = 0;
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  int bad = 0;
  if (m < 0) bad = -3;
  else if (n < 0) bad = -4;
  else if (nrhs < 0) bad = -5;
  else if (lda < (m > 1 ? m : 1)) bad = -7;
  else if (ldc < (m > 1 ? m : 1)) bad = -9;
  else if (batch < 0) bad = -12;
  if (bad) {
    if (info) *info = bad;
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  if (trans != CUBLAS_OP_N) { if (info) *info = -2; return CUBLAS_STATUS_NOT_SUPPORTED; }
  if (m < n) { if (info) *info = -3; return CUBLAS_STATUS_NOT_SUPPORTED; }
  if (batch == 0 || n == 0) {
    if (batch > 0 && dev_info) queue_of(h).fill(dev_info, 0, (std::size_t)batch);
    return CUBLAS_STATUS_SUCCESS;
  }
  using R = decltype(g_re(T{}));
  constexpr int WG = 256;
  CU2SYCL_TRY {
    queue_of(h).parallel_for(sycl::nd_range<1>((std::size_t)batch * WG, WG), [=](sycl::nd_item<1> it) {
      const int b = (int)it.get_group(0), lid = (int)it.get_local_id(0);
      const auto grp = it.get_group();
      const sycl::sub_group sg = it.get_sub_group();
      const int sgid = (int)sg.get_group_linear_id(), nsg = (int)sg.get_group_linear_range();
      const int lane = (int)sg.get_local_linear_id(), sgs = (int)sg.get_local_linear_range();
      T *A = Aarray[b];
      T *C = Carray[b];
      auto a = [&](int i, int j) -> T & { return A[i + (long long)j * lda]; };
      auto c = [&](int i, int j) -> T & { return C[i + (long long)j * ldc]; };
      for (int j = 0; j < n; ++j) {
        // reflector H = I - tau v v^H with v[j] = 1 zeroing A[j+1:m, j]
        const T alpha = a(j, j);
        R part = R(0);
        for (int i = j + 1 + lid; i < m; i += WG) {
          const T x = a(i, j);
          part += g_re(x) * g_re(x) + g_im(x) * g_im(x);
        }
        const R xnorm2 = sycl::reduce_over_group(grp, part, sycl::plus<R>());
        if (xnorm2 == R(0) && g_im(alpha) == R(0)) {  // H = I
          sycl::group_barrier(grp);
          continue;
        }
        const R ar = g_re(alpha), ai = g_im(alpha);
        R beta = sycl::sqrt(ar * ar + ai * ai + xnorm2);
        if (ar >= R(0)) beta = -beta;
        const T tau = g_make<T>((beta - ar) / beta, -ai / beta);
        const T scal = g_div(g_make<T>(R(1), R(0)), g_sub(alpha, g_make<T>(beta, R(0))));
        for (int i = j + 1 + lid; i < m; i += WG) a(i, j) = g_mul(a(i, j), scal);
        if (lid == 0) a(j, j) = g_make<T>(beta, R(0));
        sycl::group_barrier(grp);
        // apply H^H = I - conj(tau) v v^H to A[:, j+1:n] and to C: one column per sub-group
        const T ctau = g_conj(tau);
        for (int col = sgid; col < (n - j - 1) + nrhs; col += nsg) {
          T *x = col < n - j - 1 ? &a(0, j + 1 + col) : &c(0, col - (n - j - 1));
          R wr = R(0), wi = R(0);
          for (int i = j + lane; i < m; i += sgs) {
            const T v = i == j ? g_make<T>(R(1), R(0)) : a(i, j);
            const T p = g_mul(g_conj(v), x[i]);
            wr += g_re(p);
            wi += g_im(p);
          }
          wr = sycl::reduce_over_group(sg, wr, sycl::plus<R>());
          if constexpr (g_cplx<T>::value) wi = sycl::reduce_over_group(sg, wi, sycl::plus<R>());
          const T f = g_mul(ctau, g_make<T>(wr, wi));
          for (int i = j + lane; i < m; i += sgs) {
            const T v = i == j ? g_make<T>(R(1), R(0)) : a(i, j);
            x[i] = g_sub(x[i], g_mul(f, v));
          }
        }
        sycl::group_barrier(grp);
      }
      int zero = 0;
      for (int j = 0; j < n && !zero; ++j)
        if (g_re(a(j, j)) == R(0) && g_im(a(j, j)) == R(0)) zero = j + 1;
      if (lid == 0 && dev_info) dev_info[b] = zero;
      if (zero) return;  // uniform across the work-group
      // R x = (Q^H C)[0:n], upper triangular back substitution
      for (int r = n - 1; r >= 0; --r) {
        for (int col = lid; col < nrhs; col += WG) c(r, col) = g_div(c(r, col), a(r, r));
        sycl::group_barrier(grp);
        for (int e = lid; e < r * nrhs; e += WG) {
          const int i = e % r, col = e / r;
          c(i, col) = g_sub(c(i, col), g_mul(a(i, r), c(r, col)));
        }
        sycl::group_barrier(grp);
      }
    });
  } CU2SYCL_CATCH(const sycl::exception & cu2sycl_unused_e_) {
    return CUBLAS_STATUS_EXECUTION_FAILED;
  }
  return CUBLAS_STATUS_SUCCESS;
}
}  // namespace l12
}  // namespace blas
}  // namespace cu2sycl

#define CU2SYCL_A_GELS(T) (cublasHandle_t h, cublasOperation_t trans, int m, int n, int nrhs, T *const Aarray[], \
                           int lda, T *const Carray[], int ldc, int *info, int *devInfoArray, int batchSize)
#define CU2SYCL_GELS(NAME, T)                                                                                \
  inline cublasStatus_t NAME CU2SYCL_A_GELS(T) {                                                            \
    return cu2sycl::blas::l12::gels_batched(h, trans, m, n, nrhs, Aarray, lda, Carray, ldc, info, devInfoArray, \
                                            batchSize);                                                      \
  }
CU2SYCL_GELS(cublasSgelsBatched, float)
CU2SYCL_GELS(cublasDgelsBatched, double)
CU2SYCL_GELS(cublasCgelsBatched, cuComplex)
CU2SYCL_GELS(cublasZgelsBatched, cuDoubleComplex)
#undef CU2SYCL_GELS
#undef CU2SYCL_A_GELS

#undef CU2SYCL_A_GEMM
#undef CU2SYCL_A_GEMV
#undef CU2SYCL_A_SYRK
#undef CU2SYCL_A_TRSM
#undef CU2SYCL_A_TRMM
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
#undef CU2SYCL_A_ROT
#undef CU2SYCL_A_ROTG
