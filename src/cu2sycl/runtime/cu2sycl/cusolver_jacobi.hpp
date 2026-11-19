// cu2sycl/cusolver_jacobi.hpp — device Jacobi solvers behind cuSOLVER's SVD
// and symmetric eigen routines.  Included by cu2sycl/cusolver.hpp (it uses
// that header's handle, launch helpers and geqrf / orgqr bodies).
//
//   SVD     one-sided (Hestenes) Jacobi.  The columns of a working copy G of
//           A are rotated in pairs until they are mutually orthogonal; then
//           sigma_j = ||g_j||, u_j = g_j / sigma_j, and the rotations
//           accumulated in V give the right singular vectors.  A wide matrix
//           (m < n) is factored through A^T.
//   eigen   two-sided cyclic Jacobi on a full symmetric copy of A (one launch
//           computes a round's rotations, one applies them as 2 x 2 blocks).
//
// The parallel round-robin ordering: a sweep is Np - 1 rounds (Np = n
// rounded up to even) of Np / 2 disjoint column pairs, all rotated at once.
// Small problems run every sweep in one work-group (one launch per matrix,
// which is also how the batched routines run).  Larger ones launch one kernel
// per round over the whole device, one sub-group per column pair.  A sweep in
// which no pair needed a rotation (|g_p . g_q| <= tol ||g_p|| ||g_q||, tol at
// least sqrt(m) eps; columns at the rounding level of ||A|| count as zero)
// ends the iteration; the host reads that flag once per sweep.
//
// Full U (jobu = 'A' with m > n) and the left vectors of zero singular values
// are completed to an orthonormal basis with Householder QR (geqrf + orgqr).
#pragma once
#include "cu2sycl/exceptions.hpp"

namespace cu2sycl {
namespace solver {

// ---------------------------------------------------------------------------
// shared pieces
// ---------------------------------------------------------------------------
/// round-robin pair `pi` of round `r` over Np (even) indices; p < q
inline void rr_pair(int Np, int r, int pi, int &p, int &q) {
  auto idx = [=](int x) { return x == 0 ? 0 : ((x - 1 + r) % (Np - 1)) + 1; };
  const int a = idx(pi), b = idx(Np - 1 - pi);
  p = a < b ? a : b;
  q = a < b ? b : a;
}

/// Jacobi options (syevjInfo / gesvdjInfo, or the defaults of syevd / gesvd)
struct jacobi_opts {
  double tol = 0;      // <= 0: machine epsilon
  int max_sweeps = 0;  // <= 0: default for the type
  bool sort = true;
};
/// what a Jacobi run reports back (syevj/gesvdj GetSweeps / GetResidual)
struct jacobi_stats {
  int sweeps = 0;
  double residual = 0;
};

template <class T>
inline T jacobi_tol(const jacobi_opts &o) {
  const double e = std::numeric_limits<T>::epsilon();
  return (T)(o.tol > e ? o.tol : e);
}
template <class T>
inline int jacobi_sweeps(const jacobi_opts &o) {
  return o.max_sweeps > 0 ? o.max_sweeps : (sizeof(T) == 4 ? 40 : 60);
}

/// device scratch: the caller's workspace when it is big enough, else a
/// temporary allocation released (after the queue drains) by the destructor
struct scratch {
  sycl::queue *q = nullptr;
  void *own = nullptr;
  char *p = nullptr;
  scratch(sycl::queue &qq, void *work, std::size_t have, std::size_t need) : q(&qq) {
    if (work && have >= need) {
      p = (char *)work;
    } else {
      own = sycl::malloc_device(need ? need : 1, qq);
      if (!own) CU2SYCL_THROW(sycl::exception(sycl::make_error_code(sycl::errc::memory_allocation)));
      p = (char *)own;
    }
  }
  scratch(const scratch &) = delete;
  scratch &operator=(const scratch &) = delete;
  ~scratch() {
    if (own) {
      CU2SYCL_TRY {
        q->wait();
      } CU2SYCL_CATCH_ALL {
      }
      sycl::free(own, *q);
    }
  }
  template <class U>
  U *take(std::size_t count) {  // carve `count` U's, 256-byte aligned
    U *r = (U *)p;
    p += (count * sizeof(U) + 255) / 256 * 256;
    return r;
  }
};
inline std::size_t carve(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

/// largest sub-group size of the device (sizes a launch that maps pairs to sub-groups)
inline int max_sg(sycl::queue &q) {
  int m = 1;
  for (auto s : q.get_device().get_info<sycl::info::device::sub_group_sizes>()) m = std::max(m, (int)s);
  return m;
}

template <class T>
inline void atomic_or_flag(int *f) {
  sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device> a(*f);
  a.store(1);
}
template <class T>
inline void atomic_add_d(T *p, T v) {
  sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device> a(*p);
  a.fetch_add(v);
}

// ---------------------------------------------------------------------------
// one-sided Jacobi SVD
// ---------------------------------------------------------------------------
/// Rotate columns p, q of G (m rows) and V (nv rows) so that g_p . g_q = 0.
/// Executed by one sub-group (or any group: `Grp` with reduce_over_group).
/// Returns whether a rotation was applied; adds gamma^2 to *resid.
template <class T, class Grp>
inline bool svd_rotate(Grp g, int l, int L, T *G, i64 ldg, int m, T *V, i64 ldv, int nv, int p, int q, T tol,
                       T zero2, T &gamma2) {
  T *gp = G + p * ldg, *gq = G + q * ldg;
  T a = 0, b = 0, c = 0;
  for (int i = l; i < m; i += L) {
    const T x = gp[i], y = gq[i];
    a += x * x;
    b += y * y;
    c += x * y;
  }
  a = sycl::reduce_over_group(g, a, sycl::plus<T>());
  b = sycl::reduce_over_group(g, b, sycl::plus<T>());
  c = sycl::reduce_over_group(g, c, sycl::plus<T>());
  gamma2 = c * c;
  // columns at the rounding level of ||A|| count as zero: nothing to rotate
  if (c == T(0) || !(a > zero2) || !(b > zero2) || !(sycl::fabs(c) > tol * sycl::sqrt(a) * sycl::sqrt(b)))
    return false;
  const T zeta = (b - a) / (T(2) * c);
  const T t = sycl::copysign(T(1), zeta) / (sycl::fabs(zeta) + sycl::hypot(T(1), zeta));
  const T cs = T(1) / sycl::sqrt(T(1) + t * t), sn = cs * t;
  for (int i = l; i < m; i += L) {
    const T x = gp[i], y = gq[i];
    gp[i] = cs * x - sn * y;
    gq[i] = sn * x + cs * y;
  }
  T *vp = V + p * ldv, *vq = V + q * ldv;
  for (int i = l; i < nv; i += L) {
    const T x = vp[i], y = vq[i];
    vp[i] = cs * x - sn * y;
    vq[i] = sn * x + cs * y;
  }
  return true;
}

/// Where the singular vectors go.  `left` receives u_j (from G), `right`
/// receives v_j (from V); each may be written as columns (ld = column
/// stride) or transposed as rows (VT), and may be absent.
template <class T>
struct svd_dest {
  T *p = nullptr;
  i64 ld = 0;
  bool rows = false;  // write vector k as row k (transposed)
  void put(int k, int i, T v) const {
    if (rows)
      p[k + i * ld] = v;
    else
      p[i + k * ld] = v;
  }
};

/// Finish: sigma_j = ||g_j||, ranks (descending unless !sort), S[rank], left
/// column rank = g_j / sigma_j (zero when sigma_j <= thr), right column rank
/// = v_j.  `nsmall` counts the sigma_j <= thr.  Group-wide body (one group
/// per matrix) for the single-work-group path.
template <class T>
inline void svd_finish_group(sycl::nd_item<1> &it, T *G, i64 ldg, int m, int n, const T *V, i64 ldv, T *S,
                             svd_dest<T> L, svd_dest<T> R, bool sort, T *nrm, int *nsmall) {
  auto g = it.get_group();
  auto sg = it.get_sub_group();
  const int lid = (int)it.get_local_id(0), ls = (int)it.get_local_range(0);
  const int sl = (int)sg.get_local_linear_id(), sL = (int)sg.get_local_linear_range();
  const int sid = (int)sg.get_group_linear_id(), ns = (int)sg.get_group_linear_range();
  for (int j = sid; j < n; j += ns) {
    T s = 0;
    for (int i = sl; i < m; i += sL) s += G[i + j * ldg] * G[i + j * ldg];
    s = sycl::reduce_over_group(sg, s, sycl::plus<T>());
    if (sl == 0) nrm[j] = sycl::sqrt(s);
  }
  sycl::group_barrier(g);
  T mx = 0;
  for (int j = lid; j < n; j += ls) mx = sycl::fmax(mx, nrm[j]);
  mx = sycl::reduce_over_group(g, mx, sycl::maximum<T>());
  const T thr = mx * std::numeric_limits<T>::epsilon() * T(m > n ? m : n);
  int small = 0;
  for (int j = 0; j < n; ++j) {
    const T sj = nrm[j];
    int rank = j;
    if (sort) {
      rank = 0;
      for (int k = 0; k < n; ++k) rank += (nrm[k] > sj) || (nrm[k] == sj && k < j);
    }
    if (lid == 0) S[rank] = sj;
    const bool zero = !(sj > thr);
    small += zero;
    if (L.p)
      for (int i = lid; i < m; i += ls) L.put(rank, i, zero ? T(0) : G[i + j * ldg] / sj);
    if (R.p)
      for (int i = lid; i < n; i += ls) R.put(rank, i, V[i + j * ldv]);
  }
  if (lid == 0 && nsmall) *nsmall = small;
}

/// Single-work-group SVD of the m x n (m >= n) matrix in G: sets V = I, then
/// runs sweeps until none rotates.  Returns the number of sweeps.
template <class T>
inline int svd_group(sycl::nd_item<1> &it, T *G, i64 ldg, int m, int n, T *V, i64 ldv, T tol, int max_sweeps,
                     T &resid) {
  auto g = it.get_group();
  auto sg = it.get_sub_group();
  const int lid = (int)it.get_local_id(0), ls = (int)it.get_local_range(0);
  const int sl = (int)sg.get_local_linear_id(), sL = (int)sg.get_local_linear_range();
  const int sid = (int)sg.get_group_linear_id(), ns = (int)sg.get_group_linear_range();
  for (i64 e = lid; e < (i64)n * n; e += ls) {
    const i64 j = e / n, i = e - j * n;
    V[i + j * ldv] = i == j ? T(1) : T(0);
  }
  T f2 = 0;
  for (i64 e = lid; e < (i64)m * n; e += ls) {
    const i64 j = e / m, i = e - j * m;
    f2 += G[i + j * ldg] * G[i + j * ldg];
  }
  const T eps = std::numeric_limits<T>::epsilon();
  const T zero2 = sycl::reduce_over_group(g, f2, sycl::plus<T>()) * eps * eps;
  tol = sycl::fmax(tol, eps * sycl::sqrt(T(m)));
  sycl::group_barrier(g);
  const int Np = n + (n & 1), npairs = Np / 2;
  int sweep = 0;
  resid = 0;
  while (sweep < max_sweeps) {
    ++sweep;
    int rot = 0;
    T r2 = 0;
    for (int r = 0; r < Np - 1; ++r) {
      for (int pi = sid; pi < npairs; pi += ns) {
        int p, q;
        rr_pair(Np, r, pi, p, q);
        if (q >= n) continue;
        T g2;
        rot |= svd_rotate(sg, sl, sL, G, ldg, m, V, ldv, n, p, q, tol, zero2, g2);
        if (sl == 0) r2 += g2;
      }
      sycl::group_barrier(g);
    }
    resid = sycl::sqrt(sycl::reduce_over_group(g, r2, sycl::plus<T>()));
    if (!sycl::reduce_over_group(g, rot, sycl::maximum<int>())) break;
  }
  return sweep;
}

/// One round of the multi-work-group SVD: one sub-group per pair.
template <class T>
inline void svd_round(sycl::queue &q, int sgmax, T *G, i64 ldg, int m, int n, T *V, i64 ldv, int r, T tol,
                      T zero2, int *flag, T *resid) {
  const int Np = n + (n & 1), npairs = Np / 2;
  const int wg = 256, per = std::max(1, wg / sgmax);
  const i64 groups = (npairs + per - 1) / per;
  q.parallel_for(sycl::nd_range<1>(sycl::range<1>((std::size_t)(groups * wg)), sycl::range<1>((std::size_t)wg)),
                 [=](sycl::nd_item<1> it) {
    auto sg = it.get_sub_group();
    const int sl = (int)sg.get_local_linear_id(), sL = (int)sg.get_local_linear_range();
    const i64 pi = (i64)it.get_group(0) * sg.get_group_linear_range() + sg.get_group_linear_id();
    if (pi >= npairs) return;
    int p, qq;
    rr_pair(Np, r, (int)pi, p, qq);
    if (qq >= n) return;
    T g2;
    const bool rot = svd_rotate(sg, sl, sL, G, ldg, m, V, ldv, n, p, qq, tol, zero2, g2);
    if (sl == 0) {
      if (rot) atomic_or_flag<T>(flag);
      if (g2 != T(0)) atomic_add_d(resid, g2);
    }
  });
}

/// whether an mm x nn (mm >= nn) SVD runs in one work-group
inline bool svd_small(int mm, int nn) { return nn <= 48 && (i64)mm * nn <= 48 * 1024; }

template <class T>
inline std::size_t svd_work_bytes(int mm, int nn) {
  const int ms = 128;  // >= jacobi_sweeps upper default + slack
  return carve((std::size_t)mm * nn * sizeof(T)) + carve((std::size_t)nn * nn * sizeof(T)) +
         carve((std::size_t)nn * sizeof(T)) + carve((ms + 1) * sizeof(T)) + carve((ms + 2) * sizeof(int));
}

/// Complete the first r (orthonormal) columns of L (mm rows) to `full`
/// orthonormal columns: Householder QR of those r columns; the trailing
/// columns of the explicit Q span their orthogonal complement.  Group-wide;
/// Qb is mm x full scratch (ld mm), tau `full`.
template <class T>
inline void complete_group(sycl::nd_item<1> &it, svd_dest<T> L, int mm, int r, int full, T *Qb, T *tau) {
  const int lid = (int)it.get_local_id(0), ls = (int)it.get_local_range(0);
  const i64 ld = mm;
  for (i64 e = lid; e < (i64)mm * full; e += ls) {
    const int k = (int)(e / mm), i = (int)(e - (i64)k * mm);
    Qb[e] = k < r ? (L.rows ? L.p[k + i * L.ld] : L.p[i + k * L.ld]) : T(0);
  }
  bar(it);
  if (r > 0) geqrf_body(it, Qb, ld, mm, r, tau);
  bar(it);
  orgqr_body(it, Qb, ld, mm, full, r, tau);
  bar(it);
  for (i64 e = lid; e < (i64)mm * (full - r); e += ls) {
    const int k = r + (int)(e / mm), i = (int)(e % mm);
    L.put(k, i, Qb[i + k * ld]);
  }
}

template <class T>
inline void svd_complete(sycl::queue &q, svd_dest<T> L, int mm, int r, int full) {
  if (r >= full) return;
  T *Qb = sycl::malloc_device<T>((std::size_t)mm * full + full, q);
  if (!Qb) CU2SYCL_THROW(sycl::exception(sycl::make_error_code(sycl::errc::memory_allocation)));
  T *tau = Qb + (std::size_t)mm * full;
  if (large_path(mm, full)) {
    const i64 ld = mm;
    launch_n(q, (i64)full * (i64)mm, [=](i64 x_) {
      const i64 ix0_ = x_ / (i64)mm, ix1_ = x_ - ix0_ * (i64)mm;
      const int k = (int)ix0_, i = (int)ix1_;
      Qb[i + k * ld] = k < r ? (L.rows ? L.p[k + i * L.ld] : L.p[i + k * L.ld]) : T(0);
    });
    if (r > 0) geqrf_large(q, Qb, ld, mm, r, tau);
    orgqr_large(q, Qb, ld, mm, full, r, tau);
    launch_n(q, (i64)(full - r) * (i64)mm, [=](i64 x_) {
      const i64 ix0_ = x_ / (i64)mm, ix1_ = x_ - ix0_ * (i64)mm;
      const int k = r + (int)ix0_, i = (int)ix1_;
      L.put(k, i, Qb[i + k * ld]);
    });
  } else {
    const int wg = wg_size(q, 256);
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>((std::size_t)wg), sycl::range<1>((std::size_t)wg)),
                   [=](sycl::nd_item<1> it) { complete_group(it, L, mm, r, full, Qb, tau); });
  }
  q.wait();
  sycl::free(Qb, q);
}

/// scratch per matrix of the batched SVD (elements of T)
inline std::size_t svdb_elems(int mm, int nn) {
  return (std::size_t)mm * nn + (std::size_t)nn * nn + nn + (std::size_t)mm * mm + mm + 2;
}

/// gesvdjBatched: one work-group per matrix runs the Jacobi sweeps, the
/// outputs and (for m != n or zero singular values) the completion of the
/// larger side to a full orthonormal basis.  A_b = A + b*lda*n,
/// S_b = S + b*min(m,n), U_b = U + b*ldu*m (m x m), V_b = V + b*ldv*n (n x n).
template <class T>
inline void svd_batched(sycl::queue &q, int m, int n, const T *A, i64 lda, T *S, T *U, i64 ldu, T *V, i64 ldv,
                        bool vec, T *buf, int *info, T tol, int max_sweeps, bool sort, int batch) {
  const bool trans = m < n;
  const int mm = trans ? n : m, nn = trans ? m : n;
  const std::size_t per = svdb_elems(mm, nn);
  const int wg = wg_size(q, 128);
  q.parallel_for(sycl::nd_range<1>(sycl::range<1>((std::size_t)batch * wg), sycl::range<1>((std::size_t)wg)),
                 [=](sycl::nd_item<1> it) {
    const i64 b = it.get_group(0);
    const int lid = (int)it.get_local_id(0), ls = (int)it.get_local_range(0);
    T *G = buf + b * per, *Vw = G + (i64)mm * nn, *nrm = Vw + (i64)nn * nn, *Qb = nrm + nn, *tau = Qb + (i64)mm * mm;
    int *nsmall = (int *)(tau + mm);
    const T *Ab = A + b * lda * n;
    for (i64 e = lid; e < (i64)mm * nn; e += ls) {
      const i64 j = e / mm, i = e - j * mm;
      G[e] = trans ? Ab[j + i * lda] : Ab[i + j * lda];
    }
    sycl::group_barrier(it.get_group());
    T resid;
    svd_group(it, G, (i64)mm, mm, nn, Vw, (i64)nn, tol, max_sweeps, resid);
    svd_dest<T> Ud{U + b * ldu * m, ldu, false}, Vd{V + b * ldv * n, ldv, false};
    svd_dest<T> Ld = trans ? Vd : Ud, Rd = trans ? Ud : Vd, none{};
    svd_finish_group(it, G, (i64)mm, mm, nn, Vw, (i64)nn, S + b * nn, vec ? Ld : none, vec ? Rd : none, sort, nrm,
                     nsmall);
    sycl::group_barrier(it.get_group());
    const int r = nn - *nsmall;
    if (vec && r < mm) complete_group(it, Ld, mm, r, mm, Qb, tau);
    if (lid == 0 && info) info[b] = 0;
  });
}

/// SVD of op(A) where op(A) is mm x nn with mm >= nn: op = identity, or the
/// transpose when `trans` (A is then nn x mm, read as rows).  Writes S (nn),
/// the left vectors (mm x nn, or completed to mm x lfull columns), the right
/// vectors (nn x nn).  Blocking: returns after the work completes.
template <class T>
inline jacobi_stats svd_run(sycl::queue &q, const T *A, i64 lda, bool trans, int mm, int nn, T *S, svd_dest<T> L,
                            int lfull, svd_dest<T> R, const jacobi_opts &o, void *work, std::size_t wbytes,
                            int *info) {
  jacobi_stats st;
  const T tol = jacobi_tol<T>(o);
  const int max_sweeps = jacobi_sweeps<T>(o);
  if (nn == 0) {
    if (info) q.fill(info, 0, 1).wait();
    return st;
  }
  scratch sc(q, work, wbytes, svd_work_bytes<T>(mm, nn));
  T *G = sc.take<T>((std::size_t)mm * nn), *V = sc.take<T>((std::size_t)nn * nn), *nrm = sc.take<T>(nn);
  T *res = sc.take<T>(max_sweeps + 1);
  int *flags = sc.take<int>(max_sweeps + 2);
  const i64 ldg = mm, ldv = nn;
  launch_n(q, (i64)nn * (i64)mm, [=](i64 x_) {
    const i64 ix0_ = x_ / (i64)mm, ix1_ = x_ - ix0_ * (i64)mm;
    const i64 j = ix0_, i = ix1_;
    G[i + j * ldg] = trans ? A[j + i * lda] : A[i + j * lda];
  });
  int *nsmall = flags + max_sweeps + 1;
  const bool small = svd_small(mm, nn);
  if (small) {
    const int wg = wg_size(q, 256);
    T *rs = res;
    int *sw = flags;
    const bool sort = o.sort;
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>((std::size_t)wg), sycl::range<1>((std::size_t)wg)),
                   [=](sycl::nd_item<1> it) {
      T resid;
      const int s = svd_group(it, G, ldg, mm, nn, V, ldv, tol, max_sweeps, resid);
      svd_finish_group(it, G, ldg, mm, nn, V, ldv, S, L, R, sort, nrm, nsmall);
      if (it.get_local_id(0) == 0) {
        *sw = s;
        *rs = resid;
      }
    });
    int s = 0;
    T rr = 0;
    q.memcpy(&s, sw, sizeof s);
    q.memcpy(&rr, rs, sizeof rr);
    q.wait();
    st.sweeps = s;
    st.residual = rr;
  } else {
    const int sgmax = max_sg(q);
    launch_n(q, (i64)nn * (i64)nn, [=](i64 x_) {
      const i64 ix0_ = x_ / (i64)nn, ix1_ = x_ - ix0_ * (i64)nn;
      V[ix1_ + ix0_ * ldv] = ix0_ == ix1_ ? T(1) : T(0);
    });
    q.fill(flags, 0, max_sweeps + 2);
    q.fill(res, T(0), max_sweeps + 1);
    T *f2 = res + max_sweeps;  // ||A||_F^2 (the residual slot past the last sweep)
    q.parallel_for(sycl::range<1>((std::size_t)mm * nn), sycl::reduction(f2, sycl::plus<T>()),
                   [=](sycl::item<1> ix, auto &acc) { acc += G[ix[0]] * G[ix[0]]; });
    T fn2 = 0;
    q.memcpy(&fn2, f2, sizeof fn2);
    q.wait();
    const T eps = std::numeric_limits<T>::epsilon();
    const T zero2 = fn2 * eps * eps, tolr = std::max(tol, eps * std::sqrt(T(mm)));
    const int Np = nn + (nn & 1);
    for (int s = 0; s < max_sweeps; ++s) {
      for (int r = 0; r < Np - 1; ++r) svd_round(q, sgmax, G, ldg, mm, nn, V, ldv, r, tolr, zero2, flags + s, res + s);
      int f = 0;
      T rr = 0;
      q.memcpy(&f, flags + s, sizeof f);
      q.memcpy(&rr, res + s, sizeof rr);
      q.wait();
      st.sweeps = s + 1;
      st.residual = std::sqrt((double)rr);
      if (!f) break;
    }
    // norms, then ranks and the scaled / permuted outputs
    const int wg = 256, per = std::max(1, wg / sgmax);
    const i64 groups = (nn + per - 1) / per;
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>((std::size_t)(groups * wg)), sycl::range<1>((std::size_t)wg)),
                   [=](sycl::nd_item<1> it) {
      auto sg = it.get_sub_group();
      const int sl = (int)sg.get_local_linear_id(), sL = (int)sg.get_local_linear_range();
      const i64 j = (i64)it.get_group(0) * sg.get_group_linear_range() + sg.get_group_linear_id();
      if (j >= nn) return;
      T s = 0;
      for (int i = sl; i < mm; i += sL) s += G[i + j * ldg] * G[i + j * ldg];
      s = sycl::reduce_over_group(sg, s, sycl::plus<T>());
      if (sl == 0) nrm[j] = sycl::sqrt(s);
    });
    T *Sx = S;
    const bool sort = o.sort;
    // one work-group per column j: its rank, S, and the two scattered vectors
    const int fw = wg_size(q, 256);
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>((std::size_t)nn * fw), sycl::range<1>((std::size_t)fw)),
                   [=](sycl::nd_item<1> it) {
      auto g = it.get_group();
      const int j = (int)it.get_group(0), lid = (int)it.get_local_id(0), ls = (int)it.get_local_range(0);
      const T sj = nrm[j];
      int rk = 0;
      T mx = 0;
      for (int k = lid; k < nn; k += ls) {
        rk += sort ? ((nrm[k] > sj) || (nrm[k] == sj && k < j)) : 0;
        mx = sycl::fmax(mx, nrm[k]);
      }
      const int rank = sort ? sycl::reduce_over_group(g, rk, sycl::plus<int>()) : j;
      mx = sycl::reduce_over_group(g, mx, sycl::maximum<T>());
      const T thr = mx * std::numeric_limits<T>::epsilon() * T(mm > nn ? mm : nn);
      const bool zero = !(sj > thr);
      if (lid == 0) {
        Sx[rank] = sj;
        if (zero) sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device>(*nsmall)++;
      }
      if (L.p)
        for (int i = lid; i < mm; i += ls) L.put(rank, i, zero ? T(0) : G[i + (i64)j * ldg] / sj);
      if (R.p)
        for (int i = lid; i < nn; i += ls) R.put(rank, i, V[i + (i64)j * ldv]);
    });
  }
  int nz = 0;
  q.memcpy(&nz, nsmall, sizeof nz).wait();
  if (L.p && (nz > 0 || lfull > nn)) svd_complete(q, L, mm, nn - nz, lfull);
  if (info) q.fill(info, 0, 1).wait();
  return st;
}

// ---------------------------------------------------------------------------
// two-sided Jacobi eigen solver for larger n (the small case is the
// single-work-group kernel in cusolver.hpp's eig): per round one launch
// computes the rotations, a second applies J^T A J as independent 2 x 2 blocks
// (and V J).
// ---------------------------------------------------------------------------
template <class T>
inline std::size_t eig_work_bytes(int n) {
  const int Np = n + (n & 1), ms = 128;
  return 2 * carve((std::size_t)n * n * sizeof(T)) + carve((std::size_t)Np * sizeof(T)) + carve(n * sizeof(T)) +
         carve((ms + 1) * sizeof(T)) + carve((ms + 2) * sizeof(int));
}

/// Eigen-decomposition of the symmetric n x n matrix A (uplo triangle).
/// W ascending (when sorted); with `vec`, the eigenvectors overwrite A.  Blocking.
template <class T>
inline jacobi_stats eig_run(sycl::queue &q, bool vec, bool lower, int n, T *A, i64 lda, T *W, const jacobi_opts &o,
                            void *work, std::size_t wbytes, int *info) {
  jacobi_stats st;
  const T tol = jacobi_tol<T>(o);
  const int max_sweeps = jacobi_sweeps<T>(o);
  if (n == 0) {
    if (info) q.fill(info, 0, 1).wait();
    return st;
  }
  scratch sc(q, work, wbytes, eig_work_bytes<T>(n));
  const int Np = n + (n & 1), npairs = Np / 2;
  T *Aw = sc.take<T>((std::size_t)n * n), *V = sc.take<T>((std::size_t)n * n), *cs = sc.take<T>(Np);
  T *dg = sc.take<T>(n);
  T *res = sc.take<T>(max_sweeps + 1);
  int *flags = sc.take<int>(max_sweeps + 2);
  const i64 ld = n;
  launch_n(q, (i64)n * (i64)n, [=](i64 x_) {
    const i64 ix0_ = x_ / (i64)n, ix1_ = x_ - ix0_ * (i64)n;
    const i64 j = ix0_, i = ix1_;
    const bool mine = lower ? i >= j : i <= j;
    Aw[i + j * ld] = mine ? A[i + j * lda] : A[j + i * lda];
    V[i + j * ld] = i == j ? T(1) : T(0);
  });
  q.fill(flags, 0, max_sweeps + 2);
  q.fill(res, T(0), max_sweeps + 1);
  T *f2 = res + max_sweeps;  // ||A||_F^2
  q.parallel_for(sycl::range<1>((std::size_t)n * n), sycl::reduction(f2, sycl::plus<T>()),
                 [=](sycl::item<1> ix, auto &acc) { acc += Aw[ix[0]] * Aw[ix[0]]; });
  T fn2 = 0;
  q.memcpy(&fn2, f2, sizeof fn2);
  q.wait();
  // |a_pq| at the rounding level of ||A|| is not worth a rotation (it moves the
  // eigenvalues by no more than the backward error syevd allows)
  const T floor_ = std::numeric_limits<T>::epsilon() * std::sqrt(fn2);
  const i64 nblk = (i64)npairs * npairs, nvec = vec ? (i64)npairs * n : 0;
  for (int s = 0; s < max_sweeps; ++s) {
    int *flag = flags + s;
    T *rs = res + s;
    for (int r = 0; r < Np - 1; ++r) {
      launch_n(q, (i64)npairs, [=](i64 ix0_) {
        const int pi = (int)ix0_;
        int p, qq;
        rr_pair(Np, r, pi, p, qq);
        T c = T(1), sn = T(0);
        if (qq < n) {
          const T apq = Aw[p + qq * ld];
          if (apq != T(0)) {
            atomic_add_d(rs, apq * apq);
            const T app = Aw[p + p * ld], aqq = Aw[qq + qq * ld];
            if (sycl::fabs(apq) > sycl::fmax(tol * sycl::sqrt(sycl::fabs(app)) * sycl::sqrt(sycl::fabs(aqq)), floor_)) {
              const T th = (aqq - app) / (T(2) * apq);
              const T t = sycl::copysign(T(1), th) / (sycl::fabs(th) + sycl::hypot(th, T(1)));
              c = T(1) / sycl::sqrt(t * t + T(1));
              sn = t * c;
              atomic_or_flag<T>(flag);
            }
          }
        }
        cs[2 * pi] = c;
        cs[2 * pi + 1] = sn;
      });
      launch_n(q, (i64)(nblk + nvec), [=](i64 ix0_) {
        const i64 e = ix0_;
        if (e < nblk) {  // A <- J^T A J on the 2x2 block (rows of pair bi, columns of pair bj)
          const int bi = (int)(e / npairs), bj = (int)(e - (i64)bi * npairs);
          const T ci = cs[2 * bi], si = cs[2 * bi + 1], cj = cs[2 * bj], sj = cs[2 * bj + 1];
          if (si == T(0) && sj == T(0)) return;
          int pi, qi, pj, qj;
          rr_pair(Np, r, bi, pi, qi);
          rr_pair(Np, r, bj, pj, qj);
          const bool hi = qi < n, hj = qj < n;  // false: the pair holds the padding index
          T a00 = Aw[pi + pj * ld], a01 = hj ? Aw[pi + qj * ld] : T(0);
          T a10 = hi ? Aw[qi + pj * ld] : T(0), a11 = hi && hj ? Aw[qi + qj * ld] : T(0);
          // columns: (x, y) -> (c x - s y, s x + c y)
          T b00 = cj * a00 - sj * a01, b01 = sj * a00 + cj * a01;
          T b10 = cj * a10 - sj * a11, b11 = sj * a10 + cj * a11;
          // rows
          T n00 = ci * b00 - si * b10, n10 = si * b00 + ci * b10;
          T n01 = ci * b01 - si * b11, n11 = si * b01 + ci * b11;
          if (bi == bj && si != T(0)) n01 = n10 = T(0);
          Aw[pi + pj * ld] = n00;
          if (hj) Aw[pi + qj * ld] = n01;
          if (hi) Aw[qi + pj * ld] = n10;
          if (hi && hj) Aw[qi + qj * ld] = n11;
        } else {  // V <- V J (row `row` of the columns of pair b)
          const i64 f = e - nblk;
          const int b = (int)(f / n), row = (int)(f - (i64)b * n);
          const T c = cs[2 * b], sn = cs[2 * b + 1];
          if (sn == T(0)) return;
          int p, qq;
          rr_pair(Np, r, b, p, qq);
          const T x = V[row + p * ld], y = V[row + qq * ld];
          V[row + p * ld] = c * x - sn * y;
          V[row + qq * ld] = sn * x + c * y;
        }
      });
    }
    int f = 0;
    T rr = 0;
    q.memcpy(&f, flag, sizeof f);
    q.memcpy(&rr, rs, sizeof rr);
    q.wait();
    st.sweeps = s + 1;
    st.residual = std::sqrt(2.0 * (double)rr);
    if (!f) break;
  }
  const bool sort = o.sort;
  launch_n(q, (i64)n, [=](i64 ix0_) { dg[ix0_] = Aw[ix0_ + ix0_ * ld]; });
  const int fw = wg_size(q, 256);
  q.parallel_for(sycl::nd_range<1>(sycl::range<1>((std::size_t)n * fw), sycl::range<1>((std::size_t)fw)),
                 [=](sycl::nd_item<1> it) {
    auto g = it.get_group();
    const int i = (int)it.get_group(0), lid = (int)it.get_local_id(0), ls = (int)it.get_local_range(0);
    const T wi = dg[i];
    int rk = 0;
    if (sort)
      for (int j = lid; j < n; j += ls) rk += (dg[j] < wi) || (dg[j] == wi && j < i);
    const int rank = sort ? sycl::reduce_over_group(g, rk, sycl::plus<int>()) : i;
    if (lid == 0) W[rank] = wi;
    if (vec)
      for (int r = lid; r < n; r += ls) A[r + (i64)rank * lda] = V[r + (i64)i * ld];
  });
  if (info) q.fill(info, 0, 1);
  q.wait();
  return st;
}

}  // namespace solver
}  // namespace cu2sycl
