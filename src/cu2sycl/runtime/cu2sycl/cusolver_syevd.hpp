// cu2sycl/cusolver_syevd.hpp — device symmetric eigensolver behind syevd /
// Xsyevd for n > eig_group_max.  Included by cu2sycl/cusolver.hpp.
//
//   1. sytrd   blocked Householder tridiagonalization (LAPACK dsytrd/dlatrd,
//              lower) on a full symmetric working copy: per column one
//              work-group forms the reflector and finishes the previous
//              column of W, one device-wide launch computes A22 v (and the
//              panel corrections V^T v, W^T v); per 32-column panel one tile
//              GEMM applies A22 -= V W^T + W V^T.  In double the panel
//              corrections of each column also run device-wide.
//   2. float values only: multisection (Sturm counts) per eigenvalue, one
//              sub-group each.
//      otherwise: divide and conquer (Cuppen; LAPACK dlaed0-3 logic).  Leaves
//              of 16 are solved by the single-work-group Jacobi; each merge
//              deflates (one work-group per merge), solves the secular
//              equation (one sub-group per root, rational interpolation of
//              both poles safeguarded by bisection), recomputes z
//              (Gu-Eisenstat, so the vectors are orthogonal) and multiplies
//              the merged eigenvector matrix in with a batched tile GEMM
//              (top-only / mixed / bottom-only columns, so each half of the
//              rows multiplies only the columns that are nonzero there).
//   3. ormtr   blocked back-transformation Z <- Q Z with compact WY blocks of
//              32 reflectors (V^T Z by a split-K GEMM).
// Everything runs on the device; the host only enqueues.
#pragma once

namespace cu2sycl {
namespace solver {
namespace evd {

constexpr int nb = 32;  // panel width (sytrd, ormtr)
constexpr int lf = 16;  // D&C leaf size

struct gdims {
  int rows, cols, inner;
};

/// Batched tile GEMM: for batch z, acc(i, j) = sum_l a(z, i, l) b(z, l, j) over
/// i < rows, j < cols, l < inner (dims(z)), then c(z, i, j, acc).  Tiles of
/// (16 RM) x 64 per 256 items.  AL / BL: a's / b's l index is the contiguous
/// one in memory (load mapping).  ksplit > 0 splits the l range into chunks
/// of ksplit (one work-group each; c then must accumulate, e.g. atomically).
template <class T, int RM, bool AL, bool BL, class Dims, class FA, class FB, class FC>
inline void gemm(sycl::queue &q, int batches, int maxrows, int maxcols, int maxinner, int ksplit, Dims dims, FA a,
                 FB b, FC c) {
  constexpr int TR = 16 * RM, TC = 64, KC = 16;
  if (batches <= 0 || maxrows <= 0 || maxcols <= 0) return;
  const int nsplit = (ksplit > 0 && maxinner > ksplit) ? (maxinner + ksplit - 1) / ksplit : 1;
  const std::size_t gr = (std::size_t)(maxrows + TR - 1) / TR, gc = (std::size_t)(maxcols + TC - 1) / TC;
  const std::size_t gz = (std::size_t)batches * nsplit;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<T, 2> As(sycl::range<2>(KC, TR + 1), h), Bs(sycl::range<2>(KC, TC + 1), h);
    h.parallel_for(sycl::nd_range<3>(sycl::range<3>(gz, gr * 16, gc * 16), sycl::range<3>(1, 16, 16)),
                   [=](sycl::nd_item<3> it) {
      const int z = (int)it.get_group(0), bt = z / nsplit, sp = z - bt * nsplit;
      const gdims dm = dims(bt);
      const int i0 = (int)it.get_group(1) * TR, j0 = (int)it.get_group(2) * TC;
      if (i0 >= dm.rows || j0 >= dm.cols) return;  // uniform over the work-group
      int l0 = 0, l1 = dm.inner;
      if (nsplit > 1) {
        l0 = sp * ksplit;
        l1 = sycl::min(dm.inner, l0 + ksplit);
        if (l0 >= l1) return;
      }
      const int ty = (int)it.get_local_id(1), tx = (int)it.get_local_id(2), tid = ty * 16 + tx;
      T acc[RM][4];
      for (int r = 0; r < RM; ++r)
        for (int s = 0; s < 4; ++s) acc[r][s] = T(0);
      for (int l = l0; l < l1; l += KC) {
        for (int e = tid; e < TR * KC; e += 256) {
          int ii, ll;
          if (AL) {
            ll = e % KC;
            ii = e / KC;
          } else {
            ii = e % TR;
            ll = e / TR;
          }
          const int gi = i0 + ii, gl = l + ll;
          As[ll][ii] = (gi < dm.rows && gl < l1) ? a(bt, gi, gl) : T(0);
        }
        for (int e = tid; e < TC * KC; e += 256) {
          int jj, ll;
          if (BL) {
            ll = e % KC;
            jj = e / KC;
          } else {
            jj = e % TC;
            ll = e / TC;
          }
          const int gj = j0 + jj, gl = l + ll;
          Bs[ll][jj] = (gj < dm.cols && gl < l1) ? b(bt, gl, gj) : T(0);
        }
        sycl::group_barrier(it.get_group());
#pragma unroll 4
        for (int ll = 0; ll < KC; ++ll) {
          T av[RM], bv[4];
          for (int r = 0; r < RM; ++r) av[r] = As[ll][ty + 16 * r];
          for (int s = 0; s < 4; ++s) bv[s] = Bs[ll][tx + 16 * s];
          for (int r = 0; r < RM; ++r)
            for (int s = 0; s < 4; ++s) acc[r][s] += av[r] * bv[s];
        }
        sycl::group_barrier(it.get_group());
      }
      for (int r = 0; r < RM; ++r)
        for (int s = 0; s < 4; ++s) {
          const int i = i0 + ty + 16 * r, j = j0 + tx + 16 * s;
          if (i < dm.rows && j < dm.cols) c(bt, i, j, acc[r][s]);
        }
    });
  });
}

template <class T>
inline void atomic_add(T *p, T v) {
  sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>
      a(*p);
  a.fetch_add(v);
}

// ---------------------------------------------------------------------------
// tridiagonalization: Aw (n x n, ld n, both triangles) -> d, e, reflectors in
// the strict lower part (v_c(c+1) = 1 stored explicitly), tau.
// Wp: n x nb (ld n), y: n, t: 2 nb, sacc: n (zeroed here).
// `split` (double): the panel corrections of each column run device-wide (one
// item per row) instead of in the single work-group, whose one SM is slow in
// fp64; the work-group then only does O(m) work.
// ---------------------------------------------------------------------------
template <class T>
inline void sytrd(sycl::queue &q, int n, T *Aw, T *Wp, T *y, T *t, T *d, T *e, T *tau, T *sacc) {
  const int Lmax = wg_size(q, 1024);
  const i64 ld = n;
  const int per = sg_per_wg(q);
  const bool split = sizeof(T) > 4;
  if (split) q.fill(sacc, T(0), (std::size_t)n);
  for (int k = 0; k < n; k += nb) {
    const int pb = std::min(nb, n - k);
    for (int i = 0; i <= pb; ++i) {
      const int c = k + i;
      const bool fin = i == pb;
      if (fin && c >= n) break;
      if (split && i > 0) {
        // device-wide: w = tau (y - V t1 - W t2) into W(:, i-1), sacc[c] = w.v;
        // A(:, c) -= the panel terms j < i-1
        const int rows = n - c;
        launch(q, (rows + 255) / 256, 256, [=](sycl::nd_item<1> it, i64 grp) {
          const int r = c + (int)grp * 256 + (int)it.get_local_id(0);
          const int ip = i - 1, pc = c - 1;
          T part = T(0);
          if (r < n) {
            T w = y[r], x = fin ? T(0) : Aw[r + c * ld];
            for (int j = 0; j < ip; ++j) {
              const T vr = Aw[r + (k + j) * ld], wr = Wp[r + j * ld];
              w -= vr * t[j] + wr * t[nb + j];
              if (!fin) x -= vr * Wp[c + j * ld] + wr * Aw[c + (k + j) * ld];
            }
            w *= tau[pc];
            Wp[r + ip * ld] = w;
            if (!fin) Aw[r + c * ld] = x;
            part = w * Aw[r + pc * ld];
          }
          part = sycl::reduce_over_group(it.get_group(), part, sycl::plus<T>());
          if (it.get_local_id(0) == 0) atomic_add(sacc + c, part);
        });
      }
      // one work-group: finish column i-1 of W, update column c, form H(c)
      const int L = std::min(Lmax, std::max(64, (n - c + 63) / 64 * 64));
      launch(q, 1, L, [=](sycl::nd_item<1> it, i64) {
        auto g = it.get_group();
        const int lid = (int)it.get_local_id(0), ls = (int)it.get_local_range(0);
        auto A = [=](i64 r, i64 s) -> T & { return Aw[r + s * ld]; };
        auto Wm = [=](i64 r, i64 j) -> T & { return Wp[r + j * ld]; };
        if (i > 0 && split) {
          const int ip = i - 1, pc = c - 1;
          const T a2 = T(-0.5) * tau[pc] * sacc[c];
          for (int r = c + lid; r < n; r += ls) Wm(r, ip) += a2 * A(r, pc);
          bar(it);
          if (fin) return;
          const T wc = Wm(c, ip);  // V(c, ip) = 1
          for (int r = c + lid; r < n; r += ls) A(r, c) -= A(r, pc) * wc + Wm(r, ip);
          bar(it);
        } else if (i > 0) {  // w = tau (A22 v - V (W^T v) - W (V^T v)); w += -tau/2 (w.v) v
          const int ip = i - 1, pc = c - 1;
          const T tp = tau[pc];
          T part = T(0);
          for (int r = c + lid; r < n; r += ls) {
            T w = y[r];
            for (int j = 0; j < ip; ++j) w -= A(r, k + j) * t[j] + Wm(r, j) * t[nb + j];
            w *= tp;
            Wm(r, ip) = w;
            part += w * A(r, pc);
          }
          const T s = sycl::reduce_over_group(g, part, sycl::plus<T>());
          const T a2 = T(-0.5) * tp * s;
          for (int r = c + lid; r < n; r += ls) Wm(r, ip) += a2 * A(r, pc);
          bar(it);
          if (fin) return;
          // A(c:n, c) -= V W(c, :)^T + W V(c, :)^T
          for (int r = c + lid; r < n; r += ls) {
            T x = A(r, c);
            for (int j = 0; j < i; ++j) x -= A(r, k + j) * Wm(c, j) + Wm(r, j) * A(c, k + j);
            A(r, c) = x;
          }
          bar(it);
        }
        if (fin) return;
        if (lid == 0) d[c] = A(c, c);
        if (c == n - 1) {
          if (lid == 0) tau[c] = T(0);
          return;
        }
        const T alpha = A(c + 1, c);
        T part = T(0);
        for (int r = c + 2 + lid; r < n; r += ls) part += A(r, c) * A(r, c);
        const T xn2 = sycl::reduce_over_group(g, part, sycl::plus<T>());
        T tt = T(0), beta = alpha, scal = T(0);
        if (xn2 > T(0)) {
          beta = -sycl::copysign(sycl::hypot(alpha, sycl::sqrt(xn2)), alpha);
          tt = (beta - alpha) / beta;
          scal = T(1) / (alpha - beta);
        }
        if (tt != T(0))
          for (int r = c + 2 + lid; r < n; r += ls) A(r, c) *= scal;
        if (lid == 0) {
          tau[c] = tt;
          e[c] = beta;
          A(c + 1, c) = T(1);
        }
      });
      if (fin || c >= n - 1) continue;
      // device-wide: y = A22 v, t1 = W^T v, t2 = V^T v (one sub-group per output)
      const int m = n - c - 1, cnt = m + 2 * i;
      const bool uselocal = (std::size_t)m * sizeof(T) <= 32768;
      const std::size_t groups = (std::size_t)(cnt + per - 1) / per;
      q.submit([&](sycl::handler &h) {
        sycl::local_accessor<T, 1> vl(sycl::range<1>(uselocal ? (std::size_t)m : 1), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(groups * 256), sycl::range<1>(256)),
                       [=](sycl::nd_item<1> it) {
          const T *vg = Aw + (c + 1) + c * ld;
          if (uselocal) {
            for (int r = (int)it.get_local_id(0); r < m; r += 256) vl[r] = vg[r];
            sycl::group_barrier(it.get_group());
          }
          auto sg = it.get_sub_group();
          const int o = (int)(it.get_group(0) * sg.get_group_linear_range() + sg.get_group_linear_id());
          if (o >= cnt) return;
          const int l = (int)sg.get_local_linear_id(), Ls = (int)sg.get_local_linear_range();
          const T *col;
          if (o < m) col = Aw + (c + 1 + o) * ld + (c + 1);
          else if (o < m + i) col = Wp + (o - m) * ld + (c + 1);
          else col = Aw + (k + (o - m - i)) * ld + (c + 1);
          T s = T(0);
          if (uselocal)
            for (int r = l; r < m; r += Ls) s += col[r] * vl[r];
          else
            for (int r = l; r < m; r += Ls) s += col[r] * vg[r];
          s = sycl::reduce_over_group(sg, s, sycl::plus<T>());
          if (l == 0) {
            if (o < m) y[c + 1 + o] = s;
            else if (o < m + i) t[o - m] = s;
            else t[nb + (o - m - i)] = s;
          }
        });
      });
    }
    const int r0 = k + pb, rest = n - r0;
    if (rest <= 0) continue;
    // A22 -= V W^T + W V^T (full square: both triangles stay valid)
    gemm<T, 4, false, false>(
        q, 1, rest, rest, 2 * pb, 0, [=](int) { return gdims{rest, rest, 2 * pb}; },
        [=](int, int ii, int l) { return l < pb ? Aw[(r0 + ii) + (k + l) * ld] : Wp[(r0 + ii) + (l - pb) * ld]; },
        [=](int, int l, int j) { return l < pb ? Wp[(r0 + j) + l * ld] : Aw[(r0 + j) + (k + l - pb) * ld]; },
        [=](int, int ii, int j, T acc) { Aw[(r0 + ii) + (r0 + j) * ld] -= acc; });
  }
}

// ---------------------------------------------------------------------------
// eigenvalues of the tridiagonal (d, e) by multisection, ascending into W
// ---------------------------------------------------------------------------
template <class T>
inline void tri_eigvals(sycl::queue &q, int n, const T *d, const T *e, T *W) {
  per_column(q, n, [=](auto sg, int l, int L, int i) {
    T gl = std::numeric_limits<T>::max(), gu = -std::numeric_limits<T>::max(), em = T(0);
    for (int j = l; j < n; j += L) {
      const T a0 = j > 0 ? sycl::fabs(e[j - 1]) : T(0), a1 = j < n - 1 ? sycl::fabs(e[j]) : T(0);
      gl = sycl::fmin(gl, d[j] - a0 - a1);
      gu = sycl::fmax(gu, d[j] + a0 + a1);
      em = sycl::fmax(em, a1 * a1);
    }
    gl = sycl::reduce_over_group(sg, gl, sycl::minimum<T>());
    gu = sycl::reduce_over_group(sg, gu, sycl::maximum<T>());
    em = sycl::reduce_over_group(sg, em, sycl::maximum<T>());
    const T eps = std::numeric_limits<T>::epsilon();
    const T pivmin = std::numeric_limits<T>::min() * sycl::fmax(T(1), em);
    const T tn = sycl::fmax(sycl::fabs(gl), sycl::fabs(gu));
    gl -= T(2) * eps * tn * T(n) + T(4) * pivmin;
    gu += T(2) * eps * tn * T(n) + T(4) * pivmin;
    const T atol = eps * tn;
    T lo = gl, hi = gu;
    for (int itr = 0; itr < 64; ++itr) {
      if (hi - lo <= sycl::fmax(atol, T(2) * eps * sycl::fmax(sycl::fabs(lo), sycl::fabs(hi)))) break;
      const T x = lo + (hi - lo) * T(l + 1) / T(L + 1);
      int cnt = 0;
      T qv = T(1);
      for (int j = 0; j < n; ++j) {
        qv = j ? d[j] - x - e[j - 1] * e[j - 1] / qv : d[j] - x;
        if (sycl::fabs(qv) < pivmin) qv = -pivmin;
        cnt += qv < T(0);
      }
      const T nlo = sycl::reduce_over_group(sg, cnt <= i ? x : lo, sycl::maximum<T>());
      const T nhi = sycl::reduce_over_group(sg, cnt > i ? x : hi, sycl::minimum<T>());
      if (nlo == lo && nhi == hi) break;
      lo = nlo;
      hi = nhi;
    }
    if (l == 0) W[i] = (lo + hi) / T(2);
  });
}

// ---------------------------------------------------------------------------
// divide and conquer on the tridiagonal (d, e): eigenvalues (scaled by
// 1 / scal[0], ascending) into lam, eigenvectors into Q (n x n, ld n).
// d is modified.
// ---------------------------------------------------------------------------
template <class T>
struct dc_ws {
  T *Q, *Qp, *Sm, *Lw;
  T *lam, *lamt, *sd, *sz, *dl, *zz, *tv, *zh, *rc, *rs, *rh, *scal;
  int *so, *col, *org, *rk, *ra, *rb, *kc, *nr, *ip, *cn;  // cn: 2 per merge
};

inline int dc_merges_max(int n) { return n / (2 * lf) + 2; }

template <class T>
inline void stedc(sycl::queue &q, int n, T *d, const T *e, const dc_ws<T> &w) {
  const i64 ld = n;
  T *Q = w.Q, *Qp = w.Qp, *Sm = w.Sm, *Lw = w.Lw, *lam = w.lam, *lamt = w.lamt, *sd = w.sd, *szv = w.sz, *dl = w.dl,
    *zz = w.zz, *tv = w.tv, *zh = w.zh, *rc = w.rc, *rs = w.rs, *rh = w.rh, *scal = w.scal;
  int *so = w.so, *col = w.col, *org = w.org, *rk = w.rk, *ra = w.ra, *rb = w.rb, *kc = w.kc, *nr = w.nr, *ip = w.ip,
      *cn = w.cn;
  // scale to max norm 1; subtract |beta| at every split (multiples of lf)
  const int L = wg_size(q, 1024);
  launch(q, 1, L, [=](sycl::nd_item<1> it, i64) {
    const int lid = (int)it.get_local_id(0), ls = (int)it.get_local_range(0);
    T mx = T(0);
    for (int j = lid; j < n; j += ls) {
      mx = sycl::fmax(mx, sycl::fabs(d[j]));
      if (j < n - 1) mx = sycl::fmax(mx, sycl::fabs(e[j]));
    }
    mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<T>());
    const T s = mx > T(0) ? mx : T(1);
    bar(it);
    for (int j = lid; j < n; j += ls) d[j] /= s;
    if (lid == 0) scal[0] = s;
    bar(it);
    for (int sp = 1 + lid; sp * lf < n; sp += ls) {
      const int i = sp * lf;
      const T b = sycl::fabs(e[i - 1]) / s;
      d[i - 1] -= b;
      d[i] -= b;
    }
  });
  q.fill(Q, T(0), (std::size_t)n * n);
  // leaves: single-work-group Jacobi on each lf x lf tridiagonal block
  const int nleaves = (n + lf - 1) / lf;
  // off(A) at a few times the rounding level of the rotations themselves
  const T ltol = std::numeric_limits<T>::epsilon() * T(4 * lf);
  const int lsweeps = sizeof(T) == 4 ? 20 : 30;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<T, 1> cs(sycl::range<1>(lf), h);
    h.parallel_for(sycl::nd_range<1>(sycl::range<1>((std::size_t)nleaves * 64), sycl::range<1>(64)),
                   [=](sycl::nd_item<1> it) {
      const int b = (int)it.get_group(0), lo = b * lf, sz = sycl::min(lf, n - lo);
      const int lid = (int)it.get_local_id(0), ls = (int)it.get_local_range(0);
      const T s = scal[0];
      T *Ab = Q + lo + lo * ld;
      for (int j = lid; j < sz; j += ls) {
        Ab[j + j * ld] = d[lo + j];
        if (j + 1 < sz) Ab[(j + 1) + j * ld] = e[lo + j] / s;
      }
      bar(it);
      T *lw = Lw + (std::size_t)b * 2 * lf * lf;
      eig_group(it, cs, Ab, ld, sz, true, true, lam + lo, lw, lw + lf * lf, ltol, lsweeps, true, (int *)nullptr,
                (int *)nullptr, (T *)nullptr);
    });
  });
  const T eps = std::numeric_limits<T>::epsilon();
  for (int S = 2 * lf; S / 2 < n; S *= 2) {
    const int nm = (n - S / 2 + S - 1) / S;  // merges with a split point inside the matrix
    // 1. z, sorted order, deflation (one work-group per merge; the scan is serial)
    launch(q, nm, 256, [=](sycl::nd_item<1> it, i64 bb) {
      const int b = (int)bb, lo = b * S, m = lo + S / 2, hi = sycl::min(lo + S, n), K = hi - lo, n1 = m - lo,
                n2 = hi - m;
      const int lid = (int)it.get_local_id(0), ls = (int)it.get_local_range(0);
      const T beta = e[m - 1] / scal[0];
      const T sgn = beta < T(0) ? T(-1) : T(1), r2 = sycl::sqrt(T(0.5));
      T dmx = T(0), zmx = T(0);
      for (int j = lid; j < K; j += ls) {
        int pos;
        const T v = lam[lo + j];
        if (j < n1) {  // count of the second list < v
          int a = 0, c2 = n2;
          while (a < c2) {
            const int md = (a + c2) / 2;
            if (lam[m + md] < v) a = md + 1;
            else c2 = md;
          }
          pos = j + a;
        } else {  // count of the first list <= v
          int a = 0, c2 = n1;
          while (a < c2) {
            const int md = (a + c2) / 2;
            if (lam[lo + md] <= v) a = md + 1;
            else c2 = md;
          }
          pos = (j - n1) + a;
        }
        const T zv = j < n1 ? Q[(m - 1) + (lo + j) * ld] * r2 : sgn * Q[m + (lo + j) * ld] * r2;
        so[lo + pos] = lo + j;
        org[lo + pos] = j < n1 ? 1 : 3;  // column type: top only / bottom only (2: mixed)
        sd[lo + pos] = v;
        szv[lo + pos] = zv;
        dmx = sycl::fmax(dmx, sycl::fabs(v));
        zmx = sycl::fmax(zmx, sycl::fabs(zv));
      }
      dmx = sycl::reduce_over_group(it.get_group(), dmx, sycl::maximum<T>());
      zmx = sycl::reduce_over_group(it.get_group(), zmx, sycl::maximum<T>());
      bar(it);
      if (lid != 0) return;
      const T tol = T(8) * eps * sycl::fmax(dmx, zmx), rho = T(2) * sycl::fabs(beta);
      int k = 0, nd = 0, nrot = 0, pj = -1;
      for (int j = 0; j < K; ++j) {
        const T zj = szv[lo + j];
        if (rho * sycl::fabs(zj) <= tol) {
          const int o = K - 1 - nd++;
          col[lo + o] = so[lo + j];
          dl[lo + o] = sd[lo + j];
          continue;
        }
        if (pj < 0) {
          pj = j;
          continue;
        }
        T sn = szv[lo + pj], cn = zj;
        const T tz = sycl::hypot(cn, sn), tg = sd[lo + j] - sd[lo + pj];
        cn /= tz;
        sn = -sn / tz;
        if (sycl::fabs(tg * cn * sn) <= tol) {  // rotate z(pj) into z(j); pj deflates
          szv[lo + j] = tz;
          szv[lo + pj] = T(0);
          if (org[lo + pj] != org[lo + j]) org[lo + j] = 2;
          ra[lo + nrot] = so[lo + pj];
          rb[lo + nrot] = so[lo + j];
          rc[lo + nrot] = cn;
          rs[lo + nrot] = sn;
          ++nrot;
          const T dp = sd[lo + pj], dj = sd[lo + j];
          sd[lo + pj] = dp * cn * cn + dj * sn * sn;
          sd[lo + j] = dp * sn * sn + dj * cn * cn;
          const int o = K - 1 - nd++;
          col[lo + o] = so[lo + pj];
          dl[lo + o] = sd[lo + pj];
        } else {
          col[lo + k] = so[lo + pj];
          dl[lo + k] = sd[lo + pj];
          zz[lo + k] = szv[lo + pj];
          rk[lo + k] = org[lo + pj];
          ++k;
        }
        pj = j;
      }
      if (pj >= 0) {
        col[lo + k] = so[lo + pj];
        dl[lo + k] = sd[lo + pj];
        zz[lo + k] = szv[lo + pj];
        rk[lo + k] = org[lo + pj];
        ++k;
      }
      // inner GEMM order of the non-deflated columns: top-only, mixed, bottom-only
      int c1 = 0, c2 = 0;
      for (int p = 0; p < k; ++p) {
        c1 += rk[lo + p] == 1;
        c2 += rk[lo + p] == 2;
      }
      int a1 = 0, a2 = c1, a3 = c1 + c2;
      for (int p = 0; p < k; ++p) {
        const int ty = rk[lo + p];
        ip[lo + p] = ty == 1 ? a1++ : (ty == 2 ? a2++ : a3++);
      }
      cn[2 * b] = c1;
      cn[2 * b + 1] = c2;
      kc[b] = k;
      nr[b] = nrot;
      rh[b] = rho;
    });
    // 2. deflation rotations on the rows of each merge
    launch_n(q, (i64)std::min(n, nm * S), [=](i64 ix0_) {
      const int r = (int)ix0_, b = r / S, lo = b * S, nrot = nr[b];
      for (int s2 = 0; s2 < nrot; ++s2) {
        const T cn = rc[lo + s2], sn = rs[lo + s2];
        T &x = Q[r + (i64)ra[lo + s2] * ld];
        T &yv = Q[r + (i64)rb[lo + s2] * ld];
        const T a0 = x, b0 = yv;
        x = cn * a0 + sn * b0;
        yv = cn * b0 - sn * a0;
      }
    });
    // 3. permuted copy: non-deflated columns first (grouped by type), then deflated
    launch_n(q, (i64)std::min(n, nm * S) * (i64)S, [=](i64 x_) {
      const i64 ix0_ = x_ / (i64)S, ix1_ = x_ - ix0_ * (i64)S;
      const int gp = (int)ix0_, rr = (int)ix1_, b = gp / S, lo = b * S, hi = sycl::min(lo + S, n);
      if (lo + rr >= hi) return;
      const int dst = gp - lo < kc[b] ? lo + ip[gp] : gp;
      Qp[(lo + rr) + (i64)dst * ld] = Q[(lo + rr) + (i64)col[gp] * ld];
    });
    // 4. secular equation, one sub-group per root: lambda_i = dl[org] + tau
    per_column(q, nm * S, [=](auto sg, int l, int Ls, int gi) {
      const int b = gi / S, i = gi - b * S, lo = b * S, k = kc[b];
      if (i >= k) return;
      const T rho = rh[b];
      const T *D = dl + lo, *Z = zz + lo;
      int o;
      T lob, hib;
      if (i < k - 1) {
        const T di = D[i], gap = D[i + 1] - di, mid = gap / T(2);
        T s = T(0);
        for (int j = l; j < k; j += Ls) s += Z[j] * Z[j] / ((D[j] - di) - mid);
        const T g = T(1) + rho * sycl::reduce_over_group(sg, s, sycl::plus<T>());
        if (g > T(0)) {
          o = i;
          lob = T(0);
          hib = mid;
        } else {
          o = i + 1;
          lob = (di - D[i + 1]) + mid;
          hib = T(0);
        }
      } else {
        T s = T(0);
        for (int j = l; j < k; j += Ls) s += Z[j] * Z[j];
        o = k - 1;
        lob = T(0);
        hib = rho * sycl::reduce_over_group(sg, s, sycl::plus<T>());
      }
      const T dor = D[o], p1 = D[i] - dor, p2 = i < k - 1 ? D[i + 1] - dor : T(0);
      T tau = (lob + hib) / T(2);
      for (int itr = 0; itr < 100; ++itr) {
        T psi = 0, dpsi = 0, phi = 0, dphi = 0, eb = 0;
        for (int j = l; j < k; j += Ls) {
          const T den = (D[j] - dor) - tau, tz = Z[j] * Z[j] / den, dt = tz / den;
          if (j <= i) {
            psi += tz;
            dpsi += dt;
          } else {
            phi += tz;
            dphi += dt;
          }
          eb += sycl::fabs(tz);
        }
        psi = rho * sycl::reduce_over_group(sg, psi, sycl::plus<T>());
        dpsi = rho * sycl::reduce_over_group(sg, dpsi, sycl::plus<T>());
        phi = rho * sycl::reduce_over_group(sg, phi, sycl::plus<T>());
        dphi = rho * sycl::reduce_over_group(sg, dphi, sycl::plus<T>());
        eb = rho * sycl::reduce_over_group(sg, eb, sycl::plus<T>());
        const T g = T(1) + psi + phi;
        if (g > T(0)) hib = tau;
        else lob = tau;
        if (sycl::fabs(g) <= T(4) * eps * (T(1) + eb)) break;
        if (hib - lob <= T(2) * eps * sycl::fmax(sycl::fabs(lob), sycl::fabs(hib))) break;
        const T D1 = p1 - tau;
        T nt = tau;
        bool ok = false;
        if (i < k - 1) {  // psi ~ A1 + B1/(p1 - x), phi ~ A2 + B2/(p2 - x)
          const T D2 = p2 - tau, B1 = dpsi * D1 * D1, B2 = dphi * D2 * D2;
          const T C = T(1) + psi - dpsi * D1 + phi - dphi * D2;
          const T bq = C * (D1 + D2) + B1 + B2, cq = D1 * D2 * g;
          const T disc = bq * bq - T(4) * C * cq;
          if (disc >= T(0)) {
            const T qq = (bq + sycl::copysign(sycl::sqrt(disc), bq)) / T(2);
            T eta = T(0);
            bool have = false;
            if (qq != T(0)) {
              const T r1 = cq / qq;
              if (r1 > D1 && r1 < D2) {
                eta = r1;
                have = true;
              }
            }
            if (!have && C != T(0)) {
              const T r2v = qq / C;
              if (r2v > D1 && r2v < D2) {
                eta = r2v;
                have = true;
              }
            }
            if (have) {
              nt = tau + eta;
              ok = true;
            }
          }
        } else {
          const T B1 = dpsi * D1 * D1, C = T(1) + psi - dpsi * D1;
          if (C > T(0)) {
            nt = tau + D1 + B1 / C;
            ok = true;
          }
        }
        if (!ok || !(nt > lob && nt < hib)) nt = (lob + hib) / T(2);
        if (nt == tau) break;
        tau = nt;
      }
      if (l == 0) {
        org[lo + i] = o;
        tv[lo + i] = tau;
      }
    });
    // 5. z recomputed from the computed roots (Gu-Eisenstat)
    per_column(q, nm * S, [=](auto sg, int l, int Ls, int gj) {
      const int b = gj / S, j = gj - b * S, lo = b * S, k = kc[b];
      if (j >= k) return;
      const T rho = rh[b];
      const T *D = dl + lo;
      const T dj = D[j];
      T p = T(1);
      for (int mm = l; mm < k; mm += Ls) {
        const T lmd = (D[org[lo + mm]] - dj) + tv[lo + mm];
        p *= mm == j ? lmd / rho : lmd / (D[mm] - dj);
      }
      p = sycl::reduce_over_group(sg, p, sycl::multiplies<T>());
      if (l == 0) zh[lo + j] = sycl::copysign(sycl::sqrt(sycl::fmax(p, T(0))), zz[lo + j]);
    });
    // 6. eigenvectors of D + rho z z^T (columns of Sm), eigenvalues into lamt
    per_column(q, nm * S, [=](auto sg, int l, int Ls, int gi) {
      const int b = gi / S, i = gi - b * S, lo = b * S, k = kc[b], K = sycl::min(lo + S, n) - lo;
      if (i >= K) return;
      if (i >= k) {
        if (l == 0) lamt[lo + i] = dl[lo + i];
        return;
      }
      const T *D = dl + lo;
      const T dor = D[org[lo + i]], ta = tv[lo + i];
      T *sc = Sm + lo + (i64)(lo + i) * ld;
      T nrm = T(0);
      for (int j = l; j < k; j += Ls) {
        const T s = zh[lo + j] / ((D[j] - dor) - ta);
        sc[ip[lo + j]] = s;
        nrm += s * s;
      }
      nrm = sycl::reduce_over_group(sg, nrm, sycl::plus<T>());
      const T inv = T(1) / sycl::sqrt(nrm);
      for (int j = l; j < k; j += Ls) sc[ip[lo + j]] *= inv;
      if (l == 0) lamt[lo + i] = dor + ta;
    });
    // 7. ascending rank of every eigenvalue of the merge
    per_column(q, nm * S, [=](auto sg, int l, int Ls, int gp) {
      const int b = gp / S, p = gp - b * S, lo = b * S, K = sycl::min(lo + S, n) - lo;
      if (p >= K) return;
      const T v = lamt[lo + p];
      int cnt = 0;
      for (int qq = l; qq < K; qq += Ls) {
        const T u = lamt[lo + qq];
        cnt += (u < v) || (u == v && qq < p);
      }
      cnt = sycl::reduce_over_group(sg, cnt, sycl::plus<int>());
      if (l == 0) rk[lo + p] = lo + cnt;
    });
    // 8. Q(:, non-deflated) = Qp(:, 0:k) * S, written in rank order.  The top
    // half of the rows sees only the top-only and mixed columns, the bottom
    // half only the mixed and bottom-only ones.
    const int h = S / 2;
    gemm<T, 4, false, true>(
        q, nm, h, S, S, 0, [=](int b) { return gdims{h, kc[b], cn[2 * b] + cn[2 * b + 1]}; },
        [=](int b, int ii, int l) { return Qp[(b * S + ii) + (i64)(b * S + l) * ld]; },
        [=](int b, int l, int j) { return Sm[(b * S + l) + (i64)(b * S + j) * ld]; },
        [=](int b, int ii, int j, T acc) { Q[(b * S + ii) + (i64)rk[b * S + j] * ld] = acc; });
    gemm<T, 4, false, true>(
        q, nm, h, S, S, 0,
        [=](int b) { return gdims{sycl::min(b * S + S, n) - b * S - h, kc[b], kc[b] - cn[2 * b]}; },
        [=](int b, int ii, int l) { return Qp[(b * S + h + ii) + (i64)(b * S + cn[2 * b] + l) * ld]; },
        [=](int b, int l, int j) { return Sm[(b * S + cn[2 * b] + l) + (i64)(b * S + j) * ld]; },
        [=](int b, int ii, int j, T acc) { Q[(b * S + h + ii) + (i64)rk[b * S + j] * ld] = acc; });
    // 9. deflated columns and the eigenvalues, in rank order
    launch_n(q, (i64)std::min(n, nm * S) * (i64)S, [=](i64 x_) {
      const i64 ix0_ = x_ / (i64)S, ix1_ = x_ - ix0_ * (i64)S;
      const int gp = (int)ix0_, rr = (int)ix1_, b = gp / S, lo = b * S, hi = sycl::min(lo + S, n);
      if (lo + rr >= hi) return;
      if (rr == 0) lam[rk[gp]] = lamt[gp];
      if (gp - lo >= kc[b]) Q[(lo + rr) + (i64)rk[gp] * ld] = Qp[(lo + rr) + (i64)gp * ld];
    });
  }
}

// ---------------------------------------------------------------------------
// Z <- Q Z, Q = H(0) ... H(n-2) from sytrd.  Y: nb x (nb + n), Y2: nb x n.
// ---------------------------------------------------------------------------
template <class T>
inline void ormtr(sycl::queue &q, int n, const T *Aw, const T *tau, T *Z, T *Y, T *Y2) {
  const i64 ld = n;
  const int nref = n - 1, nblk = (nref + nb - 1) / nb;
  for (int bi = nblk - 1; bi >= 0; --bi) {
    const int j0 = bi * nb, b = std::min(nb, nref - j0), mr = n - j0 - 1;
    auto vv = [=](int r, int i) -> T { return r < i ? T(0) : (r == i ? T(1) : Aw[(j0 + 1 + r) + (i64)(j0 + i) * ld]); };
    q.fill(Y, T(0), (std::size_t)nb * (nb + n));
    // Y = V^T [V | Z(j0+1:, :)]  (split-K, atomic accumulation)
    gemm<T, 2, true, true>(
        q, 1, b, b + n, mr, 128, [=](int) { return gdims{b, b + n, mr}; },
        [=](int, int ii, int l) { return vv(l, ii); },
        [=](int, int l, int j) { return j < b ? vv(l, j) : Z[(j0 + 1 + l) + (i64)(j - b) * ld]; },
        [=](int, int ii, int j, T acc) { atomic_add(Y + ii + (i64)j * nb, acc); });
    // T factor (dlarft, forward columnwise) and Y2 = T Y(:, b:)
    const int cpg = 64;
    q.submit([&](sycl::handler &h) {
      sycl::local_accessor<T, 2> Tl(sycl::range<2>(nb, nb + 1), h), yl(sycl::range<2>(nb, cpg + 1), h);
      h.parallel_for(sycl::nd_range<1>(sycl::range<1>((std::size_t)((n + cpg - 1) / cpg) * 256), sycl::range<1>(256)),
                     [=](sycl::nd_item<1> it) {
        const int lid = (int)it.get_local_id(0), c0 = (int)it.get_group(0) * cpg;
        for (int e2 = lid; e2 < nb * nb; e2 += 256) {
          const int r = e2 % nb, cc = e2 / nb;
          Tl[r][cc] = (r == cc && r < b) ? tau[j0 + r] : T(0);
        }
        for (int e2 = lid; e2 < nb * cpg; e2 += 256) {
          const int r = e2 % nb, cc = e2 / nb;
          yl[r][cc] = (r < b && c0 + cc < n) ? Y[r + (i64)(b + c0 + cc) * nb] : T(0);
        }
        bar(it);
        for (int i = 1; i < b; ++i) {
          if (lid < i) {
            T s = T(0);
            for (int p = lid; p < i; ++p) s += Tl[lid][p] * Y[p + (i64)i * nb];
            Tl[lid][i] = -tau[j0 + i] * s;
          }
          bar(it);
        }
        for (int e2 = lid; e2 < nb * cpg; e2 += 256) {
          const int r = e2 % nb, cc = e2 / nb;
          if (r >= b || c0 + cc >= n) continue;
          T s = T(0);
          for (int p = r; p < b; ++p) s += Tl[r][p] * yl[p][cc];
          Y2[r + (i64)(c0 + cc) * nb] = s;
        }
      });
    });
    // Z(j0+1:, :) -= V Y2
    gemm<T, 4, false, true>(
        q, 1, mr, n, b, 0, [=](int) { return gdims{mr, n, b}; }, [=](int, int ii, int l) { return vv(ii, l); },
        [=](int, int l, int j) { return Y2[l + (i64)j * nb]; },
        [=](int, int ii, int j, T acc) { Z[(j0 + 1 + ii) + (i64)j * ld] -= acc; });
  }
}

}  // namespace evd

/// whether syevd_dev runs divide and conquer: always with vectors; without,
/// float uses multisection (cheap in fp32), double the D&C (Sturm counts are
/// fp64-division latency bound)
template <class T>
inline bool evd_dc(bool vec) {
  return vec || sizeof(T) > 4;
}

/// device workspace of syevd_dev in bytes
template <class T>
inline std::size_t evd_bytes(int n, bool vec) {
  const std::size_t N = (std::size_t)n, nn = N * N, tb = sizeof(T);
  std::size_t b = carve(nn * tb) + carve(N * evd::nb * tb) + carve(N * tb) + carve(2 * evd::nb * tb) +
                  4 * carve(N * tb);
  if (evd_dc<T>(vec)) {
    const std::size_t nl = (N + evd::nb - 1) / evd::nb, mm = (std::size_t)evd::dc_merges_max(n);
    b += 3 * carve(nn * tb) + carve(nl * 2 * evd::nb * evd::nb * tb) + 12 * carve(N * tb) + carve(mm * tb) +
         carve(tb) + 7 * carve(N * sizeof(int)) + 4 * carve(mm * sizeof(int)) +
         carve((std::size_t)evd::nb * (evd::nb + N) * tb) + carve((std::size_t)evd::nb * N * tb);
  }
  return b;
}

/// syevd for n > eig_group_max: tridiagonalization, divide and conquer (or
/// multisection without vectors), back-transformation.  Asynchronous unless
/// the caller's workspace is too small (the temporary is then freed after a wait).
template <class T>
inline void syevd_dev(sycl::queue &q, bool vec, bool lower, int n, T *A, i64 lda, T *W, void *work, std::size_t wbytes,
                      int *info) {
  scratch sc(q, work, wbytes, evd_bytes<T>(n, vec));
  const std::size_t N = (std::size_t)n, nn = N * N;
  T *Aw = sc.take<T>(nn), *Wp = sc.take<T>(N * evd::nb), *y = sc.take<T>(N), *t = sc.take<T>(2 * evd::nb);
  T *d = sc.take<T>(N), *e = sc.take<T>(N), *tau = sc.take<T>(N), *sacc = sc.take<T>(N);
  const i64 ld = n;
  launch_n(q, (i64)N * (i64)N, [=](i64 x_) {
    const i64 ix0_ = x_ / (i64)N, ix1_ = x_ - ix0_ * (i64)N;
    const i64 j = (i64)ix0_, i = (i64)ix1_;
    const bool mine = lower ? i >= j : i <= j;
    Aw[i + j * ld] = mine ? A[i + j * lda] : A[j + i * lda];
  });
  evd::sytrd(q, n, Aw, Wp, y, t, d, e, tau, sacc);
  if (!evd_dc<T>(vec)) {
    evd::tri_eigvals(q, n, d, e, W);
    if (info) q.fill(info, 0, 1);
    if (sc.own) q.wait();
    return;
  }
  const std::size_t nl = (N + evd::nb - 1) / evd::nb, mm = (std::size_t)evd::dc_merges_max(n);
  evd::dc_ws<T> w;
  w.Q = sc.take<T>(nn);
  w.Qp = sc.take<T>(nn);
  w.Sm = sc.take<T>(nn);
  w.Lw = sc.take<T>(nl * 2 * evd::nb * evd::nb);
  T **vecs[] = {&w.lam, &w.lamt, &w.sd, &w.sz, &w.dl, &w.zz, &w.tv, &w.zh, &w.rc, &w.rs};
  for (T **p : vecs) *p = sc.take<T>(N);
  T *spare1 = sc.take<T>(N), *spare2 = sc.take<T>(N);
  (void)spare1;
  (void)spare2;
  w.rh = sc.take<T>(mm);
  w.scal = sc.take<T>(1);
  int **ivecs[] = {&w.so, &w.col, &w.org, &w.rk, &w.ra, &w.rb, &w.ip};
  for (int **p : ivecs) *p = sc.take<int>(N);
  w.kc = sc.take<int>(mm);
  w.cn = sc.take<int>(2 * mm);
  w.nr = sc.take<int>(mm);
  T *Y = sc.take<T>((std::size_t)evd::nb * (evd::nb + N)), *Y2 = sc.take<T>((std::size_t)evd::nb * N);
  evd::stedc(q, n, d, e, w);
  T *lam = w.lam, *scal = w.scal, *Q = w.Q;
  launch_n(q, (i64)N, [=](i64 ix0_) { W[ix0_] = lam[ix0_] * scal[0]; });
  if (vec) {
    evd::ormtr(q, n, Aw, tau, Q, Y, Y2);
    launch_n(q, (i64)N * (i64)N, [=](i64 x_) {
      const i64 ix0_ = x_ / (i64)N, ix1_ = x_ - ix0_ * (i64)N;
      const i64 j = (i64)ix0_, i = (i64)ix1_;
      A[i + j * lda] = Q[i + j * ld];
    });
  }
  if (info) q.fill(info, 0, 1);
  if (sc.own) q.wait();
}

}  // namespace solver
}  // namespace cu2sycl
