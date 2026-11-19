// cu2sycl/cusolver_gesvd.hpp — device SVD behind gesvd / Xgesvd (m >= n)
// beyond the single-work-group Jacobi sizes.  Included by cu2sycl/cusolver.hpp.
//
//   1. gebrd   blocked Householder bidiagonalization (LAPACK dgebrd/dlabrd,
//              upper bidiagonal) of a working copy.  Per column four launches:
//              finish the previous column of X and update column c (the last
//              work-group to finish forms the left reflector from the
//              device-wide sum of squares), A^T v with the panel terms V^T v,
//              X^T v (one sub-group per output), Y(:, i) and the update of row
//              c (the last work-group forms the right reflector), and A u in
//              column chunks with Y^T u, U^T u.  Per 32-column panel one tile
//              GEMM applies A22 -= V Y^T + X U^T.
//   2. the bidiagonal SVD through the Golub-Kahan form: the 2n x 2n
//              tridiagonal with zero diagonal and off-diagonal (d0, e0, d1,
//              e1, ..., d_{n-1}) has eigenvalues +-sigma_j with eigenvectors
//              (v_0, u_0, v_1, u_1, ...) / sqrt(2).  Divide and conquer
//              (cusolver_syevd.hpp's stedc) gives an orthonormal eigenbasis;
//              the n largest eigenpairs give sigma_j and, normalized
//              separately, u_j and v_j (a mixture of the +-sigma_j vectors
//              leaves both halves parallel to u_j and v_j).  Below sqrt(eps)
//              sigma_0 the halves are re-orthogonalized against the larger
//              ones (Gram-Schmidt); at the rounding level (sigma_j <= max(m, n)
//              eps sigma_0), where the eigenvectors mix freely inside the null
//              space, u_j / v_j come from an orthonormal completion instead.
//   3. U = Q [U_B 0; 0 I] and V = P V_B with compact WY blocks of 32
//              reflectors (ormbr), straight into the caller's U (or A).
// Everything runs on the device; the host reads two counts (how many singular
// values are small / at the rounding level) before step 3.  Values only
// (jobu = jobvt = 'N'): float bisects the Golub-Kahan eigenvalues
// (multisection), double runs the divide and conquer.
#pragma once

namespace cu2sycl {
namespace solver {
namespace bsvd {

constexpr int nb = evd::nb;  // panel width (gebrd, ormbr)
constexpr int rch = 128;     // columns per chunk of the row GEMV (A u)

template <class T>
struct brd_ws {
  T *X, *Y, *yv, *tt, *P, *d, *e, *tq, *tp, *acc;
  int *tick;
};

inline int row_chunks(int n) { return std::max(1, (n + rch - 1) / rch); }

/// Device-wide sum of `part` over the `groups` work-groups of the launch:
/// true in the last work-group to arrive (with the total), which then also
/// sees every other group's global writes.  acc / ticket are zero on entry
/// and are reset for the next launch.
template <class T>
inline bool last_group(sycl::nd_item<1> &it, T part, T *acc, int *ticket, int groups, T &total) {
  auto g = it.get_group();
  part = sycl::reduce_over_group(g, part, sycl::plus<T>());
  sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
  sycl::group_barrier(g);
  int last = 0;
  if (it.get_local_id(0) == 0) {
    sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device> a(*acc);
    a.fetch_add(part);
    sycl::atomic_ref<int, sycl::memory_order::acq_rel, sycl::memory_scope::device> t(*ticket);
    last = t.fetch_add(1) == groups - 1;
  }
  last = sycl::group_broadcast(g, last, 0);
  if (!last) return false;
  sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
  total = sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device>(*acc).load();
  sycl::group_barrier(g);
  if (it.get_local_id(0) == 0) {
    *acc = T(0);
    *ticket = 0;
  }
  return true;
}

/// Householder reflector from alpha and ||x||^2 (LAPACK dlarfg without rescaling)
template <class T>
inline void reflector(T alpha, T xn2, T &tau, T &beta, T &scal) {
  tau = T(0);
  beta = alpha;
  scal = T(0);
  if (xn2 > T(0)) {
    beta = -sycl::copysign(sycl::hypot(alpha, sycl::sqrt(xn2)), alpha);
    tau = (beta - alpha) / beta;
    scal = T(1) / (alpha - beta);
  }
}

/// Upper bidiagonalization of the m x n (m >= n) matrix Aw (ld m): d, e, the
/// left reflectors in the columns (v_c(c) = 1 stored), tauq, the right
/// reflectors in the rows (u_c(c+1) = 1 stored), taup.
template <class T>
inline void gebrd(sycl::queue &q, int m, int n, T *Aw, const brd_ws<T> &w) {
  const i64 ld = m, ldy = n;
  T *X = w.X, *Y = w.Y, *yv = w.yv, *t1 = w.tt, *t2 = w.tt + nb, *s1 = w.tt + 2 * nb, *s2 = w.tt + 3 * nb, *P = w.P;
  T *d = w.d, *e = w.e, *tq = w.tq, *tp = w.tp;
  const int per = sg_per_wg(q);
  cu2sycl::memset(q, w.acc, 0, 2 * sizeof(T));
  cu2sycl::memset(q, w.tick, 0, 2 * sizeof(int));
  for (int k = 0; k < n; k += nb) {
    const int pb = std::min(nb, n - k);
    for (int i = 0; i <= pb; ++i) {
      const int c = k + i;
      const bool fin = i == pb;
      // (a) X(:, i-1) = taup (sum of the A u chunks - V s1 - X s2); column c -= V Y(c, :)^T + X U(c, :)^T
      // (b) ... and ||A(c+1:, c)||^2; the last work-group forms the left reflector H(c)
      const bool xprev = i > 0 && c - 1 < n - 1, colup = !fin && i > 0;
      const int nchp = xprev ? row_chunks(n - c) : 0;
      auto xcol = [=](int r) {
        if (xprev) {
          const int ip = i - 1;
          T x = T(0);
          for (int ch = 0; ch < nchp; ++ch) x += P[ch * ld + r];
          for (int l = 0; l <= ip; ++l) x -= Aw[r + (k + l) * ld] * s1[l];
          for (int l = 0; l < ip; ++l) x -= X[r + l * ld] * s2[l];
          X[r + ip * ld] = tp[c - 1] * x;
        }
      };
      if (fin) {
        if (xprev) launch_n(q, m - c, [=](i64 rr) { xcol(c + (int)rr); });
        break;
      }
      {
        const int G = (m - c + 255) / 256;
        launch(q, G, 256, [=](sycl::nd_item<1> it, i64 grp) {
          const int lid = (int)it.get_local_id(0), r = c + (int)grp * 256 + lid;
          T part = T(0);
          if (r < m) {
            xcol(r);
            T a = Aw[r + c * ld];
            if (colup) {
              for (int l = 0; l < i; ++l) a -= Aw[r + (k + l) * ld] * Y[c + l * ldy] + X[r + l * ld] * Aw[(k + l) + c * ld];
              Aw[r + c * ld] = a;
            }
            if (r > c) part = a * a;
          }
          T xn2;
          if (!last_group(it, part, w.acc, w.tick, G, xn2)) return;
          T tt, beta, scal;
          reflector(Aw[c + c * ld], xn2, tt, beta, scal);
          bar(it);  // every item has read alpha before item 0 stores the implicit 1
          if (tt != T(0))
            for (int rr = c + 1 + lid; rr < m; rr += 256) Aw[rr + c * ld] *= scal;
          if (lid == 0) {
            tq[c] = tt;
            d[c] = beta;
            Aw[c + c * ld] = T(1);
          }
        });
      }
      if (c == n - 1) continue;  // last column: no right reflector
      // (c) yv = A(c:, c+1:)^T v, t1 = V^T v, t2 = X^T v (one sub-group per output)
      {
        const int mc = m - c, nco = n - c - 1, cnt = nco + 2 * i;
        const bool uselocal = (std::size_t)mc * sizeof(T) <= 32768;
        const std::size_t groups = (std::size_t)(cnt + per - 1) / per;
        cu2sycl::submit(q, [&](sycl::handler &h) {
          sycl::local_accessor<T, 1> vl(sycl::range<1>(uselocal ? (std::size_t)mc : 1), h);
          cu2sycl::launch(h, sycl::nd_range<1>(sycl::range<1>(groups * 256), sycl::range<1>(256)),
                          [=](sycl::nd_item<1> it) {
            const T *vg = Aw + c + c * ld;
            if (uselocal) {
              for (int r = (int)it.get_local_id(0); r < mc; r += 256) vl[r] = vg[r];
              sycl::group_barrier(it.get_group());
            }
            auto sg = it.get_sub_group();
            const int o = (int)(it.get_group(0) * sg.get_group_linear_range() + sg.get_group_linear_id());
            if (o >= cnt) return;
            const int l = (int)sg.get_local_linear_id(), Ls = (int)sg.get_local_linear_range();
            const T *col;
            if (o < nco) col = Aw + c + (c + 1 + o) * ld;
            else if (o < nco + i) col = Aw + c + (k + o - nco) * ld;
            else col = X + c + (o - nco - i) * ld;
            T s = T(0);
            if (uselocal)
              for (int r = l; r < mc; r += Ls) s += col[r] * vl[r];
            else
              for (int r = l; r < mc; r += Ls) s += col[r] * vg[r];
            s = sycl::reduce_over_group(sg, s, sycl::plus<T>());
            if (l == 0) {
              if (o < nco) yv[c + 1 + o] = s;
              else if (o < nco + i) t1[o - nco] = s;
              else t2[o - nco - i] = s;
            }
          });
        });
      }
      // (d) Y(:, i) and row c -= V(c, :) Y^T + X(c, :) U^T, ||A(c, c+2:)||^2;
      // (e) the last work-group forms the right reflector G(c)
      {
        const int G = (n - c - 1 + 255) / 256;
        launch(q, G, 256, [=](sycl::nd_item<1> it, i64 grp) {
          const int lid = (int)it.get_local_id(0), j = c + 1 + (int)grp * 256 + lid;
          T part = T(0);
          if (j < n) {
            T yj = yv[j];
            for (int l = 0; l < i; ++l) yj -= Y[j + l * ldy] * t1[l] + Aw[(k + l) + j * ld] * t2[l];
            yj *= tq[c];
            Y[j + i * ldy] = yj;
            T a = Aw[c + j * ld] - yj;  // V(c, i) = 1
            for (int l = 0; l < i; ++l) a -= Y[j + l * ldy] * Aw[c + (k + l) * ld] + Aw[(k + l) + j * ld] * X[c + l * ld];
            Aw[c + j * ld] = a;
            if (j > c + 1) part = a * a;
          }
          T xn2;
          if (!last_group(it, part, w.acc + 1, w.tick + 1, G, xn2)) return;
          T tt, beta, scal;
          reflector(Aw[c + (c + 1) * ld], xn2, tt, beta, scal);
          bar(it);  // every item has read alpha before item 0 stores the implicit 1
          if (tt != T(0))
            for (int jj = c + 2 + lid; jj < n; jj += 256) Aw[c + jj * ld] *= scal;
          if (lid == 0) {
            tp[c] = tt;
            e[c] = beta;
            Aw[c + (c + 1) * ld] = T(1);
          }
        });
      }
      // (f) chunks of A(c+1:, c+1:) u (32 rows x 128 columns per work-group),
      // s1 = Y^T u, s2 = U^T u (one sub-group per output)
      {
        const int nu = n - c - 1, mr = m - c - 1, nrb = (mr + 31) / 32, nch = row_chunks(nu), cs = 2 * i + 1;
        const std::size_t G1 = (std::size_t)nrb * nch, G2 = (std::size_t)(cs + per - 1) / per;
        cu2sycl::submit(q, [&](sycl::handler &h) {
          sycl::local_accessor<T, 1> red(sycl::range<1>(256), h);
          cu2sycl::launch(h, sycl::nd_range<1>(sycl::range<1>((G1 + G2) * 256), sycl::range<1>(256)),
                          [=](sycl::nd_item<1> it) {
            const std::size_t g = it.get_group(0);
            const int lid = (int)it.get_local_id(0);
            if (g < G1) {
              const int rb = (int)(g % nrb), ch = (int)(g / nrb), rr = lid % 32, ln = lid / 32;
              const int r = c + 1 + rb * 32 + rr, j0 = c + 1 + ch * rch, j1 = sycl::min(n, j0 + rch);
              T s = T(0);
              if (r < m)
                for (int j = j0 + ln; j < j1; j += 8) s += Aw[r + j * ld] * Aw[c + j * ld];
              red[lid] = s;
              sycl::group_barrier(it.get_group());
              if (ln == 0 && r < m) {
                T t = T(0);
                for (int x = 0; x < 8; ++x) t += red[rr + 32 * x];
                P[ch * ld + r] = t;
              }
              return;
            }
            auto sg = it.get_sub_group();
            const int o = (int)((g - G1) * sg.get_group_linear_range() + sg.get_group_linear_id());
            if (o >= cs) return;
            const int l = (int)sg.get_local_linear_id(), Ls = (int)sg.get_local_linear_range();
            T s = T(0);
            if (o <= i)
              for (int j = c + 1 + l; j < n; j += Ls) s += Y[j + o * ldy] * Aw[c + j * ld];
            else
              for (int j = c + 1 + l; j < n; j += Ls) s += Aw[(k + o - i - 1) + j * ld] * Aw[c + j * ld];
            s = sycl::reduce_over_group(sg, s, sycl::plus<T>());
            if (l == 0) {
              if (o <= i) s1[o] = s;
              else s2[o - i - 1] = s;
            }
          });
        });
      }
    }
    // A22 -= V Y^T + X U^T
    const int r0 = k + pb, rr = m - r0, rc = n - r0;
    if (rc <= 0) continue;
    evd::gemm<T, 4, false, false>(
        q, 1, rr, rc, 2 * pb, 0, [=](int) { return evd::gdims{rr, rc, 2 * pb}; },
        [=](int, int ii, int l) { return l < pb ? Aw[(r0 + ii) + (k + l) * ld] : X[(r0 + ii) + (l - pb) * ld]; },
        [=](int, int l, int j) { return l < pb ? Y[(r0 + j) + l * ldy] : Aw[(k + l - pb) + (r0 + j) * ld]; },
        [=](int, int ii, int j, T acc) { Aw[(r0 + ii) + (r0 + j) * ld] -= acc; });
  }
}

/// Z <- H(0) H(1) ... H(k-1) Z for Z with M rows and nc columns (ld ldz).
/// Reflector i acts on rows i+off.., va(r, i) its entry in row r (r >= i+off,
/// 1 stored at r = i+off).  VL: va's row index is the contiguous one.
/// Y: nb x (nb + nc), Y2: nb x nc.
template <class T, bool VL, class VA>
inline void apply_q(sycl::queue &q, int M, int k, int off, VA va, const T *tau, T *Z, i64 ldz, int nc, T *Y, T *Y2) {
  const int nblk = (k + nb - 1) / nb;
  for (int bi = nblk - 1; bi >= 0; --bi) {
    const int j0 = bi * nb, b = std::min(nb, k - j0), row0 = j0 + off, mr = M - row0;
    if (mr <= 0 || b <= 0) continue;
    auto vv = [=](int l, int ii) -> T { return l < ii ? T(0) : va(row0 + l, j0 + ii); };
    cu2sycl::memset(q, Y, 0, sizeof(T) * (std::size_t)nb * (nb + nc));
    // Y = V^T [V | Z(row0:, :)]  (split-K, atomic accumulation)
    evd::gemm<T, 2, VL, true>(
        q, 1, b, b + nc, mr, 128, [=](int) { return evd::gdims{b, b + nc, mr}; },
        [=](int, int ii, int l) { return vv(l, ii); },
        [=](int, int l, int j) { return j < b ? vv(l, j) : Z[(row0 + l) + (i64)(j - b) * ldz]; },
        [=](int, int ii, int j, T acc) { evd::atomic_add(Y + ii + (i64)j * nb, acc); });
    // T factor (dlarft, forward columnwise) and Y2 = T Y(:, b:)
    const int cpg = 64;
    cu2sycl::submit(q, [&](sycl::handler &h) {
      sycl::local_accessor<T, 2> Tl(sycl::range<2>(nb, nb + 1), h), yl(sycl::range<2>(nb, cpg + 1), h);
      cu2sycl::launch(h, sycl::nd_range<1>(sycl::range<1>((std::size_t)((nc + cpg - 1) / cpg) * 256), sycl::range<1>(256)),
                      [=](sycl::nd_item<1> it) {
        const int lid = (int)it.get_local_id(0), c0 = (int)it.get_group(0) * cpg;
        for (int e2 = lid; e2 < nb * nb; e2 += 256) {
          const int r = e2 % nb, cc = e2 / nb;
          Tl[r][cc] = (r == cc && r < b) ? tau[j0 + r] : T(0);
        }
        for (int e2 = lid; e2 < nb * cpg; e2 += 256) {
          const int r = e2 % nb, cc = e2 / nb;
          yl[r][cc] = (r < b && c0 + cc < nc) ? Y[r + (i64)(b + c0 + cc) * nb] : T(0);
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
          if (r >= b || c0 + cc >= nc) continue;
          T s = T(0);
          for (int p = r; p < b; ++p) s += Tl[r][p] * yl[p][cc];
          Y2[r + (i64)(c0 + cc) * nb] = s;
        }
      });
    });
    // Z(row0:, :) -= V Y2
    evd::gemm<T, 4, !VL, true>(
        q, 1, mr, nc, b, 0, [=](int) { return evd::gdims{mr, nc, b}; }, [=](int, int ii, int l) { return vv(ii, l); },
        [=](int, int l, int j) { return Y2[l + (i64)j * nb]; },
        [=](int, int ii, int j, T acc) { Z[(row0 + ii) + (i64)j * ldz] -= acc; });
  }
}

/// workspace layout of gesvd_dev (a counting pass with `C` = counter)
template <class T>
struct ws {
  T *Aw, *dT, *eT, *Yb, *Y2b;
  brd_ws<T> b;
  evd::dc_ws<T> dc;
  int *cnt;
  template <class C>
  void carve_all(C &c, int m, int n) {
    const std::size_t M = (std::size_t)m, N = (std::size_t)n, N2 = 2 * N, nn2 = N2 * N2;
    Aw = c.template take<T>(M * N);
    b.X = c.template take<T>(M * nb);
    b.Y = c.template take<T>(N * nb);
    b.yv = c.template take<T>(N);
    b.tt = c.template take<T>(4 * nb);
    b.P = c.template take<T>((std::size_t)row_chunks(n) * M);
    b.d = c.template take<T>(N);
    b.e = c.template take<T>(N);
    b.tq = c.template take<T>(N);
    b.tp = c.template take<T>(N);
    b.acc = c.template take<T>(2);
    b.tick = c.template take<int>(2);
    dT = c.template take<T>(N2);
    eT = c.template take<T>(N2);
    const std::size_t nl = (N2 + evd::nb - 1) / evd::nb, mm = (std::size_t)evd::dc_merges_max(2 * n);
    dc.Q = c.template take<T>(nn2);
    dc.Qp = c.template take<T>(nn2);
    dc.Sm = c.template take<T>(nn2);
    dc.Lw = c.template take<T>(nl * 2 * evd::nb * evd::nb);
    T **vecs[] = {&dc.lam, &dc.lamt, &dc.sd, &dc.sz, &dc.dl, &dc.zz, &dc.tv, &dc.zh, &dc.rc, &dc.rs};
    for (T **p : vecs) *p = c.template take<T>(N2);
    dc.rh = c.template take<T>(mm);
    dc.scal = c.template take<T>(1);
    int **ivecs[] = {&dc.so, &dc.col, &dc.org, &dc.rk, &dc.ra, &dc.rb, &dc.ip};
    for (int **p : ivecs) *p = c.template take<int>(N2);
    dc.kc = c.template take<int>(mm);
    dc.cn = c.template take<int>(2 * mm);
    dc.nr = c.template take<int>(mm);
    Yb = c.template take<T>((std::size_t)nb * (nb + std::max(M, N)));
    Y2b = c.template take<T>((std::size_t)nb * std::max(M, N));
    cnt = c.template take<int>(2);
  }
};

/// Columns [j0, j1) of X (n x n, ld) made orthonormal to all earlier ones and
/// to each other, in order: classical Gram-Schmidt applied twice, starting
/// from the column itself or (`fresh`) from a pseudo-random vector.  cf: n.
template <class T>
inline void reorth(sycl::queue &q, T *X, i64 ld, int n, int j0, int j1, bool fresh, T *cf) {
  for (int j = j0; j < j1; ++j) {
    T *x = X + (i64)j * ld;
    if (fresh)
      launch_n(q, n, [=](i64 i) {
        std::uint32_t h = (std::uint32_t)(i * 2654435761u) ^ (std::uint32_t)(j * 40503u + 12345u);
        h ^= h >> 15;
        h *= 2246822519u;
        h ^= h >> 13;
        x[i] = T((int)(h & 0xffff) - 32768) / T(32768);
      });
    for (int pass = 0; pass < 2; ++pass) {
      per_column(q, j, [=](auto sg, int l, int L, int c) {  // cf = X(:, 0:j)^T x
        const T *xc = X + (i64)c * ld;
        T s = T(0);
        for (int i = l; i < n; i += L) s += xc[i] * x[i];
        s = sycl::reduce_over_group(sg, s, sycl::plus<T>());
        if (l == 0) cf[c] = s;
      });
      launch_n(q, n, [=](i64 i) {  // x -= X(:, 0:j) cf
        T s = T(0);
        for (int c = 0; c < j; ++c) s += X[i + (i64)c * ld] * cf[c];
        x[i] -= s;
      });
    }
    launch(q, 1, 256, [=](sycl::nd_item<1> it, i64) {
      const int lid = (int)it.get_local_id(0);
      T s = T(0);
      for (int i = lid; i < n; i += 256) s += x[i] * x[i];
      s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<T>());
      const T inv = s > T(0) ? T(1) / sycl::sqrt(s) : T(0);
      for (int i = lid; i < n; i += 256) x[i] *= inv;
    });
  }
}

struct counter {
  std::size_t bytes = 0;
  template <class U>
  U *take(std::size_t count) {
    bytes += carve(count * sizeof(U));
    return nullptr;
  }
};

}  // namespace bsvd

template <class T>
inline std::size_t gesvd_dev_bytes(int m, int n) {
  bsvd::ws<T> w;
  bsvd::counter c;
  w.carve_all(c, m, n);
  return c.bytes;
}

/// gesvd for m >= n: bidiagonalization, Golub-Kahan divide and conquer,
/// back-transformation.  U: m x ufull (ufull = n or m) or absent; V written
/// through R (VT rows) or absent.  Returns after the work completes.
template <class T>
inline void gesvd_dev(sycl::queue &q, const T *A, i64 lda, int m, int n, T *S, svd_dest<T> U, int ufull,
                      svd_dest<T> R, void *work, std::size_t wbytes, int *info) {
  scratch sc(q, work, wbytes, gesvd_dev_bytes<T>(m, n));
  bsvd::ws<T> w;
  w.carve_all(sc, m, n);
  const i64 ld = m;
  const int N2 = 2 * n;
  T *Aw = w.Aw;
  launch_n(q, (i64)m * n, [=](i64 x) {
    const i64 j = x / m, i = x - j * m;
    Aw[i + j * ld] = A[i + j * lda];
  });
  bsvd::gebrd(q, m, n, Aw, w.b);
  // Golub-Kahan tridiagonal: zero diagonal, off-diagonal d0, e0, d1, ..., d_{n-1}
  T *dT = w.dT, *eT = w.eT, *d = w.b.d, *e = w.b.e;
  launch_n(q, N2, [=](i64 x) {
    dT[x] = T(0);
    if (x < N2 - 1) eT[x] = (x & 1) ? e[x / 2] : d[x / 2];
  });
  const bool vecs = U.p || R.p;
  if (!vecs && sizeof(T) == 4) {  // values only, float: multisection on the eigenvalues
    T *W2 = w.dc.lam;
    evd::tri_eigvals(q, N2, dT, eT, W2);
    launch_n(q, n, [=](i64 j) { S[j] = sycl::fmax(W2[N2 - 1 - j], T(0)); });
    if (info) cu2sycl::memset(q, info, 0, sizeof(int));
    q.wait();
    return;
  }
  evd::stedc(q, N2, dT, eT, w.dc);
  // sigma_j = lambda_{N2-1-j}; u_j, v_j from the odd / even rows, normalized
  T *Q = w.dc.Q, *lam = w.dc.lam, *scal = w.dc.scal, *UB = w.dc.Qp, *VB = w.dc.Sm;
  int *cnt = w.cnt;
  const i64 ldq = N2, ldb = n;
  cu2sycl::memset(q, cnt, 0, 2 * sizeof(int));
  const T thr_f = std::numeric_limits<T>::epsilon() * T(std::max(m, n));
  const T mid_f = std::sqrt(std::numeric_limits<T>::epsilon());
  per_column(q, n, [=](auto sg, int l, int L, int j) {
    const int p = N2 - 1 - j;
    const T s0 = lam[N2 - 1] * scal[0], sj = sycl::fmax(lam[p] * scal[0], T(0));
    const T *x = Q + (i64)p * ldq;
    T nv = T(0), nu = T(0);
    for (int i = l; i < n; i += L) {
      nv += x[2 * i] * x[2 * i];
      nu += x[2 * i + 1] * x[2 * i + 1];
    }
    nv = sycl::reduce_over_group(sg, nv, sycl::plus<T>());
    nu = sycl::reduce_over_group(sg, nu, sycl::plus<T>());
    const bool tiny = !(sj > s0 * thr_f) || !(nv > T(0)) || !(nu > T(0));
    const T iv = tiny ? T(0) : T(1) / sycl::sqrt(nv), iu = tiny ? T(0) : T(1) / sycl::sqrt(nu);
    for (int i = l; i < n; i += L) {
      VB[i + j * ldb] = x[2 * i] * iv;
      UB[i + j * ldb] = x[2 * i + 1] * iu;
    }
    if (l == 0) {
      S[j] = sj;
      if (tiny) sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device>(cnt[0])++;
      else if (!(sj > s0 * mid_f)) sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device>(cnt[1])++;
    }
  });
  if (!vecs) {
    if (info) cu2sycl::memset(q, info, 0, sizeof(int));
    q.wait();
    return;
  }
  // The trailing columns (descending sigma): below sqrt(eps) sigma_0 the
  // +-sigma mixing leaves u_j / v_j slightly off orthogonal (Gram-Schmidt
  // against the earlier ones, a change of O(eps ||A||) in the residual); at
  // the rounding level they are replaced by an orthonormal completion.
  int nc[2] = {0, 0};
  q.memcpy(nc, cnt, sizeof nc).wait();
  const int nz = nc[0], nmid = nc[1], r = n - nz;
  T *cf = w.dc.lamt;
  for (T *X : {U.p ? UB : (T *)nullptr, R.p ? VB : (T *)nullptr}) {
    if (!X) continue;
    if (nmid > 0) bsvd::reorth(q, X, ldb, n, r - nmid, r, false, cf);
    if (nz > 0 && nz <= 32) bsvd::reorth(q, X, ldb, n, r, n, true, cf);
    else if (nz > 0) svd_complete(q, svd_dest<T>{X, ldb, false}, n, r, n);
  }
  if (U.p) {  // U = Q [U_B 0; 0 I]
    const svd_dest<T> Ud = U;
    const int uf = ufull;
    launch_n(q, (i64)m * uf, [=](i64 x) {
      const int j = (int)(x / m), i = (int)(x - (i64)j * m);
      Ud.put(j, i, (i < n && j < n) ? UB[i + j * ldb] : (i == j ? T(1) : T(0)));
    });
    const int kq = m > n ? n : n - 1;
    bsvd::apply_q<T, true>(
        q, m, kq, 0, [=](int r, int i) { return Aw[r + (i64)i * ld]; }, w.b.tq, U.p, U.ld, uf, w.Yb, w.Y2b);
  }
  if (R.p) {  // V = P V_B, written transposed through R
    T *VZ = Q;
    launch_n(q, (i64)n * n, [=](i64 x) { VZ[x] = VB[x]; });
    bsvd::apply_q<T, false>(
        q, n, std::max(n - 2, 0), 1, [=](int r, int i) { return Aw[i + (i64)r * ld]; }, w.b.tp, VZ, ldb, n, w.Yb,
        w.Y2b);
    const svd_dest<T> Rd = R;
    launch_n(q, (i64)n * n, [=](i64 x) {
      const int kk = (int)(x / n), i = (int)(x - (i64)kk * n);
      Rd.put(kk, i, VZ[i + (i64)kk * ldb]);
    });
  }
  if (info) cu2sycl::memset(q, info, 0, sizeof(int));
  q.wait();
}

}  // namespace solver
}  // namespace cu2sycl
