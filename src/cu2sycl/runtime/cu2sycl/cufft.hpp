// cu2sycl/cufft.hpp — cuFFT API in plain SYCL (no oneMKL).
//
// Replaces <cufft.h> and <cufftXt.h> (the Xt multi-GPU / callback API itself
// is not provided).
//
//   plans     cufftPlan1d / 2d / 3d / Many, cufftCreate + cufftMakePlan1d / 2d /
//             3d / Many / Many64, cufftEstimate*, cufftGetSize*, cufftGetSize,
//             cufftSetStream, cufftSetAutoAllocation, cufftSetWorkArea,
//             cufftSetCompatibilityMode, cufftDestroy, cufftGetVersion
//   execute   cufftExecC2C / R2C / C2R / Z2Z / D2Z / Z2D, in place or out of
//             place, CUFFT_FORWARD (-1) / CUFFT_INVERSE (+1), unnormalized
//
// Data layouts follow cuFFT: rank 1..3, dims n[0] slowest; basic layout when
// inembed / onembed is NULL (an in-place R2C input / C2R output pads the last
// dimension to 2*(n/2+1) reals), otherwise the advanced layout
// b*dist + stride*(i_last + embed[last]*(i_{last-1} + ...)).  R2C output and
// C2R input hold the n_last/2+1 non-redundant (Hermitian) coefficients.
//
// Implementation: each execution gathers the input into a contiguous complex
// work buffer of the plan's precision (real input: zero imaginary part; C2R
// input: Hermitian completion), runs one 1-D transform per dimension along
// that axis, and scatters the result to the output layout.  A 1-D transform of
// length n = 2^a 3^b 5^c 7^d 11^e 13^f is a mixed-radix Stockham autosort FFT
// (one kernel per radix-4/2/3/5/7/11/13 pass, all transforms of the batch in
// one launch); any other length uses Bluestein's chirp-z algorithm on top of
// power-of-two FFTs.  Twiddles, chirps and the Bluestein kernel spectrum are
// computed on the host in double precision and then rounded to the plan's
// precision.  Work buffers are allocated at plan time; everything is enqueued
// on the plan's stream (cudaStream_t is `sycl::queue *`, nullptr = default
// stream) without blocking the host.
#pragma once
#include "cu2sycl/exceptions.hpp"

#include <sycl/sycl.hpp>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

#include "cu2sycl/runtime.hpp"
#include "cu2sycl/cucomplex.hpp"

#define CUFFT_VER_MAJOR 11
#define CUFFT_VER_MINOR 3
#define CUFFT_VER_PATCH 0
#define CUFFT_VER_BUILD 0
#define CUFFT_VERSION (CUFFT_VER_MAJOR * 1000 + CUFFT_VER_MINOR * 100 + CUFFT_VER_PATCH)

typedef enum cufftResult_t {
  CUFFT_SUCCESS = 0x0,
  CUFFT_INVALID_PLAN = 0x1,
  CUFFT_ALLOC_FAILED = 0x2,
  CUFFT_INVALID_TYPE = 0x3,
  CUFFT_INVALID_VALUE = 0x4,
  CUFFT_INTERNAL_ERROR = 0x5,
  CUFFT_EXEC_FAILED = 0x6,
  CUFFT_SETUP_FAILED = 0x7,
  CUFFT_INVALID_SIZE = 0x8,
  CUFFT_UNALIGNED_DATA = 0x9,
  CUFFT_INCOMPLETE_PARAMETER_LIST = 0xA,
  CUFFT_INVALID_DEVICE = 0xB,
  CUFFT_PARSE_ERROR = 0xC,
  CUFFT_NO_WORKSPACE = 0xD,
  CUFFT_NOT_IMPLEMENTED = 0xE,
  CUFFT_LICENSE_ERROR = 0x0F,
  CUFFT_NOT_SUPPORTED = 0x10
} cufftResult;

typedef enum cufftType_t {
  CUFFT_R2C = 0x2a,
  CUFFT_C2R = 0x2c,
  CUFFT_C2C = 0x29,
  CUFFT_D2Z = 0x6a,
  CUFFT_Z2D = 0x6c,
  CUFFT_Z2Z = 0x69
} cufftType;

typedef enum cufftCompatibility_t { CUFFT_COMPATIBILITY_FFTW_PADDING = 0x01 } cufftCompatibility;
#define CUFFT_COMPATIBILITY_DEFAULT CUFFT_COMPATIBILITY_FFTW_PADDING

#define CUFFT_FORWARD -1
#define CUFFT_INVERSE 1

typedef int cufftHandle;
typedef float cufftReal;
typedef double cufftDoubleReal;
typedef cuComplex cufftComplex;
typedef cuDoubleComplex cufftDoubleComplex;

namespace cu2sycl {
namespace fft {

using i64 = long long;
constexpr double kPi = 3.14159265358979323846264338327950288;

template <class T>
struct c2 {
  T x, y;
};
template <class T>
inline c2<T> cmul(c2<T> a, c2<T> b) {
  return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}
template <class T>
inline c2<T> ld(const T *p, i64 i) {
  return {p[2 * i], p[2 * i + 1]};
}
template <class T>
inline void st(T *p, i64 i, c2<T> v) {
  p[2 * i] = v.x;
  p[2 * i + 1] = v.y;
}
/// twiddle exp(sign * 2 pi i m / n) from the forward table tw[m] = exp(-2 pi i m / n)
template <class T>
inline c2<T> twid(const T *tw, i64 m, int sign) {
  c2<T> w = ld(tw, m);
  if (sign > 0) w.y = -w.y;
  return w;
}

struct axis {
  i64 n = 1;
  std::vector<int> rad;  // radix passes (Stockham)
  void *tw = nullptr;    // n forward twiddles
  bool blue = false;     // Bluestein
  i64 M = 0;             // Bluestein power-of-two length
  std::vector<int> radM;
  void *twM = nullptr, *chirp = nullptr, *Df = nullptr, *Di = nullptr;
};

struct layout {
  i64 emb[3] = {1, 1, 1};
  i64 stride = 1, dist = 1;
};

enum kind_t { K_C2C = 0, K_R2C = 1, K_C2R = 2 };

struct plan {
  bool made = false;
  int rank = 0;
  i64 n[3] = {1, 1, 1};
  cufftType type = CUFFT_C2C;
  bool dbl = false;
  int kind = K_C2C;
  i64 batch = 1, N = 1;
  bool in_basic = true, out_basic = true;
  layout in, out;
  axis ax[3];
  void *buf[2] = {nullptr, nullptr};
  void *bb[2] = {nullptr, nullptr};
  sycl::queue *stream = nullptr;
  std::size_t work = 0;
};

inline std::mutex &reg_mu() {
  static std::mutex m;
  return m;
}
inline std::vector<plan *> &registry() {
  static std::vector<plan *> v;
  return v;
}
inline plan *get(cufftHandle h) {
  std::lock_guard<std::mutex> g(reg_mu());
  auto &r = registry();
  if (h < 1 || (std::size_t)h > r.size()) return nullptr;
  return r[h - 1];
}

inline bool factor(i64 n, std::vector<int> &r) {
  r.clear();
  while (n % 4 == 0) { r.push_back(4); n /= 4; }
  if (n % 2 == 0) { r.push_back(2); n /= 2; }
  for (int p : {3, 5, 7, 11, 13})
    while (n % p == 0) { r.push_back(p); n /= p; }
  return n == 1;
}

inline bool is_double(cufftType t) { return t == CUFFT_D2Z || t == CUFFT_Z2D || t == CUFFT_Z2Z; }
inline int kind_of(cufftType t) {
  switch (t) {
    case CUFFT_R2C: case CUFFT_D2Z: return K_R2C;
    case CUFFT_C2R: case CUFFT_Z2D: return K_C2R;
    default: return K_C2C;
  }
}
inline bool valid_type(cufftType t) {
  switch (t) {
    case CUFFT_R2C: case CUFFT_C2R: case CUFFT_C2C: case CUFFT_D2Z: case CUFFT_Z2D: case CUFFT_Z2Z: return true;
    default: return false;
  }
}

inline void dev_free(void *&p) {
  if (p) sycl::free(p, cu2sycl::default_queue().get_context());
  p = nullptr;
}

template <class T>
inline void *upload(const std::vector<std::complex<double>> &h) {
  sycl::queue &q = cu2sycl::default_queue();
  std::vector<T> v(2 * h.size());
  for (std::size_t i = 0; i < h.size(); ++i) {
    v[2 * i] = (T)h[i].real();
    v[2 * i + 1] = (T)h[i].imag();
  }
  T *d = sycl::malloc_device<T>(v.size() ? v.size() : 2, q);
  if (d && !v.empty()) q.memcpy(d, v.data(), v.size() * sizeof(T)).wait();
  return d;
}

inline std::vector<std::complex<double>> twiddles(i64 n) {
  std::vector<std::complex<double>> h((std::size_t)n);
  for (i64 t = 0; t < n; ++t) {
    // reduce to the first octant-ish range for accuracy: angle = 2 pi t / n
    double a = -2.0 * kPi * (double)t / (double)n;
    h[(std::size_t)t] = {std::cos(a), std::sin(a)};
  }
  return h;
}

/// in-place radix-2 FFT in double on the host (n a power of two), sign -1 forward
inline void host_fft(std::vector<std::complex<double>> &a, int sign) {
  const std::size_t n = a.size();
  for (std::size_t i = 1, j = 0; i < n; ++i) {
    std::size_t bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(a[i], a[j]);
  }
  for (std::size_t len = 2; len <= n; len <<= 1) {
    for (std::size_t i = 0; i < n; i += len)
      for (std::size_t k = 0; k < len / 2; ++k) {
        double ang = sign * 2.0 * kPi * (double)k / (double)len;
        std::complex<double> w(std::cos(ang), std::sin(ang));
        std::complex<double> u = a[i + k], v = a[i + k + len / 2] * w;
        a[i + k] = u + v;
        a[i + k + len / 2] = u - v;
      }
  }
}

template <class T>
inline bool setup_axis(axis &a, i64 n) {
  a.n = n;
  if (factor(n, a.rad)) {
    a.blue = false;
    a.tw = upload<T>(twiddles(n));
    return a.tw != nullptr;
  }
  a.blue = true;
  a.rad.clear();
  i64 M = 1;
  while (M < 2 * n - 1) M <<= 1;
  a.M = M;
  factor(M, a.radM);
  a.twM = upload<T>(twiddles(M));
  // chirp c[j] = exp(-pi i j^2 / n) (j^2 reduced mod 2n)
  std::vector<std::complex<double>> ch((std::size_t)n);
  for (i64 j = 0; j < n; ++j) {
    i64 j2 = (i64)(((unsigned long long)j * (unsigned long long)j) % (unsigned long long)(2 * n));
    double ang = -kPi * (double)j2 / (double)n;
    ch[(std::size_t)j] = {std::cos(ang), std::sin(ang)};
  }
  a.chirp = upload<T>(ch);
  // forward: d[m] = conj(c[m]) at m and M-m; D = FFT_M(d) / M.  inverse: d -> conj(d)
  std::vector<std::complex<double>> d((std::size_t)M, {0.0, 0.0}), di((std::size_t)M, {0.0, 0.0});
  for (i64 m = 0; m < n; ++m) {
    std::complex<double> v = std::conj(ch[(std::size_t)m]);
    d[(std::size_t)m] = v;
    di[(std::size_t)m] = std::conj(v);
    if (m) {
      d[(std::size_t)(M - m)] = v;
      di[(std::size_t)(M - m)] = std::conj(v);
    }
  }
  host_fft(d, -1);
  host_fft(di, -1);
  for (auto &x : d) x /= (double)M;
  for (auto &x : di) x /= (double)M;
  a.Df = upload<T>(d);
  a.Di = upload<T>(di);
  return a.twM && a.chirp && a.Df && a.Di;
}

inline void release(plan *p) {
  if (!p) return;
  if (p->stream) p->stream->wait();
  cu2sycl::default_queue().wait();
  for (auto &a : p->ax) {
    dev_free(a.tw); dev_free(a.twM); dev_free(a.chirp); dev_free(a.Df); dev_free(a.Di);
    a = axis();
  }
  dev_free(p->buf[0]); dev_free(p->buf[1]); dev_free(p->bb[0]); dev_free(p->bb[1]);
  p->made = false;
  p->work = 0;
}

inline std::size_t estimate(int rank, const i64 *n, cufftType type, i64 batch) {
  i64 N = 1;
  for (int d = 0; d < rank; ++d) N *= n[d];
  const std::size_t es = is_double(type) ? 2 * sizeof(double) : 2 * sizeof(float);
  std::size_t w = 2 * (std::size_t)(N * batch) * es;
  std::size_t bl = 0;
  std::vector<int> r;
  for (int d = 0; d < rank; ++d)
    if (!factor(n[d], r)) {
      i64 M = 1;
      while (M < 2 * n[d] - 1) M <<= 1;
      std::size_t b = (std::size_t)(N * batch / n[d] * M);
      if (b > bl) bl = b;
    }
  return w + 2 * bl * es;
}

template <class T>
inline cufftResult make_t(plan *p) {
  sycl::queue &q = cu2sycl::default_queue();
  for (int d = 0; d < p->rank; ++d)
    if (!setup_axis<T>(p->ax[d], p->n[d])) return CUFFT_ALLOC_FAILED;
  const std::size_t tot = (std::size_t)(p->N * p->batch);
  p->buf[0] = sycl::malloc_device<T>(2 * tot, q);
  p->buf[1] = sycl::malloc_device<T>(2 * tot, q);
  if (!p->buf[0] || !p->buf[1]) return CUFFT_ALLOC_FAILED;
  i64 bl = 0;
  for (int d = 0; d < p->rank; ++d)
    if (p->ax[d].blue) {
      i64 b = p->N * p->batch / p->n[d] * p->ax[d].M;
      if (b > bl) bl = b;
    }
  if (bl) {
    p->bb[0] = sycl::malloc_device<T>(2 * (std::size_t)bl, q);
    p->bb[1] = sycl::malloc_device<T>(2 * (std::size_t)bl, q);
    if (!p->bb[0] || !p->bb[1]) return CUFFT_ALLOC_FAILED;
  }
  return CUFFT_SUCCESS;
}

template <class I>
inline cufftResult make(plan *p, int rank, const I *n, const I *inembed, I istride, I idist, const I *onembed,
                        I ostride, I odist, cufftType type, I batch, std::size_t *workSize) {
  if (!p) return CUFFT_INVALID_PLAN;
  if (rank < 1 || rank > 3 || !n) return CUFFT_INVALID_SIZE;
  if (!valid_type(type)) return CUFFT_INVALID_TYPE;
  if (batch < 1) return CUFFT_INVALID_SIZE;
  for (int d = 0; d < rank; ++d)
    if (n[d] < 1) return CUFFT_INVALID_SIZE;
  if (p->made) release(p);
  p->rank = rank;
  p->type = type;
  p->dbl = is_double(type);
  p->kind = kind_of(type);
  p->batch = batch;
  p->N = 1;
  for (int d = 0; d < 3; ++d) p->n[d] = d < rank ? (i64)n[d] : 1;
  for (int d = 0; d < rank; ++d) p->N *= p->n[d];
  p->in_basic = inembed == nullptr;
  p->out_basic = onembed == nullptr;
  if (!p->in_basic) {
    for (int d = 0; d < rank; ++d) p->in.emb[d] = (i64)inembed[d];
    p->in.stride = istride;
    p->in.dist = idist;
  }
  if (!p->out_basic) {
    for (int d = 0; d < rank; ++d) p->out.emb[d] = (i64)onembed[d];
    p->out.stride = ostride;
    p->out.dist = odist;
  }
  cufftResult r = p->dbl ? make_t<double>(p) : make_t<float>(p);
  if (r != CUFFT_SUCCESS) {
    release(p);
    return r;
  }
  p->made = true;
  p->work = estimate(rank, p->n, type, p->batch);
  if (workSize) *workSize = p->work;
  return CUFFT_SUCCESS;
}

/// basic layout of the input (in = true) or output side of an execution
inline layout basic(const plan *p, bool in, bool inplace) {
  layout l;
  for (int d = 0; d < p->rank; ++d) l.emb[d] = p->n[d];
  const int last = p->rank - 1;
  const i64 nl = p->n[last];
  const bool cplx_half = (in && p->kind == K_C2R) || (!in && p->kind == K_R2C);
  const bool real_side = (in && p->kind == K_R2C) || (!in && p->kind == K_C2R);
  if (cplx_half) l.emb[last] = nl / 2 + 1;
  if (real_side && inplace) l.emb[last] = 2 * (nl / 2 + 1);
  l.stride = 1;
  l.dist = 1;
  for (int d = 0; d < p->rank; ++d) l.dist *= l.emb[d];
  return l;
}

struct dims {
  int rank;
  i64 n[3];
  i64 off(const layout &l, i64 b, const i64 *idx) const {
    i64 o = idx[0];
    for (int d = 1; d < rank; ++d) o = o * l.emb[d] + idx[d];
    return b * l.dist + o * l.stride;
  }
  void split(i64 lin, const i64 *ext, i64 *idx) const {
    for (int d = rank - 1; d >= 0; --d) {
      idx[d] = lin % ext[d];
      lin /= ext[d];
    }
  }
};

template <class T>
inline void gather(sycl::queue &q, int kind, const T *in, T *w, dims D, layout L, i64 batch, i64 N) {
  cu2sycl::launch_range(q, sycl::range<1>((std::size_t)(batch * N)), [=](sycl::id<1> id) {
    const i64 g = (i64)id[0];
    const i64 b = g / N, lin = g - b * N;
    i64 idx[3] = {0, 0, 0};
    D.split(lin, D.n, idx);
    c2<T> v;
    if (kind == K_C2C) {
      v = ld(in, D.off(L, b, idx));
    } else if (kind == K_R2C) {
      v = {in[D.off(L, b, idx)], T(0)};
    } else {
      const int last = D.rank - 1;
      if (idx[last] <= D.n[last] / 2) {
        v = ld(in, D.off(L, b, idx));
      } else {
        for (int d = 0; d < last; ++d) idx[d] = idx[d] ? D.n[d] - idx[d] : 0;
        idx[last] = D.n[last] - idx[last];
        v = ld(in, D.off(L, b, idx));
        v.y = -v.y;
      }
    }
    st(w, g, v);
  });
}

template <class T>
inline void scatter(sycl::queue &q, int kind, const T *w, T *out, dims D, layout L, i64 batch, i64 N) {
  const int last = D.rank - 1;
  i64 hn[3] = {D.n[0], D.n[1], D.n[2]};
  if (kind == K_R2C) hn[last] = D.n[last] / 2 + 1;
  i64 NH = 1;
  for (int d = 0; d < D.rank; ++d) NH *= hn[d];
  const i64 E = kind == K_R2C ? NH : N;
  cu2sycl::launch_range(q, sycl::range<1>((std::size_t)(batch * E)), [=](sycl::id<1> id) {
    const i64 g = (i64)id[0];
    const i64 b = g / E, lin = g - b * E;
    i64 idx[3] = {0, 0, 0};
    if (kind == K_R2C) {
      D.split(lin, hn, idx);
      i64 full = idx[0];
      for (int d = 1; d < D.rank; ++d) full = full * D.n[d] + idx[d];
      st(out, D.off(L, b, idx), ld(w, b * N + full));
    } else if (kind == K_C2C) {
      D.split(lin, D.n, idx);
      st(out, D.off(L, b, idx), ld(w, g));
    } else {
      D.split(lin, D.n, idx);
      out[D.off(L, b, idx)] = w[2 * g];
    }
  });
}

template <class T, int R>
inline void dft(c2<T> *v, int sign, const T *tw, i64 rstep) {
  if constexpr (R == 2) {
    c2<T> a = v[0], b = v[1];
    v[0] = {a.x + b.x, a.y + b.y};
    v[1] = {a.x - b.x, a.y - b.y};
  } else if constexpr (R == 4) {
    c2<T> s02 = {v[0].x + v[2].x, v[0].y + v[2].y}, d02 = {v[0].x - v[2].x, v[0].y - v[2].y};
    c2<T> s13 = {v[1].x + v[3].x, v[1].y + v[3].y}, d13 = {v[1].x - v[3].x, v[1].y - v[3].y};
    // j*sign*d13 : (x, y) * (0, sign) = (-sign*y, sign*x)
    const T sg = (T)sign;
    c2<T> r = {-sg * d13.y, sg * d13.x};
    v[0] = {s02.x + s13.x, s02.y + s13.y};
    v[2] = {s02.x - s13.x, s02.y - s13.y};
    v[1] = {d02.x + r.x, d02.y + r.y};
    v[3] = {d02.x - r.x, d02.y - r.y};
  } else {
    c2<T> o[R];
#pragma unroll
    for (int p = 0; p < R; ++p) {
      c2<T> acc = v[0];
#pragma unroll
      for (int k = 1; k < R; ++k) {
        c2<T> w = twid(tw, (i64)((p * k) % R) * rstep, sign);
        c2<T> m = cmul(v[k], w);
        acc.x += m.x;
        acc.y += m.y;
      }
      o[p] = acc;
    }
#pragma unroll
    for (int p = 0; p < R; ++p) v[p] = o[p];
  }
}

/// one Stockham pass of radix R over `count` transforms of length n whose
/// element k sits at ((t / s) * n * s + t % s) + k * s
template <class T, int R>
inline void stage(sycl::queue &q, const T *in, T *out, i64 n, i64 s, i64 count, i64 Ns, const T *tw, int sign) {
  const i64 nr = n / R, step = n / (Ns * R);
  cu2sycl::launch_range(q, sycl::range<1>((std::size_t)(count * nr)), [=](sycl::id<1> id) {
    const i64 g = (i64)id[0];
    const i64 t = g / nr, j = g - t * nr;
    const i64 base = (t / s) * n * s + (t % s);
    c2<T> v[R];
#pragma unroll
    for (int r = 0; r < R; ++r) v[r] = ld(in, base + (j + r * nr) * s);
    const i64 k = j % Ns;
    if (Ns > 1) {
#pragma unroll
      for (int r = 1; r < R; ++r) v[r] = cmul(v[r], twid(tw, r * k * step, sign));
    }
    dft<T, R>(v, sign, tw, nr);
    const i64 d = (j / Ns) * Ns * R + k;
#pragma unroll
    for (int r = 0; r < R; ++r) st(out, base + (d + r * Ns) * s, v[r]);
  });
}

/// mixed-radix Stockham FFT; ping-pongs between a and b, returns the buffer
/// holding the result
template <class T>
inline T *stockham(sycl::queue &q, T *a, T *b, i64 n, i64 s, i64 count, const std::vector<int> &rad, const T *tw,
                   int sign) {
  i64 Ns = 1;
  for (int R : rad) {
    switch (R) {
      case 2: stage<T, 2>(q, a, b, n, s, count, Ns, tw, sign); break;
      case 3: stage<T, 3>(q, a, b, n, s, count, Ns, tw, sign); break;
      case 4: stage<T, 4>(q, a, b, n, s, count, Ns, tw, sign); break;
      case 5: stage<T, 5>(q, a, b, n, s, count, Ns, tw, sign); break;
      case 7: stage<T, 7>(q, a, b, n, s, count, Ns, tw, sign); break;
      case 11: stage<T, 11>(q, a, b, n, s, count, Ns, tw, sign); break;
      default: stage<T, 13>(q, a, b, n, s, count, Ns, tw, sign); break;
    }
    Ns *= R;
    std::swap(a, b);
  }
  return a;
}

template <class T>
inline T *axis_fft(sycl::queue &q, const axis &ax, T *cur, T *oth, i64 s, i64 count, int sign, plan *p) {
  const i64 n = ax.n;
  if (!ax.blue) return stockham<T>(q, cur, oth, n, s, count, ax.rad, (const T *)ax.tw, sign);
  const i64 M = ax.M;
  T *B0 = (T *)p->bb[0], *B1 = (T *)p->bb[1];
  const T *ch = (const T *)ax.chirp;
  const T *D = (const T *)(sign < 0 ? ax.Df : ax.Di);
  cu2sycl::launch_range(q, sycl::range<1>((std::size_t)(count * M)), [=](sycl::id<1> id) {
    const i64 g = (i64)id[0];
    const i64 t = g / M, j = g - t * M;
    c2<T> v = {T(0), T(0)};
    if (j < n) {
      const i64 base = (t / s) * n * s + (t % s);
      c2<T> c = ld(ch, j);
      if (sign > 0) c.y = -c.y;
      v = cmul(ld(cur, base + j * s), c);
    }
    st(B0, g, v);
  });
  T *r = stockham<T>(q, B0, B1, M, 1, count, ax.radM, (const T *)ax.twM, -1);
  cu2sycl::launch_range(q, sycl::range<1>((std::size_t)(count * M)), [=](sycl::id<1> id) {
    const i64 g = (i64)id[0];
    st(r, g, cmul(ld(r, g), ld(D, g % M)));
  });
  T *r2 = stockham<T>(q, r, r == B0 ? B1 : B0, M, 1, count, ax.radM, (const T *)ax.twM, +1);
  cu2sycl::launch_range(q, sycl::range<1>((std::size_t)(count * n)), [=](sycl::id<1> id) {
    const i64 g = (i64)id[0];
    const i64 t = g / n, k = g - t * n;
    const i64 base = (t / s) * n * s + (t % s);
    c2<T> c = ld(ch, k);
    if (sign > 0) c.y = -c.y;
    st(cur, base + k * s, cmul(ld(r2, t * M + k), c));
  });
  return cur;
}

template <class T>
inline cufftResult exec(cufftHandle h, const void *idata, void *odata, int sign, cufftType t1, cufftType t2) {
  plan *p = get(h);
  if (!p || !p->made) return CUFFT_INVALID_PLAN;
  if (p->type != t1 && p->type != t2) return CUFFT_INVALID_VALUE;
  if (!idata || !odata) return CUFFT_INVALID_VALUE;
  if (sign != CUFFT_FORWARD && sign != CUFFT_INVERSE) return CUFFT_INVALID_VALUE;
  CU2SYCL_TRY {
    sycl::queue &q = cu2sycl::stream(p->stream);
    const bool inplace = idata == (const void *)odata;
    const layout li = p->in_basic ? basic(p, true, inplace) : p->in;
    const layout lo = p->out_basic ? basic(p, false, inplace) : p->out;
    dims D{p->rank, {p->n[0], p->n[1], p->n[2]}};
    T *cur = (T *)p->buf[0], *oth = (T *)p->buf[1];
    gather<T>(q, p->kind, (const T *)idata, cur, D, li, p->batch, p->N);
    i64 s = 1;
    for (int d = p->rank - 1; d >= 0; --d) {
      const i64 count = p->batch * p->N / p->n[d];
      T *r = axis_fft<T>(q, p->ax[d], cur, oth, s, count, sign, p);
      if (r != cur) std::swap(cur, oth);
      s *= p->n[d];
    }
    scatter<T>(q, p->kind, cur, (T *)odata, D, lo, p->batch, p->N);
  } CU2SYCL_CATCH(sycl::exception const & cu2sycl_unused_e_) {
    return CUFFT_EXEC_FAILED;
  }
  return CUFFT_SUCCESS;
}

}  // namespace fft
}  // namespace cu2sycl

// ---------------------------------------------------------------------------
// C API
// ---------------------------------------------------------------------------
inline cufftResult cufftCreate(cufftHandle *handle) {
  if (!handle) return CUFFT_INVALID_VALUE;
  using namespace cu2sycl::fft;
  std::lock_guard<std::mutex> g(reg_mu());
  auto &r = registry();
  for (std::size_t i = 0; i < r.size(); ++i)
    if (!r[i]) {
      r[i] = new plan();
      *handle = (cufftHandle)(i + 1);
      return CUFFT_SUCCESS;
    }
  r.push_back(new plan());
  *handle = (cufftHandle)r.size();
  return CUFFT_SUCCESS;
}

inline cufftResult cufftDestroy(cufftHandle plan) {
  using namespace cu2sycl::fft;
  cu2sycl::fft::plan *p = get(plan);
  if (!p) return CUFFT_INVALID_PLAN;
  release(p);
  {
    std::lock_guard<std::mutex> g(reg_mu());
    registry()[plan - 1] = nullptr;
  }
  delete p;
  return CUFFT_SUCCESS;
}

inline cufftResult cufftMakePlanMany(cufftHandle plan, int rank, int *n, int *inembed, int istride, int idist,
                                     int *onembed, int ostride, int odist, cufftType type, int batch,
                                     size_t *workSize) {
  return cu2sycl::fft::make<int>(cu2sycl::fft::get(plan), rank, n, inembed, istride, idist, onembed, ostride, odist,
                                 type, batch, workSize);
}
inline cufftResult cufftMakePlanMany64(cufftHandle plan, int rank, long long int *n, long long int *inembed,
                                       long long int istride, long long int idist, long long int *onembed,
                                       long long int ostride, long long int odist, cufftType type,
                                       long long int batch, size_t *workSize) {
  return cu2sycl::fft::make<long long>(cu2sycl::fft::get(plan), rank, n, inembed, istride, idist, onembed, ostride,
                                       odist, type, batch, workSize);
}
inline cufftResult cufftMakePlan1d(cufftHandle plan, int nx, cufftType type, int batch, size_t *workSize) {
  int n[1] = {nx};
  return cufftMakePlanMany(plan, 1, n, nullptr, 1, 0, nullptr, 1, 0, type, batch, workSize);
}
inline cufftResult cufftMakePlan2d(cufftHandle plan, int nx, int ny, cufftType type, size_t *workSize) {
  int n[2] = {nx, ny};
  return cufftMakePlanMany(plan, 2, n, nullptr, 1, 0, nullptr, 1, 0, type, 1, workSize);
}
inline cufftResult cufftMakePlan3d(cufftHandle plan, int nx, int ny, int nz, cufftType type, size_t *workSize) {
  int n[3] = {nx, ny, nz};
  return cufftMakePlanMany(plan, 3, n, nullptr, 1, 0, nullptr, 1, 0, type, 1, workSize);
}

namespace cu2sycl {
namespace fft {
template <class F>
inline cufftResult plan_with(cufftHandle *plan, F &&make_fn) {
  if (!plan) return CUFFT_INVALID_VALUE;
  cufftResult r = cufftCreate(plan);
  if (r != CUFFT_SUCCESS) return r;
  r = make_fn(*plan);
  if (r != CUFFT_SUCCESS) cufftDestroy(*plan);
  return r;
}
}  // namespace fft
}  // namespace cu2sycl

inline cufftResult cufftPlan1d(cufftHandle *plan, int nx, cufftType type, int batch) {
  return cu2sycl::fft::plan_with(plan, [&](cufftHandle h) { return cufftMakePlan1d(h, nx, type, batch, nullptr); });
}
inline cufftResult cufftPlan2d(cufftHandle *plan, int nx, int ny, cufftType type) {
  return cu2sycl::fft::plan_with(plan, [&](cufftHandle h) { return cufftMakePlan2d(h, nx, ny, type, nullptr); });
}
inline cufftResult cufftPlan3d(cufftHandle *plan, int nx, int ny, int nz, cufftType type) {
  return cu2sycl::fft::plan_with(plan, [&](cufftHandle h) { return cufftMakePlan3d(h, nx, ny, nz, type, nullptr); });
}
inline cufftResult cufftPlanMany(cufftHandle *plan, int rank, int *n, int *inembed, int istride, int idist,
                                 int *onembed, int ostride, int odist, cufftType type, int batch) {
  return cu2sycl::fft::plan_with(plan, [&](cufftHandle h) {
    return cufftMakePlanMany(h, rank, n, inembed, istride, idist, onembed, ostride, odist, type, batch, nullptr);
  });
}

// size queries: the plan's work buffers (allocated by the plan itself)
inline cufftResult cufftEstimateMany(int rank, int *n, int *inembed, int istride, int idist, int *onembed,
                                     int ostride, int odist, cufftType type, int batch, size_t *workSize) {
  (void)inembed; (void)istride; (void)idist; (void)onembed; (void)ostride; (void)odist;
  if (!workSize || !n || rank < 1 || rank > 3) return CUFFT_INVALID_VALUE;
  long long nn[3];
  for (int d = 0; d < rank; ++d) nn[d] = n[d];
  *workSize = cu2sycl::fft::estimate(rank, nn, type, batch);
  return CUFFT_SUCCESS;
}
inline cufftResult cufftEstimate1d(int nx, cufftType type, int batch, size_t *workSize) {
  int n[1] = {nx};
  return cufftEstimateMany(1, n, nullptr, 1, 0, nullptr, 1, 0, type, batch, workSize);
}
inline cufftResult cufftEstimate2d(int nx, int ny, cufftType type, size_t *workSize) {
  int n[2] = {nx, ny};
  return cufftEstimateMany(2, n, nullptr, 1, 0, nullptr, 1, 0, type, 1, workSize);
}
inline cufftResult cufftEstimate3d(int nx, int ny, int nz, cufftType type, size_t *workSize) {
  int n[3] = {nx, ny, nz};
  return cufftEstimateMany(3, n, nullptr, 1, 0, nullptr, 1, 0, type, 1, workSize);
}
inline cufftResult cufftGetSizeMany(cufftHandle plan, int rank, int *n, int *inembed, int istride, int idist,
                                    int *onembed, int ostride, int odist, cufftType type, int batch,
                                    size_t *workArea) {
  if (!cu2sycl::fft::get(plan)) return CUFFT_INVALID_PLAN;
  return cufftEstimateMany(rank, n, inembed, istride, idist, onembed, ostride, odist, type, batch, workArea);
}
inline cufftResult cufftGetSizeMany64(cufftHandle plan, int rank, long long int *n, long long int *inembed,
                                      long long int istride, long long int idist, long long int *onembed,
                                      long long int ostride, long long int odist, cufftType type,
                                      long long int batch, size_t *workSize) {
  (void)inembed; (void)istride; (void)idist; (void)onembed; (void)ostride; (void)odist;
  if (!cu2sycl::fft::get(plan)) return CUFFT_INVALID_PLAN;
  if (!workSize || !n || rank < 1 || rank > 3) return CUFFT_INVALID_VALUE;
  *workSize = cu2sycl::fft::estimate(rank, n, type, batch);
  return CUFFT_SUCCESS;
}
inline cufftResult cufftGetSize1d(cufftHandle plan, int nx, cufftType type, int batch, size_t *workSize) {
  int n[1] = {nx};
  return cufftGetSizeMany(plan, 1, n, nullptr, 1, 0, nullptr, 1, 0, type, batch, workSize);
}
inline cufftResult cufftGetSize2d(cufftHandle plan, int nx, int ny, cufftType type, size_t *workSize) {
  int n[2] = {nx, ny};
  return cufftGetSizeMany(plan, 2, n, nullptr, 1, 0, nullptr, 1, 0, type, 1, workSize);
}
inline cufftResult cufftGetSize3d(cufftHandle plan, int nx, int ny, int nz, cufftType type, size_t *workSize) {
  int n[3] = {nx, ny, nz};
  return cufftGetSizeMany(plan, 3, n, nullptr, 1, 0, nullptr, 1, 0, type, 1, workSize);
}
inline cufftResult cufftGetSize(cufftHandle plan, size_t *workSize) {
  cu2sycl::fft::plan *p = cu2sycl::fft::get(plan);
  if (!p) return CUFFT_INVALID_PLAN;
  if (workSize) *workSize = p->work;
  return CUFFT_SUCCESS;
}

// the plan owns its buffers: user work areas are accepted and unused
inline cufftResult cufftSetAutoAllocation(cufftHandle plan, int autoAllocate) {
  (void)autoAllocate;
  return cu2sycl::fft::get(plan) ? CUFFT_SUCCESS : CUFFT_INVALID_PLAN;
}
inline cufftResult cufftSetWorkArea(cufftHandle plan, void *workArea) {
  (void)workArea;
  return cu2sycl::fft::get(plan) ? CUFFT_SUCCESS : CUFFT_INVALID_PLAN;
}
inline cufftResult cufftSetCompatibilityMode(cufftHandle plan, cufftCompatibility mode) {
  (void)mode;
  return cu2sycl::fft::get(plan) ? CUFFT_SUCCESS : CUFFT_INVALID_PLAN;
}
inline cufftResult cufftSetStream(cufftHandle plan, cu2sycl::stream_t stream) {
  cu2sycl::fft::plan *p = cu2sycl::fft::get(plan);
  if (!p) return CUFFT_INVALID_PLAN;
  p->stream = stream;
  return CUFFT_SUCCESS;
}
inline cufftResult cufftGetVersion(int *version) {
  if (!version) return CUFFT_INVALID_VALUE;
  *version = CUFFT_VERSION;
  return CUFFT_SUCCESS;
}

inline cufftResult cufftExecC2C(cufftHandle plan, cufftComplex *idata, cufftComplex *odata, int direction) {
  return cu2sycl::fft::exec<float>(plan, idata, odata, direction, CUFFT_C2C, CUFFT_C2C);
}
inline cufftResult cufftExecR2C(cufftHandle plan, cufftReal *idata, cufftComplex *odata) {
  return cu2sycl::fft::exec<float>(plan, idata, odata, CUFFT_FORWARD, CUFFT_R2C, CUFFT_R2C);
}
inline cufftResult cufftExecC2R(cufftHandle plan, cufftComplex *idata, cufftReal *odata) {
  return cu2sycl::fft::exec<float>(plan, idata, odata, CUFFT_INVERSE, CUFFT_C2R, CUFFT_C2R);
}
inline cufftResult cufftExecZ2Z(cufftHandle plan, cufftDoubleComplex *idata, cufftDoubleComplex *odata,
                                int direction) {
  return cu2sycl::fft::exec<double>(plan, idata, odata, direction, CUFFT_Z2Z, CUFFT_Z2Z);
}
inline cufftResult cufftExecD2Z(cufftHandle plan, cufftDoubleReal *idata, cufftDoubleComplex *odata) {
  return cu2sycl::fft::exec<double>(plan, idata, odata, CUFFT_FORWARD, CUFFT_D2Z, CUFFT_D2Z);
}
inline cufftResult cufftExecZ2D(cufftHandle plan, cufftDoubleComplex *idata, cufftDoubleReal *odata) {
  return cu2sycl::fft::exec<double>(plan, idata, odata, CUFFT_INVERSE, CUFFT_Z2D, CUFFT_Z2D);
}
