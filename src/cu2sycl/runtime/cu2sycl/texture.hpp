// cu2sycl/texture.hpp — CUDA arrays and texture objects, in software.
//
// A texture object is a small trivially copyable description of its memory
// (a cudaArray, linear memory or pitched 2-D memory), passed to kernels by
// value like CUDA's 64-bit handle.  tex1Dfetch / tex1D / tex2D read it with
// CUDA's addressing (wrap, clamp, mirror, border; normalized coordinates),
// point or linear filtering, and cudaReadModeNormalizedFloat for 8- and 16-bit
// integer channels.  The reads are ordinary global loads (no texture cache).
// CUDA spells all of this in the global namespace, and so does this header.
#pragma once

#include <cstddef>
#include <cstring>
#include <type_traits>

#include <sycl/sycl.hpp>

enum cudaChannelFormatKind : int {
  cudaChannelFormatKindSigned = 0,
  cudaChannelFormatKindUnsigned = 1,
  cudaChannelFormatKindFloat = 2,
  cudaChannelFormatKindNone = 3,
};
struct cudaChannelFormatDesc {
  int x, y, z, w;
  cudaChannelFormatKind f;
};
inline cudaChannelFormatDesc cudaCreateChannelDesc(int x, int y, int z, int w, cudaChannelFormatKind f) {
  return cudaChannelFormatDesc{x, y, z, w, f};
}
namespace cu2sycl::tex_detail {
template <class T> struct channels { using c = T; static constexpr int n = 1; };
template <class T> struct has_xyzw {
  template <class U> static auto test(int) -> decltype(std::declval<U>().w, std::true_type{});
  template <class U> static std::false_type test(...);
  static constexpr bool value = decltype(test<T>(0))::value;
};
template <class T> struct has_xyz {
  template <class U> static auto test(int) -> decltype(std::declval<U>().z, std::true_type{});
  template <class U> static std::false_type test(...);
  static constexpr bool value = decltype(test<T>(0))::value;
};
template <class T> struct has_xy {
  template <class U> static auto test(int) -> decltype(std::declval<U>().y, std::true_type{});
  template <class U> static std::false_type test(...);
  static constexpr bool value = decltype(test<T>(0))::value;
};
template <class T> struct has_x {
  template <class U> static auto test(int) -> decltype(std::declval<U>().x, std::true_type{});
  template <class U> static std::false_type test(...);
  static constexpr bool value = decltype(test<T>(0))::value;
};
/// component type and count of a scalar or CUDA vector type
template <class T, class = void> struct comp { using c = T; static constexpr int n = 1; };
template <class T> struct comp<T, std::enable_if_t<std::is_class_v<T> && has_x<T>::value>> {
  using c = std::decay_t<decltype(std::declval<T>().x)>;
  static constexpr int n = has_xyzw<T>::value ? 4 : has_xyz<T>::value ? 3 : has_xy<T>::value ? 2 : 1;
};
}  // namespace cu2sycl::tex_detail
template <class T>
inline cudaChannelFormatDesc cudaCreateChannelDesc() {
  using C = typename cu2sycl::tex_detail::comp<T>::c;
  constexpr int n = cu2sycl::tex_detail::comp<T>::n, b = 8 * (int)sizeof(C);
  const cudaChannelFormatKind k = std::is_floating_point_v<C> ? cudaChannelFormatKindFloat
                                  : std::is_signed_v<C>       ? cudaChannelFormatKindSigned
                                                              : cudaChannelFormatKindUnsigned;
  return cudaChannelFormatDesc{b, n > 1 ? b : 0, n > 2 ? b : 0, n > 3 ? b : 0, k};
}

/// cudaArray: device memory of width x height x depth elements, rows
/// `pitch` bytes apart.
struct cudaArray {
  void *data = nullptr;
  std::size_t width = 0, height = 0, depth = 0, pitch = 0, elem = 0;
  cudaChannelFormatDesc desc{};
};
using cudaArray_t = cudaArray *;
using cudaArray_const_t = const cudaArray *;
struct cudaMipmappedArray;
using cudaMipmappedArray_t = cudaMipmappedArray *;

namespace cu2sycl::tex_detail {
inline std::size_t elem_bytes(const cudaChannelFormatDesc &d) { return (std::size_t)(d.x + d.y + d.z + d.w) / 8; }
inline int make_array(cudaArray_t *a, const cudaChannelFormatDesc *d, std::size_t w, std::size_t h, std::size_t dep) {
  if (!a || !d) return 1;
  auto *x = new cudaArray;
  x->desc = *d;
  x->elem = elem_bytes(*d);
  x->width = w;
  x->height = h ? h : 1;
  x->depth = dep ? dep : 1;
  x->pitch = w * x->elem;
  x->data = sycl::malloc_device(x->pitch * x->height * x->depth, cu2sycl::default_queue());
  if (!x->data) {
    delete x;
    return 2;   // cudaErrorMemoryAllocation
  }
  *a = x;
  return 0;
}
}  // namespace cu2sycl::tex_detail

inline int cudaMallocArray(cudaArray_t *a, const cudaChannelFormatDesc *d, std::size_t w, std::size_t h = 0,
                           unsigned int /*flags*/ = 0) {
  return cu2sycl::tex_detail::make_array(a, d, w, h, 1);
}
inline int cudaMalloc3DArray(cudaArray_t *a, const cudaChannelFormatDesc *d, cudaExtent e, unsigned int = 0) {
  return cu2sycl::tex_detail::make_array(a, d, e.width, e.height, e.depth);
}
inline int cudaFreeArray(cudaArray_t a) {
  if (!a) return 0;
  auto &q = cu2sycl::default_queue();
  q.wait();
  sycl::free(a->data, q);
  delete a;
  return 0;
}
/// cudaMemcpyToArray (deprecated in CUDA): count bytes into the array's rows
/// from (wOffset bytes, hOffset rows)
inline int cudaMemcpyToArray(cudaArray_t dst, std::size_t wOffset, std::size_t hOffset, const void *src,
                             std::size_t count, int /*kind*/) {
  auto &q = cu2sycl::default_queue();
  q.memcpy(static_cast<char *>(dst->data) + hOffset * dst->pitch + wOffset, src, count).wait();
  return 0;
}
inline int cudaMemcpyFromArray(void *dst, cudaArray_const_t src, std::size_t wOffset, std::size_t hOffset,
                               std::size_t count, int /*kind*/) {
  auto &q = cu2sycl::default_queue();
  q.memcpy(dst, static_cast<const char *>(src->data) + hOffset * src->pitch + wOffset, count).wait();
  return 0;
}
inline int cudaMemcpy2DToArray(cudaArray_t dst, std::size_t wOffset, std::size_t hOffset, const void *src,
                               std::size_t spitch, std::size_t width, std::size_t height, int /*kind*/) {
  auto &q = cu2sycl::default_queue();
  cu2sycl::memcpy_2d(q, static_cast<char *>(dst->data) + hOffset * dst->pitch + wOffset, dst->pitch, src, spitch,
                     width, height).wait();
  return 0;
}
inline int cudaMemcpy2DFromArray(void *dst, std::size_t dpitch, cudaArray_const_t src, std::size_t wOffset,
                                 std::size_t hOffset, std::size_t width, std::size_t height, int /*kind*/) {
  auto &q = cu2sycl::default_queue();
  cu2sycl::memcpy_2d(q, dst, dpitch, static_cast<const char *>(src->data) + hOffset * src->pitch + wOffset,
                     src->pitch, width, height).wait();
  return 0;
}

enum cudaResourceType {
  cudaResourceTypeArray = 0,
  cudaResourceTypeMipmappedArray = 1,
  cudaResourceTypeLinear = 2,
  cudaResourceTypePitch2D = 3,
};
struct cudaResourceDesc {
  cudaResourceType resType;
  union {
    struct { cudaArray_t array; } array;
    struct { cudaMipmappedArray_t mipmap; } mipmap;
    struct { void *devPtr; cudaChannelFormatDesc desc; std::size_t sizeInBytes; } linear;
    struct { void *devPtr; cudaChannelFormatDesc desc; std::size_t width, height, pitchInBytes; } pitch2D;
  } res;
};
enum cudaTextureAddressMode {
  cudaAddressModeWrap = 0,
  cudaAddressModeClamp = 1,
  cudaAddressModeMirror = 2,
  cudaAddressModeBorder = 3,
};
enum cudaTextureFilterMode { cudaFilterModePoint = 0, cudaFilterModeLinear = 1 };
enum cudaTextureReadMode { cudaReadModeElementType = 0, cudaReadModeNormalizedFloat = 1 };
struct cudaTextureDesc {
  cudaTextureAddressMode addressMode[3];
  cudaTextureFilterMode filterMode;
  cudaTextureReadMode readMode;
  int sRGB;
  float borderColor[4];
  int normalizedCoords;
  unsigned int maxAnisotropy;
  cudaTextureFilterMode mipmapFilterMode;
  float mipmapLevelBias, minMipmapLevelClamp, maxMipmapLevelClamp;
  int disableTrilinearOptimization;
  int seamlessCubemap;
};
struct cudaResourceViewDesc;

/// cudaTextureObject_t: the texture's memory and sampling state, by value.
struct cudaTextureObject_t {
  const char *data = nullptr;
  long long width = 0, height = 1, depth = 1;  // elements
  long long pitch = 0;                          // bytes between rows
  int elem = 0;                                 // bytes per element
  int nch = 0, chbits = 0, kind = 0;            // channels, bits per channel, cudaChannelFormatKind
  int addr[3] = {0, 0, 0};
  int filter = 0, read_normalized = 0, normalized_coords = 0;
  float border[4] = {0, 0, 0, 0};
  cudaTextureObject_t() = default;
  cudaTextureObject_t(unsigned long long v) { (void)v; }   // 'cudaTextureObject_t t = 0;'
  explicit operator bool() const { return data != nullptr; }
};

inline int cudaCreateTextureObject(cudaTextureObject_t *t, const cudaResourceDesc *r, const cudaTextureDesc *d,
                                   const cudaResourceViewDesc * /*view*/) {
  if (!t || !r || !d) return 1;
  cudaTextureObject_t o;
  cudaChannelFormatDesc cd{};
  switch (r->resType) {
    case cudaResourceTypeArray: {
      const cudaArray *a = r->res.array.array;
      if (!a) return 1;
      o.data = static_cast<const char *>(a->data);
      o.width = (long long)a->width;
      o.height = (long long)a->height;
      o.depth = (long long)a->depth;
      o.pitch = (long long)a->pitch;
      cd = a->desc;
      break;
    }
    case cudaResourceTypeLinear:
      cd = r->res.linear.desc;
      o.data = static_cast<const char *>(r->res.linear.devPtr);
      o.width = (long long)(r->res.linear.sizeInBytes / (cu2sycl::tex_detail::elem_bytes(cd) ? cu2sycl::tex_detail::elem_bytes(cd) : 1));
      o.pitch = (long long)r->res.linear.sizeInBytes;
      break;
    case cudaResourceTypePitch2D:
      cd = r->res.pitch2D.desc;
      o.data = static_cast<const char *>(r->res.pitch2D.devPtr);
      o.width = (long long)r->res.pitch2D.width;
      o.height = (long long)r->res.pitch2D.height;
      o.pitch = (long long)r->res.pitch2D.pitchInBytes;
      break;
    default:
      return 1;   // mipmapped arrays are not supported
  }
  o.elem = (int)cu2sycl::tex_detail::elem_bytes(cd);
  o.nch = (cd.x > 0) + (cd.y > 0) + (cd.z > 0) + (cd.w > 0);
  o.chbits = cd.x;
  o.kind = cd.f;
  for (int i = 0; i < 3; ++i) o.addr[i] = d->addressMode[i];
  o.filter = d->filterMode;
  o.read_normalized = d->readMode == cudaReadModeNormalizedFloat;
  o.normalized_coords = d->normalizedCoords;
  for (int i = 0; i < 4; ++i) o.border[i] = d->borderColor[i];
  *t = o;
  return 0;
}
inline int cudaDestroyTextureObject(cudaTextureObject_t) { return 0; }

namespace cu2sycl::tex_detail {
/// texel index i of an axis of n texels under CUDA addressing mode m;
/// -1: outside (border)
inline long long address(long long i, long long n, int m) {
  if (i >= 0 && i < n) return i;
  switch (m) {
    case cudaAddressModeWrap: { long long r = i % n; return r < 0 ? r + n : r; }
    case cudaAddressModeMirror: {
      long long p = i % (2 * n);
      if (p < 0) p += 2 * n;
      return p < n ? p : 2 * n - 1 - p;
    }
    case cudaAddressModeBorder: return -1;
    default: return i < 0 ? 0 : n - 1;   // clamp
  }
}
/// channel c of a texel as float (normalized-float read mode, or float data)
inline float channel(const cudaTextureObject_t &t, const char *p, int c) {
  const int b = t.chbits;
  if (t.kind == cudaChannelFormatKindFloat) {
    if (b == 16) return (float)reinterpret_cast<const sycl::half *>(p)[c];
    return reinterpret_cast<const float *>(p)[c];
  }
  const bool norm = t.read_normalized;
  if (t.kind == cudaChannelFormatKindUnsigned) {
    const float v = b == 8 ? (float)reinterpret_cast<const unsigned char *>(p)[c]
                  : b == 16 ? (float)reinterpret_cast<const unsigned short *>(p)[c]
                            : (float)reinterpret_cast<const unsigned int *>(p)[c];
    return norm ? v / (b == 8 ? 255.f : 65535.f) : v;
  }
  const float v = b == 8 ? (float)reinterpret_cast<const signed char *>(p)[c]
                : b == 16 ? (float)reinterpret_cast<const short *>(p)[c]
                          : (float)reinterpret_cast<const int *>(p)[c];
  return norm ? sycl::fmax(v / (b == 8 ? 127.f : 32767.f), -1.f) : v;
}
/// a texel as float channels; outside (border): the border colour
inline void texel_f(const cudaTextureObject_t &t, long long i, long long j, long long k, float out[4]) {
  if (i < 0 || j < 0 || k < 0) {
    for (int c = 0; c < 4; ++c) out[c] = t.border[c];
    return;
  }
  const char *p = t.data + (k * t.height + j) * t.pitch + i * t.elem;
  for (int c = 0; c < 4; ++c) out[c] = c < t.nch ? channel(t, p, c) : 0.f;
}
template <class T>
inline T from_floats(const float v[4]) {
  using C = typename comp<T>::c;
  constexpr int n = comp<T>::n;
  T r{};
  C *rc = reinterpret_cast<C *>(&r);
  for (int c = 0; c < n; ++c) rc[c] = (C)v[c];
  return r;
}
template <class T>
inline T texel_raw(const cudaTextureObject_t &t, long long i, long long j, long long k) {
  if (i < 0 || j < 0 || k < 0) {
    float b[4] = {t.border[0], t.border[1], t.border[2], t.border[3]};
    return from_floats<T>(b);
  }
  T v;
  std::memcpy(&v, t.data + (k * t.height + j) * t.pitch + i * t.elem, sizeof(T));
  return v;
}
/// unnormalized coordinate on an axis of n texels
inline float coord(const cudaTextureObject_t &t, float x, long long n) { return t.normalized_coords ? x * (float)n : x; }
/// whether the result is assembled from float channels (filtering or
/// normalized-float reads) rather than copied from the texel
template <class T>
inline bool as_floats(const cudaTextureObject_t &t) {
  return t.filter == cudaFilterModeLinear || t.read_normalized || sizeof(T) != (std::size_t)t.elem;
}
template <class T>
inline T fetch(const cudaTextureObject_t &t, float x, float y, float z, int dims) {
  const float u = coord(t, x, t.width), v = dims > 1 ? coord(t, y, t.height) : 0.f,
              w = dims > 2 ? coord(t, z, t.depth) : 0.f;
  if (t.filter != cudaFilterModeLinear) {
    const long long i = address((long long)sycl::floor(u), t.width, t.addr[0]);
    const long long j = dims > 1 ? address((long long)sycl::floor(v), t.height, t.addr[1]) : 0;
    const long long k = dims > 2 ? address((long long)sycl::floor(w), t.depth, t.addr[2]) : 0;
    if (!as_floats<T>(t)) return texel_raw<T>(t, i, j, k);
    float f[4];
    texel_f(t, i, j, k, f);
    return from_floats<T>(f);
  }
  // linear: weights of the texels around (u - 0.5, v - 0.5, w - 0.5)
  const float ub = u - 0.5f, vb = v - 0.5f, wb = w - 0.5f;
  const long long i0 = (long long)sycl::floor(ub), j0 = (long long)sycl::floor(vb), k0 = (long long)sycl::floor(wb);
  // the hardware keeps the weights in 9-bit fixed point (8 fraction bits);
  // so does this, so that filtered results match CUDA's
  auto q8 = [](float f) { return sycl::round(f * 256.f) * (1.f / 256.f); };
  const float a = q8(ub - (float)i0), b = q8(vb - (float)j0), c = q8(wb - (float)k0);
  float acc[4] = {0, 0, 0, 0};
  for (int dk = 0; dk < (dims > 2 ? 2 : 1); ++dk)
    for (int dj = 0; dj < (dims > 1 ? 2 : 1); ++dj)
      for (int di = 0; di < 2; ++di) {
        const float wt = (di ? a : 1.f - a) * (dims > 1 ? (dj ? b : 1.f - b) : 1.f) * (dims > 2 ? (dk ? c : 1.f - c) : 1.f);
        float f[4];
        texel_f(t, address(i0 + di, t.width, t.addr[0]), dims > 1 ? address(j0 + dj, t.height, t.addr[1]) : 0,
                dims > 2 ? address(k0 + dk, t.depth, t.addr[2]) : 0, f);
        for (int ch = 0; ch < 4; ++ch) acc[ch] += wt * f[ch];
      }
  return from_floats<T>(acc);
}
}  // namespace cu2sycl::tex_detail

template <class T>
inline T tex1Dfetch(cudaTextureObject_t t, int i) {
  // linear memory: integer indices, no filtering; out of range reads clamp
  const long long k = cu2sycl::tex_detail::address(i, t.width, cudaAddressModeClamp);
  if (!t.read_normalized && sizeof(T) == (std::size_t)t.elem) return cu2sycl::tex_detail::texel_raw<T>(t, k, 0, 0);
  float f[4];
  cu2sycl::tex_detail::texel_f(t, k, 0, 0, f);
  return cu2sycl::tex_detail::from_floats<T>(f);
}
template <class T>
inline T tex1D(cudaTextureObject_t t, float x) { return cu2sycl::tex_detail::fetch<T>(t, x, 0.f, 0.f, 1); }
template <class T>
inline T tex2D(cudaTextureObject_t t, float x, float y) { return cu2sycl::tex_detail::fetch<T>(t, x, y, 0.f, 2); }
template <class T>
inline T tex3D(cudaTextureObject_t t, float x, float y, float z) {
  return cu2sycl::tex_detail::fetch<T>(t, x, y, z, 3);
}
// the out-parameter forms: tex2D(&v, t, x, y)
template <class T>
inline void tex1Dfetch(T *r, cudaTextureObject_t t, int i) { *r = tex1Dfetch<T>(t, i); }
template <class T>
inline void tex2D(T *r, cudaTextureObject_t t, float x, float y) { *r = tex2D<T>(t, x, y); }
