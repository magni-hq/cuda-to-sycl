// cu2sycl/wmma.hpp — nvcuda::wmma (<mma.h>) for translated code.
//
// Warp-level matrix fragments emulated on the 32-wide sub-group: a fragment of
// R x C logical elements (A: M x K, B: K x N, accumulator: M x N) is held as
// num_elements = R*C/32 values per lane; lane l owns the row-major logical
// elements slot*32 + l (slot = 0 .. num_elements-1).  Like CUDA, the mapping is
// opaque: code may only apply the same element-wise operation to fragments of
// the same type (the 'for (i < num_elements) c.x[i] = alpha * a.x[i] + ...'
// idiom), which works because every fragment of a shape uses this one mapping.
//
// load/store read and write memory with the given leading dimension and
// layout, mma_sync computes D = A B + C in float (or the accumulator type) with
// sub-group shuffles: for m16n16k16, 16 shuffles fetch B's column and 128 fetch
// A's rows per lane.  This is exact (products of half / bfloat16 values are
// exact in float; the sums are done in k order) but does not use the tensor
// cores; the results can differ from CUDA's tensor-core sums in the last bits.
// The sub-group comes from the SYCL free-function query, so fragment functions
// need no extra parameters; the kernel's sub-groups must be 32 wide (as on
// the CUDA backend).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <type_traits>

#include "cu2sycl/fp16.hpp"

namespace nvcuda {
namespace wmma {
struct matrix_a {};
struct matrix_b {};
struct accumulator {};
struct row_major {};
struct col_major {};
enum layout_t { mem_row_major, mem_col_major };
namespace precision {
struct tf32 {};
struct b1 {};
struct s4 {};
struct u4 {};
}  // namespace precision

namespace detail {
inline sycl::sub_group sg() { return sycl::ext::oneapi::this_work_item::get_sub_group(); }
inline int lane() { return static_cast<int>(sg().get_local_linear_id()); }

template <class Use, int M, int N, int K> struct dims;
template <int M, int N, int K> struct dims<matrix_a, M, N, K> { static constexpr int R = M, C = K; };
template <int M, int N, int K> struct dims<matrix_b, M, N, K> { static constexpr int R = K, C = N; };
template <int M, int N, int K> struct dims<accumulator, M, N, K> { static constexpr int R = M, C = N; };

// storage type of an element (tf32 inputs are held as float)
template <class T> struct storage { using type = T; };
template <> struct storage<precision::tf32> { using type = float; };

template <class T> inline float to_f(const T &v) { return static_cast<float>(v); }
}  // namespace detail

template <class Use, int M, int N, int K, class T, class Layout = void>
struct fragment {
  static constexpr int R = detail::dims<Use, M, N, K>::R;
  static constexpr int C = detail::dims<Use, M, N, K>::C;
  static constexpr int num_elements = R * C / 32;
  using element_type = typename detail::storage<T>::type;
  using storage_element_type = element_type;
  element_type x[num_elements];
};

template <class Use, int M, int N, int K, class T, class L, class V>
inline void fill_fragment(fragment<Use, M, N, K, T, L> &f, const V &v) {
  for (int i = 0; i < f.num_elements; ++i) f.x[i] = static_cast<typename fragment<Use, M, N, K, T, L>::element_type>(v);
}

namespace detail {
template <class F, class P>
inline void load(F &f, const P *p, unsigned ldm, bool row) {
  const int l = lane();
  for (int s = 0; s < F::num_elements; ++s) {
    const int e = s * 32 + l, r = e / F::C, c = e % F::C;
    f.x[s] = static_cast<typename F::element_type>(row ? p[(std::size_t)r * ldm + c] : p[(std::size_t)c * ldm + r]);
  }
}
template <class F, class P>
inline void store(P *p, const F &f, unsigned ldm, bool row) {
  const int l = lane();
  for (int s = 0; s < F::num_elements; ++s) {
    const int e = s * 32 + l, r = e / F::C, c = e % F::C;
    (row ? p[(std::size_t)r * ldm + c] : p[(std::size_t)c * ldm + r]) = static_cast<P>(f.x[s]);
  }
}
}  // namespace detail

// A / B: the layout is part of the fragment type
template <class Use, int M, int N, int K, class T, class L, class P>
inline void load_matrix_sync(fragment<Use, M, N, K, T, L> &f, const P *p, unsigned ldm) {
  static_assert(!std::is_same_v<Use, accumulator>, "an accumulator load needs a layout_t");
  detail::load(f, p, ldm, std::is_same_v<L, row_major>);
}
// accumulator: the layout is an argument
template <int M, int N, int K, class T, class P>
inline void load_matrix_sync(fragment<accumulator, M, N, K, T, void> &f, const P *p, unsigned ldm, layout_t layout) {
  detail::load(f, p, ldm, layout == mem_row_major);
}
template <int M, int N, int K, class T, class P>
inline void store_matrix_sync(P *p, const fragment<accumulator, M, N, K, T, void> &f, unsigned ldm, layout_t layout) {
  detail::store(p, f, ldm, layout == mem_row_major);
}

// D = A B + C
template <int M, int N, int K, class TA, class LA, class TB, class LB, class TC, class TD>
inline void mma_sync(fragment<accumulator, M, N, K, TD, void> &d, const fragment<matrix_a, M, N, K, TA, LA> &a,
                     const fragment<matrix_b, M, N, K, TB, LB> &b, const fragment<accumulator, M, N, K, TC, void> &c,
                     bool /*satf*/ = false) {
  using FD = fragment<accumulator, M, N, K, TD, void>;
  using FA = fragment<matrix_a, M, N, K, TA, LA>;
  using FB = fragment<matrix_b, M, N, K, TB, LB>;
  using Acc = std::conditional_t<std::is_same_v<typename FD::element_type, double>, double,
                                 std::conditional_t<std::is_integral_v<typename FD::element_type>, int, float>>;
  const sycl::sub_group g = detail::sg();
  const int l = static_cast<int>(g.get_local_linear_id());
  Acc out[FD::num_elements];
  if constexpr (M == 16 && N == 16 && K == 16) {
    // lane l owns rows r = l/16 + 2 s (s < 8) of column cc = l % 16 of C / D;
    // A(r, k) is in lane (r % 2) * 16 + k, slot r / 2 == s; B(k, cc) in lane (k % 2) * 16 + cc, slot k / 2
    const int cc = l % 16, half = l / 16;
    Acc bcol[16];
    for (int k = 0; k < 16; ++k)
      bcol[k] = static_cast<Acc>(sycl::select_from_group(g, b.x[k / 2], (k % 2) * 16 + cc));
    for (int s = 0; s < 8; ++s) {
      Acc acc = static_cast<Acc>(c.x[s]);
      for (int k = 0; k < 16; ++k)
        acc += static_cast<Acc>(sycl::select_from_group(g, a.x[s], half * 16 + k)) * bcol[k];
      out[s] = acc;
    }
  } else {
    // any shape: fetch each needed A / B element from its owner (all slots, select one)
    for (int s = 0; s < FD::num_elements; ++s) {
      const int e = s * 32 + l, r = e / N, cc = e % N;
      Acc acc = static_cast<Acc>(c.x[s]);
      for (int k = 0; k < K; ++k) {
        const int ea = r * K + k, eb = k * N + cc;
        Acc av = 0, bv = 0;
        for (int t = 0; t < FA::num_elements; ++t) {
          const Acc v = static_cast<Acc>(sycl::select_from_group(g, a.x[t], ea % 32));
          if (t == ea / 32) av = v;
        }
        for (int t = 0; t < FB::num_elements; ++t) {
          const Acc v = static_cast<Acc>(sycl::select_from_group(g, b.x[t], eb % 32));
          if (t == eb / 32) bv = v;
        }
        acc += av * bv;
      }
      out[s] = acc;
    }
  }
  for (int s = 0; s < FD::num_elements; ++s) d.x[s] = static_cast<typename FD::element_type>(out[s]);
}

// tf32 helper: round a float to tf32 precision (10-bit mantissa, round to nearest)
inline float __float_to_tf32(float v) {
  std::uint32_t u = sycl::bit_cast<std::uint32_t>(v);
  if ((u & 0x7f800000u) != 0x7f800000u) u = (u + 0x1000u) & 0xffffe000u;
  return sycl::bit_cast<float>(u);
}
}  // namespace wmma
}  // namespace nvcuda
