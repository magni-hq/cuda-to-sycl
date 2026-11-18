// cu2sycl replacement for the libcu++ / CCCL headers <cuda/std/...>,
// <cuda/functional>, <cuda/cmath>, <cuda/type_traits>.
//
// cuda::std:: is the C++ standard library usable in device code; in SYCL the
// host standard library is (for these headers) usable in kernels, so
// cuda::std names resolve to std.  The CCCL function objects cuda::maximum /
// cuda::minimum are SYCL's, so cub.hpp and the SYCL group algorithms recognise
// them as the native max/min reductions.
#pragma once
#include <sycl/sycl.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>

#include "cuda_std.hpp"

namespace cuda {
namespace std {
using namespace ::std;
}  // namespace std

template <class T = void>
using maximum = sycl::maximum<T>;
template <class T = void>
using minimum = sycl::minimum<T>;

// <cuda/cmath>
template <class T, class U>
constexpr ::std::common_type_t<T, U> ceil_div(T a, U b) {
  return static_cast<::std::common_type_t<T, U>>((a + b - 1) / b);
}
template <class T, class U>
constexpr ::std::common_type_t<T, U> round_up(T a, U b) {
  return ceil_div(a, b) * b;
}
template <class T, class U>
constexpr ::std::common_type_t<T, U> round_down(T a, U b) {
  return static_cast<::std::common_type_t<T, U>>(a / b * b);
}

// cuda::fast_mod_div<T>: division / modulo by a run-time invariant divisor
// through a precomputed multiply-high (Granlund-Montgomery, as CCCL), for
// unsigned 32-bit and narrower integers; other types divide directly.
template <class T, bool DividendIsNonNegative = false>
class fast_mod_div {
  static_assert(::std::is_integral_v<T>, "fast_mod_div requires an integral type");
  using U = ::std::make_unsigned_t<T>;
  static constexpr bool fast = ::std::is_unsigned_v<T> && sizeof(T) <= 4;
  T d_;
  uint32_t mul_ = 0;
  uint32_t shift_ = 0;   // l - 1 (0 for d = 1)
  uint32_t shift1_ = 0;  // min(l, 1)

 public:
  fast_mod_div() = delete;
  explicit fast_mod_div(T divisor) noexcept : d_(divisor) {
    if constexpr (fast) {
      const uint64_t d = static_cast<uint64_t>(divisor);
      uint32_t l = 0;
      while ((uint64_t(1) << l) < d) ++l;            // l = ceil(log2(d))
      // m = floor(2^32 * (2^l - d) / d) + 1, quotient = (mulhi(n, m) + n) >> l
      mul_ = static_cast<uint32_t>(((uint64_t(1) << 32) * ((uint64_t(1) << l) - d)) / d + 1);
      shift1_ = l ? 1 : 0;
      shift_ = l ? l - 1 : 0;
    }
  }
  operator T() const noexcept { return d_; }

  template <class L>
  friend ::std::common_type_t<L, T> operator/(L n, fast_mod_div f) noexcept {
    if constexpr (fast && ::std::is_unsigned_v<L> && sizeof(L) <= 4) {
      // (mulhi + x) >> l without its 33-bit intermediate (Granlund-Montgomery):
      // hi + ((x - hi) >> 1) fits in 32 bits (hi <= x), so the GPU does it in
      // 32-bit registers instead of a 64-bit add and shift
      const uint32_t x = static_cast<uint32_t>(n);
      const uint32_t hi = static_cast<uint32_t>((uint64_t(x) * f.mul_) >> 32);
      return static_cast<::std::common_type_t<L, T>>((hi + ((x - hi) >> f.shift1_)) >> f.shift_);
    } else {
      return n / f.d_;
    }
  }
  template <class L>
  friend ::std::common_type_t<L, T> operator%(L n, fast_mod_div f) noexcept {
    return n - (n / f) * f.d_;
  }
};
}  // namespace cuda
