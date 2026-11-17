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
}  // namespace cuda
