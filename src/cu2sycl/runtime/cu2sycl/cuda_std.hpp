// cu2sycl/cuda_std.hpp — libcu++ <cuda/std/...> headers for translated code.
//
// libcu++'s cuda::std:: is the C++ standard library usable in device code.
// SYCL device code can use the standard library's header-only parts directly
// (type traits, limits, utility, tuple, array, functional objects, numeric
// algorithms on ranges, ...), so cuda::std names the std:: entities:
// 'cuda::std::plus<int>', 'cuda::std::numeric_limits<float>::max()',
// 'cuda::std::tuple'.  Facilities with no device counterpart in the standard
// library (cuda::std::atomic, cuda::std::barrier, ...) are not provided as
// device-capable types.
#pragma once

#include <algorithm>
#include <array>
#include <cfloat>
#include <climits>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <ratio>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

namespace cuda {
namespace std {
using namespace ::std;
}  // namespace std
}  // namespace cuda
