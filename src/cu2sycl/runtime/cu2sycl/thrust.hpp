// cu2sycl/thrust.hpp — Thrust for translated code, in plain SYCL.
//
// Replaces every <thrust/...> header.  It provides the commonly used part of
// Thrust:
//
//   containers   device_vector, host_vector, device_ptr, device_reference,
//                device_malloc / device_free, raw_pointer_cast, device_pointer_cast
//   policies     thrust::device, thrust::host, thrust::seq, thrust::cuda::par,
//                thrust::cuda::par_nosync (and .on(stream))
//   iterators    counting_iterator, constant_iterator, transform_iterator,
//                permutation_iterator, zip_iterator, discard_iterator (make_*)
//   algorithms   for_each(_n), transform, fill(_n), sequence, tabulate, copy(_n),
//                copy_if, remove(_if), remove_copy_if, unique(_by_key), (stable_)partition(_copy), gather,
//                scatter, replace(_if), reduce, reduce_by_key, transform_reduce,
//                inner_product, count(_if), find(_if), min/max/minmax_element,
//                equal, is_sorted, inclusive/exclusive_scan,
//                transform_inclusive/exclusive_scan, adjacent_difference, sort,
//                stable_sort, sort_by_key, stable_sort_by_key, shuffle, distance
//   misc         functional objects, tuple / pair (std::tuple / std::pair),
//                complex<T>, random engines and distributions (std:: ones)
//
// System selection follows Thrust: an algorithm runs on the device when it is
// given thrust::device / thrust::cuda::par, or (without a policy) when one of
// its iterators is a device iterator (device_ptr, device_vector::iterator, or a
// fancy iterator over one); otherwise it runs on the host.  Device algorithms
// are enqueued on the policy's stream (cudaStream_t is sycl::queue *) and, like
// Thrust's par, return after the work is done (par_nosync does not wait unless
// a result is returned to the host).
//
// Device algorithms accept any functor: reductions and scans keep the
// left-to-right order of the operands (the operator only needs to be
// associative), sort / sort_by_key are stable merge sorts (arithmetic keys with
// less / greater use the radix sort of cu2sycl/cub.hpp).  Differences from
// Thrust: shuffle uses std::shuffle with the given engine (a different
// permutation than Thrust's bijection shuffle), random engines and
// distributions are the standard library ones (thrust::default_random_engine
// is minstd_rand in both, but the distributions' algorithms differ).
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <ostream>
#include <random>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "cu2sycl/runtime.hpp"
#include "cu2sycl/cub.hpp"
#include "cu2sycl/algo.hpp"

#ifndef THRUST_VERSION
#define THRUST_VERSION 200800
#define THRUST_MAJOR_VERSION 2
#define THRUST_MINOR_VERSION 8
#define THRUST_SUBMINOR_VERSION 0
#define THRUST_PATCH_NUMBER 0
#endif

#include <string>
#include <system_error>
namespace thrust {
// thrust::system_error / cuda_category (thrust/system_error.h): error reports
// built from a cudaError_t code, as std::system_error
using std::system_error;
namespace detail {
struct cuda_error_category : std::error_category {
  const char *name() const noexcept override { return "cuda"; }
  std::string message(int ev) const override { return "CUDA error " + std::to_string(ev); }
};
}  // namespace detail
inline const std::error_category &cuda_category() noexcept {
  static const detail::cuda_error_category c;
  return c;
}
namespace system {
using std::system_error;
using thrust::cuda_category;
}  // namespace system

// ---------------------------------------------------------------------------
// tuple / pair
// ---------------------------------------------------------------------------
using std::get;
using std::make_pair;
using std::make_tuple;
using std::pair;
using std::tie;
using std::tuple;
using std::tuple_element;
using std::tuple_size;

// ---------------------------------------------------------------------------
// execution policies
// ---------------------------------------------------------------------------
struct host_t {};
struct seq_t {};
struct device_t {
  sycl::queue *q = nullptr;
  bool sync = true;
  device_t on(sycl::queue *s) const { return device_t{s, sync}; }
  template <class Alloc>
  device_t operator()(Alloc &&) const { return *this; }   // par(allocator): the allocator is not used
};
inline constexpr host_t host{};
inline constexpr seq_t seq{};
inline constexpr device_t device{};
namespace cuda {
inline constexpr device_t par{};
inline constexpr device_t par_nosync{nullptr, false};
}  // namespace cuda
namespace cuda_cub = cuda;
namespace system {
namespace cuda {
using thrust::cuda::par;
using thrust::cuda::par_nosync;
}  // namespace cuda
namespace cpp {
inline constexpr host_t par{};
}
namespace omp {
inline constexpr host_t par{};
}
}  // namespace system

namespace detail {
template <class P> struct is_policy_impl : std::false_type {};
template <> struct is_policy_impl<host_t> : std::true_type {};
template <> struct is_policy_impl<seq_t> : std::true_type {};
template <> struct is_policy_impl<device_t> : std::true_type {};
template <class P>
inline constexpr bool is_policy = is_policy_impl<std::remove_cv_t<std::remove_reference_t<P>>>::value;
template <class P>
inline constexpr bool is_dev = std::is_same_v<std::remove_cv_t<std::remove_reference_t<P>>, device_t>;
template <class P>
inline constexpr bool is_host = std::is_same_v<std::remove_cv_t<std::remove_reference_t<P>>, host_t>;
}  // namespace detail

// ---------------------------------------------------------------------------
// functional objects
// ---------------------------------------------------------------------------
template <class A, class R>
struct unary_function {
  typedef A argument_type;
  typedef R result_type;
};
template <class A1, class A2, class R>
struct binary_function {
  typedef A1 first_argument_type;
  typedef A2 second_argument_type;
  typedef R result_type;
};

#define CU2SYCL_THRUST_BINOP(NAME, EXPR, RES)                                                  \
  template <class T = void>                                                                    \
  struct NAME {                                                                                \
    typedef T first_argument_type;                                                             \
    typedef T second_argument_type;                                                            \
    typedef RES result_type;                                                                   \
    constexpr RES operator()(const T &a, const T &b) const { return EXPR; }                    \
  };                                                                                           \
  template <>                                                                                  \
  struct NAME<void> {                                                                          \
    template <class A, class B>                                                                \
    constexpr auto operator()(const A &a, const B &b) const -> decltype(EXPR) { return EXPR; } \
  };
CU2SYCL_THRUST_BINOP(plus, a + b, T)
CU2SYCL_THRUST_BINOP(minus, a - b, T)
CU2SYCL_THRUST_BINOP(multiplies, a * b, T)
CU2SYCL_THRUST_BINOP(divides, a / b, T)
CU2SYCL_THRUST_BINOP(modulus, a % b, T)
CU2SYCL_THRUST_BINOP(maximum, a < b ? b : a, T)
CU2SYCL_THRUST_BINOP(minimum, a < b ? a : b, T)
CU2SYCL_THRUST_BINOP(bit_and, a & b, T)
CU2SYCL_THRUST_BINOP(bit_or, a | b, T)
CU2SYCL_THRUST_BINOP(bit_xor, a ^ b, T)
CU2SYCL_THRUST_BINOP(less, a < b, bool)
CU2SYCL_THRUST_BINOP(greater, a > b, bool)
CU2SYCL_THRUST_BINOP(less_equal, a <= b, bool)
CU2SYCL_THRUST_BINOP(greater_equal, a >= b, bool)
CU2SYCL_THRUST_BINOP(equal_to, a == b, bool)
CU2SYCL_THRUST_BINOP(not_equal_to, a != b, bool)
CU2SYCL_THRUST_BINOP(logical_and, a &&b, bool)
CU2SYCL_THRUST_BINOP(logical_or, a || b, bool)
#undef CU2SYCL_THRUST_BINOP

template <class T = void>
struct negate {
  typedef T argument_type;
  typedef T result_type;
  constexpr T operator()(const T &a) const { return -a; }
};
template <class T = void>
struct logical_not {
  typedef T argument_type;
  typedef bool result_type;
  constexpr bool operator()(const T &a) const { return !a; }
};
template <class T = void>
struct identity {
  typedef T argument_type;
  typedef T result_type;
  constexpr const T &operator()(const T &a) const { return a; }
};
template <>
struct identity<void> {
  template <class A>
  constexpr A operator()(const A &a) const { return a; }
};
template <class T1 = void, class T2 = void>
struct project1st {
  template <class A, class B>
  constexpr A operator()(const A &a, const B &) const { return a; }
};
template <class T1 = void, class T2 = void>
struct project2nd {
  template <class A, class B>
  constexpr B operator()(const A &, const B &b) const { return b; }
};
template <class F>
struct unary_negate_t {
  mutable F f;
  template <class A>
  constexpr bool operator()(const A &a) const { return !f(a); }
};
template <class F>
constexpr unary_negate_t<F> not_fn(F f) { return {f}; }

// ---------------------------------------------------------------------------
// device_ptr / device_reference
// ---------------------------------------------------------------------------
template <class T> class device_ptr;

template <class T>
class device_reference {
 public:
  using value_type = std::remove_cv_t<T>;
  explicit device_reference(T *p) : p_(p) {}
  device_reference(const device_reference &) = default;
  operator value_type() const {
#ifdef __SYCL_DEVICE_ONLY__
    return *p_;
#else
    alignas(value_type) unsigned char buf[sizeof(value_type)];
    cu2sycl::default_queue().memcpy(buf, p_, sizeof(value_type)).wait();
    return *reinterpret_cast<value_type *>(buf);
#endif
  }
  device_reference &operator=(const value_type &v) {
#ifdef __SYCL_DEVICE_ONLY__
    *const_cast<value_type *>(p_) = v;
#else
    cu2sycl::default_queue().memcpy(const_cast<value_type *>(p_), &v, sizeof(value_type)).wait();
#endif
    return *this;
  }
  device_reference &operator=(const device_reference &o) { return *this = static_cast<value_type>(o); }
  device_ptr<T> operator&() const { return device_ptr<T>(p_); }
  template <class U> device_reference &operator+=(const U &v) { return *this = value_type(*this) + v; }
  template <class U> device_reference &operator-=(const U &v) { return *this = value_type(*this) - v; }
  template <class U> device_reference &operator*=(const U &v) { return *this = value_type(*this) * v; }
  template <class U> device_reference &operator/=(const U &v) { return *this = value_type(*this) / v; }
  device_reference &operator++() { return *this = value_type(*this) + 1; }
  device_reference &operator--() { return *this = value_type(*this) - 1; }
  value_type operator++(int) { value_type v = *this; *this = v + 1; return v; }
  value_type operator--(int) { value_type v = *this; *this = v - 1; return v; }

 private:
  T *p_;
};
template <class T>
std::ostream &operator<<(std::ostream &os, const device_reference<T> &r) {
  return os << static_cast<typename device_reference<T>::value_type>(r);
}

template <class T>
class device_ptr {
 public:
  using value_type = std::remove_cv_t<T>;
  using difference_type = std::ptrdiff_t;
  using pointer = device_ptr<T>;
  using reference = device_reference<T>;
  using iterator_category = std::random_access_iterator_tag;
  using element_type = T;

  device_ptr() = default;
  device_ptr(std::nullptr_t) {}
  explicit device_ptr(T *p) : p_(p) {}
  template <class U, class = std::enable_if_t<std::is_convertible_v<U *, T *>>>
  device_ptr(const device_ptr<U> &o) : p_(o.get()) {}
  template <class U, class = std::enable_if_t<std::is_convertible_v<U *, T *> && !std::is_same_v<U, T>>>
  explicit device_ptr(U *p) : p_(p) {}

  T *get() const { return p_; }
  reference operator*() const { return reference(p_); }
  reference operator[](difference_type i) const { return reference(p_ + i); }
  device_ptr &operator++() { ++p_; return *this; }
  device_ptr &operator--() { --p_; return *this; }
  device_ptr operator++(int) { device_ptr t = *this; ++p_; return t; }
  device_ptr operator--(int) { device_ptr t = *this; --p_; return t; }
  device_ptr &operator+=(difference_type n) { p_ += n; return *this; }
  device_ptr &operator-=(difference_type n) { p_ -= n; return *this; }
  device_ptr operator+(difference_type n) const { return device_ptr(p_ + n); }
  device_ptr operator-(difference_type n) const { return device_ptr(p_ - n); }
  friend device_ptr operator+(difference_type n, const device_ptr &a) { return a + n; }
  template <class U>
  difference_type operator-(const device_ptr<U> &o) const { return p_ - o.get(); }
  template <class U> bool operator==(const device_ptr<U> &o) const { return p_ == o.get(); }
  template <class U> bool operator!=(const device_ptr<U> &o) const { return p_ != o.get(); }
  template <class U> bool operator<(const device_ptr<U> &o) const { return p_ < o.get(); }
  template <class U> bool operator>(const device_ptr<U> &o) const { return p_ > o.get(); }
  template <class U> bool operator<=(const device_ptr<U> &o) const { return p_ <= o.get(); }
  template <class U> bool operator>=(const device_ptr<U> &o) const { return p_ >= o.get(); }
  bool operator==(std::nullptr_t) const { return p_ == nullptr; }
  bool operator!=(std::nullptr_t) const { return p_ != nullptr; }
  explicit operator bool() const { return p_ != nullptr; }

 private:
  T *p_ = nullptr;
};

template <class T> T *raw_pointer_cast(T *p) { return p; }
template <class T> T *raw_pointer_cast(const device_ptr<T> &p) { return p.get(); }
template <class T> device_ptr<T> device_pointer_cast(T *p) { return device_ptr<T>(p); }
template <class T> device_ptr<T> device_pointer_cast(const device_ptr<T> &p) { return p; }

template <class T = char>
device_ptr<T> device_malloc(std::size_t n) {
  return device_ptr<T>(static_cast<T *>(sycl::malloc_device(sizeof(T) * (n ? n : 1), cu2sycl::default_queue())));
}
template <class T>
void device_free(device_ptr<T> p) {
  if (p.get()) {
    cu2sycl::default_queue().wait();
    sycl::free(const_cast<std::remove_cv_t<T> *>(p.get()), cu2sycl::default_queue());
  }
}

/// thrust::device_malloc_allocator<T>: device_malloc / device_free as an
/// allocator (the base of user allocators: 'struct A : device_malloc_allocator<T>')
template <class T>
struct device_malloc_allocator {
  using value_type = T;
  using pointer = device_ptr<T>;
  using const_pointer = device_ptr<const T>;
  using reference = device_reference<T>;
  using const_reference = device_reference<const T>;
  using size_type = std::size_t;
  using difference_type = std::ptrdiff_t;
  template <class U> struct rebind { using other = device_malloc_allocator<U>; };
  device_malloc_allocator() = default;
  template <class U> device_malloc_allocator(const device_malloc_allocator<U> &) {}
  pointer allocate(size_type n) { return device_malloc<T>(n); }
  void deallocate(pointer p, size_type) { device_free(p); }
  size_type max_size() const { return std::size_t(-1) / sizeof(T); }
  bool operator==(const device_malloc_allocator &) const { return true; }
  bool operator!=(const device_malloc_allocator &) const { return false; }
};

/// thrust::cuda::pointer<T> / malloc / free (thrust/system/cuda/memory.h)
namespace cuda {
template <class T> using pointer = device_ptr<T>;
template <class T> using reference = device_reference<T>;
template <class T = char> device_ptr<T> malloc(std::size_t n) { return device_malloc<T>(n); }
template <class T> void free(device_ptr<T> p) { device_free(p); }
inline void free(void *p) { device_free(device_ptr<char>(static_cast<char *>(p))); }
}  // namespace cuda
namespace system {
namespace cuda {
using thrust::cuda::pointer;
using thrust::cuda::reference;
using thrust::cuda::malloc;
using thrust::cuda::free;
}  // namespace cuda
}  // namespace system

// ---------------------------------------------------------------------------
// fancy iterators
// ---------------------------------------------------------------------------
template <class T, class System = void, class Traversal = void, class Difference = std::ptrdiff_t>
class counting_iterator {
 public:
  using value_type = T;
  using difference_type = std::ptrdiff_t;
  using reference = T;
  using pointer = void;
  using iterator_category = std::random_access_iterator_tag;
  counting_iterator() = default;
  counting_iterator(T v) : v_(v) {}
  T operator*() const { return v_; }
  T operator[](difference_type i) const { return static_cast<T>(v_ + static_cast<T>(i)); }
  counting_iterator &operator++() { ++v_; return *this; }
  counting_iterator &operator--() { --v_; return *this; }
  counting_iterator operator++(int) { auto t = *this; ++v_; return t; }
  counting_iterator operator--(int) { auto t = *this; --v_; return t; }
  counting_iterator &operator+=(difference_type n) { v_ = static_cast<T>(v_ + static_cast<T>(n)); return *this; }
  counting_iterator &operator-=(difference_type n) { v_ = static_cast<T>(v_ - static_cast<T>(n)); return *this; }
  counting_iterator operator+(difference_type n) const { return counting_iterator(static_cast<T>(v_ + static_cast<T>(n))); }
  counting_iterator operator-(difference_type n) const { return counting_iterator(static_cast<T>(v_ - static_cast<T>(n))); }
  friend counting_iterator operator+(difference_type n, const counting_iterator &a) { return a + n; }
  difference_type operator-(const counting_iterator &o) const {
    return static_cast<difference_type>(v_) - static_cast<difference_type>(o.v_);
  }
  bool operator==(const counting_iterator &o) const { return v_ == o.v_; }
  bool operator!=(const counting_iterator &o) const { return v_ != o.v_; }
  bool operator<(const counting_iterator &o) const { return v_ < o.v_; }
  bool operator>(const counting_iterator &o) const { return v_ > o.v_; }
  bool operator<=(const counting_iterator &o) const { return v_ <= o.v_; }
  bool operator>=(const counting_iterator &o) const { return v_ >= o.v_; }

 private:
  T v_{};
};
template <class T> counting_iterator<T> make_counting_iterator(T v) { return counting_iterator<T>(v); }

template <class T, class Index = std::ptrdiff_t, class System = void>
class constant_iterator {
 public:
  using value_type = T;
  using difference_type = std::ptrdiff_t;
  using reference = T;
  using pointer = void;
  using iterator_category = std::random_access_iterator_tag;
  constant_iterator() = default;
  constant_iterator(T v, difference_type i = 0) : v_(v), i_(i) {}
  T operator*() const { return v_; }
  T operator[](difference_type) const { return v_; }
  constant_iterator &operator++() { ++i_; return *this; }
  constant_iterator &operator--() { --i_; return *this; }
  constant_iterator operator++(int) { auto t = *this; ++i_; return t; }
  constant_iterator &operator+=(difference_type n) { i_ += n; return *this; }
  constant_iterator &operator-=(difference_type n) { i_ -= n; return *this; }
  constant_iterator operator+(difference_type n) const { return constant_iterator(v_, i_ + n); }
  constant_iterator operator-(difference_type n) const { return constant_iterator(v_, i_ - n); }
  difference_type operator-(const constant_iterator &o) const { return i_ - o.i_; }
  bool operator==(const constant_iterator &o) const { return i_ == o.i_; }
  bool operator!=(const constant_iterator &o) const { return i_ != o.i_; }
  bool operator<(const constant_iterator &o) const { return i_ < o.i_; }

 private:
  T v_{};
  difference_type i_ = 0;
};
template <class T> constant_iterator<T> make_constant_iterator(T v, std::ptrdiff_t i = 0) {
  return constant_iterator<T>(v, i);
}

namespace detail {
template <class It> using it_value_t = typename std::iterator_traits<It>::value_type;
template <class It>
using deref_t = decltype(std::declval<const It &>()[0]);
}  // namespace detail

template <class F, class It, class Reference = void, class Value = void>
class transform_iterator {
 public:
  using base_value = std::remove_cv_t<std::remove_reference_t<detail::deref_t<It>>>;
  using result = decltype(std::declval<const F &>()(std::declval<detail::deref_t<It>>()));
  using value_type = std::conditional_t<std::is_void_v<Value>, std::remove_cv_t<std::remove_reference_t<result>>, Value>;
  using difference_type = std::ptrdiff_t;
  using reference = std::conditional_t<std::is_void_v<Reference>, result, Reference>;
  using pointer = void;
  using iterator_category = std::random_access_iterator_tag;
  transform_iterator() = default;
  transform_iterator(It it, F f) : it_(it), f_(f) {}
  reference operator*() const { return f_(it_[0]); }
  reference operator[](difference_type i) const { return f_(it_[i]); }
  transform_iterator &operator++() { ++it_; return *this; }
  transform_iterator &operator--() { --it_; return *this; }
  transform_iterator operator++(int) { auto t = *this; ++it_; return t; }
  transform_iterator &operator+=(difference_type n) { it_ += n; return *this; }
  transform_iterator &operator-=(difference_type n) { it_ -= n; return *this; }
  transform_iterator operator+(difference_type n) const { return transform_iterator(it_ + n, f_); }
  transform_iterator operator-(difference_type n) const { return transform_iterator(it_ - n, f_); }
  difference_type operator-(const transform_iterator &o) const { return it_ - o.it_; }
  bool operator==(const transform_iterator &o) const { return it_ == o.it_; }
  bool operator!=(const transform_iterator &o) const { return !(it_ == o.it_); }
  bool operator<(const transform_iterator &o) const { return it_ < o.it_; }
  const It &base() const { return it_; }
  const F &functor() const { return f_; }

 private:
  It it_{};
  mutable F f_{};
};
template <class It, class F> transform_iterator<F, It> make_transform_iterator(It it, F f) {
  return transform_iterator<F, It>(it, f);
}

template <class ElemIt, class IndexIt>
class permutation_iterator {
 public:
  using value_type = detail::it_value_t<ElemIt>;
  using difference_type = std::ptrdiff_t;
  using reference = detail::deref_t<ElemIt>;
  using pointer = void;
  using iterator_category = std::random_access_iterator_tag;
  permutation_iterator() = default;
  permutation_iterator(ElemIt e, IndexIt i) : e_(e), i_(i) {}
  reference operator*() const { return e_[i_[0]]; }
  reference operator[](difference_type n) const { return e_[i_[n]]; }
  permutation_iterator &operator++() { ++i_; return *this; }
  permutation_iterator &operator--() { --i_; return *this; }
  permutation_iterator operator++(int) { auto t = *this; ++i_; return t; }
  permutation_iterator &operator+=(difference_type n) { i_ += n; return *this; }
  permutation_iterator operator+(difference_type n) const { return permutation_iterator(e_, i_ + n); }
  permutation_iterator operator-(difference_type n) const { return permutation_iterator(e_, i_ - n); }
  difference_type operator-(const permutation_iterator &o) const { return i_ - o.i_; }
  bool operator==(const permutation_iterator &o) const { return i_ == o.i_; }
  bool operator!=(const permutation_iterator &o) const { return !(i_ == o.i_); }
  const ElemIt &elements() const { return e_; }
  const IndexIt &indices() const { return i_; }

 private:
  ElemIt e_{};
  IndexIt i_{};
};
template <class E, class I> permutation_iterator<E, I> make_permutation_iterator(E e, I i) {
  return permutation_iterator<E, I>(e, i);
}

template <class Tuple> class zip_iterator;
template <class... Its>
class zip_iterator<std::tuple<Its...>> {
 public:
  using value_type = std::tuple<detail::it_value_t<Its>...>;
  using difference_type = std::ptrdiff_t;
  using reference = std::tuple<detail::deref_t<Its>...>;
  using pointer = void;
  using iterator_category = std::random_access_iterator_tag;
  zip_iterator() = default;
  explicit zip_iterator(std::tuple<Its...> t) : t_(t) {}
  reference operator*() const { return (*this)[0]; }
  reference operator[](difference_type n) const {
    return std::apply([n](const Its &...it) { return reference(it[n]...); }, t_);
  }
  zip_iterator &operator+=(difference_type n) {
    std::apply([n](Its &...it) { ((it += n), ...); }, t_);
    return *this;
  }
  zip_iterator &operator-=(difference_type n) { return *this += -n; }
  zip_iterator &operator++() { return *this += 1; }
  zip_iterator &operator--() { return *this += -1; }
  zip_iterator operator++(int) { auto t = *this; *this += 1; return t; }
  zip_iterator operator+(difference_type n) const { auto t = *this; return t += n; }
  zip_iterator operator-(difference_type n) const { auto t = *this; return t += -n; }
  difference_type operator-(const zip_iterator &o) const { return std::get<0>(t_) - std::get<0>(o.t_); }
  bool operator==(const zip_iterator &o) const { return std::get<0>(t_) == std::get<0>(o.t_); }
  bool operator!=(const zip_iterator &o) const { return !(*this == o); }
  bool operator<(const zip_iterator &o) const { return std::get<0>(t_) < std::get<0>(o.t_); }
  const std::tuple<Its...> &get_iterator_tuple() const { return t_; }

 private:
  std::tuple<Its...> t_{};
};
template <class... Its> zip_iterator<std::tuple<Its...>> make_zip_iterator(std::tuple<Its...> t) {
  return zip_iterator<std::tuple<Its...>>(t);
}
template <class It0, class... Its, class = std::enable_if_t<sizeof...(Its) != 0>>
zip_iterator<std::tuple<It0, Its...>> make_zip_iterator(It0 a, Its... b) {
  return zip_iterator<std::tuple<It0, Its...>>(std::make_tuple(a, b...));
}

namespace detail {
struct discard_ref {
  template <class T>
  const discard_ref &operator=(const T &) const { return *this; }
};
}  // namespace detail
class discard_iterator {
 public:
  using value_type = void;
  using difference_type = std::ptrdiff_t;
  using reference = detail::discard_ref;
  using pointer = void;
  using iterator_category = std::random_access_iterator_tag;
  discard_iterator(difference_type i = 0) : i_(i) {}
  reference operator*() const { return {}; }
  reference operator[](difference_type) const { return {}; }
  discard_iterator &operator++() { ++i_; return *this; }
  discard_iterator operator++(int) { auto t = *this; ++i_; return t; }
  discard_iterator &operator+=(difference_type n) { i_ += n; return *this; }
  discard_iterator operator+(difference_type n) const { return discard_iterator(i_ + n); }
  difference_type operator-(const discard_iterator &o) const { return i_ - o.i_; }
  bool operator==(const discard_iterator &o) const { return i_ == o.i_; }
  bool operator!=(const discard_iterator &o) const { return i_ != o.i_; }

 private:
  difference_type i_;
};
inline discard_iterator make_discard_iterator(std::ptrdiff_t i = 0) { return discard_iterator(i); }

template <class It> struct iterator_difference { typedef typename std::iterator_traits<It>::difference_type type; };
template <class It> struct iterator_value { typedef typename std::iterator_traits<It>::value_type type; };
template <class It> struct iterator_reference { typedef typename std::iterator_traits<It>::reference type; };
template <class It> struct iterator_traits : std::iterator_traits<It> {};
template <class It> using iterator_difference_t = typename iterator_difference<It>::type;
template <class It> using iterator_value_t = typename iterator_value<It>::type;

template <class It>
auto distance(It a, It b) { return std::distance(a, b); }
template <class It, class D>
void advance(It &it, D n) { std::advance(it, n); }

// ---------------------------------------------------------------------------
// system detection and lowering of iterators for kernels
// ---------------------------------------------------------------------------
namespace detail {
// 0: any system (counting / constant / discard), 1: host, 2: device
template <class It> struct sys { static constexpr int value = 1; };
template <class T> struct sys<device_ptr<T>> { static constexpr int value = 2; };
template <class T, class S, class Tr, class D> struct sys<counting_iterator<T, S, Tr, D>> { static constexpr int value = 0; };
template <class T, class I, class S> struct sys<constant_iterator<T, I, S>> { static constexpr int value = 0; };
template <> struct sys<discard_iterator> { static constexpr int value = 0; };
constexpr int combine(int a, int b) { return a > b ? a : b; }
template <class F, class It, class R, class V> struct sys<transform_iterator<F, It, R, V>> : sys<It> {};
template <class E, class I> struct sys<permutation_iterator<E, I>> {
  static constexpr int value = combine(sys<E>::value, sys<I>::value);
};
template <class... Its> struct sys<zip_iterator<std::tuple<Its...>>> {
  static constexpr int value = std::max({0, sys<Its>::value...});
};
template <class... Its>
inline constexpr bool any_device = std::max({0, sys<std::remove_cv_t<std::remove_reference_t<Its>>>::value...}) == 2;
template <class... Its>
auto policy_for() {
  if constexpr (any_device<Its...>) return device_t{};
  else return host_t{};
}

template <class It> It lower(const It &it) { return it; }
template <class T> T *lower(const device_ptr<T> &p) { return p.get(); }
template <class F, class It, class R, class V>
auto lower(const transform_iterator<F, It, R, V> &t) {
  using L = decltype(lower(t.base()));
  return transform_iterator<F, L>(lower(t.base()), t.functor());
}
template <class E, class I>
auto lower(const permutation_iterator<E, I> &p) {
  return make_permutation_iterator(lower(p.elements()), lower(p.indices()));
}
template <class... Its>
auto lower(const zip_iterator<std::tuple<Its...>> &z) {
  return std::apply([](const Its &...it) { return make_zip_iterator(std::make_tuple(lower(it)...)); },
                    z.get_iterator_tuple());
}

inline sycl::queue &Q(const device_t &p) { return cu2sycl::stream(p.q); }
inline void fin(const device_t &p, sycl::queue &q) {
  if (p.sync) q.wait();
}

using namespace cu2sycl::algo;

// stable merge sort of keys (and values) with any comparator
template <class K, class V, bool HasV, class Comp>
void merge_sort(sycl::queue &q, K *keys, V *vals, long long n, Comp comp) {
  if (n <= 1) return;
  constexpr long long R = 16;
  // runs of R by insertion sort
  for_n(q, (n + R - 1) / R, [=](long long r) mutable {
    const long long b = r * R, e = std::min(n, b + R);
    for (long long i = b + 1; i < e; ++i) {
      K k = keys[i];
      V v{};
      if constexpr (HasV) v = vals[i];
      long long j = i;
      while (j > b && comp(k, keys[j - 1])) {
        keys[j] = keys[j - 1];
        if constexpr (HasV) vals[j] = vals[j - 1];
        --j;
      }
      keys[j] = k;
      if constexpr (HasV) vals[j] = v;
    }
  });
  if (n <= R) { q.wait(); return; }
  K *k2 = tmp<K>(q, n);
  V *v2 = HasV ? tmp<V>(q, n) : nullptr;
  K *src = keys, *dst = k2;
  V *vs = vals, *vd = v2;
  for (long long w = R; w < n; w *= 2) {
    for_n(q, n, [=](long long i) mutable {
      const long long r = i / w, base = (r / 2) * 2 * w;
      const K k = src[i];
      long long d;
      if ((r & 1) == 0) {
        long long lo = base + w, hi = std::min(n, base + 2 * w);   // B: count b < k
        const long long b0 = lo;
        if (lo >= n) { d = i; }
        else {
          while (lo < hi) { const long long m = (lo + hi) / 2; if (comp(src[m], k)) lo = m + 1; else hi = m; }
          d = i + (lo - b0);
        }
      } else {
        long long lo = base, hi = base + w;                         // A: count a <= k
        while (lo < hi) { const long long m = (lo + hi) / 2; if (comp(k, src[m])) hi = m; else lo = m + 1; }
        d = (i - w) + (lo - base);
      }
      dst[d] = k;
      if constexpr (HasV) vd[d] = vs[i];
    });
    std::swap(src, dst);
    if constexpr (HasV) std::swap(vs, vd);
  }
  if (src != keys) {
    q.memcpy(keys, src, sizeof(K) * n);
    if constexpr (HasV) q.memcpy(vals, vs, sizeof(V) * n);
  }
  q.wait();
  tmp_free(q, k2);
  if constexpr (HasV) tmp_free(q, v2);
}

template <class C, class K> struct radix_dir { static constexpr int value = 0; };   // 1 ascending, 2 descending
template <class K> struct radix_dir<less<K>, K> { static constexpr int value = 1; };
template <class K> struct radix_dir<less<void>, K> { static constexpr int value = 1; };
template <class K> struct radix_dir<std::less<K>, K> { static constexpr int value = 1; };
template <class K> struct radix_dir<std::less<void>, K> { static constexpr int value = 1; };
template <class K> struct radix_dir<greater<K>, K> { static constexpr int value = 2; };
template <class K> struct radix_dir<greater<void>, K> { static constexpr int value = 2; };
template <class K> struct radix_dir<std::greater<K>, K> { static constexpr int value = 2; };
template <class K> struct radix_dir<std::greater<void>, K> { static constexpr int value = 2; };

template <class K, class V, bool HasV, class Comp>
void sort_raw(sycl::queue &q, K *keys, V *vals, long long n, Comp comp) {
  constexpr int dir = radix_dir<Comp, K>::value;
  if constexpr (dir != 0 && std::is_arithmetic_v<K> && !std::is_same_v<K, bool> && sizeof(K) <= 8) {
    if (n <= 1) return;
    K *kin = tmp<K>(q, n);
    q.memcpy(kin, keys, sizeof(K) * n);
    V *vin = nullptr;
    if constexpr (HasV) { vin = tmp<V>(q, n); q.memcpy(vin, vals, sizeof(V) * n); }
    std::size_t bytes = 0;
    sycl::queue *qp = &q;
    auto run = [&](void *t) {
      if constexpr (HasV) {
        if (dir == 1) cub::DeviceRadixSort::SortPairs(t, bytes, kin, keys, vin, vals, n, 0, int(sizeof(K) * 8), qp);
        else cub::DeviceRadixSort::SortPairsDescending(t, bytes, kin, keys, vin, vals, n, 0, int(sizeof(K) * 8), qp);
      } else {
        if (dir == 1) cub::DeviceRadixSort::SortKeys(t, bytes, kin, keys, n, 0, int(sizeof(K) * 8), qp);
        else cub::DeviceRadixSort::SortKeysDescending(t, bytes, kin, keys, n, 0, int(sizeof(K) * 8), qp);
      }
    };
    run(nullptr);
    void *t = tmp_bytes(q, bytes ? bytes : 1);
    run(t);
    q.wait();
    tmp_free(q, t);
    tmp_free(q, kin);
    tmp_free(q, vin);
  } else {
    merge_sort<K, V, HasV>(q, keys, vals, n, comp);
  }
}

// serial (host or thrust::seq inside device code) building blocks
template <class It, class Comp>
void heap_sort(It first, long long n, Comp comp) {
  using V = it_value_t<It>;
  auto sift = [&](long long start, long long end) {
    long long root = start;
    while (2 * root + 1 < end) {
      long long c = 2 * root + 1;
      if (c + 1 < end && comp(first[c], first[c + 1])) ++c;
      if (comp(first[root], first[c])) { V t = first[root]; first[root] = first[c]; first[c] = t; root = c; }
      else return;
    }
  };
  for (long long s = n / 2 - 1; s >= 0; --s) sift(s, n);
  for (long long e = n - 1; e > 0; --e) { V t = first[0]; first[0] = first[e]; first[e] = t; sift(0, e); }
}
template <class KIt, class VIt, class Comp>
void insertion_sort_by_key(KIt k, VIt v, long long n, Comp comp) {
  using K = it_value_t<KIt>;
  using V = it_value_t<VIt>;
  for (long long i = 1; i < n; ++i) {
    K kk = k[i];
    V vv = v[i];
    long long j = i;
    while (j > 0 && comp(kk, k[j - 1])) { k[j] = k[j - 1]; v[j] = v[j - 1]; --j; }
    k[j] = kk;
    v[j] = vv;
  }
}

template <class It> using value_or_t = it_value_t<It>;
}  // namespace detail

// ---------------------------------------------------------------------------
// containers
// ---------------------------------------------------------------------------
template <class T, class Alloc = std::allocator<T>>
class host_vector;

template <class T, class Alloc = void>
class device_vector {
 public:
  using value_type = T;
  using size_type = std::size_t;
  using difference_type = std::ptrdiff_t;
  using iterator = device_ptr<T>;
  using const_iterator = device_ptr<const T>;
  using reference = device_reference<T>;
  using const_reference = device_reference<const T>;
  using pointer = device_ptr<T>;
  using const_pointer = device_ptr<const T>;
  // an allocator argument: a class type that is not a value, iterator or container
  template <class A, class = void> struct has_value_type : std::false_type {};
  template <class A> struct has_value_type<A, std::void_t<typename A::value_type>> : std::true_type {};
  template <class A>
  static constexpr bool is_alloc_arg = std::is_class_v<A> && !std::is_convertible_v<const A &, T> &&
                                       !std::is_same_v<A, device_vector> && has_value_type<A>::value;

  device_vector() = default;
  explicit device_vector(size_type n) { alloc(n); fill_with(T()); }
  device_vector(size_type n, const T &v) { alloc(n); fill_with(v); }
  device_vector(const device_vector &o) { alloc(o.n_); copy_dev(o.d_, o.n_); }
  device_vector(device_vector &&o) noexcept : d_(o.d_), n_(o.n_), cap_(o.cap_) { o.d_ = nullptr; o.n_ = o.cap_ = 0; }
  template <class U, class A2>
  device_vector(const device_vector<U, A2> &o) { alloc(o.size()); assign_dev(o.begin(), o.size()); }
  template <class U, class A2>
  device_vector(const std::vector<U, A2> &v) { alloc(v.size()); assign_host(v.data(), v.size()); }
  device_vector(std::initializer_list<T> il) { alloc(il.size()); assign_host(il.begin(), il.size()); }
  template <class It, class = std::enable_if_t<!std::is_integral_v<It>>>
  device_vector(It first, It last) { assign(first, last); }
  // with an allocator object ('device_vector<int, MyAlloc<int>> v(n, alloc)'): the
  // storage is the runtime's device memory; the allocator is kept for get_allocator
  template <class A, class = std::enable_if_t<is_alloc_arg<A>>>
  explicit device_vector(const A &a) : alloc_(a) {}
  template <class A, class = std::enable_if_t<is_alloc_arg<A>>>
  device_vector(size_type n, const A &a) : alloc_(a) { alloc(n); fill_with(T()); }
  template <class A, class = std::enable_if_t<is_alloc_arg<A>>>
  device_vector(size_type n, const T &v, const A &a) : alloc_(a) { alloc(n); fill_with(v); }
  using allocator_type = std::conditional_t<std::is_void_v<Alloc>, device_malloc_allocator<T>, Alloc>;
  allocator_type get_allocator() const { return alloc_; }
  ~device_vector() { release(); }

  device_vector &operator=(const device_vector &o) {
    if (this != &o) { resize_raw(o.n_); copy_dev(o.d_, o.n_); }
    return *this;
  }
  device_vector &operator=(device_vector &&o) noexcept {
    if (this != &o) { release(); d_ = o.d_; n_ = o.n_; cap_ = o.cap_; o.d_ = nullptr; o.n_ = o.cap_ = 0; }
    return *this;
  }
  template <class U, class A2>
  device_vector &operator=(const std::vector<U, A2> &v) { resize_raw(v.size()); assign_host(v.data(), v.size()); return *this; }
  template <class U, class A2>
  device_vector &operator=(const device_vector<U, A2> &o) { resize_raw(o.size()); assign_dev(o.begin(), o.size()); return *this; }

  template <class It>
  void assign(It first, It last) {
    if constexpr (detail::sys<It>::value == 2) {
      const auto n = static_cast<size_type>(last - first);
      resize_raw(n);
      assign_dev(first, n);
    } else if constexpr (detail::sys<It>::value == 0) {
      const auto n = static_cast<size_type>(last - first);
      resize_raw(n);
      T *d = d_;
      detail::for_n(cu2sycl::default_queue(), (long long)n, [=](long long i) mutable { d[i] = static_cast<T>(first[i]); });
      cu2sycl::default_queue().wait();
    } else {
      std::vector<T> h(first, last);
      resize_raw(h.size());
      assign_host(h.data(), h.size());
    }
  }
  void assign(size_type n, const T &v) { resize_raw(n); fill_with(v); }

  size_type size() const { return n_; }
  size_type capacity() const { return cap_; }
  size_type max_size() const { return std::numeric_limits<size_type>::max() / sizeof(T); }
  bool empty() const { return n_ == 0; }
  void reserve(size_type c) {
    if (c <= cap_) return;
    T *nd = static_cast<T *>(sycl::malloc_device(sizeof(T) * c, q()));
    if (n_) q().memcpy(nd, d_, sizeof(T) * n_).wait();
    if (d_) sycl::free(d_, q());
    d_ = nd;
    cap_ = c;
  }
  void resize(size_type n) { resize(n, T()); }
  void resize(size_type n, const T &v) {
    const size_type old = n_;
    if (n > cap_) reserve(std::max(n, cap_ * 2));
    n_ = n;
    if (n > old) {
      T *d = d_;
      detail::for_n(q(), (long long)(n - old), [=](long long i) mutable { d[old + i] = v; });
      q().wait();
    }
  }
  void clear() { n_ = 0; }
  void shrink_to_fit() {
    if (cap_ == n_) return;
    T *nd = n_ ? static_cast<T *>(sycl::malloc_device(sizeof(T) * n_, q())) : nullptr;
    if (n_) q().memcpy(nd, d_, sizeof(T) * n_).wait();
    if (d_) sycl::free(d_, q());
    d_ = nd;
    cap_ = n_;
  }
  void push_back(const T &v) {
    if (n_ == cap_) reserve(cap_ ? cap_ * 2 : 8);
    q().memcpy(d_ + n_, &v, sizeof(T)).wait();
    ++n_;
  }
  void pop_back() { if (n_) --n_; }
  void swap(device_vector &o) noexcept { std::swap(d_, o.d_); std::swap(n_, o.n_); std::swap(cap_, o.cap_); }

  iterator begin() { return iterator(d_); }
  iterator end() { return iterator(d_ + n_); }
  const_iterator begin() const { return const_iterator(d_); }
  const_iterator end() const { return const_iterator(d_ + n_); }
  const_iterator cbegin() const { return begin(); }
  const_iterator cend() const { return end(); }
  pointer data() { return pointer(d_); }
  const_pointer data() const { return const_pointer(d_); }
  reference operator[](size_type i) { return reference(d_ + i); }
  const_reference operator[](size_type i) const { return const_reference(d_ + i); }
  reference front() { return reference(d_); }
  reference back() { return reference(d_ + n_ - 1); }
  iterator erase(iterator first, iterator last) {
    const auto a = first - begin(), b = last - begin(), tail = (difference_type)n_ - b;
    if (tail > 0) {
      T *t = detail::tmp<T>(q(), tail);
      q().memcpy(t, d_ + b, sizeof(T) * tail);
      q().memcpy(d_ + a, t, sizeof(T) * tail).wait();
      sycl::free(t, q());
    }
    n_ -= (b - a);
    return begin() + a;
  }
  iterator erase(iterator pos) { return erase(pos, pos + 1); }

 private:
  static sycl::queue &q() { return cu2sycl::default_queue(); }
  void alloc(size_type n) {
    d_ = n ? static_cast<T *>(sycl::malloc_device(sizeof(T) * n, q())) : nullptr;
    n_ = cap_ = n;
  }
  void release() {
    if (d_) { q().wait(); sycl::free(d_, q()); }
    d_ = nullptr;
    n_ = cap_ = 0;
  }
  void resize_raw(size_type n) {
    if (n > cap_) { release(); alloc(n); }
    n_ = n;
  }
  void fill_with(const T &v) {
    T *d = d_;
    detail::for_n(q(), (long long)n_, [=](long long i) mutable { d[i] = v; });
    q().wait();
  }
  void copy_dev(const T *s, size_type n) {
    if (n) q().memcpy(d_, s, sizeof(T) * n).wait();
  }
  template <class U>
  void assign_host(const U *s, size_type n) {
    if (!n) return;
    if constexpr (std::is_same_v<std::remove_cv_t<U>, T>) {
      q().memcpy(d_, s, sizeof(T) * n).wait();
    } else {
      std::vector<T> h(s, s + n);
      q().memcpy(d_, h.data(), sizeof(T) * n).wait();
    }
  }
  template <class It>
  void assign_dev(It first, size_type n) {
    auto s = detail::lower(first);
    T *d = d_;
    if constexpr (std::is_pointer_v<decltype(s)> &&
                  std::is_same_v<std::remove_cv_t<std::remove_pointer_t<decltype(s)>>, T>) {
      if (n) q().memcpy(d, s, sizeof(T) * n).wait();
    } else {
      detail::for_n(q(), (long long)n, [=](long long i) mutable { d[i] = static_cast<T>(s[i]); });
      q().wait();
    }
  }

  T *d_ = nullptr;
  size_type n_ = 0, cap_ = 0;
  std::conditional_t<std::is_void_v<Alloc>, device_malloc_allocator<T>, Alloc> alloc_{};
};

template <class T, class Alloc>
class host_vector : public std::vector<T, Alloc> {
  using base = std::vector<T, Alloc>;

 public:
  using base::base;
  host_vector() = default;
  host_vector(const base &v) : base(v) {}
  host_vector(base &&v) : base(std::move(v)) {}
  template <class U, class A2>
  host_vector(const std::vector<U, A2> &v) : base(v.begin(), v.end()) {}
  template <class U, class A2>
  host_vector(const device_vector<U, A2> &d) : base(d.size()) { from_device(d); }
  template <class U, class A2>
  host_vector &operator=(const device_vector<U, A2> &d) { this->resize(d.size()); from_device(d); return *this; }
  host_vector &operator=(const base &v) { base::operator=(v); return *this; }

 private:
  template <class U, class A2>
  void from_device(const device_vector<U, A2> &d) {
    if (d.empty()) return;
    if constexpr (std::is_same_v<U, T>) {
      cu2sycl::default_queue().memcpy(this->data(), d.data().get(), sizeof(T) * d.size()).wait();
    } else {
      std::vector<U> t(d.size());
      cu2sycl::default_queue().memcpy(t.data(), d.data().get(), sizeof(U) * d.size()).wait();
      std::copy(t.begin(), t.end(), this->begin());
    }
  }
};

template <class T, class A> void swap(device_vector<T, A> &a, device_vector<T, A> &b) noexcept { a.swap(b); }

// ---------------------------------------------------------------------------
// algorithms
// ---------------------------------------------------------------------------
#define CU2SYCL_TP class P, std::enable_if_t<detail::is_policy<P>, int> = 0
#define CU2SYCL_NP(It) std::enable_if_t<!detail::is_policy<It>, int> = 0

namespace detail {
template <class It>
inline constexpr bool host_contig =
    std::is_pointer_v<It> ||
    std::is_same_v<It, typename std::vector<std::remove_cv_t<it_value_t<It>>>::iterator> ||
    std::is_same_v<It, typename std::vector<std::remove_cv_t<it_value_t<It>>>::const_iterator>;
template <class It>
auto *host_ptr(It it) {
  if constexpr (std::is_pointer_v<It>) return it;
  else return &*it;
}
}  // namespace detail

// -- for_each / transform / fill / sequence / tabulate ------------------------
template <CU2SYCL_TP, class It, class F>
It for_each_n(const P &p, It first, long long n, F f) {
  if constexpr (detail::is_dev<P>) {
    auto a = detail::lower(first);
    sycl::queue &q = detail::Q(p);
    detail::for_n(q, n, [=](long long i) mutable { f(a[i]); });
    detail::fin(p, q);
  } else {
    for (long long i = 0; i < n; ++i) f(first[i]);
  }
  return first + n;
}
template <class It, class F, CU2SYCL_NP(It)>
It for_each_n(It first, long long n, F f) { return for_each_n(detail::policy_for<It>(), first, n, f); }
template <CU2SYCL_TP, class It, class F>
It for_each(const P &p, It first, It last, F f) { return for_each_n(p, first, (long long)(last - first), f); }
template <class It, class F, CU2SYCL_NP(It)>
It for_each(It first, It last, F f) { return for_each(detail::policy_for<It>(), first, last, f); }

template <CU2SYCL_TP, class It, class Out, class F>
Out transform(const P &p, It first, It last, Out out, F f) {
  const long long n = last - first;
  if constexpr (detail::is_dev<P>) {
    auto a = detail::lower(first);
    auto o = detail::lower(out);
    sycl::queue &q = detail::Q(p);
    detail::for_n(q, n, [=](long long i) mutable { o[i] = f(a[i]); });
    detail::fin(p, q);
  } else {
    for (long long i = 0; i < n; ++i) out[i] = f(first[i]);
  }
  return out + n;
}
template <CU2SYCL_TP, class It1, class It2, class Out, class F>
Out transform(const P &p, It1 first1, It1 last1, It2 first2, Out out, F f) {
  const long long n = last1 - first1;
  if constexpr (detail::is_dev<P>) {
    auto a = detail::lower(first1);
    auto b = detail::lower(first2);
    auto o = detail::lower(out);
    sycl::queue &q = detail::Q(p);
    detail::for_n(q, n, [=](long long i) mutable { o[i] = f(a[i], b[i]); });
    detail::fin(p, q);
  } else {
    for (long long i = 0; i < n; ++i) out[i] = f(first1[i], first2[i]);
  }
  return out + n;
}
template <class It, class Out, class F, CU2SYCL_NP(It)>
Out transform(It first, It last, Out out, F f) { return transform(detail::policy_for<It, Out>(), first, last, out, f); }
template <class It1, class It2, class Out, class F, CU2SYCL_NP(It1)>
Out transform(It1 first1, It1 last1, It2 first2, Out out, F f) {
  return transform(detail::policy_for<It1, It2, Out>(), first1, last1, first2, out, f);
}

// transform_if(first, last, [stencil,] out, op, pred)
template <CU2SYCL_TP, class It, class Out, class F, class Pred>
Out transform_if(const P &p, It first, It last, Out out, F f, Pred pred) {
  const long long n = last - first;
  if constexpr (detail::is_dev<P>) {
    auto a = detail::lower(first);
    auto o = detail::lower(out);
    sycl::queue &q = detail::Q(p);
    detail::for_n(q, n, [=](long long i) mutable { if (pred(a[i])) o[i] = f(a[i]); });
    detail::fin(p, q);
  } else {
    for (long long i = 0; i < n; ++i) if (pred(first[i])) out[i] = f(first[i]);
  }
  return out + n;
}
template <class It, class Out, class F, class Pred, CU2SYCL_NP(It)>
Out transform_if(It first, It last, Out out, F f, Pred pred) {
  return transform_if(detail::policy_for<It, Out>(), first, last, out, f, pred);
}

template <CU2SYCL_TP, class It, class T>
It fill_n(const P &p, It first, long long n, const T &v) {
  if constexpr (detail::is_dev<P>) {
    auto o = detail::lower(first);
    sycl::queue &q = detail::Q(p);
    detail::for_n(q, n, [=](long long i) mutable { o[i] = v; });
    detail::fin(p, q);
  } else {
    for (long long i = 0; i < n; ++i) first[i] = v;
  }
  return first + n;
}
template <class It, class T, CU2SYCL_NP(It)>
It fill_n(It first, long long n, const T &v) { return fill_n(detail::policy_for<It>(), first, n, v); }
template <CU2SYCL_TP, class It, class T>
void fill(const P &p, It first, It last, const T &v) { fill_n(p, first, (long long)(last - first), v); }
template <class It, class T, CU2SYCL_NP(It)>
void fill(It first, It last, const T &v) { fill(detail::policy_for<It>(), first, last, v); }
template <class... A> auto uninitialized_fill(A &&...a) -> decltype(fill(std::forward<A>(a)...)) { return fill(std::forward<A>(a)...); }

template <CU2SYCL_TP, class It, class T, class S>
void sequence(const P &p, It first, It last, T init, S step) {
  const long long n = last - first;
  using V = detail::it_value_t<It>;
  if constexpr (detail::is_dev<P>) {
    auto o = detail::lower(first);
    sycl::queue &q = detail::Q(p);
    detail::for_n(q, n, [=](long long i) mutable { o[i] = static_cast<V>(init + static_cast<T>(i) * step); });
    detail::fin(p, q);
  } else {
    for (long long i = 0; i < n; ++i) first[i] = static_cast<V>(init + static_cast<T>(i) * step);
  }
}
template <CU2SYCL_TP, class It, class T>
void sequence(const P &p, It first, It last, T init) { sequence(p, first, last, init, T(1)); }
template <CU2SYCL_TP, class It>
void sequence(const P &p, It first, It last) {
  using V = detail::it_value_t<It>;
  sequence(p, first, last, V(0), V(1));
}
template <class It, CU2SYCL_NP(It)>
void sequence(It first, It last) { sequence(detail::policy_for<It>(), first, last); }
template <class It, class T, CU2SYCL_NP(It)>
void sequence(It first, It last, T init) { sequence(detail::policy_for<It>(), first, last, init); }
template <class It, class T, class S, CU2SYCL_NP(It)>
void sequence(It first, It last, T init, S step) { sequence(detail::policy_for<It>(), first, last, init, step); }

template <CU2SYCL_TP, class It, class F>
void tabulate(const P &p, It first, It last, F f) {
  const long long n = last - first;
  if constexpr (detail::is_dev<P>) {
    auto o = detail::lower(first);
    sycl::queue &q = detail::Q(p);
    detail::for_n(q, n, [=](long long i) mutable { o[i] = f(i); });
    detail::fin(p, q);
  } else {
    for (long long i = 0; i < n; ++i) first[i] = f(i);
  }
}
template <class It, class F, CU2SYCL_NP(It)>
void tabulate(It first, It last, F f) { tabulate(detail::policy_for<It>(), first, last, f); }

// -- copy ---------------------------------------------------------------------
template <CU2SYCL_TP, class It, class Out>
Out copy_n(const P &p, It first, long long n, Out out) {
  if (n <= 0) return out;
  constexpr int si = detail::sys<It>::value, so = detail::sys<Out>::value;
  using VI = std::remove_cv_t<detail::it_value_t<It>>;
  if constexpr (si == 2 && so == 1) {                       // device -> host
    sycl::queue &q = detail::is_dev<P> ? detail::Q(device_t(reinterpret_cast<const device_t &>(p))) : cu2sycl::default_queue();
    auto a = detail::lower(first);
    std::vector<VI> h(static_cast<std::size_t>(n));
    if constexpr (std::is_pointer_v<decltype(a)>) {
      q.memcpy(h.data(), a, sizeof(VI) * n).wait();
    } else {
      VI *t = detail::tmp<VI>(q, n);
      detail::for_n(q, n, [=](long long i) mutable { t[i] = a[i]; });
      q.memcpy(h.data(), t, sizeof(VI) * n).wait();
      detail::tmp_free(q, t);
    }
    for (long long i = 0; i < n; ++i) out[i] = h[i];
    return out + n;
  } else if constexpr (si != 2 && so == 2) {                 // host (or any) -> device
    sycl::queue &q = cu2sycl::default_queue();
    auto o = detail::lower(out);
    using VO = std::remove_cv_t<detail::it_value_t<Out>>;
    if constexpr (si == 0) {
      detail::for_n(q, n, [=](long long i) mutable { o[i] = first[i]; });
      q.wait();
    } else if constexpr (std::is_same_v<VI, VO> && detail::host_contig<It> && std::is_pointer_v<decltype(o)>) {
      q.memcpy(o, detail::host_ptr(first), sizeof(VO) * n).wait();
    } else {
      std::vector<VO> h(static_cast<std::size_t>(n));
      for (long long i = 0; i < n; ++i) h[i] = static_cast<VO>(first[i]);
      if constexpr (std::is_pointer_v<decltype(o)>) {
        q.memcpy(o, h.data(), sizeof(VO) * n).wait();
      } else {
        VO *t = detail::tmp<VO>(q, n);
        q.memcpy(t, h.data(), sizeof(VO) * n);
        detail::for_n(q, n, [=](long long i) mutable { o[i] = t[i]; });
        q.wait();
        detail::tmp_free(q, t);
      }
    }
    return out + n;
  } else if constexpr (detail::is_dev<P> || si == 2 || so == 2) {   // device -> device
    sycl::queue &q = detail::is_dev<P> ? detail::Q(reinterpret_cast<const device_t &>(p)) : cu2sycl::default_queue();
    auto a = detail::lower(first);
    auto o = detail::lower(out);
    if constexpr (std::is_pointer_v<decltype(a)> && std::is_pointer_v<decltype(o)> &&
                  std::is_same_v<std::remove_cv_t<std::remove_pointer_t<decltype(a)>>,
                                 std::remove_cv_t<std::remove_pointer_t<decltype(o)>>>) {
      q.memcpy(o, a, sizeof(VI) * n);
    } else {
      detail::for_n(q, n, [=](long long i) mutable { o[i] = a[i]; });
    }
    if constexpr (detail::is_dev<P>) detail::fin(reinterpret_cast<const device_t &>(p), q);
    else q.wait();
    return out + n;
  } else {
    for (long long i = 0; i < n; ++i) out[i] = first[i];
    return out + n;
  }
}
template <class It, class Out, CU2SYCL_NP(It)>
Out copy_n(It first, long long n, Out out) { return copy_n(detail::policy_for<It, Out>(), first, n, out); }
template <CU2SYCL_TP, class It, class Out>
Out copy(const P &p, It first, It last, Out out) { return copy_n(p, first, (long long)(last - first), out); }
template <class It, class Out, CU2SYCL_NP(It)>
Out copy(It first, It last, Out out) { return copy_n(detail::policy_for<It, Out>(), first, (long long)(last - first), out); }
template <class... A> auto uninitialized_copy(A &&...a) -> decltype(copy(std::forward<A>(a)...)) { return copy(std::forward<A>(a)...); }

// -- gather / scatter / replace -------------------------------------------------
template <CU2SYCL_TP, class MapIt, class It, class Out>
Out gather(const P &p, MapIt mfirst, MapIt mlast, It in, Out out) {
  const long long n = mlast - mfirst;
  if constexpr (detail::is_dev<P>) {
    auto m = detail::lower(mfirst);
    auto a = detail::lower(in);
    auto o = detail::lower(out);
    sycl::queue &q = detail::Q(p);
    detail::for_n(q, n, [=](long long i) mutable { o[i] = a[m[i]]; });
    detail::fin(p, q);
  } else {
    for (long long i = 0; i < n; ++i) out[i] = in[mfirst[i]];
  }
  return out + n;
}
template <class MapIt, class It, class Out, CU2SYCL_NP(MapIt)>
Out gather(MapIt mfirst, MapIt mlast, It in, Out out) {
  return gather(detail::policy_for<MapIt, It, Out>(), mfirst, mlast, in, out);
}
template <CU2SYCL_TP, class It, class MapIt, class Out>
void scatter(const P &p, It first, It last, MapIt map, Out out) {
  const long long n = last - first;
  if constexpr (detail::is_dev<P>) {
    auto a = detail::lower(first);
    auto m = detail::lower(map);
    auto o = detail::lower(out);
    sycl::queue &q = detail::Q(p);
    detail::for_n(q, n, [=](long long i) mutable { o[m[i]] = a[i]; });
    detail::fin(p, q);
  } else {
    for (long long i = 0; i < n; ++i) out[map[i]] = first[i];
  }
}
template <class It, class MapIt, class Out, CU2SYCL_NP(It)>
void scatter(It first, It last, MapIt map, Out out) { scatter(detail::policy_for<It, MapIt, Out>(), first, last, map, out); }
template <CU2SYCL_TP, class It, class MapIt, class StIt, class Out>
void scatter_if(const P &p, It first, It last, MapIt map, StIt st, Out out) {
  const long long n = last - first;
  if constexpr (detail::is_dev<P>) {
    auto a = detail::lower(first);
    auto m = detail::lower(map);
    auto s = detail::lower(st);
    auto o = detail::lower(out);
    sycl::queue &q = detail::Q(p);
    detail::for_n(q, n, [=](long long i) mutable { if (s[i]) o[m[i]] = a[i]; });
    detail::fin(p, q);
  } else {
    for (long long i = 0; i < n; ++i) if (st[i]) out[map[i]] = first[i];
  }
}
template <class It, class MapIt, class StIt, class Out, CU2SYCL_NP(It)>
void scatter_if(It first, It last, MapIt map, StIt st, Out out) {
  scatter_if(detail::policy_for<It, MapIt, StIt, Out>(), first, last, map, st, out);
}

template <CU2SYCL_TP, class It, class Pred, class T>
void replace_if(const P &p, It first, It last, Pred pred, const T &nv) {
  const long long n = last - first;
  if constexpr (detail::is_dev<P>) {
    auto a = detail::lower(first);
    sycl::queue &q = detail::Q(p);
    detail::for_n(q, n, [=](long long i) mutable { if (pred(a[i])) a[i] = nv; });
    detail::fin(p, q);
  } else {
    for (long long i = 0; i < n; ++i) if (pred(first[i])) first[i] = nv;
  }
}
template <CU2SYCL_TP, class It, class StIt, class Pred, class T>
void replace_if(const P &p, It first, It last, StIt st, Pred pred, const T &nv) {
  const long long n = last - first;
  if constexpr (detail::is_dev<P>) {
    auto a = detail::lower(first);
    auto s = detail::lower(st);
    sycl::queue &q = detail::Q(p);
    detail::for_n(q, n, [=](long long i) mutable { if (pred(s[i])) a[i] = nv; });
    detail::fin(p, q);
  } else {
    for (long long i = 0; i < n; ++i) if (pred(st[i])) first[i] = nv;
  }
}
template <class It, class Pred, class T, CU2SYCL_NP(It)>
void replace_if(It first, It last, Pred pred, const T &nv) { replace_if(detail::policy_for<It>(), first, last, pred, nv); }
template <class It, class StIt, class Pred, class T, CU2SYCL_NP(It)>
void replace_if(It first, It last, StIt st, Pred pred, const T &nv) {
  replace_if(detail::policy_for<It, StIt>(), first, last, st, pred, nv);
}
template <CU2SYCL_TP, class It, class T>
void replace(const P &p, It first, It last, const T &ov, const T &nv) {
  replace_if(p, first, last, [=](const auto &x) mutable { return x == ov; }, nv);
}
template <class It, class T, CU2SYCL_NP(It)>
void replace(It first, It last, const T &ov, const T &nv) { replace(detail::policy_for<It>(), first, last, ov, nv); }

// -- reductions -------------------------------------------------------------------
template <CU2SYCL_TP, class It, class T, class Op>
T reduce(const P &p, It first, It last, T init, Op op) {
  const long long n = last - first;
  if constexpr (detail::is_dev<P>) {
    auto a = detail::lower(first);
    return detail::reduce_n<T>(detail::Q(p), n, [=](long long i) mutable { return a[i]; }, init, op);
  } else {
    T v = init;
    for (long long i = 0; i < n; ++i) v = op(v, first[i]);
    return v;
  }
}
template <CU2SYCL_TP, class It, class T>
T reduce(const P &p, It first, It last, T init) { return reduce(p, first, last, init, plus<T>()); }
template <CU2SYCL_TP, class It>
detail::it_value_t<It> reduce(const P &p, It first, It last) {
  using V = detail::it_value_t<It>;
  return reduce(p, first, last, V(), plus<V>());
}
template <class It, CU2SYCL_NP(It)>
detail::it_value_t<It> reduce(It first, It last) { return reduce(detail::policy_for<It>(), first, last); }
template <class It, class T, CU2SYCL_NP(It)>
T reduce(It first, It last, T init) { return reduce(detail::policy_for<It>(), first, last, init); }
template <class It, class T, class Op, CU2SYCL_NP(It)>
T reduce(It first, It last, T init, Op op) { return reduce(detail::policy_for<It>(), first, last, init, op); }

template <CU2SYCL_TP, class It, class UOp, class T, class BOp>
T transform_reduce(const P &p, It first, It last, UOp u, T init, BOp b) {
  return reduce(p, make_transform_iterator(first, u), make_transform_iterator(last, u), init, b);
}
template <class It, class UOp, class T, class BOp, CU2SYCL_NP(It)>
T transform_reduce(It first, It last, UOp u, T init, BOp b) {
  return transform_reduce(detail::policy_for<It>(), first, last, u, init, b);
}

template <CU2SYCL_TP, class It1, class It2, class T, class Op1, class Op2>
T inner_product(const P &p, It1 first1, It1 last1, It2 first2, T init, Op1 op1, Op2 op2) {
  const long long n = last1 - first1;
  if constexpr (detail::is_dev<P>) {
    auto a = detail::lower(first1);
    auto b = detail::lower(first2);
    return detail::reduce_n<T>(detail::Q(p), n, [=](long long i) mutable { return op2(a[i], b[i]); }, init, op1);
  } else {
    T v = init;
    for (long long i = 0; i < n; ++i) v = op1(v, op2(first1[i], first2[i]));
    return v;
  }
}
template <CU2SYCL_TP, class It1, class It2, class T>
T inner_product(const P &p, It1 first1, It1 last1, It2 first2, T init) {
  return inner_product(p, first1, last1, first2, init, plus<T>(), multiplies<T>());
}
template <class It1, class It2, class T, CU2SYCL_NP(It1)>
T inner_product(It1 first1, It1 last1, It2 first2, T init) {
  return inner_product(detail::policy_for<It1, It2>(), first1, last1, first2, init);
}
template <class It1, class It2, class T, class Op1, class Op2, CU2SYCL_NP(It1)>
T inner_product(It1 first1, It1 last1, It2 first2, T init, Op1 op1, Op2 op2) {
  return inner_product(detail::policy_for<It1, It2>(), first1, last1, first2, init, op1, op2);
}

template <CU2SYCL_TP, class It, class Pred>
std::ptrdiff_t count_if(const P &p, It first, It last, Pred pred) {
  const long long n = last - first;
  if constexpr (detail::is_dev<P>) {
    auto a = detail::lower(first);
    return (std::ptrdiff_t)detail::reduce_n<long long>(
        detail::Q(p), n, [=](long long i) mutable { return pred(a[i]) ? 1LL : 0LL; }, 0LL, plus<long long>());
  } else {
    std::ptrdiff_t c = 0;
    for (long long i = 0; i < n; ++i) c += pred(first[i]) ? 1 : 0;
    return c;
  }
}
template <class It, class Pred, CU2SYCL_NP(It)>
std::ptrdiff_t count_if(It first, It last, Pred pred) { return count_if(detail::policy_for<It>(), first, last, pred); }
template <CU2SYCL_TP, class It, class T>
std::ptrdiff_t count(const P &p, It first, It last, const T &v) {
  return count_if(p, first, last, [=](const auto &x) mutable { return x == v; });
}
template <class It, class T, CU2SYCL_NP(It)>
std::ptrdiff_t count(It first, It last, const T &v) { return count(detail::policy_for<It>(), first, last, v); }

template <CU2SYCL_TP, class It, class Pred>
It find_if(const P &p, It first, It last, Pred pred) {
  const long long n = last - first;
  if constexpr (detail::is_dev<P>) {
    auto a = detail::lower(first);
    const long long k = detail::reduce_n<long long>(
        detail::Q(p), n, [=](long long i) mutable { return pred(a[i]) ? i : n; }, n, minimum<long long>());
    return first + k;
  } else {
    for (long long i = 0; i < n; ++i) if (pred(first[i])) return first + i;
    return last;
  }
}
template <class It, class Pred, CU2SYCL_NP(It)>
It find_if(It first, It last, Pred pred) { return find_if(detail::policy_for<It>(), first, last, pred); }
template <CU2SYCL_TP, class It, class T>
It find(const P &p, It first, It last, const T &v) { return find_if(p, first, last, [=](const auto &x) mutable { return x == v; }); }
template <class It, class T, CU2SYCL_NP(It)>
It find(It first, It last, const T &v) { return find(detail::policy_for<It>(), first, last, v); }
template <CU2SYCL_TP, class It, class Pred>
It find_if_not(const P &p, It first, It last, Pred pred) {
  return find_if(p, first, last, [=](const auto &x) mutable { return !pred(x); });
}
template <class It, class Pred, CU2SYCL_NP(It)>
It find_if_not(It first, It last, Pred pred) { return find_if_not(detail::policy_for<It>(), first, last, pred); }
template <CU2SYCL_TP, class It, class Pred>
bool any_of(const P &p, It first, It last, Pred pred) { return find_if(p, first, last, pred) != last; }
template <CU2SYCL_TP, class It, class Pred>
bool all_of(const P &p, It first, It last, Pred pred) { return find_if_not(p, first, last, pred) == last; }
template <CU2SYCL_TP, class It, class Pred>
bool none_of(const P &p, It first, It last, Pred pred) { return find_if(p, first, last, pred) == last; }
template <class It, class Pred, CU2SYCL_NP(It)>
bool any_of(It first, It last, Pred pred) { return any_of(detail::policy_for<It>(), first, last, pred); }
template <class It, class Pred, CU2SYCL_NP(It)>
bool all_of(It first, It last, Pred pred) { return all_of(detail::policy_for<It>(), first, last, pred); }
template <class It, class Pred, CU2SYCL_NP(It)>
bool none_of(It first, It last, Pred pred) { return none_of(detail::policy_for<It>(), first, last, pred); }

// min / max / minmax: the first smallest and the first largest element.  The
// device versions reduce (index, value) pairs, so no element is read twice.
namespace detail {
template <class V> struct ext_iv {
  long long i;
  int has;
  V v;
};
// pick the better of two candidates; ties go to the smaller index (commutative)
template <bool MAX, class V, class Comp>
inline ext_iv<V> ext_pick(const ext_iv<V> &x, const ext_iv<V> &y, Comp &comp) {
  if (!x.has) return y;
  if (!y.has) return x;
  const bool yb = MAX ? comp(x.v, y.v) : comp(y.v, x.v);
  const bool xb = MAX ? comp(y.v, x.v) : comp(x.v, y.v);
  if (yb) return y;
  if (xb) return x;
  return x.i < y.i ? x : y;
}
template <bool MAX, class P, class It, class Comp>
long long ext_index(const P &p, It first, long long n, Comp comp) {
  auto a = lower(first);
  using V = std::remove_cv_t<it_value_t<It>>;
  using IV = ext_iv<V>;
  const IV r = reduce_n<IV>(
      Q(p), n, [=](long long i) mutable { return IV{i, 1, static_cast<V>(a[i])}; }, IV{0, 0, V()},
      [=](const IV &x, const IV &y) mutable { return ext_pick<MAX>(x, y, comp); });
  return r.i;
}
template <class V> struct ext_mm {
  ext_iv<V> lo, hi;
};
}  // namespace detail

template <CU2SYCL_TP, class It, class Comp>
It min_element(const P &p, It first, It last, Comp comp) {
  const long long n = last - first;
  if (n <= 0) return last;
  if constexpr (detail::is_dev<P>) {
    return first + detail::ext_index<false>(p, first, n, comp);
  } else {
    long long b = 0;
    for (long long i = 1; i < n; ++i) if (comp(first[i], first[b])) b = i;
    return first + b;
  }
}
template <CU2SYCL_TP, class It, class Comp>
It max_element(const P &p, It first, It last, Comp comp) {
  const long long n = last - first;
  if (n <= 0) return last;
  if constexpr (detail::is_dev<P>) {
    return first + detail::ext_index<true>(p, first, n, comp);
  } else {
    long long b = 0;
    for (long long i = 1; i < n; ++i) if (comp(first[b], first[i])) b = i;
    return first + b;
  }
}
template <CU2SYCL_TP, class It, class Comp>
pair<It, It> minmax_element(const P &p, It first, It last, Comp comp) {
  const long long n = last - first;
  if (n <= 0) return {last, last};
  if constexpr (detail::is_dev<P>) {
    auto a = detail::lower(first);
    using V = std::remove_cv_t<detail::it_value_t<It>>;
    using IV = detail::ext_iv<V>;
    using MM = detail::ext_mm<V>;
    const MM r = detail::reduce_n<MM>(
        detail::Q(p), n,
        [=](long long i) mutable {
          const IV x{i, 1, static_cast<V>(a[i])};
          return MM{x, x};
        },
        MM{IV{0, 0, V()}, IV{0, 0, V()}},
        [=](const MM &x, const MM &y) mutable {
          return MM{detail::ext_pick<false>(x.lo, y.lo, comp), detail::ext_pick<true>(x.hi, y.hi, comp)};
        });
    return {first + r.lo.i, first + r.hi.i};
  } else {
    long long lo = 0, hi = 0;
    for (long long i = 1; i < n; ++i) {
      if (comp(first[i], first[lo])) lo = i;
      if (comp(first[hi], first[i])) hi = i;
    }
    return {first + lo, first + hi};
  }
}
template <CU2SYCL_TP, class It>
It min_element(const P &p, It first, It last) { return min_element(p, first, last, less<detail::it_value_t<It>>()); }
template <CU2SYCL_TP, class It>
It max_element(const P &p, It first, It last) { return max_element(p, first, last, less<detail::it_value_t<It>>()); }
template <CU2SYCL_TP, class It>
pair<It, It> minmax_element(const P &p, It first, It last) {
  return minmax_element(p, first, last, less<detail::it_value_t<It>>());
}
template <class It, CU2SYCL_NP(It)>
It min_element(It first, It last) { return min_element(detail::policy_for<It>(), first, last); }
template <class It, CU2SYCL_NP(It)>
It max_element(It first, It last) { return max_element(detail::policy_for<It>(), first, last); }
template <class It, CU2SYCL_NP(It)>
pair<It, It> minmax_element(It first, It last) { return minmax_element(detail::policy_for<It>(), first, last); }
template <class It, class Comp, CU2SYCL_NP(It)>
It min_element(It first, It last, Comp c) { return min_element(detail::policy_for<It>(), first, last, c); }
template <class It, class Comp, CU2SYCL_NP(It)>
It max_element(It first, It last, Comp c) { return max_element(detail::policy_for<It>(), first, last, c); }
template <class It, class Comp, CU2SYCL_NP(It)>
pair<It, It> minmax_element(It first, It last, Comp c) { return minmax_element(detail::policy_for<It>(), first, last, c); }

template <CU2SYCL_TP, class It1, class It2, class Pred>
bool equal(const P &p, It1 first1, It1 last1, It2 first2, Pred pred) {
  const long long n = last1 - first1;
  if constexpr (detail::is_dev<P>) {
    auto a = detail::lower(first1);
    auto b = detail::lower(first2);
    return detail::reduce_n<long long>(
               detail::Q(p), n, [=](long long i) mutable { return pred(a[i], b[i]) ? 0LL : 1LL; }, 0LL, plus<long long>()) == 0;
  } else {
    for (long long i = 0; i < n; ++i) if (!pred(first1[i], first2[i])) return false;
    return true;
  }
}
template <CU2SYCL_TP, class It1, class It2>
bool equal(const P &p, It1 first1, It1 last1, It2 first2) {
  return equal(p, first1, last1, first2, [](const auto &x, const auto &y) { return x == y; });
}
template <class It1, class It2, CU2SYCL_NP(It1)>
bool equal(It1 first1, It1 last1, It2 first2) { return equal(detail::policy_for<It1, It2>(), first1, last1, first2); }
template <class It1, class It2, class Pred, CU2SYCL_NP(It1)>
bool equal(It1 first1, It1 last1, It2 first2, Pred pred) {
  return equal(detail::policy_for<It1, It2>(), first1, last1, first2, pred);
}

template <CU2SYCL_TP, class It, class Comp>
bool is_sorted(const P &p, It first, It last, Comp comp) {
  const long long n = last - first;
  if (n < 2) return true;
  if constexpr (detail::is_dev<P>) {
    auto a = detail::lower(first);
    return detail::reduce_n<long long>(
               detail::Q(p), n - 1, [=](long long i) mutable { return comp(a[i + 1], a[i]) ? 1LL : 0LL; }, 0LL,
               plus<long long>()) == 0;
  } else {
    for (long long i = 0; i + 1 < n; ++i) if (comp(first[i + 1], first[i])) return false;
    return true;
  }
}
template <CU2SYCL_TP, class It>
bool is_sorted(const P &p, It first, It last) { return is_sorted(p, first, last, less<detail::it_value_t<It>>()); }
template <class It, CU2SYCL_NP(It)>
bool is_sorted(It first, It last) { return is_sorted(detail::policy_for<It>(), first, last); }
template <class It, class Comp, CU2SYCL_NP(It)>
bool is_sorted(It first, It last, Comp comp) { return is_sorted(detail::policy_for<It>(), first, last, comp); }

// -- scans ------------------------------------------------------------------------
namespace detail {
template <class Op, class A> struct scan_kind { static constexpr cub::detail::op_kind value = cub::detail::op_kind::other; };
template <class A> struct scan_kind<plus<A>, A> { static constexpr cub::detail::op_kind value = cub::detail::op_kind::sum; };
template <class A> struct scan_kind<plus<void>, A> { static constexpr cub::detail::op_kind value = cub::detail::op_kind::sum; };
template <class A> struct scan_kind<std::plus<A>, A> { static constexpr cub::detail::op_kind value = cub::detail::op_kind::sum; };
template <class A> struct scan_kind<std::plus<void>, A> { static constexpr cub::detail::op_kind value = cub::detail::op_kind::sum; };
template <class A> struct scan_kind<maximum<A>, A> { static constexpr cub::detail::op_kind value = cub::detail::op_kind::max; };
template <class A> struct scan_kind<maximum<void>, A> { static constexpr cub::detail::op_kind value = cub::detail::op_kind::max; };
template <class A> struct scan_kind<minimum<A>, A> { static constexpr cub::detail::op_kind value = cub::detail::op_kind::min; };
template <class A> struct scan_kind<minimum<void>, A> { static constexpr cub::detail::op_kind value = cub::detail::op_kind::min; };

template <class P, class It, class Out, class A, class Op>
Out scan_any(const P &p, It first, It last, Out out, Op op, bool incl, bool has_init, A init) {
  const long long n = last - first;
  if (n <= 0) return out;
  if constexpr (is_dev<P>) {
    auto a = lower(first);
    auto o = lower(out);
    sycl::queue &q = Q(p);
    constexpr cub::detail::op_kind K = scan_kind<Op, A>::value;
    if constexpr (K != cub::detail::op_kind::other && std::is_arithmetic_v<A> && !std::is_same_v<A, bool> &&
                  std::is_same_v<std::remove_cv_t<it_value_t<It>>, A>) {
      // plus / maximum / minimum on arithmetic values: cub.hpp's group-scan path
      std::size_t bytes = 0;
      sycl::queue *qp = &q;
      auto run = [&](void *t) {
        if (incl) cub::detail::scan<K, true>(t, bytes, a, o, n, init, has_init, qp);
        else cub::detail::scan<K, false>(t, bytes, a, o, n, init, has_init, qp);
      };
      run(nullptr);
      void *t = tmp_bytes(q, bytes ? bytes : 1);
      run(t);
      q.wait();
      tmp_free(q, t);
    } else {
      scan_n<A>(q, n, [=](long long i) mutable { return a[i]; }, [=](long long i, const A &v) mutable { o[i] = v; }, op,
                incl, has_init, init);
    }
  } else {
    std::vector<A> tmpv;
    tmpv.reserve(static_cast<std::size_t>(n));
    bool hc = has_init;
    alignas(A) unsigned char buf[sizeof(A)];
    A *carry = reinterpret_cast<A *>(buf);
    if (hc) new (carry) A(init);
    for (long long i = 0; i < n; ++i) {
      const A x = static_cast<A>(first[i]);
      if (incl) {
        if (hc) *carry = op(*carry, x);
        else { new (carry) A(x); hc = true; }
        tmpv.push_back(*carry);
      } else {
        tmpv.push_back(*carry);
        *carry = op(*carry, x);
      }
    }
    for (long long i = 0; i < n; ++i) out[i] = tmpv[static_cast<std::size_t>(i)];
  }
  return out + n;
}
}  // namespace detail

template <CU2SYCL_TP, class It, class Out, class Op>
Out inclusive_scan(const P &p, It first, It last, Out out, Op op) {
  using A = detail::it_value_t<It>;
  return detail::scan_any(p, first, last, out, op, true, false, A());
}
template <CU2SYCL_TP, class It, class Out>
Out inclusive_scan(const P &p, It first, It last, Out out) {
  return inclusive_scan(p, first, last, out, plus<detail::it_value_t<It>>());
}
template <CU2SYCL_TP, class It, class Out, class T, class Op>
Out inclusive_scan(const P &p, It first, It last, Out out, T init, Op op) {
  return detail::scan_any(p, first, last, out, op, true, true, init);
}
template <class It, class Out, CU2SYCL_NP(It)>
Out inclusive_scan(It first, It last, Out out) { return inclusive_scan(detail::policy_for<It, Out>(), first, last, out); }
template <class It, class Out, class Op, CU2SYCL_NP(It)>
Out inclusive_scan(It first, It last, Out out, Op op) {
  return inclusive_scan(detail::policy_for<It, Out>(), first, last, out, op);
}
template <CU2SYCL_TP, class It, class Out, class T, class Op>
Out exclusive_scan(const P &p, It first, It last, Out out, T init, Op op) {
  return detail::scan_any(p, first, last, out, op, false, true, init);
}
template <CU2SYCL_TP, class It, class Out, class T>
Out exclusive_scan(const P &p, It first, It last, Out out, T init) {
  return exclusive_scan(p, first, last, out, init, plus<T>());
}
template <CU2SYCL_TP, class It, class Out>
Out exclusive_scan(const P &p, It first, It last, Out out) {
  using V = detail::it_value_t<It>;
  return exclusive_scan(p, first, last, out, V(), plus<V>());
}
template <class It, class Out, CU2SYCL_NP(It)>
Out exclusive_scan(It first, It last, Out out) { return exclusive_scan(detail::policy_for<It, Out>(), first, last, out); }
template <class It, class Out, class T, CU2SYCL_NP(It)>
Out exclusive_scan(It first, It last, Out out, T init) {
  return exclusive_scan(detail::policy_for<It, Out>(), first, last, out, init);
}
template <class It, class Out, class T, class Op, CU2SYCL_NP(It)>
Out exclusive_scan(It first, It last, Out out, T init, Op op) {
  return exclusive_scan(detail::policy_for<It, Out>(), first, last, out, init, op);
}
template <CU2SYCL_TP, class It, class Out, class UOp, class BOp>
Out transform_inclusive_scan(const P &p, It first, It last, Out out, UOp u, BOp b) {
  return inclusive_scan(p, make_transform_iterator(first, u), make_transform_iterator(last, u), out, b);
}
template <class It, class Out, class UOp, class BOp, CU2SYCL_NP(It)>
Out transform_inclusive_scan(It first, It last, Out out, UOp u, BOp b) {
  return transform_inclusive_scan(detail::policy_for<It, Out>(), first, last, out, u, b);
}
template <CU2SYCL_TP, class It, class Out, class UOp, class T, class BOp>
Out transform_exclusive_scan(const P &p, It first, It last, Out out, UOp u, T init, BOp b) {
  return exclusive_scan(p, make_transform_iterator(first, u), make_transform_iterator(last, u), out, init, b);
}
template <class It, class Out, class UOp, class T, class BOp, CU2SYCL_NP(It)>
Out transform_exclusive_scan(It first, It last, Out out, UOp u, T init, BOp b) {
  return transform_exclusive_scan(detail::policy_for<It, Out>(), first, last, out, u, init, b);
}

template <CU2SYCL_TP, class It, class Out, class Op>
Out adjacent_difference(const P &p, It first, It last, Out out, Op op) {
  const long long n = last - first;
  if (n <= 0) return out;
  using V = detail::it_value_t<It>;
  if constexpr (detail::is_dev<P>) {
    auto a = detail::lower(first);
    auto o = detail::lower(out);
    sycl::queue &q = detail::Q(p);
    V *t = detail::tmp<V>(q, n);
    detail::for_n(q, n, [=](long long i) mutable { t[i] = i == 0 ? V(a[0]) : V(op(a[i], a[i - 1])); });
    detail::for_n(q, n, [=](long long i) mutable { o[i] = t[i]; });
    q.wait();
    detail::tmp_free(q, t);
  } else {
    std::vector<V> t(static_cast<std::size_t>(n));
    t[0] = first[0];
    for (long long i = 1; i < n; ++i) t[i] = op(first[i], first[i - 1]);
    for (long long i = 0; i < n; ++i) out[i] = t[i];
  }
  return out + n;
}
template <CU2SYCL_TP, class It, class Out>
Out adjacent_difference(const P &p, It first, It last, Out out) {
  return adjacent_difference(p, first, last, out, minus<detail::it_value_t<It>>());
}
template <class It, class Out, CU2SYCL_NP(It)>
Out adjacent_difference(It first, It last, Out out) { return adjacent_difference(detail::policy_for<It, Out>(), first, last, out); }
template <class It, class Out, class Op, CU2SYCL_NP(It)>
Out adjacent_difference(It first, It last, Out out, Op op) {
  return adjacent_difference(detail::policy_for<It, Out>(), first, last, out, op);
}

// -- compaction: copy_if / remove_if / unique / reduce_by_key ----------------------
template <CU2SYCL_TP, class It, class StIt, class Out, class Pred>
Out copy_if(const P &p, It first, It last, StIt st, Out out, Pred pred) {
  const long long n = last - first;
  if constexpr (detail::is_dev<P>) {
    auto a = detail::lower(first);
    auto s = detail::lower(st);
    auto o = detail::lower(out);
    sycl::queue &q = detail::Q(p);
    const long long c = detail::compact_n(q, n, [=](long long i) mutable { return (bool)pred(s[i]); },
                                          [=](long long i, long long k) mutable { o[k] = a[i]; });
    q.wait();
    return out + c;
  } else {
    long long k = 0;
    for (long long i = 0; i < n; ++i) if (pred(st[i])) out[k++] = first[i];
    return out + k;
  }
}
template <CU2SYCL_TP, class It, class Out, class Pred>
Out copy_if(const P &p, It first, It last, Out out, Pred pred) { return copy_if(p, first, last, first, out, pred); }
template <class It, class Out, class Pred, CU2SYCL_NP(It)>
Out copy_if(It first, It last, Out out, Pred pred) { return copy_if(detail::policy_for<It, Out>(), first, last, out, pred); }
template <class It, class StIt, class Out, class Pred, CU2SYCL_NP(It)>
Out copy_if(It first, It last, StIt st, Out out, Pred pred) {
  return copy_if(detail::policy_for<It, StIt, Out>(), first, last, st, out, pred);
}
template <CU2SYCL_TP, class It, class Out, class Pred>
Out remove_copy_if(const P &p, It first, It last, Out out, Pred pred) {
  return copy_if(p, first, last, out, [=](const auto &x) mutable { return !pred(x); });
}
template <class It, class Out, class Pred, CU2SYCL_NP(It)>
Out remove_copy_if(It first, It last, Out out, Pred pred) {
  return remove_copy_if(detail::policy_for<It, Out>(), first, last, out, pred);
}
template <CU2SYCL_TP, class It, class Out, class T>
Out remove_copy(const P &p, It first, It last, Out out, const T &v) {
  return copy_if(p, first, last, out, [=](const auto &x) mutable { return !(x == v); });
}
template <class It, class Out, class T, CU2SYCL_NP(It)>
Out remove_copy(It first, It last, Out out, const T &v) { return remove_copy(detail::policy_for<It, Out>(), first, last, out, v); }

namespace detail {
// in-place compaction of [first, last) keeping the elements with keep(i)
template <class P, class It, class Keep>
It compact_inplace(const P &p, It first, It last, Keep keep) {
  const long long n = last - first;
  if (n <= 0) return first;
  using V = std::remove_cv_t<it_value_t<It>>;
  if constexpr (is_dev<P>) {
    auto a = lower(first);
    sycl::queue &q = Q(p);
    V *t = tmp<V>(q, n);
    const long long c = compact_n(q, n, keep, [=](long long i, long long k) mutable { t[k] = a[i]; });
    for_n(q, c, [=](long long i) mutable { a[i] = t[i]; });
    q.wait();
    tmp_free(q, t);
    return first + c;
  } else {
    std::vector<V> t;
    for (long long i = 0; i < n; ++i) if (keep(i)) t.push_back(first[i]);
    for (std::size_t i = 0; i < t.size(); ++i) first[i] = t[i];
    return first + (long long)t.size();
  }
}
}  // namespace detail

template <CU2SYCL_TP, class It, class Pred>
It remove_if(const P &p, It first, It last, Pred pred) {
  if constexpr (detail::is_dev<P>) {
    auto a = detail::lower(first);
    return detail::compact_inplace(p, first, last, [=](long long i) mutable { return !pred(a[i]); });
  } else {
    return detail::compact_inplace(p, first, last, [&](long long i) { return !pred(first[i]); });
  }
}
template <CU2SYCL_TP, class It, class StIt, class Pred>
It remove_if(const P &p, It first, It last, StIt st, Pred pred) {
  if constexpr (detail::is_dev<P>) {
    auto s = detail::lower(st);
    return detail::compact_inplace(p, first, last, [=](long long i) mutable { return !pred(s[i]); });
  } else {
    return detail::compact_inplace(p, first, last, [&](long long i) { return !pred(st[i]); });
  }
}
template <class It, class Pred, CU2SYCL_NP(It)>
It remove_if(It first, It last, Pred pred) { return remove_if(detail::policy_for<It>(), first, last, pred); }
template <class It, class StIt, class Pred, CU2SYCL_NP(It)>
It remove_if(It first, It last, StIt st, Pred pred) { return remove_if(detail::policy_for<It, StIt>(), first, last, st, pred); }
template <CU2SYCL_TP, class It, class T>
It remove(const P &p, It first, It last, const T &v) { return remove_if(p, first, last, [=](const auto &x) mutable { return x == v; }); }
template <class It, class T, CU2SYCL_NP(It)>
It remove(It first, It last, const T &v) { return remove(detail::policy_for<It>(), first, last, v); }

template <CU2SYCL_TP, class It, class Pred>
It unique(const P &p, It first, It last, Pred pred) {
  if constexpr (detail::is_dev<P>) {
    auto a = detail::lower(first);
    return detail::compact_inplace(p, first, last, [=](long long i) mutable { return i == 0 || !pred(a[i - 1], a[i]); });
  } else {
    return detail::compact_inplace(p, first, last, [&](long long i) { return i == 0 || !pred(first[i - 1], first[i]); });
  }
}
template <CU2SYCL_TP, class It>
It unique(const P &p, It first, It last) {
  return unique(p, first, last, equal_to<detail::it_value_t<It>>());
}
template <class It, CU2SYCL_NP(It)>
It unique(It first, It last) { return unique(detail::policy_for<It>(), first, last); }
template <class It, class Pred, CU2SYCL_NP(It)>
It unique(It first, It last, Pred pred) { return unique(detail::policy_for<It>(), first, last, pred); }

template <CU2SYCL_TP, class KIt, class VIt, class Pred>
pair<KIt, VIt> unique_by_key(const P &p, KIt kfirst, KIt klast, VIt vfirst, Pred pred) {
  const long long n = klast - kfirst;
  if (n <= 0) return {kfirst, vfirst};
  using K = std::remove_cv_t<detail::it_value_t<KIt>>;
  using V = std::remove_cv_t<detail::it_value_t<VIt>>;
  if constexpr (detail::is_dev<P>) {
    auto k = detail::lower(kfirst);
    auto v = detail::lower(vfirst);
    sycl::queue &q = detail::Q(p);
    K *tk = detail::tmp<K>(q, n);
    V *tv = detail::tmp<V>(q, n);
    const long long c = detail::compact_n(
        q, n, [=](long long i) mutable { return i == 0 || !pred(k[i - 1], k[i]); },
        [=](long long i, long long j) mutable { tk[j] = k[i]; tv[j] = v[i]; });
    detail::for_n(q, c, [=](long long i) mutable { k[i] = tk[i]; v[i] = tv[i]; });
    q.wait();
    detail::tmp_free(q, tk);
    detail::tmp_free(q, tv);
    return {kfirst + c, vfirst + c};
  } else {
    long long c = 0;
    for (long long i = 0; i < n; ++i) {
      if (i == 0 || !pred(kfirst[c - 1], kfirst[i])) {
        K kk = kfirst[i];
        V vv = vfirst[i];
        kfirst[c] = kk;
        vfirst[c] = vv;
        ++c;
      }
    }
    return {kfirst + c, vfirst + c};
  }
}
template <CU2SYCL_TP, class KIt, class VIt>
pair<KIt, VIt> unique_by_key(const P &p, KIt kfirst, KIt klast, VIt vfirst) {
  return unique_by_key(p, kfirst, klast, vfirst, equal_to<detail::it_value_t<KIt>>());
}
template <class KIt, class VIt, CU2SYCL_NP(KIt)>
pair<KIt, VIt> unique_by_key(KIt kfirst, KIt klast, VIt vfirst) {
  return unique_by_key(detail::policy_for<KIt, VIt>(), kfirst, klast, vfirst);
}
template <class KIt, class VIt, class Pred, CU2SYCL_NP(KIt)>
pair<KIt, VIt> unique_by_key(KIt kfirst, KIt klast, VIt vfirst, Pred pred) {
  return unique_by_key(detail::policy_for<KIt, VIt>(), kfirst, klast, vfirst, pred);
}

template <CU2SYCL_TP, class KIt, class VIt, class KOut, class VOut, class Pred, class Op>
pair<KOut, VOut> reduce_by_key(const P &p, KIt kfirst, KIt klast, VIt vfirst, KOut kout, VOut vout, Pred pred, Op op) {
  const long long n = klast - kfirst;
  if (n <= 0) return {kout, vout};
  using V = std::remove_cv_t<detail::it_value_t<VIt>>;
  if constexpr (detail::is_dev<P>) {
    auto k = detail::lower(kfirst);
    auto v = detail::lower(vfirst);
    auto ko = detail::lower(kout);
    auto vo = detail::lower(vout);
    sycl::queue &q = detail::Q(p);
    auto head = [=](long long i) mutable { return i == 0 || !pred(k[i - 1], k[i]); };
    // one segmented scan of (heads so far, segment flag, running value): the
    // last element of each segment writes its value, the head writes its key
    struct CFV {
      long long c;
      int f;
      V v;
    };
    long long *cnt = detail::tmp<long long>(q, 1);
    detail::scan_n<CFV>(
        q, n, [=](long long i) mutable { const int h = head(i) ? 1 : 0; return CFV{h, h, static_cast<V>(v[i])}; },
        [=](long long i, const CFV &x) mutable {
          if (head(i)) ko[x.c - 1] = k[i];
          if (i == n - 1) { vo[x.c - 1] = x.v; *cnt = x.c; }
          else if (head(i + 1)) vo[x.c - 1] = x.v;
        },
        [=](const CFV &a, const CFV &b) mutable {
          return b.f ? CFV{a.c + b.c, 1, b.v} : CFV{a.c + b.c, a.f, static_cast<V>(op(a.v, b.v))};
        },
        true, false, CFV{0, 0, V()});
    const long long ns = detail::read1(q, cnt);
    detail::tmp_free(q, cnt);
    return {kout + ns, vout + ns};
  } else {
    long long s = -1;
    alignas(V) unsigned char buf[sizeof(V)];
    V *cur = reinterpret_cast<V *>(buf);
    for (long long i = 0; i < n; ++i) {
      if (i == 0 || !pred(kfirst[i - 1], kfirst[i])) {
        if (s >= 0) vout[s] = *cur;
        ++s;
        kout[s] = kfirst[i];
        new (cur) V(vfirst[i]);
      } else {
        *cur = op(*cur, vfirst[i]);
      }
    }
    vout[s] = *cur;
    return {kout + (s + 1), vout + (s + 1)};
  }
}
template <CU2SYCL_TP, class KIt, class VIt, class KOut, class VOut, class Pred>
pair<KOut, VOut> reduce_by_key(const P &p, KIt kfirst, KIt klast, VIt vfirst, KOut kout, VOut vout, Pred pred) {
  return reduce_by_key(p, kfirst, klast, vfirst, kout, vout, pred, plus<detail::it_value_t<VIt>>());
}
template <CU2SYCL_TP, class KIt, class VIt, class KOut, class VOut>
pair<KOut, VOut> reduce_by_key(const P &p, KIt kfirst, KIt klast, VIt vfirst, KOut kout, VOut vout) {
  return reduce_by_key(p, kfirst, klast, vfirst, kout, vout, equal_to<detail::it_value_t<KIt>>(),
                       plus<detail::it_value_t<VIt>>());
}
template <class KIt, class VIt, class KOut, class VOut, CU2SYCL_NP(KIt)>
pair<KOut, VOut> reduce_by_key(KIt kfirst, KIt klast, VIt vfirst, KOut kout, VOut vout) {
  return reduce_by_key(detail::policy_for<KIt, VIt, KOut, VOut>(), kfirst, klast, vfirst, kout, vout);
}
template <class KIt, class VIt, class KOut, class VOut, class Pred, CU2SYCL_NP(KIt)>
pair<KOut, VOut> reduce_by_key(KIt kfirst, KIt klast, VIt vfirst, KOut kout, VOut vout, Pred pred) {
  return reduce_by_key(detail::policy_for<KIt, VIt, KOut, VOut>(), kfirst, klast, vfirst, kout, vout, pred);
}
template <class KIt, class VIt, class KOut, class VOut, class Pred, class Op, CU2SYCL_NP(KIt)>
pair<KOut, VOut> reduce_by_key(KIt kfirst, KIt klast, VIt vfirst, KOut kout, VOut vout, Pred pred, Op op) {
  return reduce_by_key(detail::policy_for<KIt, VIt, KOut, VOut>(), kfirst, klast, vfirst, kout, vout, pred, op);
}

// -- partitioning (stable: both groups keep their order) ---------------------------------
template <CU2SYCL_TP, class It, class StIt, class Pred>
It stable_partition(const P &p, It first, It last, StIt st, Pred pred) {
  const long long n = last - first;
  if (n <= 0) return first;
  using V = std::remove_cv_t<detail::it_value_t<It>>;
  if constexpr (detail::is_dev<P>) {
    auto a = detail::lower(first);
    auto s = detail::lower(st);
    sycl::queue &q = detail::Q(p);
    V *t = detail::tmp<V>(q, n);
    const long long c = detail::compact_n(q, n, [=](long long i) mutable { return (bool)pred(s[i]); },
                                          [=](long long i, long long k) { t[k] = a[i]; });
    detail::compact_n(q, n, [=](long long i) mutable { return !(bool)pred(s[i]); },
                      [=](long long i, long long k) { t[c + k] = a[i]; });
    detail::for_n(q, n, [=](long long i) { a[i] = t[i]; });
    q.wait();
    detail::tmp_free(q, t);
    return first + c;
  } else {
    std::vector<V> yes, no;
    for (long long i = 0; i < n; ++i) (pred(st[i]) ? yes : no).push_back(first[i]);
    for (std::size_t i = 0; i < yes.size(); ++i) first[i] = yes[i];
    for (std::size_t i = 0; i < no.size(); ++i) first[yes.size() + i] = no[i];
    return first + (long long)yes.size();
  }
}
template <CU2SYCL_TP, class It, class Pred>
It stable_partition(const P &p, It first, It last, Pred pred) { return stable_partition(p, first, last, first, pred); }
template <class It, class Pred, CU2SYCL_NP(It)>
It stable_partition(It first, It last, Pred pred) { return stable_partition(detail::policy_for<It>(), first, last, pred); }
template <class It, class StIt, class Pred, CU2SYCL_NP(It)>
It stable_partition(It first, It last, StIt st, Pred pred) {
  return stable_partition(detail::policy_for<It, StIt>(), first, last, st, pred);
}
template <class... A> auto partition(A &&...a) -> decltype(stable_partition(std::forward<A>(a)...)) {
  return stable_partition(std::forward<A>(a)...);
}

template <CU2SYCL_TP, class It, class OutT, class OutF, class Pred>
pair<OutT, OutF> partition_copy(const P &p, It first, It last, OutT ot, OutF of, Pred pred) {
  const OutT et = copy_if(p, first, last, ot, pred);
  const OutF ef = copy_if(p, first, last, of, [=](const auto &x) mutable { return !pred(x); });
  return {et, ef};
}
template <class It, class OutT, class OutF, class Pred, CU2SYCL_NP(It)>
pair<OutT, OutF> partition_copy(It first, It last, OutT ot, OutF of, Pred pred) {
  return partition_copy(detail::policy_for<It, OutT, OutF>(), first, last, ot, of, pred);
}
template <CU2SYCL_TP, class It, class Pred>
bool is_partitioned(const P &p, It first, It last, Pred pred) {
  const It f = find_if_not(p, first, last, pred);
  return find_if(p, f, last, pred) == last;
}
template <class It, class Pred, CU2SYCL_NP(It)>
bool is_partitioned(It first, It last, Pred pred) { return is_partitioned(detail::policy_for<It>(), first, last, pred); }
template <CU2SYCL_TP, class It, class Pred>
It partition_point(const P &p, It first, It last, Pred pred) { return find_if_not(p, first, last, pred); }
template <class It, class Pred, CU2SYCL_NP(It)>
It partition_point(It first, It last, Pred pred) { return partition_point(detail::policy_for<It>(), first, last, pred); }

// -- sorting --------------------------------------------------------------------------
namespace detail {
template <class P, class KIt, class VIt, bool HasV, class Comp>
void sort_any(const P &p, KIt kfirst, KIt klast, VIt vfirst, Comp comp) {
  const long long n = klast - kfirst;
  if (n <= 1) return;
  using K = std::remove_cv_t<it_value_t<KIt>>;
  if constexpr (is_dev<P>) {
    sycl::queue &q = Q(p);
    auto k = lower(kfirst);
    using V = std::conditional_t<HasV, std::remove_cv_t<it_value_t<VIt>>, char>;
    K *kp;
    V *vp = nullptr;
    constexpr bool kraw = std::is_same_v<decltype(k), K *>;
    if constexpr (kraw) kp = k;
    else { kp = tmp<K>(q, n); for_n(q, n, [=](long long i) mutable { kp[i] = k[i]; }); }
    [[maybe_unused]] auto v = [&] { if constexpr (HasV) return lower(vfirst); else return (char *)nullptr; }();
    constexpr bool vraw = !HasV || std::is_same_v<decltype(v), V *>;
    if constexpr (HasV) {
      if constexpr (vraw) vp = v;
      else { vp = tmp<V>(q, n); for_n(q, n, [=](long long i) mutable { vp[i] = v[i]; }); }
    }
    sort_raw<K, V, HasV>(q, kp, vp, n, comp);
    if constexpr (!kraw) { for_n(q, n, [=](long long i) mutable { k[i] = kp[i]; }); }
    if constexpr (HasV && !vraw) { for_n(q, n, [=](long long i) mutable { v[i] = vp[i]; }); }
    q.wait();
    if constexpr (!kraw) tmp_free(q, kp);
    if constexpr (HasV && !vraw) tmp_free(q, vp);
  } else if constexpr (is_host<P>) {
    if constexpr (HasV) {
      using V = std::remove_cv_t<it_value_t<VIt>>;
      std::vector<long long> idx(static_cast<std::size_t>(n));
      for (long long i = 0; i < n; ++i) idx[i] = i;
      std::vector<K> ks(static_cast<std::size_t>(n));
      std::vector<V> vs(static_cast<std::size_t>(n));
      for (long long i = 0; i < n; ++i) { ks[i] = kfirst[i]; vs[i] = vfirst[i]; }
      std::stable_sort(idx.begin(), idx.end(), [&](long long a, long long b) { return comp(ks[a], ks[b]); });
      for (long long i = 0; i < n; ++i) { kfirst[i] = ks[idx[i]]; vfirst[i] = vs[idx[i]]; }
    } else {
      std::vector<K> ks(static_cast<std::size_t>(n));
      for (long long i = 0; i < n; ++i) ks[i] = kfirst[i];
      std::stable_sort(ks.begin(), ks.end(), comp);
      for (long long i = 0; i < n; ++i) kfirst[i] = ks[i];
    }
  } else {                                     // thrust::seq (may run inside device code)
    if constexpr (HasV) insertion_sort_by_key(kfirst, vfirst, n, comp);
    else heap_sort(kfirst, n, comp);
  }
}
}  // namespace detail

template <CU2SYCL_TP, class It, class Comp>
void sort(const P &p, It first, It last, Comp comp) { detail::sort_any<P, It, It, false>(p, first, last, first, comp); }
template <CU2SYCL_TP, class It>
void sort(const P &p, It first, It last) { sort(p, first, last, less<detail::it_value_t<It>>()); }
template <class It, CU2SYCL_NP(It)>
void sort(It first, It last) { sort(detail::policy_for<It>(), first, last); }
template <class It, class Comp, CU2SYCL_NP(It)>
void sort(It first, It last, Comp comp) { sort(detail::policy_for<It>(), first, last, comp); }
template <class... A> auto stable_sort(A &&...a) -> decltype(sort(std::forward<A>(a)...)) { return sort(std::forward<A>(a)...); }

template <CU2SYCL_TP, class KIt, class VIt, class Comp>
void sort_by_key(const P &p, KIt kfirst, KIt klast, VIt vfirst, Comp comp) {
  detail::sort_any<P, KIt, VIt, true>(p, kfirst, klast, vfirst, comp);
}
template <CU2SYCL_TP, class KIt, class VIt>
void sort_by_key(const P &p, KIt kfirst, KIt klast, VIt vfirst) {
  sort_by_key(p, kfirst, klast, vfirst, less<detail::it_value_t<KIt>>());
}
template <class KIt, class VIt, CU2SYCL_NP(KIt)>
void sort_by_key(KIt kfirst, KIt klast, VIt vfirst) { sort_by_key(detail::policy_for<KIt, VIt>(), kfirst, klast, vfirst); }
template <class KIt, class VIt, class Comp, CU2SYCL_NP(KIt)>
void sort_by_key(KIt kfirst, KIt klast, VIt vfirst, Comp comp) {
  sort_by_key(detail::policy_for<KIt, VIt>(), kfirst, klast, vfirst, comp);
}
template <class... A> auto stable_sort_by_key(A &&...a) -> decltype(sort_by_key(std::forward<A>(a)...)) {
  return sort_by_key(std::forward<A>(a)...);
}

// -- shuffle (std::shuffle with the given engine; not Thrust's permutation) -----------
template <CU2SYCL_TP, class It, class G>
void shuffle(const P &p, It first, It last, G &&g) {
  const long long n = last - first;
  if (n <= 1) return;
  using V = std::remove_cv_t<detail::it_value_t<It>>;
  if constexpr (detail::is_dev<P>) {
    std::vector<V> h(static_cast<std::size_t>(n));
    copy_n(p, first, n, h.begin());
    std::shuffle(h.begin(), h.end(), g);
    copy_n(host, h.begin(), n, first);
  } else {
    std::vector<V> h(static_cast<std::size_t>(n));
    for (long long i = 0; i < n; ++i) h[i] = first[i];
    std::shuffle(h.begin(), h.end(), g);
    for (long long i = 0; i < n; ++i) first[i] = h[i];
  }
}
template <class It, class G, CU2SYCL_NP(It)>
void shuffle(It first, It last, G &&g) { shuffle(detail::policy_for<It>(), first, last, std::forward<G>(g)); }

// -- binary search on sorted ranges (scalar forms) ---------------------------------------
template <CU2SYCL_TP, class It, class T, class Comp>
It lower_bound(const P &, It first, It last, const T &v, Comp comp) {
  long long lo = 0, hi = last - first;
  while (lo < hi) { const long long m = (lo + hi) / 2; if (comp(first[m], v)) lo = m + 1; else hi = m; }
  return first + lo;
}
template <CU2SYCL_TP, class It, class T, class Comp>
It upper_bound(const P &, It first, It last, const T &v, Comp comp) {
  long long lo = 0, hi = last - first;
  while (lo < hi) { const long long m = (lo + hi) / 2; if (comp(v, first[m])) hi = m; else lo = m + 1; }
  return first + lo;
}
template <CU2SYCL_TP, class It, class T>
It lower_bound(const P &p, It first, It last, const T &v) { return lower_bound(p, first, last, v, less<>()); }
template <CU2SYCL_TP, class It, class T>
It upper_bound(const P &p, It first, It last, const T &v) { return upper_bound(p, first, last, v, less<>()); }
template <CU2SYCL_TP, class It, class T>
bool binary_search(const P &p, It first, It last, const T &v) {
  It it = lower_bound(p, first, last, v);
  return it != last && !(v < static_cast<detail::it_value_t<It>>(*it));
}
template <class It, class T, CU2SYCL_NP(It)>
It lower_bound(It first, It last, const T &v) { return lower_bound(seq, first, last, v); }
template <class It, class T, CU2SYCL_NP(It)>
It upper_bound(It first, It last, const T &v) { return upper_bound(seq, first, last, v); }
template <class It, class T, CU2SYCL_NP(It)>
bool binary_search(It first, It last, const T &v) { return binary_search(seq, first, last, v); }

#undef CU2SYCL_TP
#undef CU2SYCL_NP

// ---------------------------------------------------------------------------
// complex<T>
// ---------------------------------------------------------------------------
template <class T>
struct alignas(sizeof(T) * 2) complex {   // aligned like Thrust's complex
  using value_type = T;
  T re{}, im{};
  constexpr complex(const T &r = T(), const T &i = T()) : re(r), im(i) {}
  template <class U>
  constexpr complex(const complex<U> &o) : re(static_cast<T>(o.real())), im(static_cast<T>(o.imag())) {}
  template <class U>
  complex(const std::complex<U> &o) : re(static_cast<T>(o.real())), im(static_cast<T>(o.imag())) {}
  operator std::complex<T>() const { return std::complex<T>(re, im); }
  constexpr T real() const { return re; }
  constexpr T imag() const { return im; }
  void real(T v) { re = v; }
  void imag(T v) { im = v; }
  complex &operator+=(const complex &o) { re += o.re; im += o.im; return *this; }
  complex &operator-=(const complex &o) { re -= o.re; im -= o.im; return *this; }
  complex &operator*=(const complex &o) { *this = *this * o; return *this; }
  complex &operator/=(const complex &o) { *this = *this / o; return *this; }
  complex &operator+=(const T &o) { re += o; return *this; }
  complex &operator-=(const T &o) { re -= o; return *this; }
  complex &operator*=(const T &o) { re *= o; im *= o; return *this; }
  complex &operator/=(const T &o) { re /= o; im /= o; return *this; }
  friend complex operator+(const complex &a, const complex &b) { return {a.re + b.re, a.im + b.im}; }
  friend complex operator-(const complex &a, const complex &b) { return {a.re - b.re, a.im - b.im}; }
  friend complex operator*(const complex &a, const complex &b) {
    return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
  }
  friend complex operator/(const complex &a, const complex &b) {
    const T d = b.re * b.re + b.im * b.im;
    return {(a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d};
  }
  friend complex operator+(const complex &a, const T &b) { return {a.re + b, a.im}; }
  friend complex operator-(const complex &a, const T &b) { return {a.re - b, a.im}; }
  friend complex operator*(const complex &a, const T &b) { return {a.re * b, a.im * b}; }
  friend complex operator/(const complex &a, const T &b) { return {a.re / b, a.im / b}; }
  friend complex operator+(const T &a, const complex &b) { return {a + b.re, b.im}; }
  friend complex operator-(const T &a, const complex &b) { return {a - b.re, -b.im}; }
  friend complex operator*(const T &a, const complex &b) { return {a * b.re, a * b.im}; }
  friend complex operator/(const T &a, const complex &b) { return complex(a) / b; }
  friend complex operator-(const complex &a) { return {-a.re, -a.im}; }
  friend complex operator+(const complex &a) { return a; }
  friend bool operator==(const complex &a, const complex &b) { return a.re == b.re && a.im == b.im; }
  friend bool operator!=(const complex &a, const complex &b) { return !(a == b); }
  friend bool operator==(const complex &a, const T &b) { return a.re == b && a.im == T(); }
};
template <class T> T abs(const complex<T> &z) { return sycl::hypot(z.re, z.im); }
template <class T> T arg(const complex<T> &z) { return sycl::atan2(z.im, z.re); }
template <class T> T norm(const complex<T> &z) { return z.re * z.re + z.im * z.im; }
template <class T> complex<T> conj(const complex<T> &z) { return {z.re, -z.im}; }
template <class T> complex<T> polar(const T &r, const T &t = T()) { return {r * sycl::cos(t), r * sycl::sin(t)}; }
template <class T> complex<T> exp(const complex<T> &z) { return polar(sycl::exp(z.re), z.im); }
template <class T> complex<T> log(const complex<T> &z) { return {sycl::log(abs(z)), arg(z)}; }
template <class T> complex<T> sqrt(const complex<T> &z) {
  const T r = abs(z);
  const T a = sycl::sqrt((r + sycl::fabs(z.re)) / T(2));
  if (a == T(0)) return {T(0), T(0)};
  if (z.re >= T(0)) return {a, z.im / (T(2) * a)};
  return {sycl::fabs(z.im) / (T(2) * a), z.im >= T(0) ? a : -a};
}
template <class T> complex<T> pow(const complex<T> &z, const complex<T> &w) { return exp(w * log(z)); }
template <class T> complex<T> pow(const complex<T> &z, const T &w) { return exp(complex<T>(w) * log(z)); }
template <class T> complex<T> sin(const complex<T> &z) {
  return {sycl::sin(z.re) * sycl::cosh(z.im), sycl::cos(z.re) * sycl::sinh(z.im)};
}
template <class T> complex<T> cos(const complex<T> &z) {
  return {sycl::cos(z.re) * sycl::cosh(z.im), -sycl::sin(z.re) * sycl::sinh(z.im)};
}
template <class T> std::ostream &operator<<(std::ostream &os, const complex<T> &z) {
  return os << '(' << z.re << ',' << z.im << ')';
}

// ---------------------------------------------------------------------------
// random (standard library engines and distributions)
// ---------------------------------------------------------------------------
namespace random {
using default_random_engine = std::minstd_rand;
using minstd_rand = std::minstd_rand;
using minstd_rand0 = std::minstd_rand0;
using ranlux24 = std::ranlux24;
using ranlux48 = std::ranlux48;
using taus88 = std::minstd_rand;   // no standard equivalent
template <class T = int> using uniform_int_distribution = std::uniform_int_distribution<T>;
template <class T = double> using uniform_real_distribution = std::uniform_real_distribution<T>;
template <class T = double> using normal_distribution = std::normal_distribution<T>;
}  // namespace random
using random::default_random_engine;
using random::minstd_rand;
using random::uniform_int_distribution;
using random::uniform_real_distribution;
using random::normal_distribution;

// placeholders-free helpers some programs name
template <class T> struct is_execution_policy : std::bool_constant<detail::is_policy<T>> {};

}  // namespace thrust
