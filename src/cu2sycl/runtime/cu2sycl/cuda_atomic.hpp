// cu2sycl/cuda_atomic.hpp — libcu++ <cuda/atomic> (and <cuda/std/atomic>) for translated code.
//
// cuda::atomic<T, Scope> holds a T and cuda::atomic_ref<T, Scope> refers to one; both perform
// each operation through sycl::atomic_ref at the matching memory scope (thread_scope_block:
// work-group, thread_scope_device: device, thread_scope_system: system), so they work in device
// code and in host code alike.  cuda::memory_order_* are ::std::memory_order values.
#pragma once

#include <atomic>
#include <cstddef>
#include <type_traits>

#include <sycl/sycl.hpp>

namespace cuda {

#ifndef CU2SYCL_CUDA_THREAD_SCOPE
#define CU2SYCL_CUDA_THREAD_SCOPE
enum thread_scope {
  thread_scope_system = 0,
  thread_scope_device = 1,
  thread_scope_block = 2,
  thread_scope_thread = 3,
};
#endif

using ::std::memory_order;
using ::std::memory_order_acq_rel;
using ::std::memory_order_acquire;
using ::std::memory_order_consume;
using ::std::memory_order_relaxed;
using ::std::memory_order_release;
using ::std::memory_order_seq_cst;

namespace atomic_detail {
constexpr sycl::memory_scope scope(thread_scope s) {
  return s == thread_scope_block    ? sycl::memory_scope::work_group
         : s == thread_scope_thread ? sycl::memory_scope::work_item
         : s == thread_scope_device ? sycl::memory_scope::device
                                    : sycl::memory_scope::system;
}
// consume is acquire; the sycl::atomic_ref operations take the order as an argument
inline sycl::memory_order order(::std::memory_order o) {
  switch (o) {
    case ::std::memory_order_relaxed: return sycl::memory_order::relaxed;
    case ::std::memory_order_consume:
    case ::std::memory_order_acquire: return sycl::memory_order::acquire;
    case ::std::memory_order_release: return sycl::memory_order::release;
    case ::std::memory_order_acq_rel: return sycl::memory_order::acq_rel;
    default: return sycl::memory_order::seq_cst;
  }
}
template <class T, thread_scope S>
using ref_t = sycl::atomic_ref<T, sycl::memory_order::seq_cst, scope(S), sycl::access::address_space::generic_space>;
}  // namespace atomic_detail

template <class T, thread_scope Scope = thread_scope_system>
class atomic_ref {
 public:
  using value_type = T;
  explicit atomic_ref(T &obj) : p_(&obj) {}
  atomic_ref(const atomic_ref &) = default;

  T load(memory_order o = memory_order_seq_cst) const { return r().load(atomic_detail::order(o)); }
  void store(T v, memory_order o = memory_order_seq_cst) const { r().store(v, atomic_detail::order(o)); }
  operator T() const { return load(); }
  T operator=(T v) const {
    store(v);
    return v;
  }
  T exchange(T v, memory_order o = memory_order_seq_cst) const { return r().exchange(v, atomic_detail::order(o)); }
  bool compare_exchange_strong(T &expected, T desired, memory_order o = memory_order_seq_cst) const {
    return r().compare_exchange_strong(expected, desired, atomic_detail::order(o));
  }
  bool compare_exchange_weak(T &expected, T desired, memory_order o = memory_order_seq_cst) const {
    return r().compare_exchange_weak(expected, desired, atomic_detail::order(o));
  }
  T fetch_add(T v, memory_order o = memory_order_seq_cst) const { return r().fetch_add(v, atomic_detail::order(o)); }
  T fetch_sub(T v, memory_order o = memory_order_seq_cst) const { return r().fetch_sub(v, atomic_detail::order(o)); }
  template <class U = T, class = ::std::enable_if_t<::std::is_integral_v<U>>>
  T fetch_and(T v, memory_order o = memory_order_seq_cst) const { return r().fetch_and(v, atomic_detail::order(o)); }
  template <class U = T, class = ::std::enable_if_t<::std::is_integral_v<U>>>
  T fetch_or(T v, memory_order o = memory_order_seq_cst) const { return r().fetch_or(v, atomic_detail::order(o)); }
  template <class U = T, class = ::std::enable_if_t<::std::is_integral_v<U>>>
  T fetch_xor(T v, memory_order o = memory_order_seq_cst) const { return r().fetch_xor(v, atomic_detail::order(o)); }
  T fetch_min(T v, memory_order o = memory_order_seq_cst) const { return r().fetch_min(v, atomic_detail::order(o)); }
  T fetch_max(T v, memory_order o = memory_order_seq_cst) const { return r().fetch_max(v, atomic_detail::order(o)); }
  T operator++() const { return fetch_add(1) + 1; }
  T operator++(int) const { return fetch_add(1); }
  T operator--() const { return fetch_sub(1) - 1; }
  T operator--(int) const { return fetch_sub(1); }
  T operator+=(T v) const { return fetch_add(v) + v; }
  T operator-=(T v) const { return fetch_sub(v) - v; }

 private:
  atomic_detail::ref_t<T, Scope> r() const { return atomic_detail::ref_t<T, Scope>(*p_); }
  T *p_;
};

template <class T, thread_scope Scope = thread_scope_system>
class atomic {
 public:
  using value_type = T;
  atomic() = default;
  constexpr atomic(T v) : v_(v) {}
  atomic(const atomic &) = delete;
  atomic &operator=(const atomic &) = delete;

  T load(memory_order o = memory_order_seq_cst) const { return ref().load(o); }
  void store(T v, memory_order o = memory_order_seq_cst) { ref().store(v, o); }
  operator T() const { return load(); }
  T operator=(T v) {
    store(v);
    return v;
  }
  T exchange(T v, memory_order o = memory_order_seq_cst) { return ref().exchange(v, o); }
  bool compare_exchange_strong(T &e, T d, memory_order o = memory_order_seq_cst) {
    return ref().compare_exchange_strong(e, d, o);
  }
  bool compare_exchange_weak(T &e, T d, memory_order o = memory_order_seq_cst) {
    return ref().compare_exchange_weak(e, d, o);
  }
  T fetch_add(T v, memory_order o = memory_order_seq_cst) { return ref().fetch_add(v, o); }
  T fetch_sub(T v, memory_order o = memory_order_seq_cst) { return ref().fetch_sub(v, o); }
  T fetch_min(T v, memory_order o = memory_order_seq_cst) { return ref().fetch_min(v, o); }
  T fetch_max(T v, memory_order o = memory_order_seq_cst) { return ref().fetch_max(v, o); }
  T operator++() { return ++ref(); }
  T operator++(int) { return ref()++; }
  T operator--() { return --ref(); }
  T operator--(int) { return ref()--; }
  T operator+=(T v) { return ref() += v; }
  T operator-=(T v) { return ref() -= v; }

 private:
  atomic_ref<T, Scope> ref() const { return atomic_ref<T, Scope>(const_cast<T &>(v_)); }
  T v_{};
};

namespace std {
template <class T>
using atomic = ::cuda::atomic<T, thread_scope_system>;
template <class T>
using atomic_ref = ::cuda::atomic_ref<T, thread_scope_system>;
}  // namespace std

}  // namespace cuda
