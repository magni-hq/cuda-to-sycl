// cu2sycl/cuda_barrier.hpp — libcu++ <cuda/barrier> for translated code.
//
// cuda::barrier<Scope> is a split arrive/wait barrier with phases: each
// participant arrive()s (getting a token for the current phase) and later
// wait()s for that phase to complete; the phase completes once the expected
// number of arrivals has happened.  Here it is a counter and a phase number
// updated with SYCL atomics (work-group scope for thread_scope_block), the
// way libcu++ implements it without hardware mbarriers.  Waiting spins, so it
// needs a device on which the work-items of a group make independent progress
// (NVIDIA GPUs since Volta do); a device that runs a group's work-items one
// after another (the SYCL CPU device) cannot wait.
//
// cuda::memcpy_async(group, dst, src, size, barrier) copies cooperatively and
// synchronously: every thread of the group copies its share before it reaches
// the barrier, and the barrier's release/acquire ordering makes the whole copy
// visible to every thread that waited on the phase, as CUDA guarantees.  The
// copy does not overlap with computation as the hardware's does.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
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

namespace detail {
struct empty_completion {
  void operator()() const noexcept {}
};
constexpr sycl::memory_scope sycl_scope(thread_scope s) {
  return s == thread_scope_block    ? sycl::memory_scope::work_group
         : s == thread_scope_thread ? sycl::memory_scope::work_item
         : s == thread_scope_device ? sycl::memory_scope::device
                                    : sycl::memory_scope::system;
}
}  // namespace detail

template <std::size_t N>
struct aligned_size_t {
  static constexpr std::size_t align = N;
  std::size_t value;
  constexpr explicit aligned_size_t(std::size_t v) : value(v) {}
  constexpr operator std::size_t() const { return value; }
};

template <thread_scope Scope, class CompletionF = detail::empty_completion>
class barrier {
 public:
  using arrival_token = unsigned;

  // trivial, so that a __shared__ barrier (group-local memory without a
  // constructor run) is fine; init() sets it up
  barrier() = default;
  barrier(const barrier &) = delete;
  barrier &operator=(const barrier &) = delete;
  explicit barrier(std::ptrdiff_t expected, CompletionF = CompletionF())
      : expected_((unsigned)expected), count_(0), phase_(0), drops_(0) {}

  [[nodiscard]] arrival_token arrive(std::ptrdiff_t update = 1) {
    const unsigned p = phase().load(sycl::memory_order::acquire);
    const unsigned old = count().fetch_add((unsigned)update, sycl::memory_order::acq_rel);
    if (old + (unsigned)update == expected().load(sycl::memory_order::relaxed)) complete(p);
    return p;
  }
  void wait(arrival_token token) const {
    while (const_cast<barrier *>(this)->phase().load(sycl::memory_order::acquire) == token) {
    }
  }
  void arrive_and_wait() { wait(arrive()); }
  /// Arrive, and leave the participant set from the next phase on.
  /// (an arrival in this phase; the phase's completer lowers the expected count)
  void arrive_and_drop() {
    drops().fetch_add(1u, sycl::memory_order::relaxed);
    (void)arrive();
  }
  static constexpr std::ptrdiff_t max() noexcept { return 0x7fffffff; }

  friend void init(barrier *b, std::ptrdiff_t expected, CompletionF = CompletionF()) {
    b->expected_ = (unsigned)expected;
    b->count_ = 0;
    b->phase_ = 0;
    b->drops_ = 0;
  }

 private:
  static constexpr sycl::memory_scope ms = detail::sycl_scope(Scope);
  template <class T>
  using aref = sycl::atomic_ref<T, sycl::memory_order::relaxed, ms, sycl::access::address_space::generic_space>;
  aref<unsigned> count() { return aref<unsigned>(count_); }
  aref<unsigned> phase() { return aref<unsigned>(phase_); }
  aref<unsigned> expected() { return aref<unsigned>(expected_); }
  aref<unsigned> drops() { return aref<unsigned>(drops_); }
  void complete(unsigned p) {
    if constexpr (!std::is_same_v<CompletionF, detail::empty_completion>) CompletionF{}();
    count().store(0u, sycl::memory_order::relaxed);
    expected().fetch_sub(drops().exchange(0u, sycl::memory_order::relaxed), sycl::memory_order::relaxed);
    phase().store(p + 1u, sycl::memory_order::release);   // releases the waiters
  }

  unsigned expected_;
  unsigned count_;
  unsigned phase_;
  unsigned drops_;
};

namespace detail {
/// The group's threads copy n bytes together (each thread a strided share).
template <class Group>
inline void group_copy(const Group &g, void *dst, const void *src, std::size_t n) {
  const std::size_t r = g.thread_rank(), s = g.size();
  if (((reinterpret_cast<std::uintptr_t>(dst) | reinterpret_cast<std::uintptr_t>(src) | n) & 15u) == 0) {
    auto *d = static_cast<sycl::uint4 *>(dst);
    auto *q = static_cast<const sycl::uint4 *>(src);
    for (std::size_t i = r; i < n / 16; i += s) d[i] = q[i];
  } else if (((reinterpret_cast<std::uintptr_t>(dst) | reinterpret_cast<std::uintptr_t>(src) | n) & 3u) == 0) {
    auto *d = static_cast<unsigned *>(dst);
    auto *q = static_cast<const unsigned *>(src);
    for (std::size_t i = r; i < n / 4; i += s) d[i] = q[i];
  } else {
    auto *d = static_cast<unsigned char *>(dst);
    auto *q = static_cast<const unsigned char *>(src);
    for (std::size_t i = r; i < n; i += s) d[i] = q[i];
  }
}
}  // namespace detail

/// cuda::memcpy_async(group, dst, src, size, barrier): complete once the
/// barrier's current phase completes (here: done before this thread arrives).
template <class Group, class Size, thread_scope S, class F>
inline auto memcpy_async(const Group &g, void *dst, const void *src, Size size, barrier<S, F> &)
    -> decltype(g.thread_rank(), g.size(), void()) {
  detail::group_copy(g, dst, src, (std::size_t)size);
}
/// cuda::memcpy_async(dst, src, size, barrier): this thread's copy.
template <class Size, thread_scope S, class F>
inline void memcpy_async(void *dst, const void *src, Size size, barrier<S, F> &) {
  std::memcpy(dst, src, (std::size_t)size);
}

}  // namespace cuda
