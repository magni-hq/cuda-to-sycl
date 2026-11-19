// cu2sycl/cuda_pipeline_lib.hpp — libcu++ <cuda/pipeline> for translated code.
//
// cuda::pipeline is a FIFO of stages: producers acquire a stage, issue
// asynchronous copies into it (cuda::memcpy_async) and commit it; consumers
// wait for the oldest committed stage, use it and release it.  Here the copies
// are synchronous (done when memcpy_async returns), so a stage is complete at
// commit, and what remains of the pipeline is its ordering between threads:
//
//  - thread-scope pipelines (cuda::make_pipeline()): each thread waits only
//    for its own copies, so every operation besides the copy is a no-op;
//  - group pipelines whose threads are all producers and consumers
//    (cuda::make_pipeline(group, &state)): consumer_wait is a group barrier
//    (other threads' copies become visible) and producer_acquire is one too
//    (no thread overwrites a stage another thread has not released yet);
//  - group pipelines with separate producer and consumer threads
//    (make_pipeline(group, &state, role) / producer count): producer_commit
//    and consumer_wait are the group barrier that each role reaches once per
//    stage, so the roles meet stage by stage (needs >= 2 stages, as the
//    producer fills the next stage while consumers read the current one).
//
// Barriers need every thread of the group to take part, as CUDA's collective
// pipeline operations do.  Nothing spins, so this also runs on devices whose
// work-items of a group do not progress independently (the SYCL CPU device).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "cu2sycl/cuda_barrier.hpp"
#include "cu2sycl/runtime.hpp"

namespace cuda {

enum class pipeline_role { producer, consumer };

/// The shared state of a group pipeline (kept in __shared__ memory by the
/// program; trivially constructible, holds nothing here).
template <thread_scope Scope, std::uint8_t StagesCount>
struct pipeline_shared_state {
  static constexpr std::uint8_t stages = StagesCount;
  unsigned unused_;
};

template <thread_scope Scope>
class pipeline {
 public:
  pipeline() = default;
  void producer_acquire() {
    if (mode_ == 1) group_.sync();
  }
  void producer_commit() {
    if (mode_ == 2) group_.sync();
  }
  void consumer_wait() {
    if (mode_ != 0) group_.sync();
  }
  template <class Rep, class Period>
  bool consumer_wait_for(const Rep &, const Period &) {
    consumer_wait();
    return true;
  }
  void consumer_release() {}
  bool quit() { return true; }

  // set up by make_pipeline
  int mode_ = 0;  // 0: thread scope; 1: every thread both roles; 2: separate roles
  cu2sycl::cg::thread_group group_{};
};

/// cuda::make_pipeline(): this thread's own pipeline
inline pipeline<thread_scope_thread> make_pipeline() { return pipeline<thread_scope_thread>{}; }

template <class Group, thread_scope Scope, std::uint8_t N>
inline pipeline<Scope> make_pipeline(const Group &g, pipeline_shared_state<Scope, N> *) {
  pipeline<Scope> p;
  p.mode_ = 1;
  p.group_ = cu2sycl::cg::thread_group(g);
  return p;
}
template <class Group, thread_scope Scope, std::uint8_t N>
inline pipeline<Scope> make_pipeline(const Group &g, pipeline_shared_state<Scope, N> *, pipeline_role) {
  pipeline<Scope> p;
  p.mode_ = 2;
  p.group_ = cu2sycl::cg::thread_group(g);
  return p;
}
template <class Group, thread_scope Scope, std::uint8_t N>
inline pipeline<Scope> make_pipeline(const Group &g, pipeline_shared_state<Scope, N> *, std::size_t producers) {
  pipeline<Scope> p;
  p.mode_ = producers == 0 || producers >= g.size() ? 1 : 2;
  p.group_ = cu2sycl::cg::thread_group(g);
  return p;
}

/// cuda::pipeline_consumer_wait_prior<N>(pipe): wait for all but the N most
/// recent stages (all of them are complete here)
template <std::uint8_t Prior, thread_scope Scope>
inline void pipeline_consumer_wait_prior(pipeline<Scope> &p) {
  p.consumer_wait();
}
template <thread_scope Scope>
inline void pipeline_producer_commit(pipeline<Scope> &p, barrier<thread_scope_block> &) {
  p.producer_commit();
}

/// cuda::memcpy_async(dst, src, size, pipe): this thread's copy
template <class Size, thread_scope Scope>
inline void memcpy_async(void *dst, const void *src, Size size, pipeline<Scope> &) {
  std::memcpy(dst, src, (std::size_t)size);
}
/// cuda::memcpy_async(group, dst, src, size, pipe): the group copies together
template <class Group, class Size, thread_scope Scope>
inline auto memcpy_async(const Group &g, void *dst, const void *src, Size size, pipeline<Scope> &)
    -> decltype(g.thread_rank(), g.size(), void()) {
  detail::group_copy(g, dst, src, (std::size_t)size);
}

}  // namespace cuda
