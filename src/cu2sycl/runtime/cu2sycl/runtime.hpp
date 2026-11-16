// cu2sycl/runtime.hpp — minimal header-only support library for code
// produced by the cu2sycl CUDA->SYCL translator.
//
// Design goal: generated code uses plain SYCL 2020 wherever a direct
// equivalent exists.  This header only provides what SYCL has no spelling
// for: CUDA-layout vector types, dim3, stream/event semantics, device
// symbols (__constant__/__device__ globals), CUDA-exact warp shuffles and a
// handful of type-generic atomics/intrinsics.  It is intentionally small and
// has no dependency other than <sycl/sycl.hpp>.
#pragma once

#include <sycl/sycl.hpp>
#if __has_include(<sycl/ext/oneapi/experimental/profiling_tag.hpp>)
#include <sycl/ext/oneapi/experimental/profiling_tag.hpp>
#endif

#include <algorithm>
#include <chrono>
#include <cfloat>
#include <climits>
#include <cmath>
#include <math.h>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <string>
#include <type_traits>
#include <vector>

// CUDA runtime version that translated code sees in `#if CUDART_VERSION >= ...`
// (undefined would silently select pre-CUDA-11 branches).  Override with -D.
#ifndef CUDART_VERSION
#define CUDART_VERSION 12000
#endif

namespace cu2sycl {

// ---------------------------------------------------------------------------
// Devices and queues
// ---------------------------------------------------------------------------
namespace detail {
struct state {
  std::vector<sycl::device> devices;
  int current = 0;
  std::vector<sycl::queue *> queues;  // default queue per device (lazily)
  std::vector<sycl::queue *> streams;  // user-created streams
  std::mutex mu;
  state() {
    try {
      sycl::device d{sycl::default_selector_v};
      devices.push_back(d);
      for (auto &x : sycl::device::get_devices())
        if (x != d && x.get_info<sycl::info::device::device_type>() ==
                          d.get_info<sycl::info::device::device_type>())
          devices.push_back(x);
    } catch (...) {
      devices = sycl::device::get_devices();
    }
    queues.assign(devices.size(), nullptr);
  }
  static state &get() {
    static state s;
    return s;
  }
};
inline void async_handler(sycl::exception_list el) {
  for (auto &e : el) {
    try {
      std::rethrow_exception(e);
    } catch (sycl::exception const &ex) {
      std::fprintf(stderr, "cu2sycl: asynchronous SYCL exception: %s\n", ex.what());
    }
  }
}
}  // namespace detail

/// The in-order queue standing in for CUDA's legacy default stream.
inline sycl::queue &default_queue() {
  auto &s = detail::state::get();
  std::lock_guard<std::mutex> g(s.mu);
  auto &q = s.queues[s.current];
  if (!q)
    q = new sycl::queue(s.devices[s.current], detail::async_handler,
                        sycl::property_list{sycl::property::queue::in_order()});
  return *q;
}

/// cudaStream_t is `sycl::queue *`; nullptr is the default stream.
using stream_t = sycl::queue *;
inline sycl::queue &stream(sycl::queue *s) { return s ? *s : default_queue(); }

inline sycl::queue *stream_create() {
  auto &dq = default_queue();
  auto *q = new sycl::queue(dq.get_context(), dq.get_device(), detail::async_handler,
                            sycl::property_list{sycl::property::queue::in_order()});
  auto &s = detail::state::get();
  std::lock_guard<std::mutex> g(s.mu);
  s.streams.push_back(q);
  return q;
}

inline void stream_destroy(sycl::queue *q) {
  if (!q) return;
  q->wait();
  auto &s = detail::state::get();
  {
    std::lock_guard<std::mutex> g(s.mu);
    s.streams.erase(std::remove(s.streams.begin(), s.streams.end(), q), s.streams.end());
  }
  delete q;
}

/// cudaDeviceSynchronize: waits for the default queue and every stream.
inline void device_synchronize() {
  default_queue().wait_and_throw();
  auto &s = detail::state::get();
  std::vector<sycl::queue *> qs;
  {
    std::lock_guard<std::mutex> g(s.mu);
    qs = s.streams;
  }
  for (auto *q : qs) q->wait_and_throw();
}

inline int device_count() { return (int)detail::state::get().devices.size(); }
inline int get_device() { return detail::state::get().current; }
inline void set_device(int i) {
  auto &s = detail::state::get();
  if (i >= 0 && i < (int)s.devices.size()) s.current = i;
}

struct device_prop {
  char name[256];
  std::size_t totalGlobalMem;
  std::size_t sharedMemPerBlock;
  int regsPerBlock;
  int warpSize;
  int maxThreadsPerBlock;
  int maxThreadsDim[3];
  int maxGridSize[3];
  int clockRate;
  int multiProcessorCount;
  int major, minor;
  int memoryClockRate;
  int memoryBusWidth;
  int l2CacheSize;
  int maxThreadsPerMultiProcessor;
  std::size_t totalConstMem;
  int concurrentKernels;
  int unifiedAddressing;
  int managedMemory;
  int asyncEngineCount;
  int canMapHostMemory;
  int integrated;
  int computeMode;
  int ECCEnabled;
  int pciBusID, pciDeviceID, pciDomainID;
  std::size_t memPitch;
  std::size_t sharedMemPerMultiprocessor;
  int regsPerMultiprocessor;
  int deviceOverlap;
};

inline device_prop device_properties(int dev = -1) {
  auto &s = detail::state::get();
  const sycl::device &d = s.devices[dev < 0 ? s.current : dev];
  device_prop p{};
  std::string n = d.get_info<sycl::info::device::name>();
  std::snprintf(p.name, sizeof(p.name), "%s", n.c_str());
  p.totalGlobalMem = d.get_info<sycl::info::device::global_mem_size>();
  p.sharedMemPerBlock = d.get_info<sycl::info::device::local_mem_size>();
  p.totalConstMem = p.totalGlobalMem;
  p.regsPerBlock = 65536;
  auto sgs = d.get_info<sycl::info::device::sub_group_sizes>();
  p.warpSize = std::find(sgs.begin(), sgs.end(), 32) != sgs.end() ? 32 : (int)sgs.back();
  p.maxThreadsPerBlock = (int)d.get_info<sycl::info::device::max_work_group_size>();
  auto wi = d.get_info<sycl::info::device::max_work_item_sizes<3>>();
  p.maxThreadsDim[0] = (int)wi[2];
  p.maxThreadsDim[1] = (int)wi[1];
  p.maxThreadsDim[2] = (int)wi[0];
  p.maxGridSize[0] = 0x7fffffff;
  p.maxGridSize[1] = p.maxGridSize[2] = 65535;
  p.clockRate = (int)d.get_info<sycl::info::device::max_clock_frequency>() * 1000;
  p.multiProcessorCount = (int)d.get_info<sycl::info::device::max_compute_units>();
#ifdef CU2SYCL_CUDA_ARCH_LEVEL
  // report the arch level device code was translated for (cu2sycl --cuda-arch),
  // so host dispatch on the compute capability matches the device #if branches
  p.major = CU2SYCL_CUDA_ARCH_LEVEL / 100;
  p.minor = CU2SYCL_CUDA_ARCH_LEVEL % 100 / 10;
#else
  p.major = 8;
  p.minor = 0;
#endif
  p.l2CacheSize = (int)d.get_info<sycl::info::device::global_mem_cache_size>();
  p.maxThreadsPerMultiProcessor = p.maxThreadsPerBlock;
  p.concurrentKernels = 1;
  p.unifiedAddressing = 1;
  p.managedMemory = d.has(sycl::aspect::usm_shared_allocations);
  p.asyncEngineCount = 2;
  p.deviceOverlap = 1;
  p.canMapHostMemory = d.has(sycl::aspect::usm_host_allocations);
  p.integrated = d.get_info<sycl::info::device::host_unified_memory>();
  p.memPitch = 0x7fffffff;
  p.sharedMemPerMultiprocessor = p.sharedMemPerBlock;
  p.regsPerMultiprocessor = 65536;
  return p;
}

inline int stream_priority_range(int *least, int *greatest) {
  if (least) *least = 0;
  if (greatest) *greatest = 0;
  return 0;
}
inline void mem_get_info(std::size_t *free_b, std::size_t *total_b) {
  auto d = default_queue().get_device();
  std::size_t total = d.get_info<sycl::info::device::global_mem_size>();
  if (total_b) *total_b = total;
  if (free_b) *free_b = total;  // SYCL has no portable free-memory query
}
// cudaOccupancyMaxActiveBlocksPerMultiprocessor: an estimate.  SYCL exposes no
// per-compute-unit thread or register limits, so this assumes an sm_80-class
// unit (2048 resident threads, at most 32 blocks) bounded by local memory;
// 0 when the block cannot be launched at all.
inline int occupancy_max_active_blocks(int *n, int block_size, std::size_t dyn_smem) {
  auto d = default_queue().get_device();
  const int max_wg = (int)d.get_info<sycl::info::device::max_work_group_size>();
  const std::size_t lmem = d.get_info<sycl::info::device::local_mem_size>();
  int r = 0;
  if (block_size > 0 && block_size <= max_wg && dyn_smem <= lmem) {
    r = std::min(32, std::max(1, 2048 / block_size));
    if (dyn_smem > 0) r = (int)std::min<std::size_t>((std::size_t)r, lmem / dyn_smem);
  }
  if (n) *n = r;
  return 0;
}

// ---------------------------------------------------------------------------
// Errors (SYCL reports errors through exceptions; status codes are always 0)
// ---------------------------------------------------------------------------
inline const char *error_string(int e) { return e == 0 ? "no error" : "cu2sycl error"; }

enum memcpy_kind {
  memcpy_host_to_host = 0,
  memcpy_host_to_device = 1,
  memcpy_device_to_host = 2,
  memcpy_device_to_device = 3,
  memcpy_default = 4
};

/// cudaMemcpy2D / cudaMemcpy2DAsync
inline sycl::event memcpy_2d(sycl::queue &q, void *dst, std::size_t dpitch, const void *src,
                             std::size_t spitch, std::size_t width, std::size_t height) {
  if (dpitch == width && spitch == width) return q.memcpy(dst, src, width * height);
  sycl::event e;
  for (std::size_t r = 0; r < height; ++r)
    e = q.memcpy(static_cast<char *>(dst) + r * dpitch,
                 static_cast<const char *>(src) + r * spitch, width);
  return e;
}

// ---------------------------------------------------------------------------
// Events: recorded through a host_task so recording is asynchronous and the
// timestamp is taken when all prior work in the stream has completed.
// ---------------------------------------------------------------------------
struct event_impl {
  sycl::event ev;
  std::chrono::steady_clock::time_point t{};
  bool recorded = false;
  bool device_time = false;   // ev carries a device timestamp (profiling tag)
};
using event_t = event_impl *;

inline event_t event_create() { return new event_impl(); }
inline void event_destroy(event_t e) {
  if (e && e->recorded) e->ev.wait();
  delete e;
}
// Like cudaEventRecord: a device-side timestamp when the backend supports
// profiling tags (CUDA, Level Zero), otherwise a host timestamp taken when the
// preceding work completes.
inline void event_record(event_t e, sycl::queue *s = nullptr) {
  sycl::queue &q = stream(s);
  e->recorded = true;
  if (q.get_device().has(sycl::aspect::ext_oneapi_queue_profiling_tag)) {
    e->device_time = true;
    e->ev = sycl::ext::oneapi::experimental::submit_profiling_tag(q);
    return;
  }
  e->device_time = false;
  e->ev = q.submit([&](sycl::handler &h) {
    h.host_task([e] { e->t = std::chrono::steady_clock::now(); });
  });
}
inline void event_synchronize(event_t e) {
  if (e->recorded) e->ev.wait_and_throw();
}
inline bool event_query(event_t e) {
  return !e->recorded || e->ev.get_info<sycl::info::event::command_execution_status>() ==
                             sycl::info::event_command_status::complete;
}
inline float event_elapsed_ms(event_t a, event_t b) {
  event_synchronize(a);
  event_synchronize(b);
  if (a->device_time && b->device_time) {
    namespace P = sycl::info::event_profiling;
    auto t0 = a->ev.get_profiling_info<P::command_end>();
    auto t1 = b->ev.get_profiling_info<P::command_end>();
    return (float)((double)((long long)(t1 - t0)) * 1e-6);
  }
  return std::chrono::duration<float, std::milli>(b->t - a->t).count();
}
inline void stream_wait_event(sycl::queue *s, event_t e) {
  if (e && e->recorded) stream(s).ext_oneapi_submit_barrier({e->ev});
}

// ---------------------------------------------------------------------------
// Event-free submission.  A CUDA launch / async copy returns nothing, so the
// translation does not need the sycl::event that q.parallel_for() creates;
// sycl_ext_oneapi_enqueue_functions skips it (about 1.3 us per launch on the
// CUDA backend).  Plain SYCL is used where the extension is unavailable.
// ---------------------------------------------------------------------------
#if defined(SYCL_EXT_ONEAPI_ENQUEUE_FUNCTIONS)
namespace syclex_ = sycl::ext::oneapi::experimental;
template <int D, class K>
inline void launch(sycl::queue &q, const sycl::nd_range<D> &r, const K &k) { syclex_::nd_launch(q, r, k); }
template <int D, class K>
inline void launch(sycl::handler &h, const sycl::nd_range<D> &r, const K &k) { syclex_::nd_launch(h, r, k); }
template <class F>
inline void submit(sycl::queue &q, F &&cgf) { syclex_::submit(q, std::forward<F>(cgf)); }
inline void memcpy(sycl::queue &q, void *dst, const void *src, std::size_t n) { syclex_::memcpy(q, dst, src, n); }
inline void memset(sycl::queue &q, void *p, int v, std::size_t n) { syclex_::memset(q, p, v, n); }
#else
template <int D, class K>
inline void launch(sycl::queue &q, const sycl::nd_range<D> &r, const K &k) { q.parallel_for(r, k); }
template <int D, class K>
inline void launch(sycl::handler &h, const sycl::nd_range<D> &r, const K &k) { h.parallel_for(r, k); }
template <class F>
inline void submit(sycl::queue &q, F &&cgf) { q.submit(std::forward<F>(cgf)); }
inline void memcpy(sycl::queue &q, void *dst, const void *src, std::size_t n) { q.memcpy(dst, src, n); }
inline void memset(sycl::queue &q, void *p, int v, std::size_t n) { q.memset(p, v, n); }
#endif
inline void memcpy(sycl::queue *q, void *dst, const void *src, std::size_t n) { memcpy(stream(q), dst, src, n); }
// cudaMemcpy(..., cudaMemcpyDefault): device-to-device copies do not block the
// host in CUDA; anything touching host memory does.
inline void memcpy_auto(sycl::queue &q, void *dst, const void *src, std::size_t n) {
  const auto ctx = q.get_context();
  if (sycl::get_pointer_type(dst, ctx) == sycl::usm::alloc::device &&
      sycl::get_pointer_type(src, ctx) == sycl::usm::alloc::device)
    memcpy(q, dst, src, n);
  else
    q.memcpy(dst, src, n).wait();
}
inline void memset(sycl::queue *q, void *p, int v, std::size_t n) { memset(stream(q), p, v, n); }

// ---------------------------------------------------------------------------
// Staged kernel arguments.  DPC++ launch cost grows with the byte size of the
// kernel's captured arguments (~10 ns/byte on CUDA, vs. flat in CUDA), so large
// by-value structs are copied into a per-queue device arena and the kernel
// receives a pointer.  Small arguments pass through unchanged.
// ---------------------------------------------------------------------------
template <class T>
struct staged {
  const T *p;
};
// The kernel parameter keeps its constness: a 'T&' parameter is only produced
// for objects the translator proved are never written, so the const_cast is
// never used for a store.
template <class T>
inline T &unstage(const T &v) { return const_cast<T &>(v); }
template <class T>
inline T &unstage(const staged<T> &s) { return *const_cast<T *>(s.p); }

namespace detail {
struct arg_arena {
  static constexpr std::size_t cap = std::size_t(4) << 20;
  char *host = nullptr, *dev = nullptr;
  std::size_t off = 0;
  const void *put(sycl::queue &q, const void *src, std::size_t n, std::size_t align) {
    if (!dev) {
      dev = static_cast<char *>(sycl::malloc_device(cap, q));
      host = static_cast<char *>(sycl::malloc_host(cap, q));
    }
    off = (off + align - 1) / align * align;
    if (off + n > cap) {   // wrap: earlier copies/kernels must be done with the slots
      q.wait();
      off = 0;
    }
    std::memcpy(host + off, src, n);
    memcpy(q, dev + off, host + off, n);  // in-order queue: lands before the kernel
    const void *r = dev + off;
    off += n;
    return r;
  }
};
inline arg_arena &arena_for(sycl::queue &q) {
  static std::mutex m;
  static std::unordered_map<sycl::queue, arg_arena> arenas;
  std::lock_guard<std::mutex> g(m);
  return arenas[q];
}
}  // namespace detail

#ifndef CU2SYCL_STAGE_THRESHOLD
#define CU2SYCL_STAGE_THRESHOLD 256   // structs this big usually hold arrays indexed at run time
#endif
constexpr std::size_t stage_threshold = CU2SYCL_STAGE_THRESHOLD;
// Kernel parameter type for a by-value struct: a copy when small (stays in
// registers), a reference to the staged device copy when large.
template <class T>
using arg_t = std::conditional_t<(sizeof(T) >= stage_threshold && std::is_trivially_copyable_v<T>), T &, T>;
template <class T>
inline auto stage(sycl::queue &q, const T &v) {
  if constexpr (sizeof(T) >= stage_threshold && std::is_trivially_copyable_v<T>) {
    return staged<T>{static_cast<const T *>(detail::arena_for(q).put(q, &v, sizeof(T), alignof(T)))};
  } else {
    return v;
  }
}
template <class T>
inline auto stage(sycl::queue *q, const T &v) { return stage(stream(q), v); }

// ---------------------------------------------------------------------------
// Device symbols: storage for __constant__ / __device__ globals.  T may be an
// array type.  ptr() returns a device USM pointer of type T*; the host-side
// initializer (if any) is uploaded on first use.
// ---------------------------------------------------------------------------
template <class T>
struct symbol {
  T init{};
  T *dev = nullptr;
  T *ptr() {
    if (!dev) {
      auto &q = default_queue();
      void *raw = sycl::malloc_device(sizeof(T), q);
      q.memcpy(raw, &init, sizeof(T)).wait();
      dev = static_cast<T *>(raw);
    }
    return dev;
  }
};

template <class T>
inline void memcpy_to_symbol(symbol<T> &s, const void *src, std::size_t n, std::size_t off = 0,
                             sycl::queue *q = nullptr, bool sync = true) {
  auto e = stream(q).memcpy(const_cast<char *>(reinterpret_cast<const char *>(s.ptr())) + off, src, n);
  if (sync) e.wait();
}
template <class T>
inline void memcpy_from_symbol(void *dst, symbol<T> &s, std::size_t n, std::size_t off = 0,
                               sycl::queue *q = nullptr, bool sync = true) {
  auto e = stream(q).memcpy(dst, reinterpret_cast<const char *>(s.ptr()) + off, n);
  if (sync) e.wait();
}
template <class T>
inline void get_symbol_address(void **p, symbol<T> &s) {
  *p = s.ptr();
}

// ---------------------------------------------------------------------------
// dim3 and CUDA-layout vector types
// ---------------------------------------------------------------------------
struct dim3 {
  unsigned int x, y, z;
  constexpr dim3(unsigned int x_ = 1, unsigned int y_ = 1, unsigned int z_ = 1)
      : x(x_), y(y_), z(z_) {}
  operator sycl::range<3>() const { return sycl::range<3>(z, y, x); }
};

/// Dynamic shared memory is allocated in 16-byte chunks so any CUDA type
/// can be placed in it.
struct alignas(16) smem_chunk {
  unsigned char b[16];
};

#define CU2SYCL_VEC2(T, N, A)                                   \
  struct alignas(A) N##2 { T x, y; };                           \
  inline N##2 make_##N##2(T x, T y) { return N##2{x, y}; }
#define CU2SYCL_VEC3(T, N)                                      \
  struct N##3 { T x, y, z; };                                   \
  inline N##3 make_##N##3(T x, T y, T z) { return N##3{x, y, z}; }
#define CU2SYCL_VEC4(T, N, A)                                   \
  struct alignas(A) N##4 { T x, y, z, w; };                     \
  inline N##4 make_##N##4(T x, T y, T z, T w) { return N##4{x, y, z, w}; }
#define CU2SYCL_VEC1(T, N)                                      \
  struct N##1 { T x; };                                         \
  inline N##1 make_##N##1(T x) { return N##1{x}; }
#define CU2SYCL_VECS(T, N, A2, A4) \
  CU2SYCL_VEC1(T, N) CU2SYCL_VEC2(T, N, A2) CU2SYCL_VEC3(T, N) CU2SYCL_VEC4(T, N, A4)

CU2SYCL_VECS(float, float, 8, 16)
CU2SYCL_VECS(double, double, 16, 16)
CU2SYCL_VECS(int, int, 8, 16)
CU2SYCL_VECS(unsigned int, uint, 8, 16)
CU2SYCL_VECS(short, short, 4, 8)
CU2SYCL_VECS(unsigned short, ushort, 4, 8)
CU2SYCL_VECS(signed char, char, 2, 4)
CU2SYCL_VECS(unsigned char, uchar, 2, 4)
CU2SYCL_VECS(long long, longlong, 16, 16)
CU2SYCL_VECS(unsigned long long, ulonglong, 16, 16)
CU2SYCL_VECS(long, long, 2 * sizeof(long), 16)
CU2SYCL_VECS(unsigned long, ulong, 2 * sizeof(long), 16)
#undef CU2SYCL_VECS
#undef CU2SYCL_VEC1
#undef CU2SYCL_VEC2
#undef CU2SYCL_VEC3
#undef CU2SYCL_VEC4

// ---------------------------------------------------------------------------
// Device-side helpers
// ---------------------------------------------------------------------------

/// CUDA's min/max accept mixed argument types (usual arithmetic conversions).
template <class A, class B>
inline auto min(A a, B b) -> std::common_type_t<A, B> {
  using C = std::common_type_t<A, B>;
  return C(a) < C(b) ? C(a) : C(b);
}
template <class A, class B>
inline auto max(A a, B b) -> std::common_type_t<A, B> {
  using C = std::common_type_t<A, B>;
  return C(a) < C(b) ? C(b) : C(a);
}

// 'long' atomics are routed through 'long long' (same width on LP64): some
// backends only provide the long long builtins.
template <class T>
using atomic_t = std::conditional_t<
    std::is_integral_v<T> && sizeof(T) == 8,
    std::conditional_t<std::is_signed_v<T>, long long, unsigned long long>, T>;

template <sycl::access::address_space S = sycl::access::address_space::generic_space,
          sycl::memory_scope Sc = sycl::memory_scope::device, class T>
inline sycl::atomic_ref<atomic_t<T>, sycl::memory_order::relaxed, Sc, S> aref(T *p) {
  return sycl::atomic_ref<atomic_t<T>, sycl::memory_order::relaxed, Sc, S>(
      *reinterpret_cast<atomic_t<T> *>(p));
}

#define CU2SYCL_ATOMIC(NAME, OP) \
  template <sycl::access::address_space S = sycl::access::address_space::generic_space, \
            sycl::memory_scope Sc = sycl::memory_scope::device, class T, class U> \
  inline T NAME(T *p, U v) { \
    return static_cast<T>(aref<S, Sc>(p).OP(static_cast<atomic_t<T>>(static_cast<T>(v)))); \
  }
CU2SYCL_ATOMIC(atomic_add_ref, fetch_add)
CU2SYCL_ATOMIC(atomic_sub, fetch_sub)
CU2SYCL_ATOMIC(atomic_min, fetch_min)
CU2SYCL_ATOMIC(atomic_max, fetch_max)
CU2SYCL_ATOMIC(atomic_and, fetch_and)
CU2SYCL_ATOMIC(atomic_or, fetch_or)
CU2SYCL_ATOMIC(atomic_xor, fetch_xor)
CU2SYCL_ATOMIC(atomic_exch, exchange)
#undef CU2SYCL_ATOMIC

#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
// PTX atomics for the cases DPC++'s CUDA backend lowers poorly: float add
// becomes a compare-exchange loop and 64-bit compare-exchange is missing.
// Generic addressing is valid for global and shared memory alike.
#define CU2SYCL_PTX_SCOPED(SC, OP, ...) \
  if constexpr (SC == sycl::memory_scope::work_group) { \
    asm volatile("atom.relaxed.cta." OP __VA_ARGS__ : "memory"); \
  } else if constexpr (SC == sycl::memory_scope::system) { \
    asm volatile("atom.relaxed.sys." OP __VA_ARGS__ : "memory"); \
  } else { \
    asm volatile("atom.relaxed.gpu." OP __VA_ARGS__ : "memory"); \
  }
template <sycl::memory_scope Sc>
inline float ptx_add_f32(float *p, float v) {
  float r;
  CU2SYCL_PTX_SCOPED(Sc, "add.f32 %0, [%1], %2;", : "=f"(r) : "l"(p), "f"(v))
  return r;
}
// shared-memory form: generic atomics on shared memory are slower than .shared
inline float ptx_add_f32_shared(float *p, float v) {
  float r;
  unsigned long long a;
  asm("cvta.to.shared.u64 %0, %1;" : "=l"(a) : "l"(p));
  asm volatile("atom.relaxed.cta.shared.add.f32 %0, [%1], %2;" : "=f"(r) : "l"(a), "f"(v) : "memory");
  return r;
}
template <sycl::memory_scope Sc>
inline unsigned long long ptx_cas_b64(void *p, unsigned long long e, unsigned long long d) {
  unsigned long long r;
  CU2SYCL_PTX_SCOPED(Sc, "cas.b64 %0, [%1], %2, %3;", : "=l"(r) : "l"(p), "l"(e), "l"(d))
  return r;
}
#define CU2SYCL_PTX_SCOPED_U32 CU2SYCL_PTX_SCOPED
#endif

template <sycl::access::address_space S = sycl::access::address_space::generic_space,
          sycl::memory_scope Sc = sycl::memory_scope::device, class T, class U>
inline T atomic_add(T *p, U v) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  if constexpr (std::is_same_v<std::remove_cv_t<T>, float>) {
    if constexpr (S == sycl::access::address_space::local_space)
      return ptx_add_f32_shared(p, static_cast<float>(v));
    else
      return ptx_add_f32<Sc>(p, static_cast<float>(v));
  } else
#endif
  {
    return atomic_add_ref<S, Sc>(p, v);
  }
}

template <sycl::access::address_space S = sycl::access::address_space::generic_space,
          sycl::memory_scope Sc = sycl::memory_scope::device, class T, class U, class V>
inline T atomic_cas(T *p, U expected, V desired) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  if constexpr (sizeof(T) == 8 && std::is_integral_v<T>) {
    return static_cast<T>(ptx_cas_b64<Sc>(p, static_cast<unsigned long long>(static_cast<T>(expected)),
                                         static_cast<unsigned long long>(static_cast<T>(desired))));
  } else
#endif
  {
    atomic_t<T> e = static_cast<atomic_t<T>>(static_cast<T>(expected));
    aref<S, Sc>(p).compare_exchange_strong(e, static_cast<atomic_t<T>>(static_cast<T>(desired)));
    return static_cast<T>(e);
  }
}
template <sycl::access::address_space S = sycl::access::address_space::generic_space,
          sycl::memory_scope Sc = sycl::memory_scope::device>
inline unsigned int atomic_inc(unsigned int *p, unsigned int limit) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  // atom.inc has CUDA's wraparound semantics; a CAS loop serializes badly
  unsigned int res;
  if constexpr (S == sycl::access::address_space::local_space) {
    unsigned long long a;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(a) : "l"(p));
    asm volatile("atom.relaxed.cta.shared.inc.u32 %0, [%1], %2;" : "=r"(res) : "l"(a), "r"(limit) : "memory");
  } else {
    CU2SYCL_PTX_SCOPED_U32(Sc, "inc.u32 %0, [%1], %2;", : "=r"(res) : "l"(p), "r"(limit))
  }
  return res;
#endif
  auto r = aref<S, Sc>(p);
  unsigned int old = r.load();
  while (!r.compare_exchange_weak(old, old >= limit ? 0u : old + 1u)) {
  }
  return old;
}
template <sycl::access::address_space S = sycl::access::address_space::generic_space,
          sycl::memory_scope Sc = sycl::memory_scope::device>
inline unsigned int atomic_dec(unsigned int *p, unsigned int limit) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  unsigned int res;
  if constexpr (S == sycl::access::address_space::local_space) {
    unsigned long long a;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(a) : "l"(p));
    asm volatile("atom.relaxed.cta.shared.dec.u32 %0, [%1], %2;" : "=r"(res) : "l"(a), "r"(limit) : "memory");
  } else {
    CU2SYCL_PTX_SCOPED_U32(Sc, "dec.u32 %0, [%1], %2;", : "=r"(res) : "l"(p), "r"(limit))
  }
  return res;
#endif
  auto r = aref<S, Sc>(p);
  unsigned int old = r.load();
  while (!r.compare_exchange_weak(old, (old == 0u || old > limit) ? limit : old - 1u)) {
  }
  return old;
}

// --- warp (sub-group) operations with exact CUDA semantics -----------------
// SYCL leaves out-of-range shifts unspecified; CUDA returns the caller's own
// value.  `width` partitions the warp into independent segments like CUDA.
template <class T>
inline T shfl(sycl::sub_group sg, T v, int src, int width = 32) {
  unsigned lane = sg.get_local_linear_id();
  unsigned base = lane & ~(unsigned)(width - 1);
  return sycl::select_from_group(sg, v, base + ((unsigned)src & (unsigned)(width - 1)));
}
template <class T>
inline T shfl_down(sycl::sub_group sg, T v, unsigned d, int width = 32) {
  unsigned lane = sg.get_local_linear_id();
  T r = sycl::shift_group_left(sg, v, d);
  if (width == 32) return (lane + d < 32u) ? r : v;
  unsigned seg = lane & (unsigned)(width - 1);
  return (seg + d < (unsigned)width) ? r : v;
}
template <class T>
inline T shfl_up(sycl::sub_group sg, T v, unsigned d, int width = 32) {
  unsigned lane = sg.get_local_linear_id();
  T r = sycl::shift_group_right(sg, v, d);
  unsigned seg = lane & (unsigned)(width - 1);
  return (seg >= d) ? r : v;
}
template <class T>
inline T shfl_xor(sycl::sub_group sg, T v, unsigned m, int width = 32) {
  if (width == 32) return sycl::permute_group_by_xor(sg, v, m);
  unsigned lane = sg.get_local_linear_id();
  unsigned dst = lane ^ m;
  unsigned base = lane & ~(unsigned)(width - 1);
  if (dst >= base + (unsigned)width) dst = lane;
  return sycl::select_from_group(sg, v, dst);
}
inline unsigned int ballot(sycl::sub_group sg, bool p) {
  unsigned lane = sg.get_local_linear_id();
  return sycl::reduce_over_group(sg, p ? (1u << lane) : 0u, sycl::bit_or<unsigned int>());
}

// --- warp_item: CUDA warp layout for multi-dimensional blocks ---------------
// SYCL does not specify how sub-groups are formed from a 2-D/3-D work-group,
// while CUDA forms warps from consecutive linear thread ids (x fastest).  For
// kernels that use warp operations with multi-dimensional blocks, cu2sycl
// launches a 1-D nd_range and reconstructs the N-D ids here, so sub-groups are
// exactly CUDA warps.  The interface mirrors sycl::nd_item<D>.
template <int D>
struct warp_item {
  sycl::nd_item<1> it;
  sycl::range<D> lr, gr;
  sycl::id<D> lid, grp;
  warp_item(const sycl::nd_item<1> &i, const sycl::range<D> &local, const sycl::range<D> &groups)
      : it(i), lr(local), gr(groups) {
    // 32-bit decomposition: 64-bit division is emulated on GPUs
    unsigned a = (unsigned)i.get_local_linear_id();
    for (int d = D - 1; d >= 0; --d) {
      lid[d] = a % (unsigned)lr[d];
      a /= (unsigned)lr[d];
    }
    std::size_t b = i.get_group_linear_id();
    if (b <= 0xffffffffu) {
      unsigned b32 = (unsigned)b;
      for (int d = D - 1; d >= 0; --d) {
        grp[d] = b32 % (unsigned)gr[d];
        b32 /= (unsigned)gr[d];
      }
    } else {
      for (int d = D - 1; d >= 0; --d) {
        grp[d] = b % gr[d];
        b /= gr[d];
      }
    }
  }
  std::size_t get_local_id(int d) const { return lid[d]; }
  sycl::id<D> get_local_id() const { return lid; }
  std::size_t get_group(int d) const { return grp[d]; }
  sycl::group<1> get_group() const { return it.get_group(); }
  sycl::id<D> get_group_id() const { return grp; }
  std::size_t get_local_range(int d) const { return lr[d]; }
  sycl::range<D> get_local_range() const { return lr; }
  std::size_t get_group_range(int d) const { return gr[d]; }
  std::size_t get_global_id(int d) const { return grp[d] * lr[d] + lid[d]; }
  std::size_t get_global_range(int d) const { return gr[d] * lr[d]; }
  std::size_t get_local_linear_id() const { return it.get_local_linear_id(); }
  sycl::sub_group get_sub_group() const { return it.get_sub_group(); }
};

// --- cooperative groups (thread_block / thread_block_tile) ------------------
namespace cg {
template <int D, class Item = sycl::nd_item<D>>
struct thread_block {
  Item it;
  void sync() const { sycl::group_barrier(it.get_group()); }
  unsigned thread_rank() const { return (unsigned)it.get_local_linear_id(); }
  unsigned size() const { return (unsigned)it.get_local_range().size(); }
  unsigned num_threads() const { return size(); }
  auto group() const { return it.get_group(); }
  dim3 group_index() const { return idx3(it.get_group_id()); }
  dim3 thread_index() const { return idx3(it.get_local_id()); }
  dim3 group_dim() const { return idx3(it.get_local_range()); }
  template <class V>
  static dim3 idx3(V v) {
    if constexpr (D == 1) return dim3((unsigned)v[0]);
    else if constexpr (D == 2) return dim3((unsigned)v[1], (unsigned)v[0]);
    else return dim3((unsigned)v[2], (unsigned)v[1], (unsigned)v[0]);
  }
};
template <int D>
inline thread_block<D> this_thread_block(const sycl::nd_item<D> &it) { return {it}; }
template <int D>
inline thread_block<D, warp_item<D>> this_thread_block(const warp_item<D> &it) { return {it}; }

/// A tile of N <= 32 consecutive threads.  N == 32 is exactly a sub-group;
/// smaller tiles are segments of the sub-group.
template <unsigned N>
struct thread_block_tile {
  sycl::sub_group sg;
  unsigned lane() const { return (unsigned)sg.get_local_linear_id(); }
  unsigned thread_rank() const { return lane() % N; }
  /// index of this tile within the thread block
  unsigned meta_group_rank() const {
    return (unsigned)sg.get_group_linear_id() * (32u / N) + lane() / N;
  }
  unsigned meta_group_size() const { return (unsigned)sg.get_group_linear_range() * (32u / N); }
  static constexpr unsigned size() { return N; }
  static constexpr unsigned num_threads() { return N; }
  void sync() const { sycl::group_barrier(sg); }
  template <class T> T shfl(T v, int src) const { return cu2sycl::shfl(sg, v, src, (int)N); }
  template <class T> T shfl_down(T v, unsigned d) const { return cu2sycl::shfl_down(sg, v, d, (int)N); }
  template <class T> T shfl_up(T v, unsigned d) const { return cu2sycl::shfl_up(sg, v, d, (int)N); }
  template <class T> T shfl_xor(T v, unsigned m) const { return cu2sycl::shfl_xor(sg, v, m, (int)N); }
  unsigned ballot(bool p) const {
    unsigned b = cu2sycl::ballot(sg, p);
    if constexpr (N == 32) return b;
    else return (b >> ((lane() / N) * N)) & ((1u << N) - 1u);
  }
  bool any(bool p) const { return ballot(p) != 0u; }
  bool all(bool p) const {
    if constexpr (N == 32) return sycl::all_of_group(sg, p);
    else return ballot(p) == ((1u << N) - 1u);
  }
};
template <unsigned N, int D, class I>
inline thread_block_tile<N> tiled_partition(const thread_block<D, I> &b) {
  static_assert(N <= 32 && (N & (N - 1)) == 0, "tile size must be a power of two <= 32");
  return {b.it.get_sub_group()};
}

template <class T> struct plus { T operator()(T a, T b) const { return a + b; } };
template <class T> struct less { T operator()(T a, T b) const { return b < a ? b : a; } };
template <class T> struct greater { T operator()(T a, T b) const { return a < b ? b : a; } };
template <class T> struct bit_and { T operator()(T a, T b) const { return a & b; } };
template <class T> struct bit_or { T operator()(T a, T b) const { return a | b; } };
template <class T> struct bit_xor { T operator()(T a, T b) const { return a ^ b; } };

template <class G> inline void sync(const G &g) { g.sync(); }

/// cg::reduce over a tile (butterfly; every lane receives the result).
template <unsigned N, class T, class Op>
inline T reduce(const thread_block_tile<N> &t, T v, Op op) {
  if constexpr (N == 32) {
    if constexpr (std::is_same_v<Op, plus<T>>) return sycl::reduce_over_group(t.sg, v, sycl::plus<T>());
    else if constexpr (std::is_same_v<Op, less<T>>) return sycl::reduce_over_group(t.sg, v, sycl::minimum<T>());
    else if constexpr (std::is_same_v<Op, greater<T>>) return sycl::reduce_over_group(t.sg, v, sycl::maximum<T>());
  }
  for (unsigned m = N / 2; m > 0; m >>= 1) v = op(v, t.shfl_xor(v, m));
  return v;
}
#if defined(SYCL_EXT_ONEAPI_NON_UNIFORM_GROUPS)
// coalesced_threads(): the currently active work-items of the sub-group
// (sycl_ext_oneapi_non_uniform_groups' opportunistic group).
struct coalesced_group {
  decltype(sycl::ext::oneapi::experimental::this_work_item::get_opportunistic_group()) g;
  unsigned thread_rank() const { return (unsigned)g.get_local_linear_id(); }
  unsigned size() const { return (unsigned)g.get_local_linear_range(); }
  unsigned num_threads() const { return size(); }
  template <class T>
  T shfl(T v, unsigned src) const { return sycl::select_from_group(g, v, src); }
  template <class T>
  bool any(T p) const { return sycl::any_of_group(g, (bool)p); }
  template <class T>
  bool all(T p) const { return sycl::all_of_group(g, (bool)p); }
  void sync() const { sycl::group_barrier(g); }
};
inline coalesced_group coalesced_threads() {
  return {sycl::ext::oneapi::experimental::this_work_item::get_opportunistic_group()};
}
#endif
}  // namespace cg

// --- bit / conversion intrinsics -------------------------------------------
inline int ffs(int x) { return x == 0 ? 0 : (int)sycl::ctz((unsigned)x) + 1; }
inline int ffsll(long long x) { return x == 0 ? 0 : (int)sycl::ctz((unsigned long long)x) + 1; }
inline unsigned int brev(unsigned int x) {
  x = ((x >> 1) & 0x55555555u) | ((x & 0x55555555u) << 1);
  x = ((x >> 2) & 0x33333333u) | ((x & 0x33333333u) << 2);
  x = ((x >> 4) & 0x0F0F0F0Fu) | ((x & 0x0F0F0F0Fu) << 4);
  x = ((x >> 8) & 0x00FF00FFu) | ((x & 0x00FF00FFu) << 8);
  return (x >> 16) | (x << 16);
}
template <class T>
inline void sincos(T x, T *s, T *c) {
  T cv;
  *s = sycl::sincos(x, &cv);   // one fused call, like CUDA's sincosf
  *c = cv;
}
inline void fast_sincos(float x, float *s, float *c) {   // __sincosf
  *s = sycl::native::sin(x);
  *c = sycl::native::cos(x);
}
inline int float2int_rn(float x) { return (int)sycl::rint(x); }
inline unsigned int byte_perm(unsigned int x, unsigned int y, unsigned int s) {
  unsigned long long v = ((unsigned long long)y << 32) | x;
  unsigned int r = 0;
  for (int i = 0; i < 4; ++i) r |= (unsigned int)((v >> (8 * ((s >> (4 * i)) & 7))) & 0xff) << (8 * i);
  return r;
}
inline unsigned long long brevll(unsigned long long x) {
  return ((unsigned long long)brev((unsigned int)x) << 32) | brev((unsigned int)(x >> 32));
}
// --- SIMD-in-a-word intrinsics (__v*2: two 16-bit lanes, __v*4: four 8-bit lanes)
// Each lane is computed independently (no carries between lanes); the result
// lane keeps the low B bits.  Signed variants sign-extend the lanes first.
namespace detail {
template <int B, bool S> inline int simd_lane(unsigned int x, int i) {
  const unsigned int v = (x >> (i * B)) & ((1u << B) - 1u);
  return S ? (int)(v ^ (1u << (B - 1))) - (1 << (B - 1)) : (int)v;
}
template <int B, bool S, class F> inline unsigned int simd2(unsigned int a, unsigned int b, F f) {
  unsigned int r = 0;
  for (int i = 0; i < 32 / B; ++i)
    r |= ((unsigned int)f(simd_lane<B, S>(a, i), simd_lane<B, S>(b, i)) & ((1u << B) - 1u)) << (i * B);
  return r;
}
template <int B, bool S> inline int simd_sat(int v) {
  const int lo = S ? -(1 << (B - 1)) : 0, hi = S ? (1 << (B - 1)) - 1 : (1 << B) - 1;
  return v < lo ? lo : (v > hi ? hi : v);
}
template <int B, bool S> inline unsigned int simd_sad(unsigned int a, unsigned int b) {
  unsigned int s = 0;
  for (int i = 0; i < 32 / B; ++i) {
    const int d = simd_lane<B, S>(a, i) - simd_lane<B, S>(b, i);
    s += (unsigned int)(d < 0 ? -d : d);
  }
  return s;
}
}  // namespace detail
#define CU2SYCL_SIMD(name, B, S, expr)                                              \
  inline unsigned int name(unsigned int a, unsigned int b) {                        \
    return detail::simd2<B, S>(a, b, [](int x, int y) { return (expr); });          \
  }
#define CU2SYCL_SIMD_ALL(n, B, M)                                                   \
  CU2SYCL_SIMD(vadd##n, B, false, x + y)                                            \
  CU2SYCL_SIMD(vsub##n, B, false, x - y)                                            \
  CU2SYCL_SIMD(vaddss##n, B, true, (detail::simd_sat<B, true>(x + y)))              \
  CU2SYCL_SIMD(vaddus##n, B, false, (detail::simd_sat<B, false>(x + y)))            \
  CU2SYCL_SIMD(vsubss##n, B, true, (detail::simd_sat<B, true>(x - y)))              \
  CU2SYCL_SIMD(vsubus##n, B, false, (detail::simd_sat<B, false>(x - y)))            \
  CU2SYCL_SIMD(vabsdiffs##n, B, true, (x > y ? x - y : y - x))                      \
  CU2SYCL_SIMD(vabsdiffu##n, B, false, (x > y ? x - y : y - x))                     \
  CU2SYCL_SIMD(vavgu##n, B, false, (x + y + 1) >> 1)                                \
  CU2SYCL_SIMD(vavgs##n, B, true, (x + y < 0 ? (x + y) >> 1 : (x + y + 1) >> 1))    \
  CU2SYCL_SIMD(vhaddu##n, B, false, (x + y) >> 1)                                   \
  CU2SYCL_SIMD(vmaxs##n, B, true, (x > y ? x : y))                                  \
  CU2SYCL_SIMD(vmaxu##n, B, false, (x > y ? x : y))                                 \
  CU2SYCL_SIMD(vmins##n, B, true, (x < y ? x : y))                                  \
  CU2SYCL_SIMD(vminu##n, B, false, (x < y ? x : y))                                 \
  CU2SYCL_SIMD(vcmpeq##n, B, false, (x == y ? M : 0))                               \
  CU2SYCL_SIMD(vcmpne##n, B, false, (x != y ? M : 0))                               \
  CU2SYCL_SIMD(vcmpges##n, B, true, (x >= y ? M : 0))                               \
  CU2SYCL_SIMD(vcmpgeu##n, B, false, (x >= y ? M : 0))                              \
  CU2SYCL_SIMD(vcmpgts##n, B, true, (x > y ? M : 0))                                \
  CU2SYCL_SIMD(vcmpgtu##n, B, false, (x > y ? M : 0))                               \
  CU2SYCL_SIMD(vcmples##n, B, true, (x <= y ? M : 0))                               \
  CU2SYCL_SIMD(vcmpleu##n, B, false, (x <= y ? M : 0))                              \
  CU2SYCL_SIMD(vcmplts##n, B, true, (x < y ? M : 0))                                \
  CU2SYCL_SIMD(vcmpltu##n, B, false, (x < y ? M : 0))                               \
  CU2SYCL_SIMD(vseteq##n, B, false, (x == y ? 1 : 0))                               \
  CU2SYCL_SIMD(vsetne##n, B, false, (x != y ? 1 : 0))                               \
  CU2SYCL_SIMD(vsetges##n, B, true, (x >= y ? 1 : 0))                               \
  CU2SYCL_SIMD(vsetgeu##n, B, false, (x >= y ? 1 : 0))                              \
  CU2SYCL_SIMD(vsetgts##n, B, true, (x > y ? 1 : 0))                                \
  CU2SYCL_SIMD(vsetgtu##n, B, false, (x > y ? 1 : 0))                               \
  CU2SYCL_SIMD(vsetles##n, B, true, (x <= y ? 1 : 0))                               \
  CU2SYCL_SIMD(vsetleu##n, B, false, (x <= y ? 1 : 0))                              \
  CU2SYCL_SIMD(vsetlts##n, B, true, (x < y ? 1 : 0))                                \
  CU2SYCL_SIMD(vsetltu##n, B, false, (x < y ? 1 : 0))                               \
  inline unsigned int vabs##n(unsigned int a) { return vabsdiffs##n(a, 0u); }       \
  inline unsigned int vabsss##n(unsigned int a) {                                   \
    return detail::simd2<B, true>(a, 0u, [](int x, int) { return detail::simd_sat<B, true>(x < 0 ? -x : x); }); \
  }                                                                                 \
  inline unsigned int vneg##n(unsigned int a) { return vsub##n(0u, a); }            \
  inline unsigned int vnegss##n(unsigned int a) { return vsubss##n(0u, a); }        \
  inline unsigned int vsads##n(unsigned int a, unsigned int b) { return detail::simd_sad<B, true>(a, b); } \
  inline unsigned int vsadu##n(unsigned int a, unsigned int b) { return detail::simd_sad<B, false>(a, b); }
CU2SYCL_SIMD_ALL(2, 16, 0xffff)
CU2SYCL_SIMD_ALL(4, 8, 0xff)
#undef CU2SYCL_SIMD_ALL
#undef CU2SYCL_SIMD

// __dp4a / __dp2a_lo / __dp2a_hi: byte (and halfword) dot products with accumulate
inline int dp4a(int a, int b, int c) {
  for (int i = 0; i < 4; ++i) c += detail::simd_lane<8, true>((unsigned int)a, i) * detail::simd_lane<8, true>((unsigned int)b, i);
  return c;
}
inline unsigned int dp4a(unsigned int a, unsigned int b, unsigned int c) {
  for (int i = 0; i < 4; ++i)
    c += (unsigned int)(detail::simd_lane<8, false>(a, i) * detail::simd_lane<8, false>(b, i));
  return c;
}
inline int dp2a_lo(int a, int b, int c) {   // a: two 16-bit lanes, b: low two bytes
  for (int i = 0; i < 2; ++i) c += detail::simd_lane<16, true>((unsigned int)a, i) * detail::simd_lane<8, true>((unsigned int)b, i);
  return c;
}
inline int dp2a_hi(int a, int b, int c) {   // a: two 16-bit lanes, b: high two bytes
  for (int i = 0; i < 2; ++i) c += detail::simd_lane<16, true>((unsigned int)a, i) * detail::simd_lane<8, true>((unsigned int)b, i + 2);
  return c;
}
inline unsigned int dp2a_lo(unsigned int a, unsigned int b, unsigned int c) {
  for (int i = 0; i < 2; ++i) c += (unsigned int)(detail::simd_lane<16, false>(a, i) * detail::simd_lane<8, false>(b, i));
  return c;
}
inline unsigned int dp2a_hi(unsigned int a, unsigned int b, unsigned int c) {
  for (int i = 0; i < 2; ++i) c += (unsigned int)(detail::simd_lane<16, false>(a, i) * detail::simd_lane<8, false>(b, i + 2));
  return c;
}

// __trap: abort the kernel.  __nanosleep: a scheduling hint; CUDA allows any
// duration in [0, 2*t], so returning immediately is conforming.
inline void trap() {
#ifdef __SYCL_DEVICE_ONLY__
  __builtin_trap();
#else
  std::abort();
#endif
}
inline void nanosleep(unsigned int) {}

// __mul24 / __umul24: product of the low 24 bits (sign-extended for __mul24).
inline int mul24(int a, int b) { return ((a << 8) >> 8) * ((b << 8) >> 8); }
inline unsigned int umul24(unsigned int a, unsigned int b) { return (a & 0xffffffu) * (b & 0xffffffu); }

// --- warp match --------------------------------------------------------------
template <class T>
inline unsigned int match_any(const sycl::sub_group &sg, T v) {
  unsigned int r = 0;
  const unsigned int n = sg.get_local_range()[0];
  for (unsigned int l = 0; l < n; ++l)
    if (sycl::select_from_group(sg, v, l) == v) r |= 1u << l;
  return r;
}
template <class T>
inline unsigned int match_all(const sycl::sub_group &sg, T v, int *pred) {
  const bool same = sycl::all_of_group(sg, sycl::group_broadcast(sg, v, 0) == v);
  if (pred) *pred = same;
  if (!same) return 0u;
  const unsigned int n = sg.get_local_range()[0];
  return n >= 32 ? 0xffffffffu : ((1u << n) - 1u);
}

}  // namespace cu2sycl

// CUDA's global min/max overloads (math_functions.hpp) for code that calls
// them unqualified from places cu2sycl does not rewrite (e.g. macro bodies).
#ifndef CU2SYCL_NO_GLOBAL_MINMAX
#define CU2SYCL_MINMAX(T)                                                   \
  inline T min(T a, T b) { return b < a ? b : a; }                          \
  inline T max(T a, T b) { return a < b ? b : a; }
CU2SYCL_MINMAX(int)
CU2SYCL_MINMAX(unsigned int)
CU2SYCL_MINMAX(long)
CU2SYCL_MINMAX(unsigned long)
CU2SYCL_MINMAX(long long)
CU2SYCL_MINMAX(unsigned long long)
CU2SYCL_MINMAX(float)
CU2SYCL_MINMAX(double)
#undef CU2SYCL_MINMAX
#endif

// CUDA spells these in the global namespace.
using cu2sycl::dim3;
#define CU2SYCL_USING_VEC(N) \
  using cu2sycl::N##1; using cu2sycl::N##2; using cu2sycl::N##3; using cu2sycl::N##4; \
  using cu2sycl::make_##N##1; using cu2sycl::make_##N##2; using cu2sycl::make_##N##3; \
  using cu2sycl::make_##N##4;
CU2SYCL_USING_VEC(float)
CU2SYCL_USING_VEC(double)
CU2SYCL_USING_VEC(int)
CU2SYCL_USING_VEC(uint)
CU2SYCL_USING_VEC(short)
CU2SYCL_USING_VEC(ushort)
CU2SYCL_USING_VEC(char)
CU2SYCL_USING_VEC(uchar)
CU2SYCL_USING_VEC(longlong)
CU2SYCL_USING_VEC(ulonglong)
CU2SYCL_USING_VEC(long)
CU2SYCL_USING_VEC(ulong)
#undef CU2SYCL_USING_VEC
