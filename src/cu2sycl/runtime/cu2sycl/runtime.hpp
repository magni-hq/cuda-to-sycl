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

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>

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
  p.major = 8;
  p.minor = 0;
  p.l2CacheSize = (int)d.get_info<sycl::info::device::global_mem_cache_size>();
  p.maxThreadsPerMultiProcessor = p.maxThreadsPerBlock;
  p.concurrentKernels = 1;
  p.unifiedAddressing = 1;
  p.managedMemory = d.has(sycl::aspect::usm_shared_allocations);
  return p;
}

inline void mem_get_info(std::size_t *free_b, std::size_t *total_b) {
  auto d = default_queue().get_device();
  std::size_t total = d.get_info<sycl::info::device::global_mem_size>();
  if (total_b) *total_b = total;
  if (free_b) *free_b = total;  // SYCL has no portable free-memory query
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
};
using event_t = event_impl *;

inline event_t event_create() { return new event_impl(); }
inline void event_destroy(event_t e) {
  if (e && e->recorded) e->ev.wait();
  delete e;
}
inline void event_record(event_t e, sycl::queue *s = nullptr) {
  e->recorded = true;
  e->ev = stream(s).submit([&](sycl::handler &h) {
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
  return std::chrono::duration<float, std::milli>(b->t - a->t).count();
}
inline void stream_wait_event(sycl::queue *s, event_t e) {
  if (e && e->recorded) stream(s).ext_oneapi_submit_barrier({e->ev});
}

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
      dev = static_cast<T *>(sycl::malloc_device(sizeof(T), q));
      q.memcpy(dev, &init, sizeof(T)).wait();
    }
    return dev;
  }
};

template <class T>
inline void memcpy_to_symbol(symbol<T> &s, const void *src, std::size_t n, std::size_t off = 0,
                             sycl::queue *q = nullptr, bool sync = true) {
  auto e = stream(q).memcpy(reinterpret_cast<char *>(s.ptr()) + off, src, n);
  if (sync) e.wait();
}
template <class T>
inline void memcpy_from_symbol(void *dst, symbol<T> &s, std::size_t n, std::size_t off = 0,
                               sycl::queue *q = nullptr, bool sync = true) {
  auto e = stream(q).memcpy(dst, reinterpret_cast<char *>(s.ptr()) + off, n);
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
#define CU2SYCL_VECS(T, N, A2, A4) CU2SYCL_VEC2(T, N, A2) CU2SYCL_VEC3(T, N) CU2SYCL_VEC4(T, N, A4)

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
#undef CU2SYCL_VECS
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

template <sycl::access::address_space S = sycl::access::address_space::generic_space,
          sycl::memory_scope Sc = sycl::memory_scope::device, class T>
inline sycl::atomic_ref<T, sycl::memory_order::relaxed, Sc, S> aref(T *p) {
  return sycl::atomic_ref<T, sycl::memory_order::relaxed, Sc, S>(*p);
}

#define CU2SYCL_ATOMIC(NAME, OP)                                                         \
  template <sycl::access::address_space S = sycl::access::address_space::generic_space, \
            sycl::memory_scope Sc = sycl::memory_scope::device, class T, class U>       \
  inline T NAME(T *p, U v) {                                                            \
    return aref<S, Sc>(p).OP(static_cast<T>(v));                                        \
  }
CU2SYCL_ATOMIC(atomic_add, fetch_add)
CU2SYCL_ATOMIC(atomic_sub, fetch_sub)
CU2SYCL_ATOMIC(atomic_min, fetch_min)
CU2SYCL_ATOMIC(atomic_max, fetch_max)
CU2SYCL_ATOMIC(atomic_and, fetch_and)
CU2SYCL_ATOMIC(atomic_or, fetch_or)
CU2SYCL_ATOMIC(atomic_xor, fetch_xor)
CU2SYCL_ATOMIC(atomic_exch, exchange)
#undef CU2SYCL_ATOMIC

template <sycl::access::address_space S = sycl::access::address_space::generic_space,
          sycl::memory_scope Sc = sycl::memory_scope::device, class T, class U, class V>
inline T atomic_cas(T *p, U expected, V desired) {
  T e = static_cast<T>(expected);
  aref<S, Sc>(p).compare_exchange_strong(e, static_cast<T>(desired));
  return e;
}
template <sycl::access::address_space S = sycl::access::address_space::generic_space,
          sycl::memory_scope Sc = sycl::memory_scope::device>
inline unsigned int atomic_inc(unsigned int *p, unsigned int limit) {
  auto r = aref<S, Sc>(p);
  unsigned int old = r.load();
  while (!r.compare_exchange_weak(old, old >= limit ? 0u : old + 1u)) {
  }
  return old;
}
template <sycl::access::address_space S = sycl::access::address_space::generic_space,
          sycl::memory_scope Sc = sycl::memory_scope::device>
inline unsigned int atomic_dec(unsigned int *p, unsigned int limit) {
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
  *s = sycl::sin(x);
  *c = sycl::cos(x);
}
inline int float2int_rn(float x) { return (int)sycl::rint(x); }
inline unsigned int byte_perm(unsigned int x, unsigned int y, unsigned int s) {
  unsigned long long v = ((unsigned long long)y << 32) | x;
  unsigned int r = 0;
  for (int i = 0; i < 4; ++i) r |= (unsigned int)((v >> (8 * ((s >> (4 * i)) & 7))) & 0xff) << (8 * i);
  return r;
}

}  // namespace cu2sycl

// CUDA spells these in the global namespace.
using cu2sycl::dim3;
#define CU2SYCL_USING_VEC(N) \
  using cu2sycl::N##2; using cu2sycl::N##3; using cu2sycl::N##4; \
  using cu2sycl::make_##N##2; using cu2sycl::make_##N##3; using cu2sycl::make_##N##4;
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
#undef CU2SYCL_USING_VEC
