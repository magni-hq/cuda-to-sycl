// cu2sycl/runtime.hpp — minimal header-only support library for code
// produced by the cu2sycl CUDA->SYCL translator.
//
// Design goal: generated code uses plain SYCL 2020 wherever a direct
// equivalent exists.  This header only provides what SYCL has no spelling
// for: CUDA-layout vector types, dim3, stream/event semantics, device
// symbols (__constant__/__device__ globals), CUDA-exact warp shuffles and a
// handful of type-generic atomics/intrinsics.  It is intentionally small and
// has no dependency other than <sycl/sycl.hpp>.
//
// Device and queue: device 0 is the device chosen by sycl::default_selector_v
// (so ONEAPI_DEVICE_SELECTOR picks it, as for any SYCL program); further
// devices of the same type follow it for cudaSetDevice.  The default queue
// (CUDA's default stream, cu2sycl::default_queue()) and every queue made by
// cudaStreamCreate are in-order queues on that device, so kernels and copies
// on one stream run in submission order exactly as in CUDA.  Code that wants
// its own sycl::queue can use cu2sycl::default_queue() instead of creating one.
//
// Launches go through cu2sycl::launch, which uses the oneAPI enqueue-functions
// extension (nd_launch: no event per launch) when the compiler provides it and
// plain queue::parallel_for otherwise.
#pragma once
#include "cu2sycl/exceptions.hpp"

#include <sycl/sycl.hpp>
#include "ptx.hpp"
// DPC++ leaves SYCL_EXTERNAL undefined under -fno-sycl-rdc (no cross-TU device
// calls); the libdevice (__nv_*) declarations here only need device linkage
#ifndef SYCL_EXTERNAL
#ifdef __SYCL_DEVICE_ONLY__
#define SYCL_EXTERNAL __attribute__((sycl_device))
#else
#define SYCL_EXTERNAL
#endif
#endif
#if __has_include(<sycl/ext/oneapi/experimental/cuda/builtins.hpp>)
#include <sycl/ext/oneapi/experimental/cuda/builtins.hpp>
#endif
#if __has_include(<sycl/ext/oneapi/experimental/profiling_tag.hpp>)
#include <sycl/ext/oneapi/experimental/profiling_tag.hpp>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cfloat>
#include <climits>
#include <cmath>
#include <math.h>
#include <cstdint>
#if defined(__linux__)
#include <dlfcn.h>
#endif
#include <cstdlib>
#include <ctime>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <tuple>
#include <optional>
#include <functional>
#include <string>
#include <type_traits>
#include <vector>

// Defined in the device compilation pass only: code the translator keeps to the
// device (inline PTX) is guarded with it rather than with __SYCL_DEVICE_ONLY__,
// which the translator reserves for the CUDA source's own SYCL branches.
#ifdef __SYCL_DEVICE_ONLY__
#define CU2SYCL_DEVICE_PASS 1
#endif

// CUDA runtime version that translated code sees in `#if CUDART_VERSION >= ...`
// (undefined would silently select pre-CUDA-11 branches).  Override with -D.
#ifndef CUDART_VERSION
#define CUDART_VERSION 12000
#endif
// <cuda.h> (driver API) version, consistent with CUDART_VERSION
#ifndef CUDA_VERSION
#define CUDA_VERSION CUDART_VERSION
#endif
// nvcc's own version, which feature tests in CUDA headers use
// ('#if __CUDACC_VER_MAJOR__ >= 11' around mma / bf16 paths): the same release
#ifndef __CUDACC_VER_MAJOR__
#define __CUDACC_VER_MAJOR__ (CUDART_VERSION / 1000)
#endif
#ifndef __CUDACC_VER_MINOR__
#define __CUDACC_VER_MINOR__ (CUDART_VERSION % 1000 / 10)
#endif
#ifndef __CUDACC_VER_BUILD__
#define __CUDACC_VER_BUILD__ 0
#endif
// The CUDA headers this runtime replaces are "included": code guarded by their
// include guards (cuda-samples' helper_cuda.h: '#ifdef __DRIVER_TYPES_H__')
// stays visible, and a CUDA header kept by the program does not pull in
// vector_types.h a second time (its float4 would clash with cu2sycl's).
#ifndef __CUDA_RUNTIME_H__
#define __CUDA_RUNTIME_H__
#endif
#ifndef __CUDA_RUNTIME_API_H__
#define __CUDA_RUNTIME_API_H__
#endif
#ifndef __DRIVER_TYPES_H__
#define __DRIVER_TYPES_H__
#endif
#ifndef __VECTOR_TYPES_H__
#define __VECTOR_TYPES_H__
#endif

// nvcc accepts narrowing in braced initialisation ('uchar4 v = {s.x, s.y, ..}'
// with ushort fields) with a warning; clang makes it an error by default
#pragma clang diagnostic ignored "-Wc++11-narrowing"

namespace cu2sycl {
/// T& spelled without a '(' after T's name (implicit array parameters whose
/// element type is also a function-like macro of the program: 'float4(a,b,c,d)')
template <class T> using lref = T &;
/// C's 'void *' converts to any object pointer; C++'s does not.  A C source
/// translated as C++ wraps such a value in this ('p->buf = c_void_ptr{malloc(n)}').
struct c_void_ptr {
  void *p;
  template <class T>
  operator T *() const { return static_cast<T *>(p); }
};

// ---------------------------------------------------------------------------
// Devices and queues
// ---------------------------------------------------------------------------
namespace detail {
struct state {
  std::vector<sycl::device> devices;
  // default queue per device, created on first use; read without the lock
  std::unique_ptr<std::atomic<sycl::queue *>[]> queues;
  std::vector<sycl::queue *> streams;  // user-created streams
  std::mutex mu;
  // bytes of device/managed memory allocated through cu2sycl, per device
  // (free-memory estimate where the backend cannot report it)
  std::vector<std::size_t> allocated;
  std::unordered_map<const void *, std::pair<int, std::size_t>> allocs;
  state() {
    CU2SYCL_TRY {
      sycl::device d{sycl::default_selector_v};
      devices.push_back(d);
      // the other devices of the default device's type on its backend, as
      // CUDA lists each GPU of its one driver once: an Intel GPU is also an
      // OpenCL device next to its Level Zero one, and listing both made
      // ggml split a model across two "GPUs" that are the same hardware
      for (auto &x : sycl::device::get_devices())
        if (x != d && x.get_backend() == d.get_backend() &&
            x.get_info<sycl::info::device::device_type>() ==
                d.get_info<sycl::info::device::device_type>())
          devices.push_back(x);
    } CU2SYCL_CATCH_ALL {
      devices = sycl::device::get_devices();
    }
    queues.reset(new std::atomic<sycl::queue *>[devices.size() ? devices.size() : 1]);
    for (std::size_t i = 0; i < devices.size(); ++i) queues[i].store(nullptr);
    allocated.assign(devices.size(), 0);
  }
  static state &get() {
    static state s;
    return s;
  }
};
/// The calling thread's current device (cudaSetDevice is per host thread).
inline int &current_device() {
  static thread_local int cur = 0;
  return cur;
}
inline int device_index(const sycl::device &d) {
  auto &s = state::get();
  for (std::size_t i = 0; i < s.devices.size(); ++i)
    if (s.devices[i] == d) return (int)i;
  return -1;
}
inline void async_handler(sycl::exception_list el) {
  for (auto &e : el) {
    CU2SYCL_TRY {
      std::rethrow_exception(e);
    } CU2SYCL_CATCH(sycl::exception const &ex) {
      std::fprintf(stderr, "cu2sycl: asynchronous SYCL exception: %s\n", ex.what());
    }
  }
}
}  // namespace detail

/// The in-order queue standing in for CUDA's legacy default stream, on the
/// current device (device 0 = sycl::default_selector_v).
inline sycl::queue &default_queue() {
  auto &s = detail::state::get();
  const int c = detail::current_device();
  auto &slot = s.queues[c];
  sycl::queue *q = slot.load(std::memory_order_acquire);
  if (!q) {
    std::lock_guard<std::mutex> g(s.mu);
    q = slot.load(std::memory_order_relaxed);
    if (!q) {
      q = new sycl::queue(s.devices[c], detail::async_handler,
                          sycl::property_list{sycl::property::queue::in_order()});
      slot.store(q, std::memory_order_release);
    }
  }
  return *q;
}

/// cudaStream_t is `sycl::queue *`; nullptr is the default stream.
using stream_t = sycl::queue *;

// CUDA's legacy default stream synchronizes with every blocking stream (made
// by cudaStreamCreate, or WithFlags(cudaStreamDefault)) on the device: an
// operation on it starts after their earlier work, and their later work
// starts after it.  Programs that create streams have their default-stream
// operations go through legacy() and their stream operations through stream().
namespace detail {
inline std::vector<sycl::queue *> &nonblocking_streams() {
  static std::vector<sycl::queue *> v;
  return v;
}
inline bool is_blocking(sycl::queue *q) {
  auto &v = nonblocking_streams();
  return std::find(v.begin(), v.end(), q) == v.end();
}
}  // namespace detail
inline sycl::queue &legacy(sycl::queue &dq) {
  auto &s = detail::state::get();
  std::vector<sycl::event> evs;
  {
    std::lock_guard<std::mutex> g(s.mu);
    for (auto *q : s.streams)
      if (q != &dq && detail::is_blocking(q) && q->get_device() == dq.get_device() && !q->ext_oneapi_empty())
        evs.push_back(q->ext_oneapi_submit_barrier());
  }
  if (!evs.empty()) dq.ext_oneapi_submit_barrier(evs);
  return dq;
}
// a default queue captured by copy in a non-mutable lambda is const there;
// sycl::queue is a shared handle, so the copy orders the same queue
inline sycl::queue legacy(const sycl::queue &dq) {
  sycl::queue c = dq;
  legacy(c);
  return c;
}
inline sycl::queue &stream(sycl::queue *s) {
  if (!s) return legacy(default_queue());
  auto &dq = default_queue();
  if (s == &dq) return *s;
  bool blocking;
  {
    std::lock_guard<std::mutex> g(detail::state::get().mu);
    blocking = detail::is_blocking(s);
  }
  // ext_oneapi_empty() is a driver query (every native stream of the queue):
  // only blocking streams need it, so a launch on a cudaStreamNonBlocking
  // stream (ggml's) costs no extra driver calls
  if (blocking && s->get_device() == dq.get_device() && !dq.ext_oneapi_empty())
    s->ext_oneapi_submit_barrier({dq.ext_oneapi_submit_barrier()});
  return *s;
}

/// cudaStreamCreate / WithFlags / WithPriority (flags: cudaStreamNonBlocking = 1)
inline sycl::queue *stream_create(unsigned flags = 0) {
  auto &dq = default_queue();
  auto *q = new sycl::queue(dq.get_context(), dq.get_device(), detail::async_handler,
                            sycl::property_list{sycl::property::queue::in_order()});
  auto &s = detail::state::get();
  std::lock_guard<std::mutex> g(s.mu);
  s.streams.push_back(q);
  if (flags & 1u) detail::nonblocking_streams().push_back(q);
  return q;
}

inline void stream_destroy(sycl::queue *q) {
  if (!q) return;
  q->wait();
  auto &s = detail::state::get();
  {
    std::lock_guard<std::mutex> g(s.mu);
    s.streams.erase(std::remove(s.streams.begin(), s.streams.end(), q), s.streams.end());
    auto &nb = detail::nonblocking_streams();
    nb.erase(std::remove(nb.begin(), nb.end(), q), nb.end());
  }
  delete q;
}

/// cudaDeviceSynchronize: waits for the current device's default queue and
/// every stream created on that device.
inline void device_synchronize() {
  sycl::queue &dq = default_queue();
  dq.wait_and_throw();
  const sycl::device dev = dq.get_device();
  auto &s = detail::state::get();
  std::vector<sycl::queue *> qs;
  {
    std::lock_guard<std::mutex> g(s.mu);
    qs = s.streams;
  }
  for (auto *q : qs)
    if (q->get_device() == dev) q->wait_and_throw();
}

inline int device_count() { return (int)detail::state::get().devices.size(); }

/// cudaGetDriverEntryPoint[ByVersion]: there is no CUDA driver, so every
/// symbol is reported missing (cudaDriverEntryPointSymbolNotFound) and callers
/// take their fallback path.
inline int get_driver_entry_point(const char *, void **pfn, int *status) {
  if (pfn) *pfn = nullptr;
  if (status) *status = 1;
  return 0;
}

/// CUtensorMap (TMA descriptor, CUDA driver API): opaque storage only, so code
/// declaring descriptors compiles; nothing can encode one (sm_90+ only).
struct alignas(64) tensor_map {
  unsigned long long opaque[16];
};
inline int get_device() { return detail::current_device(); }
/// NaN/Inf classification on the bit pattern: unaffected by fast-math
/// assumptions (no NaNs/Infs) that the SYCL compiler may apply to isnan().
inline int bits_isnan(float x) { return (sycl::bit_cast<std::uint32_t>(x) & 0x7fffffffu) > 0x7f800000u; }
inline int bits_isinf(float x) { return (sycl::bit_cast<std::uint32_t>(x) & 0x7fffffffu) == 0x7f800000u; }
inline int bits_isfinite(float x) { return (sycl::bit_cast<std::uint32_t>(x) & 0x7fffffffu) < 0x7f800000u; }
inline int bits_isnan(double x) {
  return (sycl::bit_cast<std::uint64_t>(x) & 0x7fffffffffffffffull) > 0x7ff0000000000000ull;
}
inline int bits_isinf(double x) {
  return (sycl::bit_cast<std::uint64_t>(x) & 0x7fffffffffffffffull) == 0x7ff0000000000000ull;
}
inline int bits_isfinite(double x) {
  return (sycl::bit_cast<std::uint64_t>(x) & 0x7fffffffffffffffull) < 0x7ff0000000000000ull;
}

/// Status of a CUDA API cu2sycl does not support (graphs, cooperative launch).
inline int unsupported_api(int code) { return code; }
/// cudaSetDevice: selects the calling thread's device; later default-stream
/// work, allocations and new streams go to it.  cudaErrorInvalidDevice (101)
/// for an out-of-range ordinal.
inline int set_device(int i) {
  auto &s = detail::state::get();
  if (i < 0 || i >= (int)s.devices.size()) return 101;
  detail::current_device() = i;
  return 0;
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
  std::size_t sharedMemPerBlockOptin;
  std::size_t reservedSharedMemPerBlock;
  int cooperativeLaunch;
  int maxBlocksPerMultiProcessor;
  int persistingL2CacheMaxSize;
  int pageableMemoryAccess;
  int concurrentManagedAccess;
  int canUseHostPointerForRegisteredMem;
  int hostNativeAtomicSupported;
  int directManagedMemAccessFromHost;
  int isMultiGpuBoard;
  int multiGpuBoardGroupID;
  int tccDriver;
  int kernelExecTimeoutEnabled;
  int globalL1CacheSupported;
  int localL1CacheSupported;
  int streamPrioritiesSupported;
  int computePreemptionSupported;
  int memoryPoolsSupported;
  int clusterLaunch;
  int unifiedFunctionPointers;
  char luid[8];
  unsigned int luidDeviceNodeMask;
  struct { char bytes[16]; } uuid;
  // texture / surface limits (CUDA's values for current GPUs; textures
  // themselves are not translated)
  std::size_t textureAlignment = 512, texturePitchAlignment = 32, surfaceAlignment = 512;
  int maxTexture1D = 131072, maxTexture1DMipmap = 32768, maxTexture1DLinear = 268435456;
  int maxTexture2D[2] = {131072, 65536}, maxTexture2DMipmap[2] = {32768, 32768};
  int maxTexture2DLinear[3] = {131072, 65000, 2097120}, maxTexture2DGather[2] = {32768, 32768};
  int maxTexture3D[3] = {16384, 16384, 16384}, maxTexture3DAlt[3] = {8192, 8192, 32768};
  int maxTextureCubemap = 32768, maxTexture1DLayered[2] = {32768, 2048};
  int maxTexture2DLayered[3] = {32768, 32768, 2048}, maxTextureCubemapLayered[2] = {32768, 2046};
  int maxSurface1D = 32768, maxSurface2D[2] = {131072, 65536}, maxSurface3D[3] = {16384, 16384, 16384};
  int maxSurface1DLayered[2] = {32768, 2048}, maxSurface2DLayered[3] = {32768, 32768, 2048};
  int maxSurfaceCubemap = 32768, maxSurfaceCubemapLayered[2] = {32768, 2046};
  int singleToDoublePrecisionPerfRatio = 32;
  int pageableMemoryAccessUsesHostPageTables = 0;
  int accessPolicyMaxWindowSize = 0;
  int hostRegisterSupported = 1, sparseCudaArraySupported = 0, hostRegisterReadOnlySupported = 0;
  int timelineSemaphoreInteropSupported = 0, gpuDirectRDMASupported = 0;
  unsigned int gpuDirectRDMAFlushWritesOptions = 0;
  int gpuDirectRDMAWritesOrdering = 0;
  unsigned int memoryPoolSupportedHandleTypes = 0;
  int deferredMappingCudaArraySupported = 0, ipcEventSupported = 0;
};

namespace detail {
// sycl_ext_intel_device_info PCI address "DDDD:BB:DD.F" (hex), when the
// backend reports one (Level Zero, and CUDA through cuDeviceGetPCIBusId).
inline bool pci_address(const sycl::device &d, unsigned *dom, unsigned *bus, unsigned *dv, unsigned *fn) {
#if defined(SYCL_EXT_INTEL_DEVICE_INFO) && SYCL_EXT_INTEL_DEVICE_INFO >= 2
  CU2SYCL_TRY {
    if (!d.has(sycl::aspect::ext_intel_pci_address)) return false;
    std::string a = d.get_info<sycl::ext::intel::info::device::pci_address>();
    return std::sscanf(a.c_str(), "%x:%x:%x.%x", dom, bus, dv, fn) == 4;
  } CU2SYCL_CATCH_ALL {
  }
#endif
  (void)d, (void)dom, (void)bus, (void)dv, (void)fn;
  return false;
}
}  // namespace detail

namespace detail {
inline bool nvidia_cc(const sycl::device &d, int &major, int &minor) {
#if defined(SYCL_EXT_ONEAPI_DEVICE_ARCHITECTURE)
  namespace ae = sycl::ext::oneapi::experimental;
  CU2SYCL_TRY {
    const auto a = d.get_info<ae::info::device::architecture>();
#define CU2SYCL_SM(MA, MI) \
    if (a == ae::architecture::nvidia_gpu_sm_##MA##MI) { major = MA; minor = MI; return true; }
    CU2SYCL_SM(5, 0) CU2SYCL_SM(5, 2) CU2SYCL_SM(5, 3) CU2SYCL_SM(6, 0) CU2SYCL_SM(6, 1)
    CU2SYCL_SM(6, 2) CU2SYCL_SM(7, 0) CU2SYCL_SM(7, 2) CU2SYCL_SM(7, 5) CU2SYCL_SM(8, 0)
    CU2SYCL_SM(8, 6) CU2SYCL_SM(8, 7) CU2SYCL_SM(8, 9) CU2SYCL_SM(9, 0)
#undef CU2SYCL_SM
  } CU2SYCL_CATCH_ALL {
  }
#endif
  (void)d, (void)major, (void)minor;
  return false;
}
}  // namespace detail

namespace detail {
inline device_prop query_device_properties(const sycl::device &d) {
  device_prop p{};
  std::string n = d.get_info<sycl::info::device::name>();
  std::snprintf(p.name, sizeof(p.name), "%s", n.c_str());
  p.totalGlobalMem = d.get_info<sycl::info::device::global_mem_size>();
  // Local memory: SYCL reports one size, the most a work-group can use.  On
  // the CUDA backend that is the opt-in limit (e.g. 99 KiB on sm_89) and the
  // backend opts kernels in by itself, so it is the opt-in value here, and the
  // default per-block limit is CUDA's 48 KiB (or less, when the device has less).
  p.sharedMemPerBlockOptin = d.get_info<sycl::info::device::local_mem_size>();
  p.sharedMemPerBlock = std::min<std::size_t>(p.sharedMemPerBlockOptin, 48 * 1024);
  p.totalConstMem = 64 * 1024;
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
  // the compute capability of the device itself, as CUDA reports it; devices
  // without one report the level device code was translated for (--cuda-arch)
  if (!detail::nvidia_cc(d, p.major, p.minor)) {
#ifdef CU2SYCL_CUDA_ARCH_LEVEL
    p.major = CU2SYCL_CUDA_ARCH_LEVEL / 100;
    p.minor = CU2SYCL_CUDA_ARCH_LEVEL % 100 / 10;
#else
    p.major = 8;
    p.minor = 0;
#endif
  }
  p.l2CacheSize = (int)d.get_info<sycl::info::device::global_mem_cache_size>();
  p.maxThreadsPerMultiProcessor = p.maxThreadsPerBlock;
  {
    // per-SM limits of NVIDIA architectures (CUDA programming guide, compute
    // capabilities table) where the device reports its compute capability
    int ma = 0, mi = 0;
    if (detail::nvidia_cc(d, ma, mi)) {
      const int cc = ma * 10 + mi;
      p.maxThreadsPerMultiProcessor = cc == 75 ? 1024 : (cc == 86 || cc == 87 || cc == 89) ? 1536 : 2048;
      p.maxBlocksPerMultiProcessor = cc == 75 ? 16 : (cc == 86 || cc == 87) ? 16 : cc == 89 ? 24 : 32;
    }
  }
  p.concurrentKernels = 1;
  p.unifiedAddressing = 1;
  p.managedMemory = d.has(sycl::aspect::usm_shared_allocations);
  p.asyncEngineCount = 2;
  p.deviceOverlap = 1;
  p.canMapHostMemory = d.has(sycl::aspect::usm_host_allocations);
  p.integrated = d.is_cpu();   // host and device share memory (CPU devices)
  p.memPitch = 0x7fffffff;
  p.sharedMemPerMultiprocessor = p.sharedMemPerBlockOptin;
  p.regsPerMultiprocessor = 65536;
  // cooperative (grid-synchronizing) launches are not translated
  p.cooperativeLaunch = 0;
  if (!p.maxBlocksPerMultiProcessor) p.maxBlocksPerMultiProcessor = 32;
  const bool gpu = d.is_gpu();
  p.canUseHostPointerForRegisteredMem = !gpu || d.has(sycl::aspect::usm_system_allocations);
  p.pageableMemoryAccess = d.has(sycl::aspect::usm_system_allocations);
  p.concurrentManagedAccess = p.managedMemory;
  p.directManagedMemAccessFromHost = p.integrated || !gpu;
  p.hostNativeAtomicSupported = !gpu;
  p.globalL1CacheSupported = p.localL1CacheSupported = 1;
  p.streamPrioritiesSupported = 0;
  p.memoryPoolsSupported = 1;   // cudaMallocAsync / cudaFreeAsync / default-pool attributes are provided
#if defined(SYCL_EXT_INTEL_DEVICE_INFO)
  CU2SYCL_TRY {
    if (d.has(sycl::aspect::ext_intel_memory_bus_width))
      p.memoryBusWidth = (int)d.get_info<sycl::ext::intel::info::device::memory_bus_width>();
    if (d.has(sycl::aspect::ext_intel_memory_clock_rate))   // MHz -> kHz
      p.memoryClockRate = (int)d.get_info<sycl::ext::intel::info::device::memory_clock_rate>() * 1000;
  } CU2SYCL_CATCH_ALL {
  }
#endif
  unsigned dom = 0, bus = 0, dv = 0, fn = 0;
  if (detail::pci_address(d, &dom, &bus, &dv, &fn)) {
    p.pciDomainID = (int)dom;
    p.pciBusID = (int)bus;
    p.pciDeviceID = (int)dv;
  }
  return p;
}
}  // namespace detail

/// cudaGetDeviceProperties / cudaDeviceGetAttribute.  The ~25 device queries
/// behind it cost about a millisecond, and libraries query attributes on every
/// call (e.g. the SM count before each GEMM launch), as CUDA answers them from
/// a cache; device properties do not change, so they are queried once.
inline device_prop device_properties(int dev = -1) {
  auto &s = detail::state::get();
  const int id = dev < 0 ? detail::current_device() : dev;
  static std::mutex m;
  static std::unordered_map<int, device_prop> cache;
  std::lock_guard<std::mutex> lk(m);
  auto it = cache.find(id);
  if (it == cache.end()) it = cache.emplace(id, detail::query_device_properties(s.devices[id])).first;
  return it->second;
}

/// cudaDeviceGetPCIBusId: "DDDD:BB:DD.F", the form CUDA 12 returns (checked
/// on an L4, where the CUDA backend's PCI address is the same string).
/// Devices without a PCI address get a placeholder in domain FFFF derived from
/// the ordinal, so ids stay unique (Ollama matches devices by this id).
inline int device_pci_bus_id(char *buf, int len, int dev) {
  auto &s = detail::state::get();
  if (dev < 0 || dev >= (int)s.devices.size()) return 101;
  if (!buf || len <= 0) return 1;
  unsigned dom = 0, bus = 0, dv = 0, fn = 0;
  if (!detail::pci_address(s.devices[dev], &dom, &bus, &dv, &fn)) {
    dom = 0xffff;
    bus = (unsigned)dev & 0xff;
  }
  std::snprintf(buf, (std::size_t)len, "%04X:%02X:%02X.%X", dom & 0xffff, bus & 0xff, dv & 0x1f, fn & 7);
  return 0;
}

}  // namespace cu2sycl
enum cudaLimit {
  cudaLimitStackSize = 0, cudaLimitPrintfFifoSize = 1, cudaLimitMallocHeapSize = 2,
  cudaLimitDevRuntimeSyncDepth = 3, cudaLimitDevRuntimePendingLaunchCount = 4,
  cudaLimitMaxL2FetchGranularity = 5, cudaLimitPersistingL2CacheSize = 6
};
namespace cu2sycl {
// cudaDeviceGetLimit: CUDA's defaults (cudaDeviceSetLimit is a no-op, so they
// are also the values in effect)
inline int device_get_limit(std::size_t *v, cudaLimit l) {
  if (!v) return 1;
  switch (l) {
    case cudaLimitStackSize: *v = 1024; return 0;
    case cudaLimitPrintfFifoSize: *v = 1u << 20; return 0;
    case cudaLimitMallocHeapSize: *v = 8u << 20; return 0;
    case cudaLimitDevRuntimeSyncDepth: *v = 2; return 0;
    case cudaLimitDevRuntimePendingLaunchCount: *v = 2048; return 0;
    case cudaLimitMaxL2FetchGranularity: *v = 64; return 0;
    case cudaLimitPersistingL2CacheSize: *v = 0; return 0;
  }
  return 1;
}
inline int stream_priority_range(int *least, int *greatest) {
  if (least) *least = 0;
  if (greatest) *greatest = 0;
  return 0;
}
// cudaMemGetInfo for the current device.  Free memory comes from
// sycl_ext_intel_device_info's free_memory where the backend reports it (CUDA:
// cuMemGetInfo; Level Zero: needs ZES_ENABLE_SYSMAN=1); otherwise it is
// estimated as the device size minus what cu2sycl itself has allocated.
inline int mem_get_info(std::size_t *free_b, std::size_t *total_b) {
  const int c = detail::current_device();
  auto &s = detail::state::get();
  const sycl::device &d = s.devices[c];
  std::size_t total = d.get_info<sycl::info::device::global_mem_size>();
  std::size_t used;
  {
    std::lock_guard<std::mutex> g(s.mu);
    used = s.allocated[c];
  }
  std::size_t free = total > used ? total - used : 0;
#if defined(SYCL_EXT_INTEL_DEVICE_INFO)
  CU2SYCL_TRY {
    if (d.has(sycl::aspect::ext_intel_free_memory))
      free = std::min<std::size_t>(d.get_info<sycl::ext::intel::info::device::free_memory>(), total);
  } CU2SYCL_CATCH_ALL {
  }
#endif
  if (total_b) *total_b = total;
  if (free_b) *free_b = free;
  return 0;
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
// cudaGetErrorString / cudaGetErrorName for the status codes cu2sycl maps
// (tables.py), with CUDA's wording: programs print these when a call fails.
namespace detail {
struct error_info {
  int code;
  const char *name, *text;
};
inline const error_info *find_error(int e) {
  static const error_info tab[] = {
      {0, "cudaSuccess", "no error"},
      {1, "cudaErrorInvalidValue", "invalid argument"},
      {2, "cudaErrorMemoryAllocation", "out of memory"},
      {3, "cudaErrorInitializationError", "initialization error"},
      {4, "cudaErrorCudartUnloading", "driver shutting down"},
      {9, "cudaErrorInvalidConfiguration", "invalid configuration argument"},
      {13, "cudaErrorInvalidSymbol", "invalid device symbol"},
      {17, "cudaErrorInvalidDevicePointer", "invalid device pointer"},
      {21, "cudaErrorInvalidMemcpyDirection", "invalid copy direction for memcpy"},
      {35, "cudaErrorInsufficientDriver", "CUDA driver version is insufficient for CUDA runtime version"},
      {100, "cudaErrorNoDevice", "no CUDA-capable device is detected"},
      {101, "cudaErrorInvalidDevice", "invalid device ordinal"},
      {400, "cudaErrorInvalidResourceHandle", "invalid resource handle"},
      {600, "cudaErrorNotReady", "device not ready"},
      {700, "cudaErrorIllegalAddress", "an illegal memory access was encountered"},
      {701, "cudaErrorLaunchOutOfResources", "too many resources requested for launch"},
      {702, "cudaErrorLaunchTimeout", "the launch timed out and was terminated"},
      {704, "cudaErrorPeerAccessAlreadyEnabled", "peer access is already enabled"},
      {705, "cudaErrorPeerAccessNotEnabled", "peer access has not been enabled"},
      {710, "cudaErrorAssert", "device-side assert triggered"},
      {712, "cudaErrorHostMemoryAlreadyRegistered", "part or all of the requested memory range is already mapped"},
      {713, "cudaErrorHostMemoryNotRegistered", "pointer does not correspond to a registered memory region"},
      {714, "cudaErrorHardwareStackError", "hardware stack error"},
      {715, "cudaErrorIllegalInstruction", "an illegal instruction was encountered"},
      {716, "cudaErrorMisalignedAddress", "misaligned address"},
      {718, "cudaErrorInvalidPc", "invalid program counter"},
      {719,"cudaErrorLaunchFailure", "unspecified launch failure"},
      {720, "cudaErrorCooperativeLaunchTooLarge", "too many blocks in cooperative launch"},
      {801, "cudaErrorNotSupported", "operation not supported"},
      {900, "cudaErrorStreamCaptureUnsupported", "operation not permitted when stream is capturing"},
      {999, "cudaErrorUnknown", "unknown error"},
  };
  for (const auto &x : tab)
    if (x.code == e) return &x;
  return nullptr;
}
}  // namespace detail
inline const char *error_string(int e) {
  const auto *x = detail::find_error(e);
  return x ? x->text : "unrecognized error code";
}
inline const char *error_name(int e) {
  const auto *x = detail::find_error(e);
  return x ? x->name : "unrecognized error code";
}

enum mem_location_type { mem_location_invalid = 0, mem_location_device = 1, mem_location_host = 2 };
struct mem_location {   // cudaMemLocation (prefetch / advise targets)
  mem_location_type type;
  int id;
};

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
// Memory management.  Status codes follow CUDA: cudaErrorInvalidValue (1),
// cudaErrorMemoryAllocation (2), cudaErrorInvalidDevice (101),
// cudaErrorPeerAccessAlreadyEnabled (704), cudaErrorPeerAccessNotEnabled (705),
// cudaErrorHostMemoryAlreadyRegistered (712), cudaErrorHostMemoryNotRegistered (713).
// ---------------------------------------------------------------------------
namespace detail {
inline void track_alloc(sycl::queue &q, const void *p, std::size_t n) {
  const int dev = device_index(q.get_device());
  if (!p || dev < 0) return;
  auto &s = state::get();
  std::lock_guard<std::mutex> g(s.mu);
  s.allocs[p] = {dev, n};
  s.allocated[dev] += n;
}
inline void untrack_alloc(const void *p) {
  if (!p) return;
  auto &s = state::get();
  std::lock_guard<std::mutex> g(s.mu);
  auto it = s.allocs.find(p);
  if (it == s.allocs.end()) return;
  s.allocated[it->second.first] -= it->second.second;
  s.allocs.erase(it);
}
template <class T>
inline int usm_alloc(T **p, std::size_t n, sycl::queue &q, sycl::usm::alloc kind) {
  if (!p) return 1;
  *p = nullptr;
  if (n == 0) return 0;   // CUDA: success with a null pointer
  // more device memory than the device has can never succeed (the backend may
  // not fail such a request eagerly); managed memory may oversubscribe
  if (kind == sycl::usm::alloc::device &&
      n > q.get_device().get_info<sycl::info::device::global_mem_size>())
    return 2;
  void *r = nullptr;
  CU2SYCL_TRY {
    r = sycl::malloc(n, q, kind);
  } CU2SYCL_CATCH_ALL {
    r = nullptr;
  }
  if (!r) return 2;
  if (kind != sycl::usm::alloc::host) track_alloc(q, r, n);
  *p = static_cast<T *>(r);
  return 0;
}
}  // namespace detail

/// cudaMalloc / cudaMallocAsync
template <class T>
inline int malloc_device(T **p, std::size_t n, sycl::queue &q) { return detail::usm_alloc(p, n, q, sycl::usm::alloc::device); }
/// cudaMallocManaged
template <class T>
inline int malloc_shared(T **p, std::size_t n, sycl::queue &q) { return detail::usm_alloc(p, n, q, sycl::usm::alloc::shared); }
/// cudaMallocHost / cudaHostAlloc (pinned host memory, device accessible)
template <class T>
inline int malloc_host(T **p, std::size_t n, sycl::queue &q) { return detail::usm_alloc(p, n, q, sycl::usm::alloc::host); }
/// cudaFree / cudaFreeHost / cudaFreeAsync
inline int usm_free(void *p, sycl::queue &q) {
  if (!p) return 0;
  detail::untrack_alloc(p);
  sycl::free(p, q);
  return 0;
}

namespace detail {
/// The CUDA driver entry points cudaHostRegister needs on the CUDA backend,
/// looked up in the libcuda the backend has already loaded (nothing is loaded
/// for other backends, and nothing is linked at build time).
struct cuda_driver {
  int (*device_get)(int *, int) = nullptr;
  int (*primary_ctx_retain)(void **, int) = nullptr;
  int (*ctx_push)(void *) = nullptr;
  int (*ctx_pop)(void **) = nullptr;
  int (*host_register)(void *, std::size_t, unsigned) = nullptr;
  int (*host_unregister)(void *) = nullptr;
  int (*host_get_device_pointer)(unsigned long long *, void *, unsigned) = nullptr;
  bool ok = false;
  static cuda_driver &get() {
    static cuda_driver d = load();
    return d;
  }
  static cuda_driver load() {
    cuda_driver d;
#if defined(__linux__)
    void *h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
    if (!h) return d;
    auto sym = [&](auto &f, const char *name) {
      f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(dlsym(h, name));
      return f != nullptr;
    };
    d.ok = sym(d.device_get, "cuDeviceGet") && sym(d.primary_ctx_retain, "cuDevicePrimaryCtxRetain") &&
           sym(d.ctx_push, "cuCtxPushCurrent_v2") && sym(d.ctx_pop, "cuCtxPopCurrent_v2") &&
           sym(d.host_register, "cuMemHostRegister_v2") && sym(d.host_unregister, "cuMemHostUnregister") &&
           sym(d.host_get_device_pointer, "cuMemHostGetDevicePointer_v2");
#endif
    return d;
  }
  /// The primary context (the one the CUDA backend uses) of a SYCL device.
  void *context_of(const sycl::device &dev) const {
    int ord = 0;
    for (const auto &x : sycl::device::get_devices(sycl::info::device_type::gpu)) {
      if (x.get_backend() != sycl::backend::ext_oneapi_cuda) continue;
      if (x == dev) break;
      ++ord;
    }
    int cd = 0;
    void *ctx = nullptr;
    if (device_get(&cd, ord) != 0 || primary_ctx_retain(&ctx, cd) != 0) return nullptr;
    return ctx;
  }
};

struct host_registration {
  std::size_t bytes;
  bool pinned;          // imported through the backend (sycl_ext_oneapi_copy_optimize)
  void *dev = nullptr;  // CUDA backend: registered with the driver and mapped here
  void *ctx = nullptr;
};
inline std::unordered_map<void *, host_registration> &host_registrations() {
  static std::unordered_map<void *, host_registration> m;
  return m;
}
/// The device address of p inside a device-mapped cudaHostRegister range, or nullptr.
inline void *mapped_registration(const void *p) {
  auto &s = state::get();
  std::lock_guard<std::mutex> g(s.mu);
  const auto a = reinterpret_cast<std::uintptr_t>(p);
  for (const auto &[base, r] : host_registrations()) {
    const auto b = reinterpret_cast<std::uintptr_t>(base);
    if (r.dev && a >= b && a < b + r.bytes) return static_cast<char *>(r.dev) + (a - b);
  }
  return nullptr;
}
}  // namespace detail

/// cudaHostGetDevicePointer: USM host and shared memory is addressed with the
/// same pointer on the device.  Host memory registered with cudaHostRegister
/// on the CUDA backend is mapped by the driver (cuMemHostGetDevicePointer).
/// Other pageable memory is device accessible only where the device supports
/// system USM.
inline int host_get_device_pointer(void **dev, void *host, unsigned int /*flags*/) {
  if (!dev) return 1;
  *dev = nullptr;
  if (!host) return 1;
  sycl::queue &q = default_queue();
  if (void *m = detail::mapped_registration(host)) {
    *dev = m;
    return 0;
  }
  const auto t = sycl::get_pointer_type(host, q.get_context());
  if (t == sycl::usm::alloc::host || t == sycl::usm::alloc::shared ||
      (t == sycl::usm::alloc::unknown && q.get_device().has(sycl::aspect::usm_system_allocations))) {
    *dev = host;
    return 0;
  }
  return 1;
}
/// cudaHostRegister.  On the CUDA backend the range is registered with the
/// driver (page-locked and mapped into the device address space, as the CUDA
/// runtime does), so cudaHostGetDevicePointer gives kernels access to it.
/// Elsewhere it is pinned for faster copies where DPC++ provides
/// sycl_ext_oneapi_copy_optimize; otherwise (or if pinning fails) the memory
/// stays pageable, which SYCL copies handle too.
inline int host_register(void *p, std::size_t n, unsigned int /*flags*/) {
  if (!p || n == 0) return 1;
  auto &s = detail::state::get();
  {
    std::lock_guard<std::mutex> g(s.mu);
    if (detail::host_registrations().count(p)) return 712;
  }
  bool pinned = false;
  void *dev = nullptr, *ctx = nullptr;
  const sycl::device d = default_queue().get_device();
  if (d.get_backend() == sycl::backend::ext_oneapi_cuda && detail::cuda_driver::get().ok) {
    auto &drv = detail::cuda_driver::get();
    ctx = drv.context_of(d);
    if (ctx && drv.ctx_push(ctx) == 0) {
      constexpr unsigned portable = 1u, devicemap = 2u;   // CU_MEMHOSTREGISTER_*
      unsigned long long dp = 0;
      if (drv.host_register(p, n, portable | devicemap) == 0) {
        if (drv.host_get_device_pointer(&dp, p, 0) == 0) dev = reinterpret_cast<void *>(dp);
        else drv.host_unregister(p);
      }
      void *prev = nullptr;
      drv.ctx_pop(&prev);
    }
    pinned = dev != nullptr;
  }
#if defined(SYCL_EXT_ONEAPI_COPY_OPTIMIZE)
  if (!pinned) CU2SYCL_TRY {
    sycl::ext::oneapi::experimental::prepare_for_device_copy(p, n, default_queue().get_context());
    pinned = true;
  } CU2SYCL_CATCH_ALL {
  }
#endif
  std::lock_guard<std::mutex> g(s.mu);
  detail::host_registrations()[p] = detail::host_registration{n, pinned && !dev, dev, ctx};
  return 0;
}
/// cudaHostUnregister
inline int host_unregister(void *p) {
  auto &s = detail::state::get();
  bool pinned;
  void *dev, *ctx;
  {
    std::lock_guard<std::mutex> g(s.mu);
    auto &m = detail::host_registrations();
    auto it = m.find(p);
    if (it == m.end()) return 713;
    pinned = it->second.pinned;
    dev = it->second.dev;
    ctx = it->second.ctx;
    m.erase(it);
  }
  if (dev) {
    auto &drv = detail::cuda_driver::get();
    if (drv.ctx_push(ctx) == 0) {
      drv.host_unregister(p);
      void *prev = nullptr;
      drv.ctx_pop(&prev);
    }
  }
#if defined(SYCL_EXT_ONEAPI_COPY_OPTIMIZE)
  if (pinned) {
    CU2SYCL_TRY {
      sycl::ext::oneapi::experimental::release_from_device_copy(p, default_queue().get_context());
    } CU2SYCL_CATCH_ALL {
    }
  }
#endif
  (void)pinned;
  return 0;
}

// --- peer access (sycl_ext_oneapi_peer_access) ------------------------------
namespace detail {
inline std::vector<std::pair<int, int>> &peer_enabled() {
  static std::vector<std::pair<int, int>> v;
  return v;
}
}  // namespace detail
/// cudaDeviceCanAccessPeer
inline int device_can_access_peer(int *can, int dev, int peer) {
  auto &s = detail::state::get();
  const int n = (int)s.devices.size();
  if (!can) return 1;
  *can = 0;
  if (dev < 0 || dev >= n || peer < 0 || peer >= n) return 101;
  if (dev == peer) return 0;
#if defined(SYCL_EXT_ONEAPI_PEER_ACCESS)
  CU2SYCL_TRY {
    *can = s.devices[dev].ext_oneapi_can_access_peer(
        s.devices[peer], sycl::ext::oneapi::peer_access::access_supported);
  } CU2SYCL_CATCH_ALL {
    *can = 0;
  }
#endif
  return 0;
}
/// cudaDeviceEnablePeerAccess: the current device may access `peer`'s memory.
inline int device_enable_peer_access(int peer, unsigned int /*flags*/) {
  auto &s = detail::state::get();
  const int dev = detail::current_device();
  if (peer < 0 || peer >= (int)s.devices.size() || peer == dev) return 101;
  {
    std::lock_guard<std::mutex> g(s.mu);
    auto &v = detail::peer_enabled();
    if (std::find(v.begin(), v.end(), std::make_pair(dev, peer)) != v.end()) return 704;
  }
#if defined(SYCL_EXT_ONEAPI_PEER_ACCESS)
  CU2SYCL_TRY {
    s.devices[dev].ext_oneapi_enable_peer_access(s.devices[peer]);
  } CU2SYCL_CATCH_ALL {
    return 1;
  }
#else
  return 1;
#endif
  std::lock_guard<std::mutex> g(s.mu);
  detail::peer_enabled().push_back({dev, peer});
  return 0;
}
/// cudaDeviceDisablePeerAccess
inline int device_disable_peer_access(int peer) {
  auto &s = detail::state::get();
  const int dev = detail::current_device();
  {
    std::lock_guard<std::mutex> g(s.mu);
    auto &v = detail::peer_enabled();
    auto it = std::find(v.begin(), v.end(), std::make_pair(dev, peer));
    if (it == v.end()) return 705;
    v.erase(it);
  }
#if defined(SYCL_EXT_ONEAPI_PEER_ACCESS)
  CU2SYCL_TRY {
    s.devices[dev].ext_oneapi_disable_peer_access(s.devices[peer]);
  } CU2SYCL_CATCH_ALL {
  }
#endif
  return 0;
}
/// cudaMemcpyPeer(Async).  All devices share the platform's default context,
/// so a USM copy between two devices' allocations is an ordinary memcpy (the
/// backend copies directly with peer access, or stages through the host).
inline int memcpy_peer(sycl::queue &q, void *dst, int /*dst_dev*/, const void *src, int /*src_dev*/,
                       std::size_t n, bool sync) {
  if (n == 0) return 0;
  auto e = q.memcpy(dst, src, n);
  if (sync) e.wait();
  return 0;
}

// --- versions and function attributes ---------------------------------------
/// cudaRuntimeGetVersion / cudaDriverGetVersion
inline int runtime_version(int *v) {
  if (!v) return 1;
  *v = CUDART_VERSION;   // the version translated code is compiled against
  return 0;
}

/// cudaDeviceGetAttribute: one field of the device's cudaDeviceProp (get reads it)
template <class F>
inline int device_attribute(int *v, int dev, F get) {
  if (!v) return 1;                                                      // cudaErrorInvalidValue
  if (dev < 0 || dev >= (int)detail::state::get().devices.size()) return 101;  // cudaErrorInvalidDevice
  *v = get(device_properties(dev));
  return 0;
}

/// cudaFuncAttributes.  Per-kernel resource usage is not visible through SYCL
/// before the kernel is built for a device, so the fields describe the device
/// limits; ptxVersion/binaryVersion are the reported compute capability.
struct func_attributes {
  std::size_t sharedSizeBytes;
  std::size_t constSizeBytes;
  std::size_t localSizeBytes;
  int maxThreadsPerBlock;
  int numRegs;
  int ptxVersion;
  int binaryVersion;
  int cacheModeCA;
  int maxDynamicSharedSizeBytes;
  int preferredShmemCarveout;
  int clusterDimMustBeSet;
  int requiredClusterWidth, requiredClusterHeight, requiredClusterDepth;
  int clusterSchedulingPolicyPreference;
  int nonPortableClusterSizeAllowed;
};
/// cudaFuncGetAttributes (the kernel itself is not inspected)
inline int func_get_attributes(func_attributes *a) {
  if (!a) return 1;
  const device_prop p = device_properties();
  *a = func_attributes{};
  a->maxThreadsPerBlock = p.maxThreadsPerBlock;
  a->numRegs = 32;
  a->ptxVersion = a->binaryVersion = p.major * 10 + p.minor;
  a->maxDynamicSharedSizeBytes = (int)std::min<std::size_t>(p.sharedMemPerBlockOptin, INT_MAX);
  a->preferredShmemCarveout = -1;
  return 0;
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
// CUDA graphs through stream capture (cudaStreamBeginCapture ... EndCapture,
// cudaGraphInstantiate, cudaGraphLaunch): sycl_ext_oneapi_graph records the
// queue's commands into a command_graph that is finalized and replayed.
// ---------------------------------------------------------------------------
/// A node of a graph built with the explicit API (cudaGraphAddKernelNode):
/// what it runs on the launching stream, and the nodes it waits for.
struct graph_node_impl {
  std::function<void(sycl::queue *)> run;
  std::vector<graph_node_impl *> deps;
};
using graph_node_t = graph_node_impl *;
struct graph_impl {
  sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::modifiable> g;
  std::vector<std::shared_ptr<graph_node_impl>> nodes;   // explicit API
  bool explicit_nodes = false;
  explicit graph_impl(const sycl::queue &q) : g(q.get_context(), q.get_device()) {}
};
struct graph_exec_impl {
  std::optional<sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>> e;
  // explicit graphs: the nodes in dependency order (shared: CUDA allows
  // destroying the graph once it is instantiated)
  std::vector<std::shared_ptr<graph_node_impl>> order;
};
using graph_t = graph_impl *;
using graph_exec_t = graph_exec_impl *;
namespace detail {
inline std::unordered_map<sycl::queue *, graph_impl *> &captures() {
  static std::unordered_map<sycl::queue *, graph_impl *> m;
  return m;
}
}  // namespace detail
inline int stream_begin_capture(sycl::queue *s) {
  sycl::queue &q = stream(s);
  graph_impl *g = new graph_impl(q);
  g->g.begin_recording(q);
  detail::captures()[&q] = g;
  return 0;
}
inline int stream_end_capture(sycl::queue *s, graph_t *out) {
  sycl::queue &q = stream(s);
  auto it = detail::captures().find(&q);
  if (it == detail::captures().end()) { *out = nullptr; return 400; }   // cudaErrorInvalidResourceHandle
  it->second->g.end_recording(q);
  *out = it->second;
  detail::captures().erase(it);
  return 0;
}
inline int stream_is_capturing(sycl::queue *s, int *status) {
  *status = detail::captures().count(&stream(s)) ? 1 : 0;   // cudaStreamCaptureStatusActive / None
  return 0;
}
inline int graph_instantiate(graph_exec_t *e, graph_t g) {
  if (!g) return 400;
  auto *x = new graph_exec_impl;
  if (!g->explicit_nodes) {
    x->e.emplace(g->g.finalize());
  } else {
    // dependency order (Kahn); the nodes then run one after another on the
    // launching stream, which keeps every edge
    std::unordered_map<graph_node_impl *, int> indeg;
    std::unordered_map<graph_node_impl *, std::vector<graph_node_impl *>> succ;
    for (auto &n : g->nodes) {
      indeg[n.get()] += 0;
      for (auto *d : n->deps) {
        ++indeg[n.get()];
        succ[d].push_back(n.get());
      }
    }
    std::unordered_map<graph_node_impl *, std::shared_ptr<graph_node_impl>> own;
    std::vector<graph_node_impl *> ready;
    for (auto &n : g->nodes) {
      own[n.get()] = n;
      if (indeg[n.get()] == 0) ready.push_back(n.get());
    }
    for (std::size_t i = 0; i < ready.size(); ++i)
      for (auto *t : succ[ready[i]])
        if (--indeg[t] == 0) ready.push_back(t);
    if (ready.size() != g->nodes.size()) {   // a cycle
      delete x;
      return 1;
    }
    for (auto *n : ready) x->order.push_back(own[n]);
  }
  *e = x;
  return 0;
}
inline int graph_launch(graph_exec_t e, sycl::queue *s) {
  if (!e) return 400;
  if (e->e) stream(s).ext_oneapi_graph(*e->e);
  else
    for (auto &n : e->order) n->run(s);
  return 0;
}
inline int graph_destroy(graph_t g) { delete g; return 0; }
inline int graph_exec_destroy(graph_exec_t e) {
  if (e) default_queue().wait();
  delete e;
  return 0;
}

// ---------------------------------------------------------------------------
// Event-free submission.  A CUDA launch / async copy returns nothing, so the
// translation does not need the sycl::event that q.parallel_for() creates;
// sycl_ext_oneapi_enqueue_functions skips it (about 1.3 us per launch on the
// CUDA backend).  Plain SYCL is used where the extension is unavailable.
// ---------------------------------------------------------------------------
// cudaGetLastError / cudaPeekAtLastError: a launch SYCL rejects (a block
// larger than the device allows, ...) records cudaErrorInvalidConfiguration
// and the program continues, as in CUDA.
namespace detail {
inline int &last_error() {
  static thread_local int e = 0;
  return e;
}
/// A launch SYCL rejected: cudaErrorInvalidConfiguration, and with
/// CU2SYCL_LAUNCH_ERRORS=1 the SYCL runtime's reason on stderr.
inline void launch_rejected(const sycl::exception &ex) {
  static const bool verbose = [] {
    const char *v = std::getenv("CU2SYCL_LAUNCH_ERRORS");
    return v && v[0] && v[0] != '0';
  }();
  if (verbose) std::fprintf(stderr, "cu2sycl: launch rejected: %s\n", ex.what());
  last_error() = 9;
}
}  // namespace detail
inline int get_last_error() {
  const int e = detail::last_error();
  detail::last_error() = 0;
  return e;
}
inline int peek_at_last_error() { return detail::last_error(); }
// __launch_bounds__(maxThreads, minBlocks): ptxas fits registers to it, so a
// kernel whose bounds are dropped can use far more registers than nvcc's
// build (ggml's MMA flash attention: 255 vs 144-180) and run fewer blocks per
// SM.  The translator keeps the kernel a plain lambda and puts the bounds on
// it directly: Tag::c2s_blocks() becomes .minnctapersm through
// CU2SYCL_MIN_BLOCKS ([[intel::min_work_groups_per_cu]], NVPTX only) on the
// lambda's call operator, and Tag::c2s_threads() becomes .maxntid through the
// max_linear_work_group_size property that bounds<Tag>() passes with the
// launch.  Tag is a local struct at the launch whose values are the bounds in
// the device pass and placeholders on the host, so the kernel's type is the
// same in both.  (A wrapper functor holding the lambda would do the same, but
// DPC++ passes such a functor as one by-value parameter: its unused captures
// can no longer be dropped and short kernels pay for the larger parameter
// block, vLLM's MoE top-k gating 3-6%.)
#if defined(SYCL_EXT_ONEAPI_KERNEL_PROPERTIES)
#define CU2SYCL_LAUNCH_BOUNDS 1
#endif
#ifdef __SYCL_DEVICE_ONLY__
#define CU2SYCL_DEVICE_VALUE(dev, host) (dev)
#else
#define CU2SYCL_DEVICE_VALUE(dev, host) (host)
#endif
// ggml on an L4 with both (vs neither): MMQ 9.6 -> 8.9 ms per prefill run,
// mul_mat_vec_q 179.4 -> 171.8 and flash-attention vec 15.5 -> 12.5 ms per
// decode run; .maxntid alone changes nothing measurable.  -DCU2SYCL_LAUNCH_NO_MIN_BLOCKS
// drops .minnctapersm (for code whose register cap would make LLVM's output spill).
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__) && !defined(CU2SYCL_LAUNCH_NO_MIN_BLOCKS)
#define CU2SYCL_MIN_BLOCKS(n) [[intel::min_work_groups_per_cu(n)]]
#else
#define CU2SYCL_MIN_BLOCKS(n)
#endif
struct no_props {};
// bounds<Tag>(): the launch's kernel properties, built where the launch is
// submitted (detail::kernel_props) together with its dynamic shared memory size
template <class Tag> struct bounds_t {
  using tag_type = Tag;
};
#ifdef CU2SYCL_LAUNCH_BOUNDS
template <class Tag>
inline bounds_t<Tag> bounds() { return {}; }
#else
template <class Tag>
inline no_props bounds() { return {}; }
#endif
namespace detail {
template <int D, class P, class K>
inline void launch_h(sycl::handler &h, const sycl::nd_range<D> &r, const P &p, const K &k);
template <class K, int D>
inline bool answer_occupancy_query(const sycl::nd_range<D> &r);
}  // namespace detail
// queue / handler parallel_for with the kernel properties of bounds<Tag>()
template <int D, class P, class K>
inline sycl::event parallel_for(sycl::queue &q, const sycl::nd_range<D> &r, const P &p, const K &k) {
  if (detail::answer_occupancy_query<K>(r)) return {};
  return q.submit([&](sycl::handler &h) { detail::launch_h(h, r, p, k); });
}
template <int D, class P, class K>
inline void parallel_for(sycl::handler &h, const sycl::nd_range<D> &r, const P &p, const K &k) {
  detail::launch_h(h, r, p, k);
}
// A kernel's __launch_bounds__(nt, mb), from the translator's <kernel>_lb_()
// helper next to the kernel's declaration (evaluated in the kernel's scope);
// the launch's Tag reads it.
struct launch_bounds_t {
  int nt;
  int mb;
};

// cudaOccupancyMaxActiveBlocksPerMultiprocessor on a kernel pointer runs the
// kernel's host launch stub with this slot set: the launch then asks the SYCL
// runtime how many groups of the real compiled kernel fit on the device
// (sycl_ext_oneapi_launch_queries; on CUDA the driver's occupancy calculator,
// so registers and static shared memory count) instead of submitting it.
#if defined(__has_include)
#if __has_include(<sycl/ext/oneapi/experimental/kernel_queue_info.hpp>)
#include <sycl/ext/oneapi/experimental/kernel_queue_info.hpp>
#define CU2SYCL_HAS_LAUNCH_QUERIES 1
#endif
#endif
#ifndef CU2SYCL_HAS_LAUNCH_QUERIES
#define CU2SYCL_HAS_LAUNCH_QUERIES 0
#endif
// Dynamic shared memory (`extern __shared__`) comes from DPC++'s
// work-group scratch memory where available: its window is declared
// `.extern .shared .align 128` on CUDA, while a local_accessor's is `.align 4`,
// which keeps ptxas and LLVM from merging neighbouring shared loads into
// 64/128-bit ones as nvcc's code gets (CUDA's window is 16-byte aligned).
// The size is recorded by cu2sycl::dynamic_smem and passed to the next
// launch() in the command group as a work_group_scratch_size property.
// -DCU2SYCL_NO_SCRATCH_SMEM selects local_accessor storage instead.
#if defined(SYCL_EXT_ONEAPI_WORK_GROUP_SCRATCH_MEMORY) && !defined(CU2SYCL_NO_SCRATCH_SMEM)
#define CU2SYCL_SCRATCH_SMEM 1
#include <sycl/ext/oneapi/work_group_scratch_memory.hpp>
#else
#define CU2SYCL_SCRATCH_SMEM 0
#endif
namespace detail {
inline std::size_t &pending_scratch_bytes() {
  static thread_local std::size_t n = 0;
  return n;
}
struct occupancy_query_t {
  int *out = nullptr;          // blocks per multiprocessor; set while a query runs
  std::size_t smem = 0;        // dynamic shared memory per block
  sycl::queue *q = nullptr;
  func_attributes *attrs = nullptr;  // cudaFuncGetAttributes: describe the compiled kernel instead
};
inline occupancy_query_t &occupancy_query() {
  static thread_local occupancy_query_t s;
  return s;
}
template <class K, int D>
inline bool answer_occupancy_query(const sycl::nd_range<D> &r) {
  occupancy_query_t &oq = occupancy_query();
  if (oq.attrs) {
    // the compiled kernel's own limits: its largest work-group (__launch_bounds__,
    // registers), private memory per work-item and, on CUDA, registers per thread
    CU2SYCL_TRY {
      sycl::queue &q = *oq.q;
      const sycl::device dev = q.get_device();
      const sycl::kernel_id kid = sycl::get_kernel_id<K>();
      auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {dev}, {kid});
      const sycl::kernel k = kb.get_kernel(kid);
      oq.attrs->maxThreadsPerBlock = (int)k.get_info<sycl::info::kernel_device_specific::work_group_size>(dev);
      oq.attrs->localSizeBytes = (std::size_t)k.get_info<sycl::info::kernel_device_specific::private_mem_size>(dev);
#ifdef SYCL_EXT_CODEPLAY_KERNEL_INFO
      CU2SYCL_TRY {
        if (dev.get_backend() == sycl::backend::ext_oneapi_cuda)
          oq.attrs->numRegs =
              (int)k.get_info<sycl::ext::codeplay::experimental::info::kernel_device_specific::num_regs>(dev);
      } CU2SYCL_CATCH(const std::exception & cu2sycl_unused_e_) {
      }
#endif
    } CU2SYCL_CATCH(const std::exception &e) {
      if (std::getenv("CU2SYCL_DEBUG_OCCUPANCY")) std::fprintf(stderr, "cu2sycl: kernel attributes: %s\n", e.what());
    }
    (void)r;
    return true;
  }
  if (!oq.out) return false;
#if CU2SYCL_HAS_LAUNCH_QUERIES
  CU2SYCL_TRY {
    sycl::queue &q = *oq.q;
    const sycl::kernel_id kid = sycl::get_kernel_id<K>();
    auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {q.get_device()}, {kid});
    const sycl::kernel k = kb.get_kernel(kid);
    namespace qx = sycl::ext::oneapi::experimental::info::kernel_queue_specific;
    const std::size_t groups = k.ext_oneapi_get_info<qx::max_num_work_groups>(q, r.get_local_range(), oq.smem);
    const std::size_t cus = q.get_device().get_info<sycl::info::device::max_compute_units>();
    // 0: the device cannot answer (OpenCL CPU) or the block does not fit;
    // the estimate decides (it is 0 too when the block cannot launch)
    *oq.out = cus && groups >= cus ? (int)(groups / cus) : -1;
  } CU2SYCL_CATCH(const std::exception &e) {
    if (std::getenv("CU2SYCL_DEBUG_OCCUPANCY")) std::fprintf(stderr, "cu2sycl: occupancy query: %s\n", e.what());
    *oq.out = -1;
  }
#else
  (void)r;
  if (std::getenv("CU2SYCL_DEBUG_OCCUPANCY")) std::fprintf(stderr, "cu2sycl: no sycl_ext_oneapi_launch_queries\n");
  *oq.out = -1;
#endif
  return true;
}
// The properties of one launch: bounds<Tag>()'s max_linear_work_group_size
// and the dynamic shared memory size.  Every handler launch of a kernel goes
// through here with the same property list type (a kernel lambda launched in
// two forms would be two definitions of one kernel name), so the scratch size
// is passed even when it is 0.
template <class P>
inline auto kernel_props(const P &, std::size_t scratch) {
  namespace sx = sycl::ext::oneapi::experimental;
  (void)scratch;
  if constexpr (std::is_same_v<P, no_props>) {
#if CU2SYCL_SCRATCH_SMEM
    return sx::properties{sx::work_group_scratch_size(scratch)};
#else
    return no_props{};
#endif
  } else {
#if CU2SYCL_SCRATCH_SMEM
    return sx::properties{sx::max_linear_work_group_size<P::tag_type::c2s_threads()>,
                          sx::work_group_scratch_size(scratch)};
#else
    return sx::properties{sx::max_linear_work_group_size<P::tag_type::c2s_threads()>};
#endif
  }
}
template <int D, class P, class K>
inline void launch_h(sycl::handler &h, const sycl::nd_range<D> &r, const P &p, const K &k) {
  const std::size_t scratch = std::exchange(pending_scratch_bytes(), 0);
  if (answer_occupancy_query<K>(r)) return;
  const auto props = kernel_props(p, scratch);
  if constexpr (std::is_same_v<std::decay_t<decltype(props)>, no_props>)
    h.parallel_for(r, k);
  else
    h.parallel_for(r, props, k);
}
}  // namespace detail

#if defined(SYCL_EXT_ONEAPI_ENQUEUE_FUNCTIONS)
namespace syclex_ = sycl::ext::oneapi::experimental;
template <int D, class K>
inline void launch(sycl::queue &q, const sycl::nd_range<D> &r, const K &k) {
  if (detail::answer_occupancy_query<K>(r)) return;
  CU2SYCL_TRY {
    syclex_::nd_launch(q, r, k);
  } CU2SYCL_CATCH(const sycl::exception &ex) {
    detail::launch_rejected(ex);
  }
}
template <class F>
inline void submit(sycl::queue &q, F &&cgf) {
  CU2SYCL_TRY {
    syclex_::submit(q, std::forward<F>(cgf));
  } CU2SYCL_CATCH(const sycl::exception &ex) {
    detail::launch_rejected(ex);
  }
}
inline void memcpy(sycl::queue &q, void *dst, const void *src, std::size_t n) { syclex_::memcpy(q, dst, src, n); }
inline void memset(sycl::queue &q, void *p, int v, std::size_t n) { syclex_::memset(q, p, v, n); }
#else
template <int D, class K>
inline void launch(sycl::queue &q, const sycl::nd_range<D> &r, const K &k) {
  if (!detail::answer_occupancy_query<K>(r)) q.parallel_for(r, k);
}
template <class F>
inline void submit(sycl::queue &q, F &&cgf) { q.submit(std::forward<F>(cgf)); }
inline void memcpy(sycl::queue &q, void *dst, const void *src, std::size_t n) { q.memcpy(dst, src, n); }
inline void memset(sycl::queue &q, void *p, int v, std::size_t n) { q.memset(p, v, n); }
#endif
template <int D, class K>
inline void launch(sycl::handler &h, const sycl::nd_range<D> &r, const K &k) { detail::launch_h(h, r, no_props{}, k); }
template <int D, class P, class K>
inline void launch(sycl::handler &h, const sycl::nd_range<D> &r, const P &p, const K &k) { detail::launch_h(h, r, p, k); }
// with bounds<Tag>(): the handler's parallel_for in a submit (nd_launch's
// launch_config takes no compile-time properties)
template <int D, class P, class K>
inline void launch(sycl::queue &q, const sycl::nd_range<D> &r, const P &p, const K &k) {
  if constexpr (std::is_same_v<P, no_props>) {
    launch(q, r, k);
  } else {
    if (detail::answer_occupancy_query<K>(r)) return;
    submit(q, [&](sycl::handler &h) { detail::launch_h(h, r, p, k); });
  }
}
// A queue captured by copy in a non-mutable lambda (`auto run = [=] { kernel<<<g, b, 0, s>>>(); }`)
// is const there; sycl::queue is a shared handle, so submit through a copy.
template <int D, class K>
inline void launch(const sycl::queue &q, const sycl::nd_range<D> &r, const K &k) {
  sycl::queue c = q;
  launch(c, r, k);
}
template <class F>
inline void submit(const sycl::queue &q, F &&cgf) {
  sycl::queue c = q;
  submit(c, std::forward<F>(cgf));
}
inline void memcpy(const sycl::queue &q, void *dst, const void *src, std::size_t n) { sycl::queue c = q; memcpy(c, dst, src, n); }
inline void memset(const sycl::queue &q, void *p, int v, std::size_t n) { sycl::queue c = q; memset(c, p, v, n); }
inline void memcpy(sycl::queue *q, void *dst, const void *src, std::size_t n) { memcpy(stream(q), dst, src, n); }
/// k(sycl::id<1>(i)) for i in [0, r): the runtime's own element-wise kernels.
/// An nd_range of 256-wide work-groups with a bounds guard, launched like a
/// translated kernel: a plain range launch pays DPC++'s range-rounding device
/// queries on every call (several microseconds), and there is no event.
template <class K>
inline void launch_range(sycl::queue &q, const sycl::range<1> &r, const K &k) {
  const std::size_t n = r[0], g = (n + 255) / 256 * 256;
  if (n == 0) return;
  launch(q, sycl::nd_range<1>(sycl::range<1>(g), sycl::range<1>(256)), [=](sycl::nd_item<1> it) {
    const std::size_t i = it.get_global_id(0);
    if (i < n) k(sycl::id<1>(i));
  });
}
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

// __ldg: read through the read-only data cache where the backend has it
// (sycl_ext_oneapi_cuda_tex_cache_read emits ld.global.nc on NVPTX).
template <class T>
inline T ldg(const T *p) {
#if defined(SYCL_EXT_ONEAPI_CUDA_TEX_CACHE_READ)
  using U = std::remove_cv_t<T>;
  if constexpr (std::is_same_v<U, long> || std::is_same_v<U, unsigned long>) {
    using L = std::conditional_t<std::is_signed_v<U>, long long, unsigned long long>;
    if constexpr (sizeof(U) == sizeof(L))
      return static_cast<T>(sycl::ext::oneapi::experimental::cuda::ldg(reinterpret_cast<const L *>(p)));
    else
      return *p;
  } else if constexpr (std::is_arithmetic_v<U> && !std::is_same_v<U, bool>) {
    return sycl::ext::oneapi::experimental::cuda::ldg(p);
  } else if constexpr (std::is_trivially_copyable_v<U> && alignof(U) >= sizeof(U) &&
                       (sizeof(U) == 4 || sizeof(U) == 8 || sizeof(U) == 16)) {
    // CUDA vector types (int4, float2, uint2, ...): one ld.global.nc{,.v2,.v4}.u32
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
    // (inline PTX: LLVM lowers __nvvm_ldg_ui2/ui4 to plain ld.global.v*)
    const auto g = (unsigned long long)(__attribute__((opencl_global)) const void *)p;
    struct w2 { unsigned a, b; };
    struct w4 { unsigned a, b, c, d; };
    if constexpr (sizeof(U) == 4) {
      unsigned r;
      asm("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(g));
      return sycl::bit_cast<U>(r);
    } else if constexpr (sizeof(U) == 8) {
      w2 r;
      asm("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(r.a), "=r"(r.b) : "l"(g));
      return sycl::bit_cast<U>(r);
    } else {
      w4 r;
      asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r.a), "=r"(r.b), "=r"(r.c), "=r"(r.d) : "l"(g));
      return sycl::bit_cast<U>(r);
    }
#else
    return *p;
#endif
  } else
#endif
  {
    return *p;
  }
}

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
// registers), a reference to the staged device copy when large.  (Measured on
// mamba's selective scan: marking it __restrict__ lets LLVM hoist the fields
// out of loops, cutting global loads by 40% but adding ~24 registers per
// thread, which is slower overall; CUDA reads them from the constant bank.)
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

// A struct the translator saw has no array member: by value, its fields are
// read from the kernel parameter (constant) bank, as in CUDA, which beats a
// staged copy in global memory.  Only a very large one is staged, where the
// per-byte launch cost of DPC++ kernel arguments dominates.
#ifndef CU2SYCL_STAGE_THRESHOLD_PLAIN
#define CU2SYCL_STAGE_THRESHOLD_PLAIN 1024
#endif
constexpr std::size_t stage_threshold_plain = CU2SYCL_STAGE_THRESHOLD_PLAIN;
template <class T>
using plain_arg_t =
    std::conditional_t<(sizeof(T) >= stage_threshold_plain && std::is_trivially_copyable_v<T>), T &, T>;
template <class T>
inline auto stage_plain(sycl::queue &q, const T &v) {
  if constexpr (sizeof(T) >= stage_threshold_plain && std::is_trivially_copyable_v<T>) {
    return staged<T>{static_cast<const T *>(detail::arena_for(q).put(q, &v, sizeof(T), alignof(T)))};
  } else {
    return v;
  }
}
template <class T>
inline auto stage_plain(sycl::queue *q, const T &v) { return stage_plain(stream(q), v); }

// ---------------------------------------------------------------------------
// Device symbols: storage for __constant__ / __device__ globals.  T may be an
// array type.  ptr() returns a device USM pointer of type T*; the host-side
// initializer (if any) is uploaded on first use.
// ---------------------------------------------------------------------------
// Like CUDA, each device has its own copy (allocated on the calling thread's
// current device the first time it is used there).  Managed = true is a
// __managed__ variable: one shared-USM allocation that host code reads and
// writes directly (through *ptr()).
template <class T, bool Managed = false>
struct symbol {
  using type = T;   // the CUDA variable's type (an array type for arrays)
  static constexpr int max_devices = 64;
  T init{};
  std::atomic<T *> dev[max_devices] = {};
  T *ptr() {
    const int c = Managed ? 0 : detail::current_device();
    auto &slot = dev[c < max_devices ? c : 0];
    T *p = slot.load(std::memory_order_acquire);
    if (!p) {
      auto &q = default_queue();   // before the lock: it may take it itself
      std::lock_guard<std::mutex> g(detail::state::get().mu);
      p = slot.load(std::memory_order_relaxed);
      if (!p) {
        void *raw = Managed ? sycl::malloc_shared(sizeof(T), q) : sycl::malloc_device(sizeof(T), q);
        q.memcpy(raw, &init, sizeof(T)).wait();
        p = static_cast<T *>(raw);
        slot.store(p, std::memory_order_release);
      }
    }
    return p;
  }
};

template <class T, bool M>
inline void memcpy_to_symbol(symbol<T, M> &s, const void *src, std::size_t n, std::size_t off = 0,
                             sycl::queue *q = nullptr, bool sync = true) {
  auto e = stream(q).memcpy(const_cast<char *>(reinterpret_cast<const char *>(s.ptr())) + off, src, n);
  if (sync) e.wait();
}
template <class T, bool M>
inline void memcpy_from_symbol(void *dst, symbol<T, M> &s, std::size_t n, std::size_t off = 0,
                               sycl::queue *q = nullptr, bool sync = true) {
  auto e = stream(q).memcpy(dst, reinterpret_cast<const char *>(s.ptr()) + off, n);
  if (sync) e.wait();
}
template <class T, bool M>
inline void get_symbol_address(void **p, symbol<T, M> &s) {
  *p = s.ptr();
}

// ---------------------------------------------------------------------------
// dim3 and CUDA-layout vector types
// ---------------------------------------------------------------------------
struct dim3 {
  unsigned int x, y, z;
  constexpr dim3(unsigned int x_ = 1, unsigned int y_ = 1, unsigned int z_ = 1)
      : x(x_), y(y_), z(z_) {}
  /// from uint3 / int3 ('grid = make_uint3(8, 1, 1);'), as CUDA's dim3 converts
  template <class V, class = decltype(std::declval<const V &>().z), class = decltype(std::declval<const V &>().y)>
  constexpr dim3(const V &v) : x((unsigned)v.x), y((unsigned)v.y), z((unsigned)v.z) {}
  operator sycl::range<3>() const { return sycl::range<3>(z, y, x); }
};

/// x extent of a launch configuration value whose type the translator could
/// not see: an integer, or a dim3 (whose y and z must then be 1).
template <class T> constexpr size_t dim_x(const T &v) {
  if constexpr (std::is_same_v<std::decay_t<T>, dim3>) return v.x;
  else return static_cast<size_t>(v);
}

/// Dynamic shared memory is allocated in 16-byte chunks so any CUDA type
/// can be placed in it.
struct alignas(16) smem_chunk {
  unsigned char b[16];
};
/// The kernel's view of its dynamic shared memory (`extern __shared__ T a[]`):
/// the local_accessor<smem_chunk> data, so aligned to alignof(smem_chunk) like
/// CUDA's dynamic shared window.  DPC++'s CUDA backend declares that window
/// `.extern .shared .align 4`, so without the assumption LLVM cannot merge
/// 16-byte struct copies out of it (a CUDA `int4`-sized fragment through a
/// 4-byte-aligned type) into ld.shared.v4 and emits four 32-bit loads.
template <class T>
inline T *smem_base(T *p) {
  return static_cast<T *>(__builtin_assume_aligned(p, alignof(smem_chunk)));
}
/// A launch's dynamic shared memory, `n` smem_chunks: constructed in the
/// command group (host), indexed in the kernel (`&dyn_smem_acc[0]`).
#if CU2SYCL_SCRATCH_SMEM
struct dynamic_smem {
  dynamic_smem(sycl::range<1> n, sycl::handler &) { detail::pending_scratch_bytes() = n[0] * sizeof(smem_chunk); }
  smem_chunk &operator[](std::size_t i) const {
#ifdef __SYCL_DEVICE_ONLY__
    return static_cast<smem_chunk *>(sycl::ext::oneapi::experimental::get_work_group_scratch_memory())[i];
#else
    (void)i;
    std::abort();
#endif
  }
};
#else
struct dynamic_smem {
  sycl::local_accessor<smem_chunk, 1> acc;
  dynamic_smem(sycl::range<1> n, sycl::handler &h) : acc(n, h) {}
  smem_chunk &operator[](std::size_t i) const { return acc[i]; }
};
#endif

}  // namespace cu2sycl

// CUDA's vector types and make_* functions are declared in the global
// namespace, as in CUDA: operators a program defines for them in the global
// namespace ('float3 operator+(const float3 &, const float3 &)', helper_math)
// are then found by argument-dependent lookup also from code in the program's
// own namespaces.  cu2sycl::float3 etc. name the same types.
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

namespace cu2sycl {
#define CU2SYCL_USING_VEC(N) \
  using ::N##1; using ::N##2; using ::N##3; using ::N##4; \
  using ::make_##N##1; using ::make_##N##2; using ::make_##N##3; using ::make_##N##4;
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

// Vector load of a 16- / 8-byte CUDA vector type ('reinterpret_cast<int4 *>(p)[i]'
// in device code, rewritten by the translator).  nvcc always emits one
// ld.global.v4 for it; clang copies the struct with memcpy, and when the
// destination is a byte / half array (the common "load 16 bytes into a local
// array" idiom) SROA turns that into 16 byte loads.  Loading a vector first
// keeps the single 128-bit access.
typedef unsigned vload_v4u __attribute__((ext_vector_type(4), __may_alias__));
typedef unsigned vload_v2u __attribute__((ext_vector_type(2), __may_alias__));
template <class V>
inline V vload(const V *p) {
  if constexpr (sizeof(V) == 16 && alignof(V) >= 16 && std::is_trivially_copyable_v<V>)
    return sycl::bit_cast<V>(*reinterpret_cast<const vload_v4u *>(p));
  else if constexpr (sizeof(V) == 8 && alignof(V) >= 8 && std::is_trivially_copyable_v<V>)
    return sycl::bit_cast<V>(*reinterpret_cast<const vload_v2u *>(p));
  else
    return *p;
}
// 'lhs = reinterpret_cast<int4 *>(p)[i];': the vector load lands in lhs by
// memcpy, so a punned local array (read back as bytes / halves) stays valid
// under strict aliasing, as with nvcc.
template <class L, class V>
inline void vassign(L &dst, const V *p) {
  if constexpr (std::is_same_v<std::remove_cv_t<L>, V> && std::is_trivially_copyable_v<V>) {
    const V tmp = vload(p);
    __builtin_memcpy(&dst, &tmp, sizeof(V));
  } else {
    dst = vload(p);
  }
}

// ---------------------------------------------------------------------------
// Device-side helpers
// ---------------------------------------------------------------------------

/// CUDA's min/max accept mixed argument types (usual arithmetic conversions).
/// On floating-point values they are fminf/fmaxf (math_functions.hpp): a NaN
/// operand yields the other one, and the GPU does it in one instruction
/// (FMNMX), where a compare-and-select needs two and keeps the NaN.
///
/// The translator writes `cu2sycl::min(a, b)` for CUDA's unqualified
/// `min(a, b)`. On class-type arguments CUDA resolves that call through
/// argument-dependent lookup to the program's own overload (an element-wise
/// vector min, say), so cu2sycl forwards those calls to it. min and max are
/// function objects, which ADL never finds: a class in namespace cu2sycl
/// cannot route the forwarded call back here.
namespace minmax_adl {
void min() = delete;  // hide cu2sycl::min / ::min: only ADL candidates remain
void max() = delete;
template <class A, class B, class = void>
struct has_min : std::false_type {};
template <class A, class B>
struct has_min<A, B, std::void_t<decltype(min(std::declval<A &>(), std::declval<B &>()))>> : std::true_type {};
template <class A, class B, class = void>
struct has_max : std::false_type {};
template <class A, class B>
struct has_max<A, B, std::void_t<decltype(max(std::declval<A &>(), std::declval<B &>()))>> : std::true_type {};
template <class A, class B>
inline decltype(auto) call_min(A &a, B &b) { return min(a, b); }
template <class A, class B>
inline decltype(auto) call_max(A &a, B &b) { return max(a, b); }
template <class A, class B>
inline constexpr bool user_overload = std::is_class_v<A> || std::is_class_v<B>;
}  // namespace minmax_adl

struct min_fn {
  template <class A, class B>
  auto operator()(A a, B b) const {  // by value, like CUDA's min / max
    if constexpr (minmax_adl::user_overload<A, B> && minmax_adl::has_min<A, B>::value) {
      return minmax_adl::call_min(a, b);
    } else {
      using C = std::common_type_t<A, B>;
      if constexpr (std::is_same_v<C, float> || std::is_same_v<C, double>) return C(sycl::fmin(C(a), C(b)));
      else return C(C(a) < C(b) ? C(a) : C(b));
    }
  }
};
struct max_fn {
  template <class A, class B>
  auto operator()(A a, B b) const {  // by value, like CUDA's min / max
    if constexpr (minmax_adl::user_overload<A, B> && minmax_adl::has_max<A, B>::value) {
      return minmax_adl::call_max(a, b);
    } else {
      using C = std::common_type_t<A, B>;
      if constexpr (std::is_same_v<C, float> || std::is_same_v<C, double>) return C(sycl::fmax(C(a), C(b)));
      else return C(C(a) < C(b) ? C(b) : C(a));
    }
  }
};
inline constexpr min_fn min{};
inline constexpr max_fn max{};

// ---------------------------------------------------------------------------
// Pitched and 3-D memory (cudaMallocPitch, cudaMemset2D, cudaMalloc3D,
// cudaMemcpy3D for linear memory), host functions, occupancy, memory pools
// ---------------------------------------------------------------------------
}  // namespace cu2sycl
struct cudaExtent { std::size_t width, height, depth; };
struct cudaPos { std::size_t x, y, z; };
struct cudaPitchedPtr { void *ptr; std::size_t pitch, xsize, ysize; };
struct cudaMemcpy3DParms {
  void *srcArray = nullptr;
  cudaPos srcPos{0, 0, 0};
  cudaPitchedPtr srcPtr{nullptr, 0, 0, 0};
  void *dstArray = nullptr;
  cudaPos dstPos{0, 0, 0};
  cudaPitchedPtr dstPtr{nullptr, 0, 0, 0};
  cudaExtent extent{0, 0, 0};
  int kind = 0;
};
inline cudaExtent make_cudaExtent(std::size_t w, std::size_t h, std::size_t d) { return {w, h, d}; }
inline cudaPos make_cudaPos(std::size_t x, std::size_t y, std::size_t z) { return {x, y, z}; }
inline cudaPitchedPtr make_cudaPitchedPtr(void *p, std::size_t pitch, std::size_t xs, std::size_t ys) {
  return {p, pitch, xs, ys};
}
typedef void (*cudaHostFn_t)(void *);
#ifndef CUDART_CB
#define CUDART_CB
#endif
struct cu2sycl_mem_pool { int dev; unsigned long long release_threshold; };
typedef cu2sycl_mem_pool *cudaMemPool_t;
enum cudaMemPoolAttr {
  cudaMemPoolReuseFollowEventDependencies = 1, cudaMemPoolReuseAllowOpportunistic = 2,
  cudaMemPoolReuseAllowInternalDependencies = 3, cudaMemPoolAttrReleaseThreshold = 4,
  cudaMemPoolAttrReservedMemCurrent = 5, cudaMemPoolAttrReservedMemHigh = 6,
  cudaMemPoolAttrUsedMemCurrent = 7, cudaMemPoolAttrUsedMemHigh = 8
};
namespace cu2sycl {
constexpr std::size_t pitch_alignment = 512;   // cudaDeviceProp::texturePitchAlignment-like
template <class T>
inline int malloc_pitch(T **p, std::size_t *pitch, std::size_t width, std::size_t height, sycl::queue &q) {
  const std::size_t pt = (width + pitch_alignment - 1) / pitch_alignment * pitch_alignment;
  if (pitch) *pitch = pt;
  return malloc_device(p, pt * height, q);
}
inline int malloc_3d(cudaPitchedPtr *pp, cudaExtent e, sycl::queue &q) {
  if (!pp) return 1;
  const std::size_t pt = (e.width + pitch_alignment - 1) / pitch_alignment * pitch_alignment;
  void *p = nullptr;
  int rc = malloc_device(&p, pt * e.height * (e.depth ? e.depth : 1), q);
  *pp = {p, pt, e.width, e.height};
  return rc;
}
inline sycl::event memset_2d(sycl::queue &q, void *p, std::size_t pitch, int v, std::size_t w, std::size_t h) {
  if (pitch == w) return q.memset(p, v, w * h);
  sycl::event e;
  for (std::size_t r = 0; r < h; ++r) e = q.memset(static_cast<char *>(p) + r * pitch, v, w);
  return e;
}
inline sycl::event memcpy_3d(sycl::queue &q, const cudaMemcpy3DParms *m) {
  sycl::event e;
  if (!m || m->srcArray || m->dstArray) return e;             // CUDA arrays are not supported
  const std::size_t w = m->extent.width, h = m->extent.height, d = m->extent.depth ? m->extent.depth : 1;
  const auto &s = m->srcPtr, &t = m->dstPtr;
  const std::size_t sy = s.ysize ? s.ysize : h, ty = t.ysize ? t.ysize : h;
  for (std::size_t z = 0; z < d; ++z) {
    const char *src = static_cast<const char *>(s.ptr) + ((m->srcPos.z + z) * sy + m->srcPos.y) * s.pitch + m->srcPos.x;
    char *dst = static_cast<char *>(t.ptr) + ((m->dstPos.z + z) * ty + m->dstPos.y) * t.pitch + m->dstPos.x;
    e = memcpy_2d(q, dst, t.pitch, src, s.pitch, w, h);
  }
  return e;
}
template <class T, bool M>
inline int get_symbol_size(std::size_t *n, symbol<T, M> &) {
  if (n) *n = sizeof(T);
  return 0;
}
inline int launch_host_func(sycl::queue &q, cudaHostFn_t fn, void *data) {
  q.submit([&](sycl::handler &h) { h.host_task([=] { fn(data); }); });
  return 0;
}
/// cudaOccupancyMaxPotentialBlockSize: the largest block the device allows (capped
/// by blockSizeLimit) and enough blocks to fill every compute unit twice over
inline int occupancy_max_potential_block_size(int *min_grid, int *block, int limit) {
  auto &s = detail::state::get();
  const sycl::device &d = s.devices[detail::current_device()];
  int b = (int)d.get_info<sycl::info::device::max_work_group_size>();
  if (b > 1024) b = 1024;
  if (limit > 0 && limit < b) b = limit;
  if (block) *block = b;
  if (min_grid) *min_grid = (int)d.get_info<sycl::info::device::max_compute_units>() * (2048 / (b > 0 ? b : 1));
  return 0;
}
inline int device_get_default_mem_pool(cudaMemPool_t *p, int dev) {
  static cu2sycl_mem_pool pools[64];
  if (!p || dev < 0 || dev >= 64) return 1;
  pools[dev].dev = dev;
  *p = &pools[dev];
  return 0;
}
inline int mem_pool_set_attribute(cudaMemPool_t p, int attr, const void *v) {
  if (!p || !v) return 1;
  if (attr == cudaMemPoolAttrReleaseThreshold) p->release_threshold = *static_cast<const unsigned long long *>(v);
  return 0;
}
inline int mem_pool_get_attribute(cudaMemPool_t p, int attr, void *v) {
  if (!p || !v) return 1;
  unsigned long long r = 0;
  if (attr == cudaMemPoolAttrReleaseThreshold) r = p->release_threshold;
  else if (attr >= cudaMemPoolReuseFollowEventDependencies && attr <= cudaMemPoolReuseAllowInternalDependencies)
    r = 1;
  if (attr <= cudaMemPoolReuseAllowInternalDependencies) *static_cast<int *>(v) = (int)r;
  else *static_cast<unsigned long long *>(v) = r;
  return 0;
}

// sqrtf / sqrt(float) / __fsqrt_rn: CUDA rounds to nearest (IEEE); DPC++
// emits sqrt.approx.f32 for sycl::sqrt(float) on NVIDIA.
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
extern "C" SYCL_EXTERNAL float __nv_frsqrt_rn(float);
#endif
/// __frsqrt_rn: 1/sqrt(x) rounded to nearest (libdevice on NVIDIA)
inline float frsqrt_rn(float x) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  return __nv_frsqrt_rn(x);
#else
  return (float)(1.0 / sycl::sqrt((double)x));
#endif
}
inline float sqrt_rn(float x) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  float r;
  asm("sqrt.rn.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
#else
  return sycl::sqrt(x);
#endif
}

/// __activemask(): the lanes executing this instruction
inline unsigned activemask() {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  unsigned m;
  asm volatile("activemask.b32 %0;" : "=r"(m));
  return m;
#else
  return 0xffffffffu;
#endif
}
/// cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, n):
/// cudaErrorInvalidValue past what a block of the current device can opt in to
inline int func_set_max_dynamic_smem(long long n) {
  auto &s = detail::state::get();
  const sycl::device &d = s.devices[detail::current_device()];
  return n < 0 || (unsigned long long)n > d.get_info<sycl::info::device::local_mem_size>() ? 1 : 0;
}

// __funnelshift_*: the 64-bit value hi:lo shifted, high (l) or low (r) word kept;
// the plain forms take the shift mod 32, the 'c' forms clamp it to 32
inline unsigned funnelshift_l(unsigned lo, unsigned hi, unsigned s) {
  return (unsigned)(((((unsigned long long)hi << 32) | lo) << (s & 31u)) >> 32);
}
inline unsigned funnelshift_lc(unsigned lo, unsigned hi, unsigned s) {
  return (unsigned)(((((unsigned long long)hi << 32) | lo) << (s < 32u ? s : 32u)) >> 32);
}
inline unsigned funnelshift_r(unsigned lo, unsigned hi, unsigned s) {
  return (unsigned)((((unsigned long long)hi << 32) | lo) >> (s & 31u));
}
inline unsigned funnelshift_rc(unsigned lo, unsigned hi, unsigned s) {
  return (unsigned)((((unsigned long long)hi << 32) | lo) >> (s < 32u ? s : 32u));
}
// __fns: position of the n-th set bit of mask counting from base (n > 0
// upwards, n < 0 downwards, n == 0: base itself if set), 0xffffffff if none
inline unsigned fns(unsigned mask, unsigned base, int offset) {
  if (base > 31u) return 0xffffffffu;
  if (offset == 0) return (mask >> base) & 1u ? base : 0xffffffffu;
  int step = offset > 0 ? 1 : -1, need = offset > 0 ? offset : -offset;
  for (int b = (int)base; b >= 0 && b < 32; b += step)
    if ((mask >> b) & 1u && --need == 0) return (unsigned)b;
  return 0xffffffffu;
}
// clock() / clock64() in device code: the SM cycle counters
inline long long clock64() {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  long long r;
  asm volatile("mov.u64 %0, %%clock64;" : "=l"(r));
  return r;
#else
  return 0;
#endif
}
inline unsigned clock32() {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  unsigned r;
  asm volatile("mov.u32 %0, %%clock;" : "=r"(r));
  return r;
#else
  return 0;
#endif
}

// abs/fabs of an argument whose type the translator cannot see (template
// parameter, macro): floating point goes to sycl::fabs (the C library forms
// become compare-and-select in DPC++ device code), anything else keeps the
// library overload set (integers, user types found by ADL).
template <class T>
inline auto abs_any(T x) {
  if constexpr (std::is_floating_point_v<T> || std::is_same_v<T, sycl::half>) {
    return sycl::fabs(x);
  } else if constexpr (std::is_integral_v<T> && std::is_unsigned_v<T> && !std::is_same_v<T, bool>) {
    // abs(unsigned) converts to the signed type, as CUDA's abs(int) overload does
    using std::abs;
    return abs(static_cast<std::make_signed_t<T>>(x));
  } else {
    using std::abs;
    return abs(x);
  }
}
template <class T>
inline auto fabs_any(T x) {
  if constexpr (std::is_floating_point_v<T> || std::is_same_v<T, sycl::half>) {
    return sycl::fabs(x);
  } else if constexpr (std::is_integral_v<T>) {
    return sycl::fabs(static_cast<double>(x));
  } else {
    using std::fabs;
    return fabs(x);
  }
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

// ---------------------------------------------------------------------------
// CUDA 12 '__nv_atomic_*' builtins (explicit memory order and thread scope).
// The order/scope constants keep their CUDA names; the translator renames the
// calls to cu2sycl::nv_atomic_*.  Orders and scopes are runtime arguments of
// sycl::atomic_ref operations, so they map one to one.
// ---------------------------------------------------------------------------
#ifndef __NV_ATOMIC_RELAXED
#define __NV_ATOMIC_RELAXED 0
#define __NV_ATOMIC_CONSUME 1
#define __NV_ATOMIC_ACQUIRE 2
#define __NV_ATOMIC_RELEASE 3
#define __NV_ATOMIC_ACQ_REL 4
#define __NV_ATOMIC_SEQ_CST 5
#endif
#ifndef __NV_THREAD_SCOPE_SYSTEM
#define __NV_THREAD_SCOPE_SYSTEM 0
#define __NV_THREAD_SCOPE_DEVICE 1
#define __NV_THREAD_SCOPE_CLUSTER 2
#define __NV_THREAD_SCOPE_BLOCK 3
#define __NV_THREAD_SCOPE_THREAD 4
#endif

inline constexpr sycl::memory_order nv_order(int o) {
  switch (o) {
  case __NV_ATOMIC_RELAXED: return sycl::memory_order::relaxed;
  case __NV_ATOMIC_CONSUME:
  case __NV_ATOMIC_ACQUIRE: return sycl::memory_order::acquire;
  case __NV_ATOMIC_RELEASE: return sycl::memory_order::release;
  case __NV_ATOMIC_ACQ_REL: return sycl::memory_order::acq_rel;
  default: return sycl::memory_order::seq_cst;
  }
}
inline constexpr sycl::memory_scope nv_scope(int s) {
  switch (s) {
  case __NV_THREAD_SCOPE_THREAD: return sycl::memory_scope::work_item;
  case __NV_THREAD_SCOPE_BLOCK: return sycl::memory_scope::work_group;
  case __NV_THREAD_SCOPE_CLUSTER:  // no cluster scope in SYCL: widen to device
  case __NV_THREAD_SCOPE_DEVICE: return sycl::memory_scope::device;
  default: return sycl::memory_scope::system;
  }
}
template <class T, class V = atomic_t<std::remove_const_t<T>>>
inline sycl::atomic_ref<V, sycl::memory_order::relaxed, sycl::memory_scope::system> nv_ref(T *p) {
  return sycl::atomic_ref<V, sycl::memory_order::relaxed, sycl::memory_scope::system>(
      *reinterpret_cast<V *>(const_cast<std::remove_const_t<T> *>(p)));
}
template <class T> inline T nv_atomic_load_n(const T *p, int o, int s = __NV_THREAD_SCOPE_SYSTEM) {
  return static_cast<T>(nv_ref(p).load(nv_order(o), nv_scope(s)));
}
template <class T> inline void nv_atomic_load(const T *p, T *ret, int o, int s = __NV_THREAD_SCOPE_SYSTEM) {
  *ret = nv_atomic_load_n(p, o, s);
}
template <class T, class U> inline void nv_atomic_store_n(T *p, U v, int o, int s = __NV_THREAD_SCOPE_SYSTEM) {
  nv_ref(p).store(static_cast<atomic_t<T>>(static_cast<T>(v)), nv_order(o), nv_scope(s));
}
template <class T> inline void nv_atomic_store(T *p, T *v, int o, int s = __NV_THREAD_SCOPE_SYSTEM) {
  nv_atomic_store_n(p, *v, o, s);
}
template <class T, class U> inline T nv_atomic_exchange_n(T *p, U v, int o, int s = __NV_THREAD_SCOPE_SYSTEM) {
  return static_cast<T>(nv_ref(p).exchange(static_cast<atomic_t<T>>(static_cast<T>(v)), nv_order(o), nv_scope(s)));
}
template <class T>
inline void nv_atomic_exchange(T *p, T *v, T *ret, int o, int s = __NV_THREAD_SCOPE_SYSTEM) {
  *ret = nv_atomic_exchange_n(p, *v, o, s);
}
template <class T, class U>
inline bool nv_atomic_compare_exchange_n(T *p, T *expected, U desired, bool /*weak*/, int so, int fo,
                                         int s = __NV_THREAD_SCOPE_SYSTEM) {
  atomic_t<T> e = static_cast<atomic_t<T>>(*expected);
  bool ok = nv_ref(p).compare_exchange_strong(e, static_cast<atomic_t<T>>(static_cast<T>(desired)), nv_order(so),
                                              nv_order(fo), nv_scope(s));
  *expected = static_cast<T>(e);
  return ok;
}
template <class T>
inline bool nv_atomic_compare_exchange(T *p, T *expected, T *desired, bool weak, int so, int fo,
                                       int s = __NV_THREAD_SCOPE_SYSTEM) {
  return nv_atomic_compare_exchange_n(p, expected, *desired, weak, so, fo, s);
}
#define CU2SYCL_NV_FETCH(NAME, OP)                                                                  \
  template <class T, class U> inline T nv_atomic_##NAME(T *p, U v, int o, int s = __NV_THREAD_SCOPE_SYSTEM) { \
    return static_cast<T>(nv_ref(p).OP(static_cast<atomic_t<T>>(static_cast<T>(v)), nv_order(o), nv_scope(s))); \
  }
CU2SYCL_NV_FETCH(fetch_add, fetch_add)
CU2SYCL_NV_FETCH(fetch_sub, fetch_sub)
CU2SYCL_NV_FETCH(fetch_and, fetch_and)
CU2SYCL_NV_FETCH(fetch_or, fetch_or)
CU2SYCL_NV_FETCH(fetch_xor, fetch_xor)
CU2SYCL_NV_FETCH(fetch_min, fetch_min)
CU2SYCL_NV_FETCH(fetch_max, fetch_max)
#undef CU2SYCL_NV_FETCH
#define CU2SYCL_NV_OP(NAME, FETCH)                                                                  \
  template <class T, class U> inline void nv_atomic_##NAME(T *p, U v, int o, int s = __NV_THREAD_SCOPE_SYSTEM) { \
    (void)nv_atomic_##FETCH(p, v, o, s);                                                          \
  }
CU2SYCL_NV_OP(add, fetch_add)
CU2SYCL_NV_OP(sub, fetch_sub)
CU2SYCL_NV_OP(min, fetch_min)
CU2SYCL_NV_OP(max, fetch_max)
#undef CU2SYCL_NV_OP
inline void nv_atomic_thread_fence(int o, int s = __NV_THREAD_SCOPE_SYSTEM) {
  sycl::atomic_fence(nv_order(o), nv_scope(s));
}
// 'and'/'or'/'xor' are alternative operator tokens: no token pasting
template <class T, class U> inline void nv_atomic_and(T *p, U v, int o, int s = __NV_THREAD_SCOPE_SYSTEM) {
  (void)nv_atomic_fetch_and(p, v, o, s);
}
template <class T, class U> inline void nv_atomic_or(T *p, U v, int o, int s = __NV_THREAD_SCOPE_SYSTEM) {
  (void)nv_atomic_fetch_or(p, v, o, s);
}
template <class T, class U> inline void nv_atomic_xor(T *p, U v, int o, int s = __NV_THREAD_SCOPE_SYSTEM) {
  (void)nv_atomic_fetch_xor(p, v, o, s);
}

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

// Types sycl::atomic_ref does not cover (__half, __nv_bfloat162, ...) specialize
// this in their shim header with a static add<S, Sc>(T *, T).
template <class T, class = void>
struct custom_atomic {
  static constexpr bool value = false;
};

/// 16-bit atomics (__half, __nv_bfloat16, short): sycl::atomic_ref has no 16-bit
/// types, so the update is a compare-exchange loop on the aligned 32-bit word
/// holding the value.  Returns the old value, like CUDA.
template <sycl::access::address_space S, sycl::memory_scope Sc, class T, class F>
inline T atomic16_rmw(T *p, F f) {
  static_assert(sizeof(T) == 2, "16-bit atomics only");
  const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(p);
  unsigned int *w = reinterpret_cast<unsigned int *>(addr & ~std::uintptr_t(3));
  const unsigned sh = (addr & 2) ? 16u : 0u;
  sycl::atomic_ref<unsigned int, sycl::memory_order::relaxed, Sc, S> a(*w);
  unsigned int old = a.load();
  while (true) {
    const T ov = sycl::bit_cast<T>(static_cast<unsigned short>(old >> sh));
    const unsigned short n16 = sycl::bit_cast<unsigned short>(static_cast<T>(f(ov)));
    const unsigned int nw = (old & ~(0xFFFFu << sh)) | (static_cast<unsigned int>(n16) << sh);
    if (a.compare_exchange_weak(old, nw)) return ov;
  }
}

/// 32-bit atomics on a non-arithmetic 4-byte value (__half2, __nv_bfloat162):
/// a compare-exchange loop on the word.  CUDA updates the two halves as
/// separate atomics; updating the pair at once is at least as strong.
template <sycl::access::address_space S, sycl::memory_scope Sc, class T, class F>
inline T atomic32_rmw(T *p, F f) {
  static_assert(sizeof(T) == 4, "32-bit word atomics only");
  sycl::atomic_ref<unsigned int, sycl::memory_order::relaxed, Sc, S> a(*reinterpret_cast<unsigned int *>(p));
  unsigned int old = a.load();
  while (true) {
    const T ov = sycl::bit_cast<T>(old);
    const unsigned int nw = sycl::bit_cast<unsigned int>(static_cast<T>(f(ov)));
    if (a.compare_exchange_weak(old, nw)) return ov;
  }
}

template <sycl::access::address_space S = sycl::access::address_space::generic_space,
          sycl::memory_scope Sc = sycl::memory_scope::device, class T, class U>
inline T atomic_add(T *p, U v) {
  if constexpr (custom_atomic<std::remove_cv_t<T>>::value) {
    return custom_atomic<std::remove_cv_t<T>>::template add<S, Sc>(p, static_cast<T>(v));
  } else
  if constexpr (sizeof(T) == 2) {
    const T x = static_cast<T>(v);
    return atomic16_rmw<S, Sc>(p, [x](T o) { return static_cast<T>(o + x); });
  } else if constexpr (sizeof(T) == 4 && !std::is_arithmetic_v<std::remove_cv_t<T>>) {
    const T x = static_cast<T>(v);
    return atomic32_rmw<S, Sc>(p, [x](T o) { return static_cast<T>(o + x); });
  } else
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
  if constexpr (sizeof(T) == 2) {
    // 16-bit CAS (SYCL atomic_ref has no 16-bit types): a 32-bit CAS on the
    // aligned word that contains the value, leaving the other half unchanged
    const auto addr = reinterpret_cast<std::uintptr_t>(p);
    auto *w = reinterpret_cast<unsigned int *>(addr & ~std::uintptr_t(3));
    const unsigned sh = static_cast<unsigned>(addr & 2) * 8;
    const unsigned short e16 = sycl::bit_cast<unsigned short>(static_cast<T>(expected));
    const unsigned short d16 = sycl::bit_cast<unsigned short>(static_cast<T>(desired));
    auto r = aref<S, Sc>(w);
    unsigned int old = r.load();
    for (;;) {
      const unsigned short cur = static_cast<unsigned short>((old >> sh) & 0xFFFFu);
      if (cur != e16) return sycl::bit_cast<T>(cur);
      const unsigned int nw = (old & ~(0xFFFFu << sh)) | (static_cast<unsigned int>(d16) << sh);
      if (r.compare_exchange_weak(old, nw)) return sycl::bit_cast<T>(cur);
    }
  } else {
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

// CUDA's integer __hadd (halving add); cu2sycl/fp16.hpp overloads it for the
// 16-bit float types, whose __hadd is a plain addition.
inline int hadd(int a, int b) { return sycl::hadd(a, b); }

// --- warp (sub-group) operations with exact CUDA semantics -----------------
// SYCL leaves out-of-range shifts unspecified; CUDA returns the caller's own
// value.  `width` partitions the warp into independent segments like CUDA.
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
// NVPTX: a sub-group is a hardware warp, so the shuffles lower to one
// shfl.sync per 32-bit word with CUDA's own operand c = ((32 - width) << 8) |
// clamp (cuda's sm_30_intrinsics), whose segment and out-of-range rules are
// the CUDA semantics above: no lane-id arithmetic or selects around them.
// The member mask is the full warp, as everywhere else in cu2sycl.
namespace warp_detail {
template <class T>
inline constexpr bool shfl_words = std::is_trivially_copyable_v<T> && sizeof(T) <= 32;
enum kind { idx, down, up, bfly };
template <kind K>
inline int shfl1(int v, int b, int c, unsigned m = 0xffffffffu) {
  if constexpr (K == idx) return __nvvm_shfl_sync_idx_i32(m, v, b, c);
  else if constexpr (K == down) return __nvvm_shfl_sync_down_i32(m, v, b, c);
  else if constexpr (K == up) return __nvvm_shfl_sync_up_i32(m, v, b, c);
  else return __nvvm_shfl_sync_bfly_i32(m, v, b, c);
}
template <kind K, class T>
inline T shfl(T v, int b, int c, unsigned m = 0xffffffffu) {
  if constexpr (sizeof(T) < 4) {
    int w = 0;
    __builtin_memcpy(&w, &v, sizeof(T));
    w = shfl1<K>(w, b, c, m);
    T r;
    __builtin_memcpy(&r, &w, sizeof(T));
    return r;
  } else {
    // one shfl per 32-bit word; a size that is not a multiple of 4 is padded
    constexpr int n = (sizeof(T) + 3) / 4;
    int w[n] = {};
    __builtin_memcpy(w, &v, sizeof(T));
#pragma unroll
    for (int i = 0; i < n; ++i) w[i] = shfl1<K>(w[i], b, c, m);
    T r;
    __builtin_memcpy(&r, w, sizeof(T));
    return r;
  }
}
// every lane of a full warp gets the reduction: CUDA's 5-step xor butterfly.
// (DPC++ lowers a floating-point sub-group reduction as a scan plus a
// broadcast: 6 dependent shuffles.)
template <class T, class Op>
inline T allreduce32(T v, Op op) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = op(v, shfl<bfly>(v, m, 0x1f));
  return v;
}
}  // namespace warp_detail
#endif
template <class T>
inline T shfl(sycl::sub_group sg, T v, int src, int width = 32) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  if constexpr (warp_detail::shfl_words<T>)
    return warp_detail::shfl<warp_detail::idx>(v, src, ((32 - width) << 8) | 0x1f);
#endif
  unsigned lane = sg.get_local_linear_id();
  unsigned base = lane & ~(unsigned)(width - 1);
  return sycl::select_from_group(sg, v, base + ((unsigned)src & (unsigned)(width - 1)));
}
template <class T>
inline T shfl_down(sycl::sub_group sg, T v, unsigned d, int width = 32) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  if constexpr (warp_detail::shfl_words<T>)
    return warp_detail::shfl<warp_detail::down>(v, (int)d, ((32 - width) << 8) | 0x1f);
#endif
  d &= 31u;                                       // shfl uses the low 5 bits, like PTX
  unsigned lane = sg.get_local_linear_id();
  T r = sycl::shift_group_left(sg, v, d);
  if (width == 32) return (lane + d < 32u) ? r : v;
  unsigned seg = lane & (unsigned)(width - 1);
  return (seg + d < (unsigned)width) ? r : v;
}
template <class T>
inline T shfl_up(sycl::sub_group sg, T v, unsigned d, int width = 32) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  if constexpr (warp_detail::shfl_words<T>)
    return warp_detail::shfl<warp_detail::up>(v, (int)d, (32 - width) << 8);
#endif
  d &= 31u;
  unsigned lane = sg.get_local_linear_id();
  T r = sycl::shift_group_right(sg, v, d);
  unsigned seg = lane & (unsigned)(width - 1);
  return (seg >= d) ? r : v;
}
template <class T>
inline T shfl_xor(sycl::sub_group sg, T v, unsigned m, int width = 32) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  if constexpr (warp_detail::shfl_words<T>)
    return warp_detail::shfl<warp_detail::bfly>(v, (int)m, ((32 - width) << 8) | 0x1f);
#endif
  m &= 31u;
  if (width == 32) return sycl::permute_group_by_xor(sg, v, m);
  unsigned lane = sg.get_local_linear_id();
  unsigned dst = lane ^ m;
  unsigned base = lane & ~(unsigned)(width - 1);
  if (dst >= base + (unsigned)width) dst = lane;
  return sycl::select_from_group(sg, v, dst);
}
inline unsigned int ballot(sycl::sub_group sg, bool p) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  return __nvvm_vote_ballot_sync(0xffffffffu, p);  // one vote.sync.ballot, as in CUDA
#endif
  unsigned lane = sg.get_local_linear_id();
  return sycl::reduce_over_group(sg, p ? (1u << lane) : 0u, sycl::bit_or<unsigned int>());
}

// Warp operations with a partial member mask ('__shfl_up_sync(mask, v, 1)' where
// mask names the lanes of a 16-lane group): on NVIDIA they execute with that
// mask, as in CUDA, so lanes of other groups may be elsewhere in the code (a
// full-mask shfl.sync would wait for them); other devices run them over the
// whole sub-group.
template <class T>
inline T shfl_m(sycl::sub_group sg, unsigned mask, T v, int src, int width = 32) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  if constexpr (warp_detail::shfl_words<T>)
    return warp_detail::shfl<warp_detail::idx>(v, src, ((32 - width) << 8) | 0x1f, mask);
#endif
  (void)mask;
  return shfl(sg, v, src, width);
}
template <class T>
inline T shfl_up_m(sycl::sub_group sg, unsigned mask, T v, unsigned d, int width = 32) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  if constexpr (warp_detail::shfl_words<T>)
    return warp_detail::shfl<warp_detail::up>(v, (int)d, (32 - width) << 8, mask);
#endif
  (void)mask;
  return shfl_up(sg, v, d, width);
}
template <class T>
inline T shfl_down_m(sycl::sub_group sg, unsigned mask, T v, unsigned d, int width = 32) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  if constexpr (warp_detail::shfl_words<T>)
    return warp_detail::shfl<warp_detail::down>(v, (int)d, ((32 - width) << 8) | 0x1f, mask);
#endif
  (void)mask;
  return shfl_down(sg, v, d, width);
}
template <class T>
inline T shfl_xor_m(sycl::sub_group sg, unsigned mask, T v, unsigned m, int width = 32) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  if constexpr (warp_detail::shfl_words<T>)
    return warp_detail::shfl<warp_detail::bfly>(v, (int)m, ((32 - width) << 8) | 0x1f, mask);
#endif
  (void)mask;
  return shfl_xor(sg, v, m, width);
}
inline unsigned int ballot_m(sycl::sub_group sg, unsigned mask, bool p) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  return __nvvm_vote_ballot_sync(mask, p);
#endif
  return ballot(sg, p) & mask;
}
inline bool any_m(sycl::sub_group sg, unsigned mask, bool p) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  return __nvvm_vote_any_sync(mask, p);
#endif
  (void)mask;
  return sycl::any_of_group(sg, p);
}
inline bool all_m(sycl::sub_group sg, unsigned mask, bool p) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  return __nvvm_vote_all_sync(mask, p);
#endif
  (void)mask;
  return sycl::all_of_group(sg, p);
}
inline void syncwarp_m(sycl::sub_group sg, unsigned mask) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  __nvvm_bar_warp_sync(mask);
  return;
#endif
  (void)mask;
  sycl::group_barrier(sg);
}

// --- warp_item: CUDA warp layout for multi-dimensional blocks ---------------
// SYCL does not specify how sub-groups are formed from a 2-D/3-D work-group,
// while CUDA forms warps from consecutive linear thread ids (x fastest).  For
// kernels that use warp operations with multi-dimensional blocks, cu2sycl
// launches CUDA's grid with each block flattened into the last dimension
// (warp_nd_range) and reconstructs the N-D thread ids here, so sub-groups are
// exactly CUDA warps.  The interface mirrors sycl::nd_item<D>.
//
// The launch builds a warp_layout on the host: the block extents with a
// multiply-high divisor for each (Granlund-Montgomery, 32-bit), so the device
// rebuilds the thread ids with mul.hi/add/shift instead of integer division
// (a div.u32/rem.u32 pair is ~40 SASS instructions per dimension).
struct fast_div32 {
  uint32_t d = 1, mul = 1, shift = 0;  // n / d == (mulhi(n, mul) + n) >> shift for n < 2^32
  fast_div32() = default;
  explicit fast_div32(uint32_t divisor) : d(divisor ? divisor : 1) {
    uint32_t l = 0;
    while ((uint64_t(1) << l) < d) ++l;
    mul = static_cast<uint32_t>(((uint64_t(1) << 32) * ((uint64_t(1) << l) - d)) / d + 1);
    shift = l;
  }
  uint32_t div(uint32_t n) const {
    const uint32_t hi = static_cast<uint32_t>((uint64_t(n) * mul) >> 32);
    return static_cast<uint32_t>((uint64_t(hi) + n) >> shift);
  }
  /// n < 2^31 (a thread id): hi <= n, so hi + n fits 32 bits: mul.hi, add,
  /// shift, without the 64-bit carry chain of div()
  uint32_t div31(uint32_t n) const {
    const uint32_t hi = static_cast<uint32_t>((uint64_t(n) * mul) >> 32);
    return (hi + n) >> shift;
  }
};
namespace detail {
/// On the CUDA backend a SYCL N-D work-group is a CUDA block (SYCL dimension
/// D-1 is x), and its sub-groups are the hardware warps, formed from the
/// linear thread id with x fastest exactly as in CUDA.  There the block is
/// launched as is: the thread ids are the hardware %tid registers, which the
/// compiler treats as opaque values, like nvcc.  (Rebuilding them from a
/// flattened id instead let LLVM fold the divide chain into every address
/// computation: FlashInfer's prefill kernels went from ~180 to 255 registers
/// with spills.)  Other backends do not promise that sub-group layout, so
/// they keep the flattened launch.
inline bool native_warp_blocks() {
#ifdef __SYCL_DEVICE_ONLY__
  return false;
#else
  static const bool v = default_queue().get_device().get_backend() == sycl::backend::ext_oneapi_cuda;
  return v;
#endif
}
}  // namespace detail
template <int D>
struct warp_layout {
  sycl::range<D> lr, gr;
  fast_div32 ld[D];
  bool native = false;  // launched unflattened (CUDA backend): see native_warp_blocks
  warp_layout(const sycl::range<D> &local, const sycl::range<D> &groups)
      : lr(local), gr(groups), native(detail::native_warp_blocks()) {
    for (int d = 0; d < D; ++d) ld[d] = fast_div32((uint32_t)local[d]);
  }
};
template <int D>
struct warp_item {
  sycl::nd_item<D> it;
  sycl::range<D> lr, gr;
  sycl::id<D> lid, grp;
  /// i: an item of warp_nd_range(groups, local): the CUDA grid shape with the
  /// block flattened into the last dimension, so block ids are hardware ids
  /// and only the thread id is decomposed, with the layout's multiply-high
  /// divisors (the outermost id is the remaining quotient: no division for it)
  warp_item(const sycl::nd_item<D> &i, const warp_layout<D> &w) : it(i), lr(w.lr), gr(w.gr) {
    for (int d = 0; d < D; ++d) grp[d] = i.get_group(d);
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
    // NVPTX code runs on the CUDA backend only, whose launches are unflattened
    (void)w.native;
    for (int d = 0; d < D; ++d) lid[d] = (uint32_t)i.get_local_id(d);
    return;
#else
    if (w.native) {
      for (int d = 0; d < D; ++d) lid[d] = (uint32_t)i.get_local_id(d);
      return;
    }
#endif
    uint32_t a = (uint32_t)i.get_local_id(D - 1);  // < 1024
    for (int d = D - 1; d > 0; --d) {
      const uint32_t q = w.ld[d].div31(a);
      lid[d] = a - q * w.ld[d].d;
      a = q;
    }
    lid[0] = a;
  }
  warp_item(const sycl::nd_item<D> &i, const sycl::range<D> &local, const sycl::range<D> &groups)
      : it(i), lr(local), gr(groups) {
    // 32-bit decomposition: 64-bit division is emulated on GPUs
    unsigned a = (unsigned)i.get_local_id(D - 1);
    if (lr.size() == lr[D - 1]) {  // 1-D block (the common case): no division
      for (int d = 0; d < D - 1; ++d) lid[d] = 0;
      lid[D - 1] = a;
    } else {
      for (int d = D - 1; d >= 0; --d) {
        lid[d] = a % (unsigned)lr[d];
        a /= (unsigned)lr[d];
      }
    }
    for (int d = 0; d < D; ++d) grp[d] = i.get_group(d);
  }
  std::size_t get_local_id(int d) const { return lid[d]; }
  sycl::id<D> get_local_id() const { return lid; }
  std::size_t get_group(int d) const { return grp[d]; }
  sycl::group<D> get_group() const { return it.get_group(); }
  sycl::id<D> get_group_id() const { return grp; }
  std::size_t get_local_range(int d) const { return lr[d]; }
  sycl::range<D> get_local_range() const { return lr; }
  std::size_t get_group_range(int d) const { return gr[d]; }
  std::size_t get_global_id(int d) const { return grp[d] * lr[d] + lid[d]; }
  std::size_t get_global_range(int d) const { return gr[d] * lr[d]; }
  sycl::range<D> get_global_range() const { return gr * lr; }
  sycl::range<D> get_group_range() const { return gr; }
  // linear ids in the CUDA shape (row-major, last dimension = x fastest)
  std::size_t get_global_linear_id() const {
    std::size_t r = 0;
    for (int d = 0; d < D; ++d) r = r * get_global_range(d) + get_global_id(d);
    return r;
  }
  std::size_t get_group_linear_id() const {
    std::size_t r = 0;
    for (int d = 0; d < D; ++d) r = r * gr[d] + grp[d];
    return r;
  }
  std::size_t get_local_linear_id() const { return it.get_local_linear_id(); }
  sycl::sub_group get_sub_group() const { return it.get_sub_group(); }
};

/// nd_range for warp_item kernels: CUDA's grid of `groups` blocks, each block
/// of `local` threads flattened into the last (fastest) dimension
template <int D>
inline sycl::nd_range<D> warp_nd_range(const sycl::range<D> &groups, const sycl::range<D> &local) {
  if (detail::native_warp_blocks()) return sycl::nd_range<D>(groups * local, local);
  sycl::range<D> g = groups, l = groups;
  for (int d = 0; d < D; ++d) l[d] = 1;
  l[D - 1] = local.size();
  g[D - 1] *= local.size();
  return sycl::nd_range<D>(g, l);
}

// --- cooperative groups (thread_block / thread_block_tile) ------------------
namespace cg {
/// cooperative_groups::grid_group has no SYCL 2020 equivalent.  Code using it
/// compiles, but a grid-wide sync() traps: cu2sycl reports
/// cudaDevAttrCooperativeLaunch = 0 and cudaLaunchCooperativeKernel fails with
/// cudaErrorNotSupported, so well-behaved callers never reach it.
struct grid_group {
  unsigned long long rank_ = 0, size_ = 0, block_ = 0, blocks_ = 0;
  grid_group() = default;
  template <class Item>
  explicit grid_group(const Item &it)
      : rank_(it.get_global_linear_id()), size_(it.get_global_range().size()),
        block_(it.get_group_linear_id()), blocks_(it.get_group_range().size()) {}
  unsigned long long thread_rank() const { return rank_; }
  unsigned long long size() const { return size_; }
  unsigned long long num_threads() const { return size_; }
  unsigned long long block_rank() const { return block_; }
  unsigned long long num_blocks() const { return blocks_; }
  void sync() const {
#ifdef __SYCL_DEVICE_ONLY__
    __builtin_trap();
#else
    std::abort();
#endif
  }
  bool is_valid() const { return false; }
};
inline grid_group this_grid() { return {}; }
template <class Item>
inline grid_group this_grid(const Item &it) { return grid_group(it); }

template <int D, class Item = sycl::nd_item<D>>
struct thread_block {
  Item it;
  void sync() const { sycl::group_barrier(it.get_group()); }
  unsigned thread_rank() const { return (unsigned)it.get_local_linear_id(); }
  unsigned size() const { return (unsigned)it.get_local_range().size(); }
  unsigned num_threads() const { return size(); }
  auto group() const { return it.get_group(); }
  // the item's own group id (the warp-sized item's remapped one); sycl::nd_item
  // keeps get_group_id() protected: through its group
  template <class I>
  static auto group_id_of(const I &i, int) -> decltype(i.get_group_id()) { return i.get_group_id(); }
  template <class I>
  static auto group_id_of(const I &i, long) { return i.get_group().get_group_id(); }
  dim3 group_index() const { return idx3(group_id_of(it, 0)); }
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
/// cg::thread_group: any group above, its type erased (rank, size and sync)
struct thread_group {
  unsigned rank_ = 0, size_ = 0;
  int kind_ = 0;   // 1..3: a work-group of that SYCL dimensionality; 0: the sub-group
  thread_group() = default;
  template <int D, class I>
  thread_group(const thread_block<D, I> &b)
      : rank_(b.thread_rank()), size_(b.size()), kind_(D) {}
  template <unsigned N>
  thread_group(const thread_block_tile<N> &t) : rank_(t.thread_rank()), size_(N), kind_(0) {}
  unsigned thread_rank() const { return rank_; }
  unsigned size() const { return size_; }
  unsigned num_threads() const { return size_; }
  void sync() const {
    namespace wi = sycl::ext::oneapi::this_work_item;
    switch (kind_) {
      case 1: sycl::group_barrier(wi::get_work_group<1>()); break;
      case 2: sycl::group_barrier(wi::get_work_group<2>()); break;
      case 3: sycl::group_barrier(wi::get_work_group<3>()); break;
      default: sycl::group_barrier(wi::get_sub_group()); break;
    }
  }
};

/// cg::memcpy_async(group, dst, src, bytes): the group's threads copy
/// together, synchronously (the copy is complete when every thread has
/// returned; cg::wait / wait_prior is the barrier that makes it visible).
template <class Group, class Size>
inline auto memcpy_async(const Group &g, void *dst, const void *src, Size bytes)
    -> decltype(g.thread_rank(), g.size(), (std::size_t)bytes, void()) {
  const std::size_t n = (std::size_t)bytes, r = g.thread_rank(), s = g.size();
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
/// cg::memcpy_async(group, dst, dst_count, src, src_count): min(counts) elements
template <class Group, class T>
inline auto memcpy_async(const Group &g, T *dst, std::size_t dst_count, const T *src, std::size_t src_count)
    -> decltype(g.thread_rank(), void()) {
  const std::size_t n = dst_count < src_count ? dst_count : src_count;
  for (std::size_t i = g.thread_rank(); i < n; i += g.size()) dst[i] = src[i];
}
template <class Group> inline void wait(const Group &g) { g.sync(); }
template <unsigned Prior, class Group> inline void wait_prior(const Group &g) { g.sync(); }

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

/// cg::reduce over a tile (butterfly; every lane receives the result).  The
/// SYCL group reduction takes scalar arithmetic types only; bf16, half/bf16
/// pairs and user types go through the shuffle butterfly with the operator.
/// So do floating-point values: DPC++ lowers a floating-point sub-group
/// reduction on NVPTX as a scan plus a broadcast (6 dependent shuffles), CUDA
/// as the 5-step butterfly; integers keep the group reduction (redux.sync).
template <unsigned N, class T, class Op>
inline T reduce(const thread_block_tile<N> &t, T v, Op op) {
  if constexpr (N == 32 && std::is_integral_v<T>) {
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
  /* the lane minimum saturates to the maximum (spelled out: the NVPTX build */   \
  /* folded the clamped 0 - x into a wrapping negate) */                          \
  inline unsigned int vnegss##n(unsigned int a) {                                   \
    return detail::simd2<B, true>(a, 0u, [](int x, int) {                           \
      return x == -(1 << (B - 1)) ? (1 << (B - 1)) - 1 : -x;                        \
    });                                                                             \
  }                                                                                 \
  inline unsigned int vsads##n(unsigned int a, unsigned int b) { return detail::simd_sad<B, true>(a, b); } \
  inline unsigned int vsadu##n(unsigned int a, unsigned int b) { return detail::simd_sad<B, false>(a, b); }
CU2SYCL_SIMD_ALL(2, 16, 0xffff)
CU2SYCL_SIMD_ALL(4, 8, 0xff)
#undef CU2SYCL_SIMD_ALL
#undef CU2SYCL_SIMD

// CUDA 12 DPX intrinsics (__vimax3_s32, __viaddmax_s16x2, __vibmin_u32, ...):
// 32-bit lanes, or two 16-bit lanes packed in an unsigned int; _relu clamps
// the result at 0; the 16-bit lane add wraps like the hardware's.
namespace detail {
template <bool S> inline int dpx_lane(unsigned int a, int i) {
  const unsigned int v = (a >> (16 * i)) & 0xffffu;
  return S ? (int)(short)v : (int)v;
}
template <bool S, class F> inline unsigned int dpx2(unsigned int a, unsigned int b, unsigned int c, F f) {
  unsigned int r = 0;
  for (int i = 0; i < 2; ++i) r |= ((unsigned int)f(dpx_lane<S>(a, i), dpx_lane<S>(b, i), dpx_lane<S>(c, i)) & 0xffffu) << (16 * i);
  return r;
}
inline int dpx_wrap16(int v, bool s) { return s ? (int)(short)(v & 0xffff) : (v & 0xffff); }
}  // namespace detail
inline int vimax3_s32(int a, int b, int c) { return sycl::max(sycl::max(a, b), c); }
inline unsigned int vimax3_u32(unsigned int a, unsigned int b, unsigned int c) { return sycl::max(sycl::max(a, b), c); }
inline int vimin3_s32(int a, int b, int c) { return sycl::min(sycl::min(a, b), c); }
inline unsigned int vimin3_u32(unsigned int a, unsigned int b, unsigned int c) { return sycl::min(sycl::min(a, b), c); }
inline int vimax3_s32_relu(int a, int b, int c) { return sycl::max(vimax3_s32(a, b, c), 0); }
inline int vimin3_s32_relu(int a, int b, int c) { return sycl::max(vimin3_s32(a, b, c), 0); }
inline int vimax_s32_relu(int a, int b) { return sycl::max(sycl::max(a, b), 0); }
inline int vimin_s32_relu(int a, int b) { return sycl::max(sycl::min(a, b), 0); }
inline int viaddmax_s32(int a, int b, int c) { return sycl::max((int)((unsigned)a + (unsigned)b), c); }
inline unsigned int viaddmax_u32(unsigned int a, unsigned int b, unsigned int c) { return sycl::max(a + b, c); }
inline int viaddmin_s32(int a, int b, int c) { return sycl::min((int)((unsigned)a + (unsigned)b), c); }
inline unsigned int viaddmin_u32(unsigned int a, unsigned int b, unsigned int c) { return sycl::min(a + b, c); }
inline int viaddmax_s32_relu(int a, int b, int c) { return sycl::max(viaddmax_s32(a, b, c), 0); }
inline int viaddmin_s32_relu(int a, int b, int c) { return sycl::max(viaddmin_s32(a, b, c), 0); }
inline int vibmax_s32(int a, int b, bool *pred) { *pred = a >= b; return a >= b ? a : b; }
inline unsigned int vibmax_u32(unsigned int a, unsigned int b, bool *pred) { *pred = a >= b; return a >= b ? a : b; }
inline int vibmin_s32(int a, int b, bool *pred) { *pred = a <= b; return a <= b ? a : b; }
inline unsigned int vibmin_u32(unsigned int a, unsigned int b, bool *pred) { *pred = a <= b; return a <= b ? a : b; }
#define CU2SYCL_DPX16(name, S, expr)                                                         \
  inline unsigned int name(unsigned int a, unsigned int b, unsigned int c) {                 \
    return detail::dpx2<S>(a, b, c, [](int x, int y, int z) { (void)z; return (expr); });    \
  }
CU2SYCL_DPX16(vimax3_s16x2, true, sycl::max(sycl::max(x, y), z))
CU2SYCL_DPX16(vimax3_u16x2, false, sycl::max(sycl::max(x, y), z))
CU2SYCL_DPX16(vimin3_s16x2, true, sycl::min(sycl::min(x, y), z))
CU2SYCL_DPX16(vimin3_u16x2, false, sycl::min(sycl::min(x, y), z))
CU2SYCL_DPX16(vimax3_s16x2_relu, true, sycl::max(sycl::max(sycl::max(x, y), z), 0))
CU2SYCL_DPX16(vimin3_s16x2_relu, true, sycl::max(sycl::min(sycl::min(x, y), z), 0))
CU2SYCL_DPX16(viaddmax_s16x2, true, sycl::max(detail::dpx_wrap16(x + y, true), z))
CU2SYCL_DPX16(viaddmax_u16x2, false, sycl::max(detail::dpx_wrap16(x + y, false), z))
CU2SYCL_DPX16(viaddmin_s16x2, true, sycl::min(detail::dpx_wrap16(x + y, true), z))
CU2SYCL_DPX16(viaddmin_u16x2, false, sycl::min(detail::dpx_wrap16(x + y, false), z))
CU2SYCL_DPX16(viaddmax_s16x2_relu, true, sycl::max(sycl::max(detail::dpx_wrap16(x + y, true), z), 0))
CU2SYCL_DPX16(viaddmin_s16x2_relu, true, sycl::max(sycl::min(detail::dpx_wrap16(x + y, true), z), 0))
#undef CU2SYCL_DPX16
inline unsigned int vimax_s16x2_relu(unsigned int a, unsigned int b) { return vimax3_s16x2_relu(a, b, b); }
inline unsigned int vimin_s16x2_relu(unsigned int a, unsigned int b) { return vimin3_s16x2_relu(a, b, b); }
template <bool S, bool MAX>
inline unsigned int vib16(unsigned int a, unsigned int b, bool *pred_hi, bool *pred_lo) {
  unsigned int r = 0;
  for (int i = 0; i < 2; ++i) {
    const int x = detail::dpx_lane<S>(a, i), y = detail::dpx_lane<S>(b, i);
    const bool p = MAX ? x >= y : x <= y;
    *(i ? pred_hi : pred_lo) = p;
    r |= ((unsigned int)(p ? x : y) & 0xffffu) << (16 * i);
  }
  return r;
}
inline unsigned int vibmax_s16x2(unsigned int a, unsigned int b, bool *ph, bool *pl) { return vib16<true, true>(a, b, ph, pl); }
inline unsigned int vibmax_u16x2(unsigned int a, unsigned int b, bool *ph, bool *pl) { return vib16<false, true>(a, b, ph, pl); }
inline unsigned int vibmin_s16x2(unsigned int a, unsigned int b, bool *ph, bool *pl) { return vib16<true, false>(a, b, ph, pl); }
inline unsigned int vibmin_u16x2(unsigned int a, unsigned int b, bool *ph, bool *pl) { return vib16<false, false>(a, b, ph, pl); }

// __cvta_generic_to_shared: see ptx.hpp (cu2sycl::cvta_generic_to_shared).

// __dp4a / __dp2a_lo / __dp2a_hi: byte (and halfword) dot products with accumulate.
// On NVPTX (sm_61+) they are the dp4a/dp2a instructions; elsewhere a byte loop.
inline int dp4a(int a, int b, int c) {
#if CU2SYCL_PTX_DP4A
  return ptx::dp4a(a, b, c);
#endif
  for (int i = 0; i < 4; ++i) c += detail::simd_lane<8, true>((unsigned int)a, i) * detail::simd_lane<8, true>((unsigned int)b, i);
  return c;
}
inline unsigned int dp4a(unsigned int a, unsigned int b, unsigned int c) {
#if CU2SYCL_PTX_DP4A
  return ptx::dp4a(a, b, c);
#endif
  for (int i = 0; i < 4; ++i)
    c += (unsigned int)(detail::simd_lane<8, false>(a, i) * detail::simd_lane<8, false>(b, i));
  return c;
}
inline int dp2a_lo(int a, int b, int c) {
#if CU2SYCL_PTX_DP4A
  return ptx::dp2a_lo(a, b, c);
#endif   // a: two 16-bit lanes, b: low two bytes
  for (int i = 0; i < 2; ++i) c += detail::simd_lane<16, true>((unsigned int)a, i) * detail::simd_lane<8, true>((unsigned int)b, i);
  return c;
}
inline int dp2a_hi(int a, int b, int c) {
#if CU2SYCL_PTX_DP4A
  return ptx::dp2a_hi(a, b, c);
#endif   // a: two 16-bit lanes, b: high two bytes
  for (int i = 0; i < 2; ++i) c += detail::simd_lane<16, true>((unsigned int)a, i) * detail::simd_lane<8, true>((unsigned int)b, i + 2);
  return c;
}
inline unsigned int dp2a_lo(unsigned int a, unsigned int b, unsigned int c) {
#if CU2SYCL_PTX_DP4A
  return ptx::dp2a_lo(a, b, c);
#endif
  for (int i = 0; i < 2; ++i) c += (unsigned int)(detail::simd_lane<16, false>(a, i) * detail::simd_lane<8, false>(b, i));
  return c;
}
inline unsigned int dp2a_hi(unsigned int a, unsigned int b, unsigned int c) {
#if CU2SYCL_PTX_DP4A
  return ptx::dp2a_hi(a, b, c);
#endif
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

// ---------------------------------------------------------------------------
// Kernel pointers.  The translator gives every kernel whose address is used a
// host launch stub with the kernel's original signature; the address of the
// kernel is the stub's address.  A launch through a pointer stores the launch
// configuration in a thread-local slot and calls the stub, which takes it
// back and submits the SYCL kernel exactly as a direct launch would.  Each
// stub registers an unpacker for cudaLaunchKernel's void** argument arrays.
// ---------------------------------------------------------------------------
struct pending_launch_t {
  dim3 grid, block;
  std::size_t smem = 0;
  sycl::queue *stream = nullptr;
};
inline pending_launch_t &pending_launch() {
  static thread_local pending_launch_t p;
  return p;
}
inline pending_launch_t take_pending_launch() { return pending_launch(); }

using packed_launcher_t = void (*)(void **);
inline std::unordered_map<const void *, packed_launcher_t> &kernel_registry() {
  static std::unordered_map<const void *, packed_launcher_t> m;
  return m;
}
/// kernel stub -> a function copying a void** argument array into a callable
/// that launches the stub with those values (graph kernel nodes)
using kernel_binder_t = std::function<void()> (*)(void **);
inline std::unordered_map<const void *, kernel_binder_t> &kernel_binders() {
  static std::unordered_map<const void *, kernel_binder_t> m;
  return m;
}
namespace detail {
template <class... P, std::size_t... I>
inline void call_packed(void (*fn)(P...), void **a, std::index_sequence<I...>) {
  fn(*static_cast<std::remove_reference_t<P> *>(a[I])...);
}
}  // namespace detail
template <auto F> struct kernel_ptr {
  template <class... P> static void unpack(void (*fn)(P...), void **a) {
    detail::call_packed(fn, a, std::index_sequence_for<P...>{});
  }
  static void packed(void **a) { unpack(F, a); }
  template <class... P, std::size_t... I>
  static std::function<void()> bind_impl(void (*fn)(P...), void **a, std::index_sequence<I...>) {
    std::tuple<std::decay_t<P>...> v(*static_cast<std::remove_reference_t<P> *>(a[I])...);
    return [fn, v]() { std::apply(fn, v); };
  }
  template <class... P> static std::function<void()> bind_args(void (*fn)(P...), void **a) {
    return bind_impl(fn, a, std::index_sequence_for<P...>{});
  }
  static std::function<void()> bind(void **a) { return bind_args(F, a); }
  static inline const bool registered =
      (kernel_registry()[reinterpret_cast<const void *>(F)] = &packed,
       kernel_binders()[reinterpret_cast<const void *>(F)] = &bind, true);
};

/// cudaKernelNodeParams
struct kernel_node_params {
  void *func = nullptr;
  dim3 gridDim, blockDim;
  unsigned int sharedMemBytes = 0;
  void **kernelParams = nullptr;
  void **extra = nullptr;
};
/// cudaGraphCreate
inline int graph_create(graph_t *g, unsigned int /*flags*/ = 0) {
  if (!g) return 1;
  *g = new graph_impl(default_queue());
  (*g)->explicit_nodes = true;
  return 0;
}
/// cudaGraphAddKernelNode: the kernel's arguments are copied now, as in CUDA
inline int graph_add_kernel_node(graph_node_t *node, graph_t g, const graph_node_t *deps, std::size_t ndeps,
                                 const kernel_node_params *p) {
  if (!node || !g || !p) return 1;
  auto it = kernel_binders().find(p->func);
  if (it == kernel_binders().end()) return 98;   // cudaErrorInvalidDeviceFunction
  auto call = it->second(p->kernelParams);
  const dim3 grid = p->gridDim, block = p->blockDim;
  const std::size_t smem = p->sharedMemBytes;
  auto n = std::make_shared<graph_node_impl>();
  n->run = [call, grid, block, smem](sycl::queue *s) {
    pending_launch() = pending_launch_t{grid, block, smem, s};
    call();
  };
  for (std::size_t i = 0; i < ndeps; ++i) n->deps.push_back(deps[i]);
  *node = n.get();
  g->explicit_nodes = true;
  g->nodes.push_back(std::move(n));
  return 0;
}
/// cudaGraphAddDependencies: to[i] runs after from[i]
inline int graph_add_dependencies(graph_t g, const graph_node_t *from, const graph_node_t *to, std::size_t n) {
  if (!g) return 1;
  for (std::size_t i = 0; i < n; ++i) to[i]->deps.push_back(from[i]);
  return 0;
}

/// 'ptr<<<grid, block, smem, stream>>>(args...)' with 'ptr' a kernel pointer
template <class F, class... A>
inline void launch_ptr(F fn, const dim3 &grid, const dim3 &block, std::size_t smem, sycl::queue *stream,
                       A &&...args) {
  if constexpr (std::is_pointer_v<F>)
    if (!fn) return;
  pending_launch() = pending_launch_t{grid, block, smem, stream};
  fn(std::forward<A>(args)...);
}

/// cudaLaunchKernel(func, grid, block, args, smem, stream)
inline int launch_kernel(const void *fn, const dim3 &grid, const dim3 &block, void **args,
                         std::size_t smem = 0, sycl::queue *stream = nullptr) {
  auto &reg = kernel_registry();
  auto it = reg.find(fn);
  if (it == reg.end()) return 98;   // cudaErrorInvalidDeviceFunction
  pending_launch() = pending_launch_t{grid, block, smem, stream};
  it->second(args);
  return 0;
}
template <class... P>
inline int launch_kernel(void (*fn)(P...), const dim3 &grid, const dim3 &block, void **args,
                         std::size_t smem = 0, sycl::queue *stream = nullptr) {
  return launch_kernel(reinterpret_cast<const void *>(fn), grid, block, args, smem, stream);
}

/// cudaOccupancyMaxActiveBlocksPerMultiprocessor(n, func, block_size, smem)
/// with 'func' a kernel's host launch stub: the stub runs with a query set
/// (detail::occupancy_query) and the arguments of a zeroed buffer, and its
/// launch answers for the compiled kernel instead of submitting.  Results are
/// cached per (kernel, block size, shared memory); a kernel that cannot be
/// queried gets the estimate above.
inline int occupancy_max_active_blocks(int *n, const void *fn, int block_size, std::size_t dyn_smem) {
  struct key_t {
    const void *fn;
    int bs;
    std::size_t smem;
    bool operator==(const key_t &o) const { return fn == o.fn && bs == o.bs && smem == o.smem; }
  };
  struct hash_t {
    std::size_t operator()(const key_t &k) const {
      return std::hash<const void *>()(k.fn) ^ (std::size_t(k.bs) * 0x9e3779b97f4a7c15ull) ^ (k.smem << 20);
    }
  };
  static std::mutex mu;
  static std::unordered_map<key_t, int, hash_t> cache;
  const key_t key{fn, block_size, dyn_smem};
  {
    std::lock_guard<std::mutex> g(mu);
    auto it = cache.find(key);
    if (it != cache.end()) {
      if (n) *n = it->second;
      return 0;
    }
  }
  int r = -1;
  auto &reg = kernel_registry();
  auto it = reg.find(fn);
  if (it != reg.end() && block_size > 0) {
    alignas(256) static const unsigned char zeros[4096] = {};
    void *args[128];
    for (void *&a : args) a = const_cast<unsigned char *>(zeros);
    detail::occupancy_query_t &oq = detail::occupancy_query();
    const detail::occupancy_query_t saved = oq;
    const pending_launch_t saved_pl = pending_launch();
    const int saved_err = detail::last_error();
    oq = detail::occupancy_query_t{&r, dyn_smem, &default_queue()};
    pending_launch() = pending_launch_t{dim3(1), dim3(block_size), dyn_smem, nullptr};
    CU2SYCL_TRY {
      it->second(args);
    } CU2SYCL_CATCH_ALL {
      r = -1;
    }
    oq = saved;
    pending_launch() = saved_pl;
    detail::last_error() = saved_err;
  }
  if (r < 0 && std::getenv("CU2SYCL_DEBUG_OCCUPANCY"))
    std::fprintf(stderr, "cu2sycl: occupancy of %p (%s): estimated\n", fn, it == reg.end() ? "no stub" : "query failed");
  if (r < 0) occupancy_max_active_blocks(&r, block_size, dyn_smem);
  {
    std::lock_guard<std::mutex> g(mu);
    cache[key] = r;
  }
  if (n) *n = r;
  return 0;
}
/// cudaFuncGetAttributes(a, func) with 'func' a kernel's host launch stub:
/// device-derived defaults (func_get_attributes(a)), then the stub runs with
/// detail::occupancy_query's attrs slot set and its launch reports the
/// compiled kernel's work-group limit, private memory and registers.  Static
/// shared memory is not visible through SYCL and stays 0.
inline int func_get_attributes(func_attributes *a, const void *fn) {
  const int rc = func_get_attributes(a);
  if (rc) return rc;
  auto &reg = kernel_registry();
  auto it = reg.find(fn);
  if (it == reg.end()) return 0;
  static std::mutex mu;
  static std::unordered_map<const void *, func_attributes> cache;
  {
    std::lock_guard<std::mutex> g(mu);
    auto c = cache.find(fn);
    if (c != cache.end()) {
      const int dyn = a->maxDynamicSharedSizeBytes;
      *a = c->second;
      a->maxDynamicSharedSizeBytes = dyn;
      return 0;
    }
  }
  alignas(256) static const unsigned char zeros[4096] = {};
  void *args[128];
  for (void *&x : args) x = const_cast<unsigned char *>(zeros);
  detail::occupancy_query_t &oq = detail::occupancy_query();
  const detail::occupancy_query_t saved = oq;
  const pending_launch_t saved_pl = pending_launch();
  const int saved_err = detail::last_error();
  oq = detail::occupancy_query_t{nullptr, 0, &default_queue(), a};
  // a block size every kernel accepts, so the launch reaches the query
  pending_launch() = pending_launch_t{dim3(1), dim3(1), 0, nullptr};
  CU2SYCL_TRY {
    it->second(args);
  } CU2SYCL_CATCH_ALL {
  }
  oq = saved;
  pending_launch() = saved_pl;
  detail::last_error() = saved_err;
  std::lock_guard<std::mutex> g(mu);
  cache[fn] = *a;
  return 0;
}
/// ... with the kernel's __launch_bounds__ maxThreads (passed by the
/// translator: the bound reaches only the device compile, and not every
/// backend reports it through the kernel query)
template <class F>
inline int func_get_attributes(func_attributes *a, F fn, int max_threads = 0) {
  int rc;
  if constexpr (std::is_pointer_v<F> && std::is_function_v<std::remove_pointer_t<F>>)
    rc = func_get_attributes(a, reinterpret_cast<const void *>(fn));
  else if constexpr (std::is_convertible_v<F, const void *>)
    rc = func_get_attributes(a, static_cast<const void *>(fn));
  else
    rc = func_get_attributes(a);
  if (rc == 0 && a && max_threads > 0 && (a->maxThreadsPerBlock <= 0 || a->maxThreadsPerBlock > max_threads))
    a->maxThreadsPerBlock = max_threads;
  return rc;
}
template <class F>
inline int occupancy_max_active_blocks(int *n, F fn, int block_size, std::size_t dyn_smem) {
  if constexpr (std::is_pointer_v<F> && std::is_function_v<std::remove_pointer_t<F>>)
    return occupancy_max_active_blocks(n, reinterpret_cast<const void *>(fn), block_size, dyn_smem);
  else if constexpr (std::is_convertible_v<F, const void *>)
    return occupancy_max_active_blocks(n, static_cast<const void *>(fn), block_size, dyn_smem);
  else
    return occupancy_max_active_blocks(n, block_size, dyn_smem);
}

/// cudaOccupancyMaxPotentialBlockSize(minGrid, block, func, dynSmem, limit)
/// as CUDA computes it: over block sizes that are multiples of the warp size
/// up to the kernel's own limit (and blockSizeLimit), the one with the most
/// resident threads per multiprocessor (ties: the larger block); minGrid fills
/// every multiprocessor at that occupancy.
inline int occupancy_max_potential_block_size(int *min_grid, int *block, const void *fn, std::size_t dyn_smem,
                                              int limit, int max_threads = 0) {
  if (max_threads > 0 && (limit <= 0 || max_threads < limit)) limit = max_threads;
  if (!kernel_registry().count(fn)) return occupancy_max_potential_block_size(min_grid, block, limit);
  func_attributes fa;
  func_get_attributes(&fa, fn);
  const device_prop p = device_properties();
  int top = fa.maxThreadsPerBlock > 0 ? fa.maxThreadsPerBlock : p.maxThreadsPerBlock;
  if (limit > 0 && limit < top) top = limit;
  const int w = p.warpSize > 0 ? p.warpSize : 32;
  int best_b = top < w ? top : top / w * w, best_blocks = 0;
  long long best_threads = -1;
  for (int b = top / w * w; b >= w; b -= w) {
    int nb = 0;
    occupancy_max_active_blocks(&nb, fn, b, dyn_smem);
    if ((long long)nb * b > best_threads) {
      best_threads = (long long)nb * b;
      best_b = b;
      best_blocks = nb;
    }
  }
  if (best_b <= 0) best_b = top > 0 ? top : 1;
  if (block) *block = best_b;
  if (min_grid) *min_grid = (best_blocks > 0 ? best_blocks : 1) * p.multiProcessorCount;
  return 0;
}
template <class F>
inline int occupancy_max_potential_block_size(int *min_grid, int *block, F fn, std::size_t dyn_smem, int limit,
                                              int max_threads = 0) {
  if constexpr (std::is_pointer_v<F> && std::is_function_v<std::remove_pointer_t<F>>)
    return occupancy_max_potential_block_size(min_grid, block, reinterpret_cast<const void *>(fn), dyn_smem, limit,
                                              max_threads);
  else if constexpr (std::is_convertible_v<F, const void *>)
    return occupancy_max_potential_block_size(min_grid, block, static_cast<const void *>(fn), dyn_smem, limit,
                                              max_threads);
  else
    return occupancy_max_potential_block_size(min_grid, block, max_threads > 0 && (limit <= 0 || max_threads < limit)
                                                                   ? max_threads : limit);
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
#undef CU2SYCL_MINMAX
// floating point: fminf/fmaxf, as CUDA's (NaN-ignoring, one FMNMX instruction)
inline float min(float a, float b) { return sycl::fmin(a, b); }
inline float max(float a, float b) { return sycl::fmax(a, b); }
inline double min(double a, double b) { return sycl::fmin(a, b); }
inline double max(double a, double b) { return sycl::fmax(a, b); }
// CUDA's mixed-type overloads (math_functions.hpp): float/double give double,
// signed/unsigned give unsigned
#define CU2SYCL_MINMAX2(R, A, B)                                            \
  inline R min(A a, B b) { return (R)b < (R)a ? (R)b : (R)a; }             \
  inline R max(A a, B b) { return (R)a < (R)b ? (R)b : (R)a; }
CU2SYCL_MINMAX2(double, double, float)
CU2SYCL_MINMAX2(double, float, double)
CU2SYCL_MINMAX2(unsigned int, int, unsigned int)
CU2SYCL_MINMAX2(unsigned int, unsigned int, int)
CU2SYCL_MINMAX2(unsigned long long, long long, unsigned long long)
CU2SYCL_MINMAX2(unsigned long long, unsigned long long, long long)
#undef CU2SYCL_MINMAX2
#endif

// CUDA spells these in the global namespace (the vector types are declared
// there).
using cu2sycl::dim3;

// ---------------------------------------------------------------------------
// Extended launches (cudaLaunchKernelEx).  The translator turns
// 'cudaLaunchKernelEx(&cfg, kernel, args...)' into an ordinary launch with
// cfg's grid, block, dynamic shared memory and stream; the attributes are
// ignored.  The one ggml uses, programmatic stream serialization (PDL), only
// lets the next kernel start early: SYCL in-order queues run kernels one after
// the other, which is a valid schedule, so dropping it is safe (and the
// device-side cudaGridDependencySynchronize() becomes a no-op).
// ---------------------------------------------------------------------------
enum cudaLaunchAttributeID {
  cudaLaunchAttributeIgnore = 0,
  cudaLaunchAttributeAccessPolicyWindow = 1,
  cudaLaunchAttributeCooperative = 2,
  cudaLaunchAttributeSynchronizationPolicy = 3,
  cudaLaunchAttributeClusterDimension = 4,
  cudaLaunchAttributeClusterSchedulingPolicyPreference = 5,
  cudaLaunchAttributeProgrammaticStreamSerialization = 6,
  cudaLaunchAttributeProgrammaticEvent = 7,
  cudaLaunchAttributePriority = 8,
  cudaLaunchAttributeMemSyncDomainMap = 9,
  cudaLaunchAttributeMemSyncDomain = 10,
  cudaLaunchAttributeLaunchCompletionEvent = 12,
};
typedef cudaLaunchAttributeID cudaLaunchAttributeID_t;
union cudaLaunchAttributeValue {
  char pad[64];
  int cooperative;
  unsigned int programmaticStreamSerializationAllowed;
  struct { unsigned int x, y, z; } clusterDim;
  int priority;
};
struct cudaLaunchAttribute {
  cudaLaunchAttributeID id;
  char pad[8 - sizeof(cudaLaunchAttributeID)];
  cudaLaunchAttributeValue val;
};
typedef cudaLaunchAttribute cudaLaunchAttribute_t;
struct cudaLaunchConfig_t {
  dim3 gridDim;
  dim3 blockDim;
  size_t dynamicSmemBytes;
  cu2sycl::stream_t stream;
  cudaLaunchAttribute *attrs;
  unsigned int numAttrs;
};


// ---------------------------------------------------------------------------
// C-ABI CUDA runtime entry points for code that is not translated but linked
// with the translation: C helper files compiled as C against the CUDA headers
// (Parboil's parboil_cuda.c timers, a C main that calls cudaSetDevice).  They
// are weak, so every translated translation unit may carry them and one copy
// is linked; handles are pointers and errors ints, as in CUDA's C ABI.  The
// translated code itself never calls these names.
// ---------------------------------------------------------------------------
#ifndef CU2SYCL_NO_C_ABI
#if defined(_WIN32)
// COFF has no weak definitions that several objects may carry: clang emits a
// '.weak.<name>.default' alias per object and the linker reports them as
// duplicates (LNK2005).  An inline function kept with 'used' is a COMDAT that
// the linker folds to one copy, and untranslated code can still call it.
#define CU2SYCL_CABI extern "C" inline __attribute__((used))
#else
#define CU2SYCL_CABI extern "C" __attribute__((weak))
#endif
CU2SYCL_CABI int cudaEventCreate(void **e) { *e = cu2sycl::event_create(); return 0; }
CU2SYCL_CABI int cudaEventCreateWithFlags(void **e, unsigned int) { *e = cu2sycl::event_create(); return 0; }
CU2SYCL_CABI int cudaEventDestroy(void *e) { cu2sycl::event_destroy(static_cast<cu2sycl::event_t>(e)); return 0; }
CU2SYCL_CABI int cudaEventRecord(void *e, void *s) {
  cu2sycl::event_record(static_cast<cu2sycl::event_t>(e), static_cast<sycl::queue *>(s));
  return 0;
}
CU2SYCL_CABI int cudaEventSynchronize(void *e) { cu2sycl::event_synchronize(static_cast<cu2sycl::event_t>(e)); return 0; }
CU2SYCL_CABI int cudaEventQuery(void *e) { return cu2sycl::event_query(static_cast<cu2sycl::event_t>(e)) ? 0 : 600; }
CU2SYCL_CABI int cudaEventElapsedTime(float *ms, void *a, void *b) {
  *ms = cu2sycl::event_elapsed_ms(static_cast<cu2sycl::event_t>(a), static_cast<cu2sycl::event_t>(b));
  return 0;
}
CU2SYCL_CABI int cudaSetDevice(int d) { return cu2sycl::set_device(d); }
CU2SYCL_CABI int cudaGetDevice(int *d) { *d = cu2sycl::get_device(); return 0; }
CU2SYCL_CABI int cudaGetDeviceCount(int *n) { *n = cu2sycl::device_count(); return 0; }
CU2SYCL_CABI int cudaDeviceSynchronize() { cu2sycl::device_synchronize(); return 0; }
CU2SYCL_CABI int cudaThreadSynchronize() { cu2sycl::device_synchronize(); return 0; }
CU2SYCL_CABI int cudaGetLastError() { return 0; }
CU2SYCL_CABI int cudaPeekAtLastError() { return 0; }
CU2SYCL_CABI const char *cudaGetErrorString(int e) { return cu2sycl::error_string(e); }
CU2SYCL_CABI int cudaMalloc(void **p, std::size_t n) {
  *p = sycl::malloc_device(n ? n : 1, cu2sycl::default_queue());
  return *p ? 0 : 2;
}
CU2SYCL_CABI int cudaFree(void *p) {
  if (p) { cu2sycl::default_queue().wait(); sycl::free(p, cu2sycl::default_queue()); }
  return 0;
}
CU2SYCL_CABI int cudaMemcpy(void *d, const void *s, std::size_t n, int) {
  if (n) cu2sycl::default_queue().memcpy(d, s, n).wait();
  return 0;
}
CU2SYCL_CABI int cudaMemset(void *p, int v, std::size_t n) {
  if (n) cu2sycl::default_queue().memset(p, v, n).wait();
  return 0;
}
#undef CU2SYCL_CABI
#endif

namespace cu2sycl {
// cudaOccupancyMaxPotentialClusterSize: clusters are not translated, so the
// largest cluster a launch can use is one block.
template <class F>
inline int occupancy_max_potential_cluster_size(int *size, F, const cudaLaunchConfig_t *) {
  *size = 1;
  return 0;
}
}  // namespace cu2sycl

// CUDA bit intrinsics as functions (also for host-device library code)
#include "cu2sycl/intrinsics.hpp"

// CUDA rounding intrinsics and CUDA-only math functions
#include "nvmath.hpp"

// CUDA arrays and texture objects (cudaCreateTextureObject, tex2D<T>, ...)
#include "cu2sycl/texture.hpp"

// cudaPointerGetAttributes, cudaDeviceGetByPCIBusId
#include "cu2sycl/queries.hpp"

// CUDA math constants (CUDART_PI_F, CUDART_INF, ...), also without math_constants.h
#include "cu2sycl/math_constants.hpp"

// remaining CUDA runtime enumerations and flag macros (CUDA 12.9 values)
#include "cu2sycl/cuda_enums.hpp"
