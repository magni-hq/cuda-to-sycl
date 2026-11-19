// cu2sycl/queries.hpp — runtime queries CUDA spells in the global namespace:
// cudaPointerGetAttributes and cudaDeviceGetByPCIBusId.  Included at the end
// of runtime.hpp.
#pragma once
#include "cu2sycl/exceptions.hpp"

#include <cstdio>
#include <cstring>
#include <type_traits>

#include <sycl/sycl.hpp>

enum cudaMemoryType {
  cudaMemoryTypeUnregistered = 0,
  cudaMemoryTypeHost = 1,
  cudaMemoryTypeDevice = 2,
  cudaMemoryTypeManaged = 3,
};
struct cudaPointerAttributes {
  cudaMemoryType type;
  int device;
  void *devicePointer;
  void *hostPointer;
};

/// cudaPointerGetAttributes: the USM kind of ptr in the runtime's context
/// (device, host = cudaMallocHost, shared = cudaMallocManaged), host ranges
/// registered with cudaHostRegister, else unregistered (CUDA 11+: success,
/// type cudaMemoryTypeUnregistered, no device or host address).
inline int cudaPointerGetAttributes(cudaPointerAttributes *a, const void *ptr) {
  if (!a) return 1;  // cudaErrorInvalidValue
  *a = cudaPointerAttributes{cudaMemoryTypeUnregistered, -2, nullptr, nullptr};
  if (!ptr) return 0;
  auto &s = cu2sycl::detail::state::get();
  sycl::queue &q = cu2sycl::default_queue();
  const sycl::context ctx = q.get_context();
  void *p = const_cast<void *>(ptr);
  sycl::usm::alloc kind = sycl::usm::alloc::unknown;
  CU2SYCL_TRY {
    kind = sycl::get_pointer_type(ptr, ctx);
  } CU2SYCL_CATCH(const sycl::exception & cu2sycl_unused_e_) {
  }
  auto ordinal = [&](const sycl::device &d) {
    for (std::size_t i = 0; i < s.devices.size(); ++i)
      if (s.devices[i] == d) return (int)i;
    return cu2sycl::detail::current_device();
  };
  switch (kind) {
    case sycl::usm::alloc::device:
      a->type = cudaMemoryTypeDevice;
      a->device = ordinal(sycl::get_pointer_device(ptr, ctx));
      a->devicePointer = p;
      return 0;
    case sycl::usm::alloc::host:
      a->type = cudaMemoryTypeHost;
      a->device = cu2sycl::detail::current_device();
      a->devicePointer = a->hostPointer = p;   // USM host memory is device-accessible at the same address
      return 0;
    case sycl::usm::alloc::shared:
      a->type = cudaMemoryTypeManaged;
      a->device = ordinal(sycl::get_pointer_device(ptr, ctx));
      a->devicePointer = a->hostPointer = p;
      return 0;
    default:
      break;
  }
  {
    std::lock_guard<std::mutex> g(s.mu);
    const auto x = reinterpret_cast<std::uintptr_t>(ptr);
    for (const auto &[base, r] : cu2sycl::detail::host_registrations()) {
      const auto b = reinterpret_cast<std::uintptr_t>(base);
      if (x >= b && x < b + r.bytes) {
        a->type = cudaMemoryTypeHost;
        a->device = cu2sycl::detail::current_device();
        a->hostPointer = p;
        a->devicePointer = r.dev ? static_cast<char *>(r.dev) + (x - b) : p;
        return 0;
      }
    }
  }
  return 0;
}

/// cudaDeviceGetByPCIBusId: the ordinal whose cudaDeviceGetPCIBusId string
/// matches (case-insensitively; "BB:DD.F" without the domain means domain 0).
inline int cudaDeviceGetByPCIBusId(int *device, const char *pciBusId) {
  if (!device || !pciBusId) return 1;
  unsigned dom = 0, bus = 0, dv = 0, fn = 0;
  if (std::sscanf(pciBusId, "%x:%x:%x.%x", &dom, &bus, &dv, &fn) != 4) {
    dom = 0;
    if (std::sscanf(pciBusId, "%x:%x.%x", &bus, &dv, &fn) != 3) return 1;
  }
  const int n = (int)cu2sycl::detail::state::get().devices.size();
  for (int d = 0; d < n; ++d) {
    char buf[32];
    unsigned a = 0, b = 0, c = 0, e = 0;
    if (cu2sycl::device_pci_bus_id(buf, sizeof buf, d) == 0 && std::sscanf(buf, "%x:%x:%x.%x", &a, &b, &c, &e) == 4 &&
        a == dom && b == bus && c == dv && e == fn) {
      *device = d;
      return 0;
    }
  }
  return 101;  // cudaErrorInvalidDevice
}

/// cudaDeviceAttr with CUDA 12.9's values: code that keeps an attribute in a
/// variable or passes it on ('cudaDeviceAttr a = ...; cudaDeviceGetAttribute(&v, a, d)').
enum cudaDeviceAttr {
  cudaDevAttrMaxThreadsPerBlock = 1,
  cudaDevAttrMaxBlockDimX = 2,
  cudaDevAttrMaxBlockDimY = 3,
  cudaDevAttrMaxBlockDimZ = 4,
  cudaDevAttrMaxGridDimX = 5,
  cudaDevAttrMaxGridDimY = 6,
  cudaDevAttrMaxGridDimZ = 7,
  cudaDevAttrMaxSharedMemoryPerBlock = 8,
  cudaDevAttrTotalConstantMemory = 9,
  cudaDevAttrWarpSize = 10,
  cudaDevAttrMaxPitch = 11,
  cudaDevAttrMaxRegistersPerBlock = 12,
  cudaDevAttrClockRate = 13,
  cudaDevAttrTextureAlignment = 14,
  cudaDevAttrGpuOverlap = 15,
  cudaDevAttrMultiProcessorCount = 16,
  cudaDevAttrKernelExecTimeout = 17,
  cudaDevAttrIntegrated = 18,
  cudaDevAttrCanMapHostMemory = 19,
  cudaDevAttrComputeMode = 20,
  cudaDevAttrMaxTexture1DWidth = 21,
  cudaDevAttrMaxTexture2DWidth = 22,
  cudaDevAttrMaxTexture2DHeight = 23,
  cudaDevAttrMaxTexture3DWidth = 24,
  cudaDevAttrMaxTexture3DHeight = 25,
  cudaDevAttrMaxTexture3DDepth = 26,
  cudaDevAttrMaxTexture2DLayeredWidth = 27,
  cudaDevAttrMaxTexture2DLayeredHeight = 28,
  cudaDevAttrMaxTexture2DLayeredLayers = 29,
  cudaDevAttrSurfaceAlignment = 30,
  cudaDevAttrConcurrentKernels = 31,
  cudaDevAttrEccEnabled = 32,
  cudaDevAttrPciBusId = 33,
  cudaDevAttrPciDeviceId = 34,
  cudaDevAttrTccDriver = 35,
  cudaDevAttrMemoryClockRate = 36,
  cudaDevAttrGlobalMemoryBusWidth = 37,
  cudaDevAttrL2CacheSize = 38,
  cudaDevAttrMaxThreadsPerMultiProcessor = 39,
  cudaDevAttrAsyncEngineCount = 40,
  cudaDevAttrUnifiedAddressing = 41,
  cudaDevAttrMaxTexture1DLayeredWidth = 42,
  cudaDevAttrMaxTexture1DLayeredLayers = 43,
  cudaDevAttrMaxTexture2DGatherWidth = 45,
  cudaDevAttrMaxTexture2DGatherHeight = 46,
  cudaDevAttrMaxTexture3DWidthAlt = 47,
  cudaDevAttrMaxTexture3DHeightAlt = 48,
  cudaDevAttrMaxTexture3DDepthAlt = 49,
  cudaDevAttrPciDomainId = 50,
  cudaDevAttrTexturePitchAlignment = 51,
  cudaDevAttrMaxTextureCubemapWidth = 52,
  cudaDevAttrMaxTextureCubemapLayeredWidth = 53,
  cudaDevAttrMaxTextureCubemapLayeredLayers = 54,
  cudaDevAttrMaxSurface1DWidth = 55,
  cudaDevAttrMaxSurface2DWidth = 56,
  cudaDevAttrMaxSurface2DHeight = 57,
  cudaDevAttrMaxSurface3DWidth = 58,
  cudaDevAttrMaxSurface3DHeight = 59,
  cudaDevAttrMaxSurface3DDepth = 60,
  cudaDevAttrMaxSurface1DLayeredWidth = 61,
  cudaDevAttrMaxSurface1DLayeredLayers = 62,
  cudaDevAttrMaxSurface2DLayeredWidth = 63,
  cudaDevAttrMaxSurface2DLayeredHeight = 64,
  cudaDevAttrMaxSurface2DLayeredLayers = 65,
  cudaDevAttrMaxSurfaceCubemapWidth = 66,
  cudaDevAttrMaxSurfaceCubemapLayeredWidth = 67,
  cudaDevAttrMaxSurfaceCubemapLayeredLayers = 68,
  cudaDevAttrMaxTexture1DLinearWidth = 69,
  cudaDevAttrMaxTexture2DLinearWidth = 70,
  cudaDevAttrMaxTexture2DLinearHeight = 71,
  cudaDevAttrMaxTexture2DLinearPitch = 72,
  cudaDevAttrMaxTexture2DMipmappedWidth = 73,
  cudaDevAttrMaxTexture2DMipmappedHeight = 74,
  cudaDevAttrComputeCapabilityMajor = 75,
  cudaDevAttrComputeCapabilityMinor = 76,
  cudaDevAttrMaxTexture1DMipmappedWidth = 77,
  cudaDevAttrStreamPrioritiesSupported = 78,
  cudaDevAttrGlobalL1CacheSupported = 79,
  cudaDevAttrLocalL1CacheSupported = 80,
  cudaDevAttrMaxSharedMemoryPerMultiprocessor = 81,
  cudaDevAttrMaxRegistersPerMultiprocessor = 82,
  cudaDevAttrManagedMemory = 83,
  cudaDevAttrIsMultiGpuBoard = 84,
  cudaDevAttrMultiGpuBoardGroupID = 85,
  cudaDevAttrHostNativeAtomicSupported = 86,
  cudaDevAttrSingleToDoublePrecisionPerfRatio = 87,
  cudaDevAttrPageableMemoryAccess = 88,
  cudaDevAttrConcurrentManagedAccess = 89,
  cudaDevAttrComputePreemptionSupported = 90,
  cudaDevAttrCanUseHostPointerForRegisteredMem = 91,
  cudaDevAttrReserved92 = 92,
  cudaDevAttrReserved93 = 93,
  cudaDevAttrReserved94 = 94,
  cudaDevAttrCooperativeLaunch = 95,
  cudaDevAttrCooperativeMultiDeviceLaunch = 96,
  cudaDevAttrMaxSharedMemoryPerBlockOptin = 97,
  cudaDevAttrCanFlushRemoteWrites = 98,
  cudaDevAttrHostRegisterSupported = 99,
  cudaDevAttrPageableMemoryAccessUsesHostPageTables = 100,
  cudaDevAttrDirectManagedMemAccessFromHost = 101,
  cudaDevAttrMaxBlocksPerMultiprocessor = 106,
  cudaDevAttrMaxPersistingL2CacheSize = 108,
  cudaDevAttrMaxAccessPolicyWindowSize = 109,
  cudaDevAttrReservedSharedMemoryPerBlock = 111,
  cudaDevAttrSparseCudaArraySupported = 112,
  cudaDevAttrHostRegisterReadOnlySupported = 113,
  cudaDevAttrTimelineSemaphoreInteropSupported = 114,
  cudaDevAttrMaxTimelineSemaphoreInteropSupported = 114,
  cudaDevAttrMemoryPoolsSupported = 115,
  cudaDevAttrGPUDirectRDMASupported = 116,
  cudaDevAttrGPUDirectRDMAFlushWritesOptions = 117,
  cudaDevAttrGPUDirectRDMAWritesOrdering = 118,
  cudaDevAttrMemoryPoolSupportedHandleTypes = 119,
  cudaDevAttrClusterLaunch = 120,
  cudaDevAttrDeferredMappingCudaArraySupported = 121,
  cudaDevAttrReserved122 = 122,
  cudaDevAttrReserved123 = 123,
  cudaDevAttrReserved124 = 124,
  cudaDevAttrIpcEventSupport = 125,
  cudaDevAttrMemSyncDomainCount = 126,
  cudaDevAttrReserved127 = 127,
  cudaDevAttrReserved128 = 128,
  cudaDevAttrReserved129 = 129,
  cudaDevAttrNumaConfig = 130,
  cudaDevAttrNumaId = 131,
  cudaDevAttrReserved132 = 132,
  cudaDevAttrMpsEnabled = 133,
  cudaDevAttrHostNumaId = 134,
  cudaDevAttrD3D12CigSupported = 135,
  cudaDevAttrVulkanCigSupported = 138,
  cudaDevAttrGpuPciDeviceId = 139,
  cudaDevAttrGpuPciSubsystemId = 140,
  cudaDevAttrReserved141 = 141,
  cudaDevAttrHostNumaMemoryPoolsSupported = 142,
  cudaDevAttrHostNumaMultinodeIpcSupported = 143,
};
namespace cu2sycl {
/// cudaDeviceGetAttribute with an attribute known only at run time
inline int device_attribute_by_id(int *v, int attr, int dev) {
  if (!v) return 1;
  if (dev < 0 || dev >= (int)detail::state::get().devices.size()) return 101;
  const device_prop p = device_properties(dev);
  switch (attr) {
    case 1: *v = (int)(p.maxThreadsPerBlock); return 0;
    case 2: *v = (int)(p.maxThreadsDim[0]); return 0;
    case 3: *v = (int)(p.maxThreadsDim[1]); return 0;
    case 4: *v = (int)(p.maxThreadsDim[2]); return 0;
    case 5: *v = (int)(p.maxGridSize[0]); return 0;
    case 6: *v = (int)(p.maxGridSize[1]); return 0;
    case 7: *v = (int)(p.maxGridSize[2]); return 0;
    case 8: *v = (int)(p.sharedMemPerBlock); return 0;
    case 9: *v = (int)(p.totalConstMem); return 0;
    case 10: *v = (int)(p.warpSize); return 0;
    case 11: *v = (int)(p.memPitch); return 0;
    case 12: *v = (int)(p.regsPerBlock); return 0;
    case 13: *v = (int)(p.clockRate); return 0;
    case 14: *v = (int)(p.textureAlignment); return 0;
    case 15: *v = (int)(p.deviceOverlap); return 0;
    case 16: *v = (int)(p.multiProcessorCount); return 0;
    case 17: *v = (int)(p.kernelExecTimeoutEnabled); return 0;
    case 18: *v = (int)(p.integrated); return 0;
    case 19: *v = (int)(p.canMapHostMemory); return 0;
    case 20: *v = (int)(p.computeMode); return 0;
    case 21: *v = (int)(p.maxTexture1D); return 0;
    case 22: *v = (int)(p.maxTexture2D[0]); return 0;
    case 23: *v = (int)(p.maxTexture2D[1]); return 0;
    case 24: *v = (int)(p.maxTexture3D[0]); return 0;
    case 25: *v = (int)(p.maxTexture3D[1]); return 0;
    case 26: *v = (int)(p.maxTexture3D[2]); return 0;
    case 30: *v = (int)(p.surfaceAlignment); return 0;
    case 31: *v = (int)(p.concurrentKernels); return 0;
    case 32: *v = (int)(p.ECCEnabled); return 0;
    case 33: *v = (int)(p.pciBusID); return 0;
    case 34: *v = (int)(p.pciDeviceID); return 0;
    case 35: *v = (int)(p.tccDriver); return 0;
    case 36: *v = (int)(p.memoryClockRate); return 0;
    case 37: *v = (int)(p.memoryBusWidth); return 0;
    case 38: *v = (int)(p.l2CacheSize); return 0;
    case 39: *v = (int)(p.maxThreadsPerMultiProcessor); return 0;
    case 40: *v = (int)(p.asyncEngineCount); return 0;
    case 41: *v = (int)(p.unifiedAddressing); return 0;
    case 50: *v = (int)(p.pciDomainID); return 0;
    case 51: *v = (int)(p.texturePitchAlignment); return 0;
    case 55: *v = (int)(p.maxSurface1D); return 0;
    case 56: *v = (int)(p.maxSurface2D[0]); return 0;
    case 57: *v = (int)(p.maxSurface2D[1]); return 0;
    case 69: *v = (int)(p.maxTexture1DLinear); return 0;
    case 75: *v = (int)(p.major); return 0;
    case 76: *v = (int)(p.minor); return 0;
    case 78: *v = (int)(p.streamPrioritiesSupported); return 0;
    case 79: *v = (int)(p.globalL1CacheSupported); return 0;
    case 80: *v = (int)(p.localL1CacheSupported); return 0;
    case 81: *v = (int)(p.sharedMemPerMultiprocessor); return 0;
    case 82: *v = (int)(p.regsPerMultiprocessor); return 0;
    case 83: *v = (int)(p.managedMemory); return 0;
    case 84: *v = (int)(p.isMultiGpuBoard); return 0;
    case 85: *v = (int)(p.multiGpuBoardGroupID); return 0;
    case 86: *v = (int)(p.hostNativeAtomicSupported); return 0;
    case 87: *v = (int)(p.singleToDoublePrecisionPerfRatio); return 0;
    case 88: *v = (int)(p.pageableMemoryAccess); return 0;
    case 89: *v = (int)(p.concurrentManagedAccess); return 0;
    case 90: *v = (int)(p.computePreemptionSupported); return 0;
    case 91: *v = (int)(p.canUseHostPointerForRegisteredMem); return 0;
    case 95: *v = (int)(p.cooperativeLaunch); return 0;
    case 97: *v = (int)(p.sharedMemPerBlockOptin); return 0;
    case 99: *v = (int)(p.hostRegisterSupported); return 0;
    case 100: *v = (int)(p.pageableMemoryAccessUsesHostPageTables); return 0;
    case 101: *v = (int)(p.directManagedMemAccessFromHost); return 0;
    case 106: *v = (int)(p.maxBlocksPerMultiProcessor); return 0;
    case 108: *v = (int)(p.persistingL2CacheMaxSize); return 0;
    case 109: *v = (int)(p.accessPolicyMaxWindowSize); return 0;
    case 111: *v = (int)(p.reservedSharedMemPerBlock); return 0;
    case 115: *v = (int)(p.memoryPoolsSupported); return 0;
    case 120: *v = (int)(p.clusterLaunch); return 0;
    default: *v = 0; return 0;   // no SYCL equivalent (as for a named attribute)
  }
}
}  // namespace cu2sycl

// Cache and shared-memory bank configuration: the calls are no-ops in SYCL
// (cudaFuncSetCacheConfig etc. translate to 0), but programs also keep these
// values in variables and template parameters ('template <enum cudaFuncCache C
// = cudaFuncCachePreferNone>').  CUDA 12.9's values.
enum cudaFuncCache {
  cudaFuncCachePreferNone = 0,
  cudaFuncCachePreferShared = 1,
  cudaFuncCachePreferL1 = 2,
  cudaFuncCachePreferEqual = 3,
};
enum cudaSharedMemConfig {
  cudaSharedMemBankSizeDefault = 0,
  cudaSharedMemBankSizeFourByte = 1,
  cudaSharedMemBankSizeEightByte = 2,
};

// CUDA's integer min/max functions, for code the translator leaves as written
// (macro bodies: '#define ID(t) (... umin((uint)(t), n))').  Templates, so a
// program's own function of the same name is preferred, not redefined.
template <class A, class B, class = std::enable_if_t<std::is_integral_v<A> && std::is_integral_v<B>>>
inline unsigned umin(A a, B b) { return (unsigned)a < (unsigned)b ? (unsigned)a : (unsigned)b; }
template <class A, class B, class = std::enable_if_t<std::is_integral_v<A> && std::is_integral_v<B>>>
inline unsigned umax(A a, B b) { return (unsigned)a > (unsigned)b ? (unsigned)a : (unsigned)b; }
template <class A, class B, class = std::enable_if_t<std::is_integral_v<A> && std::is_integral_v<B>>>
inline long long llmin(A a, B b) { return (long long)a < (long long)b ? (long long)a : (long long)b; }
template <class A, class B, class = std::enable_if_t<std::is_integral_v<A> && std::is_integral_v<B>>>
inline long long llmax(A a, B b) { return (long long)a > (long long)b ? (long long)a : (long long)b; }
template <class A, class B, class = std::enable_if_t<std::is_integral_v<A> && std::is_integral_v<B>>>
inline unsigned long long ullmin(A a, B b) {
  return (unsigned long long)a < (unsigned long long)b ? (unsigned long long)a : (unsigned long long)b;
}
template <class A, class B, class = std::enable_if_t<std::is_integral_v<A> && std::is_integral_v<B>>>
inline unsigned long long ullmax(A a, B b) {
  return (unsigned long long)a > (unsigned long long)b ? (unsigned long long)a : (unsigned long long)b;
}
