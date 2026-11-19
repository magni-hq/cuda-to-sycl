// cu2sycl/queries.hpp — runtime queries CUDA spells in the global namespace:
// cudaPointerGetAttributes and cudaDeviceGetByPCIBusId.  Included at the end
// of runtime.hpp.
#pragma once
#include "cu2sycl/exceptions.hpp"

#include <cstdio>
#include <cstring>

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
