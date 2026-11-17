// cu2sycl inline-PTX support: CUDA device code that uses `asm volatile(...)`
// (tensor-core mma.sync, ldmatrix, cp.async, shfl, prmt, lop3, ...) keeps its
// asm statements verbatim; the translator wraps each one in CU2SYCL_DEVICE_ASM
// so it is compiled only in the NVPTX device pass of DPC++'s CUDA backend,
// which accepts the same PTX and the same operand constraints as nvcc
// ("h", "r", "l", "f", "d", "n", "memory").  On the host pass and on other SYCL
// targets the statement becomes a trap: such a kernel can only run on an
// NVIDIA GPU, as in CUDA.
//
// Also: the address-space conversion intrinsics (__cvta_generic_to_shared, ...)
// that such code feeds into its asm operands, and the <cuda_pipeline.h>
// primitives (__pipeline_memcpy_async, ...).
#pragma once
#include <sycl/sycl.hpp>
#include <cstddef>
#include <cstdint>

#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
#define CU2SYCL_PTX 1
#define CU2SYCL_DEVICE_ASM(...) __VA_ARGS__
#elif defined(__SYCL_DEVICE_ONLY__)
#define CU2SYCL_DEVICE_ASM(...) __builtin_trap()
#else
// host pass: device functions are compiled for the host too, but never run there
#define CU2SYCL_DEVICE_ASM(...) ((void)0)
#endif

// --- address-space conversions -------------------------------------------
// CUDA returns the address in the target window (a 32-bit shared-window
// offset for shared memory) as size_t; PTX operands take it as "r"/"l".
inline size_t __cvta_generic_to_shared(const void *p) {
#ifdef CU2SYCL_PTX
  return (size_t)(__attribute__((opencl_local)) const void *)p;
#else
  return reinterpret_cast<size_t>(p);
#endif
}
inline size_t __cvta_generic_to_global(const void *p) {
#ifdef CU2SYCL_PTX
  return (size_t)(__attribute__((opencl_global)) const void *)p;
#else
  return reinterpret_cast<size_t>(p);
#endif
}
inline void *__cvta_shared_to_generic(size_t a) {
#ifdef CU2SYCL_PTX
  return (void *)(__attribute__((opencl_local)) void *)a;
#else
  return reinterpret_cast<void *>(a);
#endif
}
inline void *__cvta_global_to_generic(size_t a) {
#ifdef CU2SYCL_PTX
  return (void *)(__attribute__((opencl_global)) void *)a;
#else
  return reinterpret_cast<void *>(a);
#endif
}
inline unsigned int __isShared(const void *p) {
#ifdef CU2SYCL_PTX
  return __nvvm_isspacep_shared(p);
#else
  (void)p;
  return 0;
#endif
}
inline unsigned int __isGlobal(const void *p) {
#ifdef CU2SYCL_PTX
  return __nvvm_isspacep_global(p);
#else
  (void)p;
  return 1;
#endif
}

// --- <cuda_pipeline.h> primitives (cp.async) -------------------------------
// size must be 4, 8 or 16 bytes; zfill bytes of the destination are zeroed.
inline void __pipeline_memcpy_async(void *dst_shared, const void *src_global, size_t size,
                                    size_t src_zfill = 0) {
#ifdef CU2SYCL_PTX
  unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst_shared));
  unsigned n = static_cast<unsigned>(size - src_zfill);
  if (size == 16)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(src_global), "r"(n) : "memory");
  else if (size == 8)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(s), "l"(src_global), "r"(n) : "memory");
  else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(s), "l"(src_global), "r"(n) : "memory");
#else
  unsigned char *d = static_cast<unsigned char *>(dst_shared);
  const unsigned char *sp = static_cast<const unsigned char *>(src_global);
  for (size_t i = 0; i < size; ++i) d[i] = i < size - src_zfill ? sp[i] : 0;
#endif
}
inline void __pipeline_commit() {
#ifdef CU2SYCL_PTX
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
// cp.async.wait_group takes an immediate; with a constant count (the usual
// case) the switch folds to the one instruction after inlining.
#ifdef CU2SYCL_PTX
#define CU2SYCL_WAIT_GROUP_CASE(k)                                  \
  case k:                                                           \
    asm volatile("cp.async.wait_group " #k ";\n" ::: "memory");     \
    return;
#endif
inline void __pipeline_wait_prior(size_t n) {
#ifdef CU2SYCL_PTX
  switch (n) {
    CU2SYCL_WAIT_GROUP_CASE(0) CU2SYCL_WAIT_GROUP_CASE(1) CU2SYCL_WAIT_GROUP_CASE(2)
    CU2SYCL_WAIT_GROUP_CASE(3) CU2SYCL_WAIT_GROUP_CASE(4) CU2SYCL_WAIT_GROUP_CASE(5)
    CU2SYCL_WAIT_GROUP_CASE(6) CU2SYCL_WAIT_GROUP_CASE(7)
    default:
      asm volatile("cp.async.wait_all;\n" ::: "memory");
  }
#else
  (void)n;
#endif
}
#ifdef CU2SYCL_PTX
#undef CU2SYCL_WAIT_GROUP_CASE
#endif
