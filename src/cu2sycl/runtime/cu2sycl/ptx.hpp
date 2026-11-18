// cu2sycl/ptx.hpp — inline-PTX fast paths for the DPC++ CUDA (NVPTX) backend.
//
// Translated CUDA keeps its own `asm(...)` statements unchanged: DPC++ compiles
// inline PTX in device code for NVPTX, and the host pass never emits it.  This
// header holds the runtime's own PTX: CUDA intrinsics whose portable SYCL form
// is slower than the instruction they stand for.  Every function here has a
// portable fallback in runtime.hpp; callers test the CU2SYCL_PTX_* macros.
//
// Shared with other PTX/tensor-core lowering work: keep each helper small, one
// instruction family per section, and guarded by its minimum sm.
#pragma once

#include <cstddef>

#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
#define CU2SYCL_PTX 1
#else
#define CU2SYCL_PTX 0
#endif

// dp4a / dp2a: sm_61+
#if CU2SYCL_PTX && defined(__SYCL_CUDA_ARCH__) && __SYCL_CUDA_ARCH__ >= 610
#define CU2SYCL_PTX_DP4A 1
#else
#define CU2SYCL_PTX_DP4A 0
#endif

namespace cu2sycl {
namespace ptx {

// clang's NVVM builtins first: inline asm in device code is a convergent call,
// and LLVM will not runtime-unroll a loop that contains one (ggml's
// mul_mat_vec_q block loop stayed rolled while nvcc unrolls it 2x).
#if CU2SYCL_PTX_DP4A && defined(__has_builtin)
#if __has_builtin(__nvvm_idp4a_s_s) && __has_builtin(__nvvm_idp2a_s_s)
#define CU2SYCL_PTX_DOT_BUILTINS 1
#endif
#endif

#if CU2SYCL_PTX_DP4A && defined(CU2SYCL_PTX_DOT_BUILTINS)
inline int dp4a(int a, int b, int c) { return __nvvm_idp4a_s_s(a, b, c); }
inline unsigned int dp4a(unsigned int a, unsigned int b, unsigned int c) { return __nvvm_idp4a_u_u(a, b, c); }
inline int dp2a_lo(int a, int b, int c) { return __nvvm_idp2a_s_s(a, b, false, c); }
inline unsigned int dp2a_lo(unsigned int a, unsigned int b, unsigned int c) { return __nvvm_idp2a_u_u(a, b, false, c); }
inline int dp2a_hi(int a, int b, int c) { return __nvvm_idp2a_s_s(a, b, true, c); }
inline unsigned int dp2a_hi(unsigned int a, unsigned int b, unsigned int c) { return __nvvm_idp2a_u_u(a, b, true, c); }
#elif CU2SYCL_PTX_DP4A
#define CU2SYCL_PTX_DOT(NAME, T, INSN)                                              \
  inline T NAME(T a, T b, T c) {                                                    \
    T r;                                                                            \
    asm(INSN " %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));                \
    return r;                                                                       \
  }
CU2SYCL_PTX_DOT(dp4a, int, "dp4a.s32.s32")
CU2SYCL_PTX_DOT(dp4a, unsigned int, "dp4a.u32.u32")
CU2SYCL_PTX_DOT(dp2a_lo, int, "dp2a.lo.s32.s32")
CU2SYCL_PTX_DOT(dp2a_lo, unsigned int, "dp2a.lo.u32.u32")
CU2SYCL_PTX_DOT(dp2a_hi, int, "dp2a.hi.s32.s32")
CU2SYCL_PTX_DOT(dp2a_hi, unsigned int, "dp2a.hi.u32.u32")
#undef CU2SYCL_PTX_DOT
#endif

}  // namespace ptx

// __cvta_generic_to_shared: the shared-window address of a generic pointer to
// shared memory, for inline PTX that takes .shared operands (cp.async,
// ldmatrix.shared, ...).  Off NVPTX it is only the pointer value.
inline size_t cvta_generic_to_shared(const void *p) {
#if CU2SYCL_PTX
  // address-space cast rather than a cvta asm: LLVM keeps seeing a shared pointer
  return (size_t)(__attribute__((opencl_local)) const void *)p;
#else
  return reinterpret_cast<size_t>(p);
#endif
}

}  // namespace cu2sycl

// ===========================================================================
// Inline PTX in translated device code (llm-kernels: inline_asm.py)
// ===========================================================================
// The translator wraps each asm statement of device code in
// CU2SYCL_DEVICE_ASM(...): kept verbatim in the NVPTX device pass (same PTX,
// same operand constraints "h", "r", "l", "f", "d", "n", "memory" as nvcc).
// Device functions are also compiled on the host pass, where PTX does not
// assemble and NVPTX constraints are rejected; there the statement is dropped
// (never executed).  On other SYCL device targets it traps: such a kernel can
// only run on an NVIDIA GPU, as in CUDA.
#if CU2SYCL_PTX
#define CU2SYCL_DEVICE_ASM(...) __VA_ARGS__
#elif defined(__SYCL_DEVICE_ONLY__)
#define CU2SYCL_DEVICE_ASM(...) __builtin_trap()
#else
#define CU2SYCL_DEVICE_ASM(...) ((void)0)
#endif

// --- address-space conversions (callable from any code, e.g. host-device
// library helpers the translator does not see as device code) ---------------
// CUDA returns the address in the target window (a 32-bit shared-window
// offset for shared memory) as size_t; PTX operands take it as "r"/"l".  The
// address-space casts let LLVM see the shared/global pointer.
inline size_t __cvta_generic_to_shared(const void *p) {
#if CU2SYCL_PTX
  return (size_t)(__attribute__((opencl_local)) const void *)p;
#else
  return reinterpret_cast<size_t>(p);
#endif
}
inline size_t __cvta_generic_to_global(const void *p) {
#if CU2SYCL_PTX
  return (size_t)(__attribute__((opencl_global)) const void *)p;
#else
  return reinterpret_cast<size_t>(p);
#endif
}
inline void *__cvta_shared_to_generic(size_t a) {
#if CU2SYCL_PTX
  return (void *)(__attribute__((opencl_local)) void *)a;
#else
  return reinterpret_cast<void *>(a);
#endif
}
inline void *__cvta_global_to_generic(size_t a) {
#if CU2SYCL_PTX
  return (void *)(__attribute__((opencl_global)) void *)a;
#else
  return reinterpret_cast<void *>(a);
#endif
}
inline unsigned int __isShared(const void *p) {
#if CU2SYCL_PTX
  return __nvvm_isspacep_shared(p);
#else
  (void)p;
  return 0;
#endif
}
inline unsigned int __isGlobal(const void *p) {
#if CU2SYCL_PTX
  return __nvvm_isspacep_global(p);
#else
  (void)p;
  return 1;
#endif
}

// --- <cuda_pipeline.h> primitives (cp.async, sm_80+) -------------------------
// size must be 4, 8 or 16 bytes; zfill bytes of the destination are zeroed.
inline void __pipeline_memcpy_async(void *dst_shared, const void *src_global, size_t size,
                                    size_t src_zfill = 0) {
#if CU2SYCL_PTX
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
#if CU2SYCL_PTX
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
// cp.async.wait_group takes an immediate; with a constant count (the usual
// case) the switch folds to the one instruction after inlining.
#if CU2SYCL_PTX
#define CU2SYCL_WAIT_GROUP_CASE(k)                                  \
  case k:                                                           \
    asm volatile("cp.async.wait_group " #k ";\n" ::: "memory");     \
    return;
#endif
inline void __pipeline_wait_prior(size_t n) {
#if CU2SYCL_PTX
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
#if CU2SYCL_PTX
#undef CU2SYCL_WAIT_GROUP_CASE
#endif
