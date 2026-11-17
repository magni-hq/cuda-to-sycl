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

#if CU2SYCL_PTX_DP4A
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
  unsigned long long a;
  asm("cvta.to.shared.u64 %0, %1;" : "=l"(a) : "l"(p));
  return static_cast<size_t>(a);
#else
  return reinterpret_cast<size_t>(p);
#endif
}

}  // namespace cu2sycl
