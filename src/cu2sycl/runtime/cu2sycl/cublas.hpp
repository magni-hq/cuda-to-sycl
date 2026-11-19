// cu2sycl/cublas.hpp — cuBLAS / cuBLASLt subset for translated code.
//
// Replaces <cublas_v2.h>, <cublas_api.h> and <cublasLt.h>.  It provides the
// part of the cuBLAS API that llama.cpp's ggml-cuda backend uses:
//
//   handles      cublasCreate / Destroy / SetStream / GetStream / SetMathMode /
//                GetMathMode / SetPointerMode / GetPointerMode / SetWorkspace /
//                LoggerConfigure, cublasGetStatusString / cublasGetStatusName
//   GEMM         cublasSgemm, cublasSgemmStridedBatched, cublasSgemmBatched,
//                cublasHgemm, cublasGemmEx, cublasGemmStridedBatchedEx,
//                cublasGemmBatchedEx (CUDA_R_64F operands with
//                CUBLAS_COMPUTE_64F run the double GEMM of cublas_level12.hpp)
//   TRSM         cublasStrsmBatched
//   level 1/2/3  cublas_level12.hpp (included at the end): real level-1,
//                gemv, D/S gemm, syrk, trsm, trmm, geam, dgmm, ...
//   cuBLASLt     handle / descriptor / layout / preference objects (with
//                Set/GetAttribute), cublasLtMatmulAlgoGetHeuristic (one
//                algorithm) and cublasLtMatmul: D = epilogue(alpha op(A) op(B)
//                + beta C) with D == C or separate, column-major layouts,
//                strided batches (BATCH_COUNT / STRIDED_BATCH_OFFSET), f32 /
//                f16 / bf16 A and B, f32 / f16 / bf16 C and D, f32 compute and
//                scale, host or device pointer mode, epilogues DEFAULT, RELU,
//                BIAS, RELU_BIAS, GELU, GELU_BIAS (tanh GELU, bias of m entries
//                per batch, BIAS_BATCH_STRIDE apart) applied in the GEMM's
//                store.  Other problems (fp8 and scaled matmuls, aux / gradient
//                epilogues, row-major or tiled orders) get no heuristic
//                (returnedAlgoCount = 0, CUBLAS_STATUS_NOT_SUPPORTED), so ggml's
//                fp8 path keeps falling back to its own kernels.
//
// Semantics follow cuBLAS: column-major storage, op(A) is m x k, op(B) is k x n,
// C is m x n; alpha/beta are read through the handle's pointer mode (host by
// default, device with CUBLAS_POINTER_MODE_DEVICE); their type follows the
// compute type (half for CUBLAS_COMPUTE_16F, float for the 32F compute types,
// double for 64F); C is not read when beta == 0; batches are either strided
// (stride in elements) or arrays of device pointers.  All work is enqueued on
// the handle's stream (cudaStream_t is `sycl::queue *`; nullptr = default
// stream) without blocking the host.
//
// Implementation: a portable tiled SYCL GEMM (64x64 output tile per 256-item
// work-group, 4x4 register block per item, local-memory staging of A and B,
// fp32 accumulation for every input type).  Inputs may be f32 / f16 / bf16
// (A and B of the same type), outputs f32 / f16 / bf16.  Accumulation is always
// fp32, so CUBLAS_COMPUTE_16F results are *more* precise than cuBLAS' fp16
// accumulation; TF32 / tensor-op math modes are accepted and compute in full
// fp32.
//
// Tensor cores: on the CUDA backend, f16 and bf16 GEMMs instead run a
// joint_matrix kernel (sycl_ext_oneapi_matrix, which DPC++ lowers to wmma /
// mma.sync on NVPTX): 64x64 or 64x128 output tile per 4-sub-group work-group, 16x16x16
// fragments, fp32 accumulators, 32-deep k slices staged through local memory
// with the next slice prefetched into registers.  It is used when the device
// code was compiled for sm_70+ (sm_80+ for bf16), which a one-time probe kernel
// reports; every other device, and CU2SYCL_BLAS_TC=0, keeps the portable
// kernel.
//
// Backend seam: every GEMM entry point funnels into cu2sycl::blas::detail::
// gemm(const gemm_args &).  With CU2SYCL_USE_ONEMATH (the oneMath library,
// <oneapi/math.hpp>) or CU2SYCL_USE_ONEMKL (Intel oneMKL's SYCL API,
// <oneapi/mkl.hpp>, the same interface in namespace oneapi::mkl) defined,
// GEMMs whose operands are a pointer + stride, with host alpha/beta and a
// type combination the library has (f32 -> f32, f16 -> f16, f16 / bf16 ->
// f32) go to blas::column_major::gemm / gemm_batch on the handle's stream, the vendor GEMM, as
// cuBLAS is on NVIDIA; the rest (pointer-array batches, device-pointer
// scalars, other mixes) keep the kernels above.  CU2SYCL_BLAS_LIB=0 turns
// the library off at run time.  The program links the library (e.g. oneMKL:
// MKL::MKL_SYCL::BLAS).
#pragma once
#include "cu2sycl/exceptions.hpp"

#include <sycl/sycl.hpp>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <optional>
#include <type_traits>

#include "cu2sycl/runtime.hpp"
// CUDA's cublas_v2.h brings in the half / bfloat16 types (library_types.h ->
// cuda_fp16.h, cuda_bf16.h); code may rely on that transitively
#include "cu2sycl/fp16.hpp"

#if defined(CU2SYCL_USE_ONEMATH)
#include <oneapi/math.hpp>
#define CU2SYCL_BLAS_LIB_NS oneapi::math
#elif defined(CU2SYCL_USE_ONEMKL)
#include <oneapi/mkl.hpp>
#define CU2SYCL_BLAS_LIB_NS oneapi::mkl
#endif

#define CUBLAS_VER_MAJOR 12
#define CUBLAS_VER_MINOR 8
#define CUBLAS_VER_PATCH 0
#define CUBLAS_VER_BUILD 0
#define CUBLAS_VERSION (CUBLAS_VER_MAJOR * 10000 + CUBLAS_VER_MINOR * 100 + CUBLAS_VER_PATCH)

// ---------------------------------------------------------------------------
// library_types.h
// ---------------------------------------------------------------------------
#ifndef CU2SYCL_HAVE_CUDA_DATA_TYPE
#define CU2SYCL_HAVE_CUDA_DATA_TYPE
typedef enum cudaDataType_t {
  CUDA_R_16F = 2, CUDA_C_16F = 6, CUDA_R_16BF = 14, CUDA_C_16BF = 15,
  CUDA_R_32F = 0, CUDA_C_32F = 4, CUDA_R_64F = 1, CUDA_C_64F = 5,
  CUDA_R_4I = 16, CUDA_C_4I = 17, CUDA_R_4U = 18, CUDA_C_4U = 19,
  CUDA_R_8I = 3, CUDA_C_8I = 7, CUDA_R_8U = 8, CUDA_C_8U = 9,
  CUDA_R_16I = 20, CUDA_C_16I = 21, CUDA_R_16U = 22, CUDA_C_16U = 23,
  CUDA_R_32I = 10, CUDA_C_32I = 11, CUDA_R_32U = 12, CUDA_C_32U = 13,
  CUDA_R_64I = 24, CUDA_C_64I = 25, CUDA_R_64U = 26, CUDA_C_64U = 27,
  CUDA_R_8F_E4M3 = 28, CUDA_R_8F_E5M2 = 29
} cudaDataType;
typedef cudaDataType cudaDataType_t;
#endif

// ---------------------------------------------------------------------------
// cublas_api.h enums
// ---------------------------------------------------------------------------
typedef enum {
  CUBLAS_STATUS_SUCCESS = 0,
  CUBLAS_STATUS_NOT_INITIALIZED = 1,
  CUBLAS_STATUS_ALLOC_FAILED = 3,
  CUBLAS_STATUS_INVALID_VALUE = 7,
  CUBLAS_STATUS_ARCH_MISMATCH = 8,
  CUBLAS_STATUS_MAPPING_ERROR = 11,
  CUBLAS_STATUS_EXECUTION_FAILED = 13,
  CUBLAS_STATUS_INTERNAL_ERROR = 14,
  CUBLAS_STATUS_NOT_SUPPORTED = 15,
  CUBLAS_STATUS_LICENSE_ERROR = 16
} cublasStatus_t;

typedef enum { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1, CUBLAS_OP_C = 2, CUBLAS_OP_HERMITAN = 2, CUBLAS_OP_CONJG = 3 } cublasOperation_t;
typedef enum { CUBLAS_FILL_MODE_LOWER = 0, CUBLAS_FILL_MODE_UPPER = 1, CUBLAS_FILL_MODE_FULL = 2 } cublasFillMode_t;
typedef enum { CUBLAS_DIAG_NON_UNIT = 0, CUBLAS_DIAG_UNIT = 1 } cublasDiagType_t;
typedef enum { CUBLAS_SIDE_LEFT = 0, CUBLAS_SIDE_RIGHT = 1 } cublasSideMode_t;
typedef enum { CUBLAS_POINTER_MODE_HOST = 0, CUBLAS_POINTER_MODE_DEVICE = 1 } cublasPointerMode_t;
typedef enum { CUBLAS_ATOMICS_NOT_ALLOWED = 0, CUBLAS_ATOMICS_ALLOWED = 1 } cublasAtomicsMode_t;
typedef enum {
  CUBLAS_DEFAULT_MATH = 0,
  CUBLAS_TENSOR_OP_MATH = 1,
  CUBLAS_PEDANTIC_MATH = 2,
  CUBLAS_TF32_TENSOR_OP_MATH = 3,
  CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION = 16
} cublasMath_t;
typedef enum {
  CUBLAS_COMPUTE_16F = 64,
  CUBLAS_COMPUTE_16F_PEDANTIC = 65,
  CUBLAS_COMPUTE_32F = 68,
  CUBLAS_COMPUTE_32F_PEDANTIC = 69,
  CUBLAS_COMPUTE_32F_FAST_16F = 74,
  CUBLAS_COMPUTE_32F_FAST_16BF = 75,
  CUBLAS_COMPUTE_32F_FAST_TF32 = 77,
  CUBLAS_COMPUTE_64F = 70,
  CUBLAS_COMPUTE_64F_PEDANTIC = 71,
  CUBLAS_COMPUTE_32I = 72,
  CUBLAS_COMPUTE_32I_PEDANTIC = 73
} cublasComputeType_t;
typedef enum {
  CUBLAS_GEMM_DEFAULT = -1,
  CUBLAS_GEMM_DFALT = -1,
  CUBLAS_GEMM_ALGO0 = 0, CUBLAS_GEMM_ALGO1 = 1, CUBLAS_GEMM_ALGO2 = 2, CUBLAS_GEMM_ALGO3 = 3,
  CUBLAS_GEMM_ALGO4 = 4, CUBLAS_GEMM_ALGO5 = 5, CUBLAS_GEMM_ALGO6 = 6, CUBLAS_GEMM_ALGO7 = 7,
  CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99,
  CUBLAS_GEMM_DFALT_TENSOR_OP = 99,
  CUBLAS_GEMM_ALGO0_TENSOR_OP = 100
} cublasGemmAlgo_t;

struct cublasContext {
  sycl::queue *stream = nullptr;  // nullptr: the default stream
  cublasMath_t math = CUBLAS_DEFAULT_MATH;
  cublasPointerMode_t pointer_mode = CUBLAS_POINTER_MODE_HOST;
  cublasAtomicsMode_t atomics = CUBLAS_ATOMICS_NOT_ALLOWED;
  void *workspace = nullptr;
  std::size_t workspace_bytes = 0;
  // internal scratch (gemv split-k partials, out-of-place trmm), ordered on
  // the stream that last used it
  void *scratch = nullptr;
  std::size_t scratch_bytes = 0;
  std::optional<sycl::queue> scratch_q;
  int compute_units = 0;  // cached device query
};
typedef cublasContext *cublasHandle_t;

namespace cu2sycl {
namespace blas {
namespace detail {

/// Compute-type argument: accepts cublasComputeType_t and, for code written
/// against CUDA < 11 (or ggml's `#define CUBLAS_COMPUTE_32F CUDA_R_32F`
/// fallback), the legacy cudaDataType_t spelling.
struct compute_arg {
  int v;
  compute_arg(cublasComputeType_t c) : v((int)c) {}
  compute_arg(cudaDataType_t d) {
    switch (d) {
      case CUDA_R_16F: v = CUBLAS_COMPUTE_16F; break;
      case CUDA_R_32F: v = CUBLAS_COMPUTE_32F; break;
      case CUDA_R_64F: v = CUBLAS_COMPUTE_64F; break;
      case CUDA_R_32I: v = CUBLAS_COMPUTE_32I; break;
      default: v = -1; break;
    }
  }
};

enum class elem : int { f32 = 0, f16 = 1, bf16 = 2, f64 = 3, bad = -1 };

inline elem elem_of(cudaDataType_t t) {
  switch (t) {
    case CUDA_R_32F: return elem::f32;
    case CUDA_R_16F: return elem::f16;
    case CUDA_R_16BF: return elem::bf16;
    case CUDA_R_64F: return elem::f64;
    default: return elem::bad;
  }
}
inline std::size_t elem_size(elem e) {
  switch (e) {
    case elem::f32: return 4;
    case elem::f16: case elem::bf16: return 2;
    case elem::f64: return 8;
    default: return 0;
  }
}

/// alpha / beta: a host value, or a device pointer read inside the kernel
/// (f32 / f16 / bf16 only, so GEMM kernels never need the fp64 aspect).
struct scalar {
  float host = 0.f;
  const void *dev = nullptr;
  elem type = elem::f32;
  float get() const {
    if (!dev) return host;
    switch (type) {
      case elem::f16: return (float)*static_cast<const sycl::half *>(dev);
      case elem::bf16: return (float)*static_cast<const sycl::ext::oneapi::bfloat16 *>(dev);
      default: return *static_cast<const float *>(dev);
    }
  }
};

inline scalar make_scalar(const cublasContext *h, const void *p, elem t) {
  scalar s;
  s.type = t;
  if (h->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
    s.dev = p;
    return s;
  }
  switch (t) {
    case elem::f16: s.host = (float)*static_cast<const sycl::half *>(p); break;
    case elem::bf16: s.host = (float)*static_cast<const sycl::ext::oneapi::bfloat16 *>(p); break;
    default: s.host = *static_cast<const float *>(p); break;
  }
  return s;
}

/// The scalar type cuBLAS expects for alpha/beta under a compute type.
inline elem scalar_type_of(int compute) {
  switch (compute) {
    case CUBLAS_COMPUTE_16F: case CUBLAS_COMPUTE_16F_PEDANTIC: return elem::f16;
    case CUBLAS_COMPUTE_32F: case CUBLAS_COMPUTE_32F_PEDANTIC: case CUBLAS_COMPUTE_32F_FAST_16F:
    case CUBLAS_COMPUTE_32F_FAST_16BF: case CUBLAS_COMPUTE_32F_FAST_TF32: return elem::f32;
    case CUBLAS_COMPUTE_64F: case CUBLAS_COMPUTE_64F_PEDANTIC: return elem::f64;
    default: return elem::bad;  // 32I compute: not implemented
  }
}

/// One operand of a (batched) GEMM: either base + batch * stride, or ptrs[batch].
struct operand {
  const void *base = nullptr;
  long long stride = 0;              // elements
  const void *const *ptrs = nullptr;  // device array of per-batch pointers
};

struct gemm_args {
  cublasOperation_t ta, tb;
  int m, n, k;
  scalar alpha, beta;
  operand a, b, c;
  elem tab, tc;  // element type of A and B; of C
  long long lda, ldb, ldc;
  int batch;
  // cuBLASLt: D (same type and shape as C) when it is not C, and the epilogue
  operand d{};
  long long ldd = 0;
  int epi = 0;                // cublasLtEpilogue_t bits: 2 RELU, 4 BIAS, 32 GELU
  const void *bias = nullptr;  // m entries per batch, bias_stride apart
  elem bias_t = elem::f32;
  long long bias_stride = 0;
};

template <class T>
inline float to_f(T v) { return static_cast<float>(v); }

constexpr int TM = 64, TN = 64, TK = 16, RM = 4, RN = 4;
constexpr int WG = (TM / RM) * (TN / RN);  // 256
static_assert(WG == 256, "tile shape");

// C's element type is a run-time switch in the epilogue (uniform branch), so
// only one kernel per input type is instantiated.
inline float load_c(const void *p, elem t) {
  if (t == elem::f16) return (float)*static_cast<const sycl::half *>(p);
  if (t == elem::bf16) return (float)*static_cast<const sycl::ext::oneapi::bfloat16 *>(p);
  return *static_cast<const float *>(p);
}
inline void store_c(void *p, elem t, float v) {
  if (t == elem::f16) *static_cast<sycl::half *>(p) = sycl::half(v);
  else if (t == elem::bf16) *static_cast<sycl::ext::oneapi::bfloat16 *>(p) = sycl::ext::oneapi::bfloat16(v);
  else *static_cast<float *>(p) = v;
}

/// cuBLASLt epilogue on one output: + bias[i], then RELU or GELU (tanh form)
inline float apply_epi(const gemm_args &a, float v, int i, int bi) {
  if (a.epi & 4) {
    const long long e = i + (long long)bi * a.bias_stride;
    v += load_c(static_cast<const char *>(a.bias) + e * (long long)elem_size(a.bias_t), a.bias_t);
  }
  if (a.epi & 2) v = v > 0.f ? v : 0.f;
  if (a.epi & 32) v = 0.5f * v * (1.f + sycl::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
  return v;
}
/// output pointer of batch entry bi: D when given, else C
inline char *out_ptr(const gemm_args &a, char *C, int bi, long long csz, long long &ldd) {
  if (!a.d.base && !a.d.ptrs) { ldd = a.ldc; return C; }
  ldd = a.ldd;
  return a.d.ptrs ? static_cast<char *>(const_cast<void *>(a.d.ptrs[bi]))
                  : static_cast<char *>(const_cast<void *>(a.d.base)) + (long long)bi * a.d.stride * csz;
}

/// Skinny GEMM (n <= 8, op(A) = A): one work-item per row of C computes all n
/// outputs of the row, walking its row of A down the columns (consecutive
/// work-items read consecutive addresses) against op(B) staged in local
/// memory; work-groups of 32/64/128 items by m, one per row block and batch.
/// A batch of small matrix-vector products otherwise fills a fraction of every
/// 64x64 tile.  ga(bi) / gb(bi): A and B of batch entry bi; st(bi, i, j, acc)
/// applies alpha / beta (and any epilogue) and stores C[i, j].
template <int NB, class TA, class TACC, class GA, class GB, class ST>
inline void launch_skinny(sycl::queue &q, int m, int n, int k, bool tb, long long lda, long long ldb, int batch,
                          GA ga, GB gb, ST st) {
  constexpr int KT = 64;
  const int W = m <= 32 ? 32 : m <= 64 ? 64 : 128;
  const int tiles = (m + W - 1) / W;
  const std::size_t groups = (std::size_t)tiles * batch;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<TACC, 1> Bs(sycl::range<1>(KT * NB), h);
    h.parallel_for(sycl::nd_range<1>(groups * W, W), [=](sycl::nd_item<1> it) {
      const std::size_t grp = it.get_group(0);
      const int lid = (int)it.get_local_id(0);
      const int bi = (int)(grp / tiles), i = (int)(grp % tiles) * W + lid;
      const TA *A = ga(bi);
      const TA *B = gb(bi);
      TACC acc[NB];
#pragma unroll
      for (int c = 0; c < NB; ++c) acc[c] = TACC(0);
      for (int k0 = 0; k0 < k; k0 += KT) {
        for (int e = lid; e < KT * NB; e += W) {
          int ll, jl;
          if (!tb) { jl = e / KT; ll = e % KT; }
          else { ll = e / NB; jl = e % NB; }
          const int l = k0 + ll;
          TACC v = TACC(0);
          if (jl < n && l < k) v = static_cast<TACC>(tb ? B[jl + (long long)l * ldb] : B[l + (long long)jl * ldb]);
          Bs[ll * NB + jl] = v;
        }
        sycl::group_barrier(it.get_group());
        if (i < m) {
          const int le = k - k0 < KT ? k - k0 : KT;
          const TA *Ap = A + i + (long long)k0 * lda;
          for (int ll = 0; ll < le; ++ll) {
            const TACC av = static_cast<TACC>(Ap[(long long)ll * lda]);
#pragma unroll
            for (int c = 0; c < NB; ++c) acc[c] = sycl::fma(av, Bs[ll * NB + c], acc[c]);
          }
        }
        sycl::group_barrier(it.get_group());
      }
      if (i < m)
#pragma unroll
        for (int c = 0; c < NB; ++c)
          if (c < n) st(bi, i, c, acc[c]);
    });
  });
}
/// The skinny kernel for op(A) = A and n <= 8; false: not that shape.
template <class TA, class TACC, class GA, class GB, class ST>
inline bool skinny_gemm(sycl::queue &q, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                        long long lda, long long ldb, int batch, GA ga, GB gb, ST st) {
  if (ta != CUBLAS_OP_N || n > 8) return false;
  const bool t = tb != CUBLAS_OP_N;
  if (n == 1) launch_skinny<1, TA, TACC>(q, m, n, k, t, lda, ldb, batch, ga, gb, st);
  else if (n == 2) launch_skinny<2, TA, TACC>(q, m, n, k, t, lda, ldb, batch, ga, gb, st);
  else if (n <= 4) launch_skinny<4, TA, TACC>(q, m, n, k, t, lda, ldb, batch, ga, gb, st);
  else launch_skinny<8, TA, TACC>(q, m, n, k, t, lda, ldb, batch, ga, gb, st);
  return true;
}
/// gemm_args (16/32-bit A and B, float accumulation) through the skinny kernel.
template <class TAB>
inline bool skinny_gemm_args(sycl::queue &q, const gemm_args &g) {
  const gemm_args a = g;
  auto ga = [a](int bi) {
    return a.a.ptrs ? static_cast<const TAB *>(a.a.ptrs[bi]) : static_cast<const TAB *>(a.a.base) + (long long)bi * a.a.stride;
  };
  auto gb = [a](int bi) {
    return a.b.ptrs ? static_cast<const TAB *>(a.b.ptrs[bi]) : static_cast<const TAB *>(a.b.base) + (long long)bi * a.b.stride;
  };
  auto st = [a](int bi, int i, int j, float acc) {
    const elem tc = a.tc;
    const long long csz = tc == elem::f32 ? 4 : 2;
    char *C = a.c.ptrs ? static_cast<char *>(const_cast<void *>(a.c.ptrs[bi]))
                       : static_cast<char *>(const_cast<void *>(a.c.base)) + (long long)bi * a.c.stride * csz;
    long long ldd;
    char *D = out_ptr(a, C, bi, csz, ldd);
    float v = a.alpha.get() * acc;
    const float beta = a.beta.get();
    if (beta != 0.f) v = sycl::fma(beta, load_c(C + (i + (long long)j * a.ldc) * csz, tc), v);
    if (a.epi) v = apply_epi(a, v, i, bi);
    store_c(D + (i + (long long)j * ldd) * csz, tc, v);
  };
  return skinny_gemm<TAB, float>(q, a.ta, a.tb, a.m, a.n, a.k, a.lda, a.ldb, a.batch, ga, gb, st);
}

template <class TAB>
struct gemm_kernel;

template <class TAB>
inline void launch_gemm(sycl::queue &q, const gemm_args &g) {
  const int tiles_m = (g.m + TM - 1) / TM, tiles_n = (g.n + TN - 1) / TN;
  const std::size_t groups = (std::size_t)tiles_m * tiles_n * g.batch;
  const gemm_args a = g;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 2> As(sycl::range<2>(TK, TM + 1), h);
    sycl::local_accessor<float, 2> Bs(sycl::range<2>(TK, TN + 1), h);
    h.parallel_for<gemm_kernel<TAB>>(
        sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) {
          const std::size_t grp = it.get_group(0);
          const int tm = (int)(grp % tiles_m);
          const int tn = (int)((grp / tiles_m) % tiles_n);
          const int bi = (int)(grp / ((std::size_t)tiles_m * tiles_n));
          const int lid = (int)it.get_local_id(0);
          const int tx = lid % (TM / RM), ty = lid / (TM / RM);
          const TAB *A = a.a.ptrs ? static_cast<const TAB *>(a.a.ptrs[bi])
                                  : static_cast<const TAB *>(a.a.base) + (long long)bi * a.a.stride;
          const TAB *B = a.b.ptrs ? static_cast<const TAB *>(a.b.ptrs[bi])
                                  : static_cast<const TAB *>(a.b.base) + (long long)bi * a.b.stride;
          const elem tc = a.tc;
          const long long csz = tc == elem::f32 ? 4 : 2;
          char *C = a.c.ptrs ? static_cast<char *>(const_cast<void *>(a.c.ptrs[bi]))
                             : static_cast<char *>(const_cast<void *>(a.c.base)) + (long long)bi * a.c.stride * csz;
          long long ldd;
          char *D = out_ptr(a, C, bi, csz, ldd);
          const int m0 = tm * TM, n0 = tn * TN;
          const bool ta = a.ta != CUBLAS_OP_N, tb = a.tb != CUBLAS_OP_N;
          float acc[RM][RN];
#pragma unroll
          for (int r = 0; r < RM; ++r)
#pragma unroll
            for (int c = 0; c < RN; ++c) acc[r][c] = 0.f;

          for (int k0 = 0; k0 < a.k; k0 += TK) {
            // stage op(A)[m0:m0+TM, k0:k0+TK] -> As[l][i]; consecutive items
            // read consecutive addresses for both transposes
#pragma unroll
            for (int q4 = 0; q4 < (TM * TK) / WG; ++q4) {
              const int e = lid + q4 * WG;
              int il, ll;
              if (!ta) { il = e % TM; ll = e / TM; }
              else { ll = e % TK; il = e / TK; }
              const int i = m0 + il, l = k0 + ll;
              float v = 0.f;
              if (i < a.m && l < a.k)
                v = to_f(ta ? A[l + (long long)i * a.lda] : A[i + (long long)l * a.lda]);
              As[ll][il] = v;
            }
            // stage op(B)[k0:k0+TK, n0:n0+TN] -> Bs[l][j]
#pragma unroll
            for (int q4 = 0; q4 < (TN * TK) / WG; ++q4) {
              const int e = lid + q4 * WG;
              int jl, ll;
              if (!tb) { ll = e % TK; jl = e / TK; }
              else { jl = e % TN; ll = e / TN; }
              const int j = n0 + jl, l = k0 + ll;
              float v = 0.f;
              if (j < a.n && l < a.k)
                v = to_f(tb ? B[j + (long long)l * a.ldb] : B[l + (long long)j * a.ldb]);
              Bs[ll][jl] = v;
            }
            sycl::group_barrier(it.get_group());
#pragma unroll
            for (int l = 0; l < TK; ++l) {
              float av[RM], bv[RN];
#pragma unroll
              for (int r = 0; r < RM; ++r) av[r] = As[l][tx + r * (TM / RM)];
#pragma unroll
              for (int c = 0; c < RN; ++c) bv[c] = Bs[l][ty + c * (TN / RN)];
#pragma unroll
              for (int r = 0; r < RM; ++r)
#pragma unroll
                for (int c = 0; c < RN; ++c) acc[r][c] = sycl::fma(av[r], bv[c], acc[r][c]);
            }
            sycl::group_barrier(it.get_group());
          }
          const float alpha = a.alpha.get(), beta = a.beta.get();
#pragma unroll
          for (int c = 0; c < RN; ++c) {
            const int j = n0 + ty + c * (TN / RN);
            if (j >= a.n) continue;
#pragma unroll
            for (int r = 0; r < RM; ++r) {
              const int i = m0 + tx + r * (TM / RM);
              if (i >= a.m) continue;
              char *p = C + (i + (long long)j * a.ldc) * csz;
              float v = alpha * acc[r][c];
              if (beta != 0.f) v = sycl::fma(beta, load_c(p, tc), v);  // C is not read when beta == 0
              if (a.epi) v = apply_epi(a, v, i, bi);
              store_c(D + (i + (long long)j * ldd) * csz, tc, v);
            }
          }
        });
  });
}


// ---------------------------------------------------------------------------
// tensor-core GEMM (joint_matrix, NVPTX only)

#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__) && defined(__SYCL_CUDA_ARCH__)
#define CU2SYCL_BLAS_DEV_ARCH __SYCL_CUDA_ARCH__
#else
#define CU2SYCL_BLAS_DEV_ARCH 0
#endif
// reqd_sub_group_size(32) only where the tensor-core body exists, so other
// device compilers never see a sub-group size they may not support
#if defined(__SYCL_DEVICE_ONLY__) && !defined(__NVPTX__)
#define CU2SYCL_BLAS_SG32
#else
#define CU2SYCL_BLAS_SG32 [[sycl::reqd_sub_group_size(32)]]
#endif

template <class TAB>
constexpr int tc_min_arch() { return std::is_same<TAB, sycl::half>::value ? 700 : 800; }

struct tc_probe_kernel;

/// __SYCL_CUDA_ARCH__ the device code was compiled for (0: not NVPTX, or
/// CU2SYCL_BLAS_TC=0).  Probed once per process with a one-item kernel.
inline int tc_arch(sycl::queue &q) {
  static int arch = -1;
  if (arch >= 0) return arch;
  int a = 0;
  const char *env = std::getenv("CU2SYCL_BLAS_TC");
  if (!(env && env[0] == '0') && q.get_device().get_backend() == sycl::backend::ext_oneapi_cuda) {
    CU2SYCL_TRY {
      int *d = sycl::malloc_device<int>(1, q);
      if (d) {
        q.single_task<tc_probe_kernel>([=]() { *d = CU2SYCL_BLAS_DEV_ARCH; }).wait();
        q.memcpy(&a, d, sizeof(int)).wait();
        sycl::free(d, q);
      }
    } CU2SYCL_CATCH(const sycl::exception & cu2sycl_unused_e_) {
      a = 0;
    }
  }
  arch = a;
  return arch;
}

constexpr int TC_BK = 32, TC_LD = TC_BK + 8;  // LD: 80-byte rows
constexpr int TC_WG = 128;                     // 4 sub-groups of 32, 2 x 2 over the tile

struct alignas(32) tc_chunk { std::uint32_t w[8]; };
using tc_vec = sycl::vec<std::uint32_t, 4>;  // 8 x 16-bit elements

template <class TAB, int FM, int FN>
struct gemm_tc_kernel;

/// One 8-element k-run of op(X)[row, l0 : l0+8], for a k-contiguous operand
/// (transposed A, non-transposed B) or a strided one; out-of-range elements are 0.
template <class TAB>
inline tc_vec tc_load8(const TAB *X, long long ld, bool kcontig, bool vec_ok, int row, int nrows, int l0,
                       int k) {
  if (row < nrows && kcontig && vec_ok && l0 + 8 <= k)
    return *reinterpret_cast<const tc_vec *>(X + (long long)row * ld + l0);
  TAB e[8];
#pragma unroll
  for (int x = 0; x < 8; ++x) {
    const int l = l0 + x;
    e[x] = TAB(0.f);
    if (row < nrows && l < k) e[x] = kcontig ? X[(long long)row * ld + l] : X[row + (long long)l * ld];
  }
  tc_vec v;
  std::memcpy(&v, e, sizeof(v));
  return v;
}

/// FM x FN 16x16 fragments per sub-group: a (32 FM) x (32 FN) tile per work-group.
template <class TAB, int FM, int FN>
inline void launch_gemm_tc(sycl::queue &q, const gemm_args &g) {
  constexpr int TC_BM = 32 * FM, TC_BN = 32 * FN;
  constexpr int RA = TC_BM * TC_BK / 8 / TC_WG, RB = TC_BN * TC_BK / 8 / TC_WG;  // 8-element runs per item
  const int tiles_m = (g.m + TC_BM - 1) / TC_BM, tiles_n = (g.n + TC_BN - 1) / TC_BN;
  const std::size_t groups = (std::size_t)tiles_m * tiles_n * g.batch;
  const gemm_args a = g;
  q.submit([&](sycl::handler &h) {
    // A tile [BM][LD], B tile [BN][LD] (both k-contiguous), 4 x 16x16 f32 scratch
    constexpr int ab_chunks = (TC_BM + TC_BN) * TC_LD * 2 / 32;
    sycl::local_accessor<tc_chunk, 1> smem(sycl::range<1>(ab_chunks + 4 * 256 * 4 / 32), h);
    h.parallel_for<gemm_tc_kernel<TAB, FM, FN>>(
        sycl::nd_range<1>(groups * TC_WG, TC_WG),
        [a, smem, tiles_m, tiles_n](sycl::nd_item<1> it) CU2SYCL_BLAS_SG32 {
#if CU2SYCL_BLAS_DEV_ARCH >= 700
          if constexpr (CU2SYCL_BLAS_DEV_ARCH >= tc_min_arch<TAB>()) {
            namespace jm = sycl::ext::oneapi::experimental::matrix;
            using sycl::access::address_space;
            using sycl::access::decorated;
            const std::size_t grp = it.get_group(0);
            const int tm = (int)(grp % tiles_m);
            const int tn = (int)((grp / tiles_m) % tiles_n);
            const int bi = (int)(grp / ((std::size_t)tiles_m * tiles_n));
            const int lid = (int)it.get_local_id(0);
            sycl::sub_group sg = it.get_sub_group();
            const int sgid = (int)sg.get_group_linear_id(), lane = (int)sg.get_local_linear_id();
            const int wm = sgid % 2, wn = sgid / 2;  // (16 FM) x (16 FN) sub-tile per sub-group
            const TAB *A = a.a.ptrs ? static_cast<const TAB *>(a.a.ptrs[bi])
                                    : static_cast<const TAB *>(a.a.base) + (long long)bi * a.a.stride;
            const TAB *B = a.b.ptrs ? static_cast<const TAB *>(a.b.ptrs[bi])
                                    : static_cast<const TAB *>(a.b.base) + (long long)bi * a.b.stride;
            const elem tc = a.tc;
            const long long csz = tc == elem::f32 ? 4 : 2;
            char *C = a.c.ptrs ? static_cast<char *>(const_cast<void *>(a.c.ptrs[bi]))
                               : static_cast<char *>(const_cast<void *>(a.c.base)) + (long long)bi * a.c.stride * csz;
            long long ldd;
            char *D = out_ptr(a, C, bi, csz, ldd);
            const int m0 = tm * TC_BM, n0 = tn * TC_BN;
            // op(A)[i, l] is k-contiguous when A is transposed; op(B)[l, j] when B is not
            const bool ka = a.ta != CUBLAS_OP_N, kb = a.tb == CUBLAS_OP_N;
            const bool va = ka && a.lda % 8 == 0 && ((std::uintptr_t)A & 15) == 0;
            const bool vb = kb && a.ldb % 8 == 0 && ((std::uintptr_t)B & 15) == 0;
            const int rm = a.m - m0, rn = a.n - n0;

            TAB *As = reinterpret_cast<TAB *>(&smem[0]);
            TAB *Bs = As + TC_BM * TC_LD;
            float *Cs = reinterpret_cast<float *>(Bs + TC_BN * TC_LD) + sgid * 256;
            const TAB *Ag = A + (ka ? (long long)m0 * a.lda : (long long)m0);
            const TAB *Bg = B + (kb ? (long long)n0 * a.ldb : (long long)n0);

            // each item stages two 8-element runs of A and two of B per k slice
            tc_vec ra[RA], rb[RB];
            auto fetch = [&](int k0) {
#pragma unroll
              for (int v = 0; v < RA; ++v) {
                const int e = lid + v * TC_WG, row = e / (TC_BK / 8), kv = (e % (TC_BK / 8)) * 8;
                ra[v] = tc_load8(Ag, a.lda, ka, va, row, rm, k0 + kv, a.k);
              }
#pragma unroll
              for (int v = 0; v < RB; ++v) {
                const int e = lid + v * TC_WG, row = e / (TC_BK / 8), kv = (e % (TC_BK / 8)) * 8;
                rb[v] = tc_load8(Bg, a.ldb, kb, vb, row, rn, k0 + kv, a.k);
              }
            };
            jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 16, 16> acc[FM][FN];
#pragma unroll
            for (int i = 0; i < FM; ++i)
#pragma unroll
              for (int j = 0; j < FN; ++j) jm::joint_matrix_fill(sg, acc[i][j], 0.0f);

            fetch(0);
            for (int k0 = 0; k0 < a.k; k0 += TC_BK) {
              sycl::group_barrier(it.get_group());
#pragma unroll
              for (int v = 0; v < RA; ++v) {
                const int e = lid + v * TC_WG, row = e / (TC_BK / 8), kv = (e % (TC_BK / 8)) * 8;
                *reinterpret_cast<tc_vec *>(As + row * TC_LD + kv) = ra[v];
              }
#pragma unroll
              for (int v = 0; v < RB; ++v) {
                const int e = lid + v * TC_WG, row = e / (TC_BK / 8), kv = (e % (TC_BK / 8)) * 8;
                *reinterpret_cast<tc_vec *>(Bs + row * TC_LD + kv) = rb[v];
              }
              sycl::group_barrier(it.get_group());
              if (k0 + TC_BK < a.k) fetch(k0 + TC_BK);  // global latency overlaps the MMAs
#pragma unroll
              for (int kk = 0; kk < TC_BK; kk += 16) {
                jm::joint_matrix<sycl::sub_group, TAB, jm::use::a, 16, 16, jm::layout::row_major> fa[FM];
                jm::joint_matrix<sycl::sub_group, TAB, jm::use::b, 16, 16, jm::layout::col_major> fb[FN];
#pragma unroll
                for (int i = 0; i < FM; ++i)
                  jm::joint_matrix_load(
                      sg, fa[i],
                      sycl::address_space_cast<address_space::local_space, decorated::no>(
                          As + (wm * TC_BM / 2 + i * 16) * TC_LD + kk),
                      TC_LD);
#pragma unroll
                for (int j = 0; j < FN; ++j)
                  jm::joint_matrix_load(
                      sg, fb[j],
                      sycl::address_space_cast<address_space::local_space, decorated::no>(
                          Bs + (wn * TC_BN / 2 + j * 16) * TC_LD + kk),
                      TC_LD);
#pragma unroll
                for (int i = 0; i < FM; ++i)
#pragma unroll
                  for (int j = 0; j < FN; ++j) jm::joint_matrix_mad(sg, acc[i][j], fa[i], fb[j], acc[i][j]);
              }
            }

            // epilogue: one fragment at a time through the sub-group's scratch,
            // 16 lanes per C column (C is column-major, rows contiguous)
            const float alpha = a.alpha.get(), beta = a.beta.get();
#pragma unroll
            for (int i = 0; i < FM; ++i)
#pragma unroll
              for (int j = 0; j < FN; ++j) {
                jm::joint_matrix_store(
                    sg, acc[i][j],
                    sycl::address_space_cast<address_space::local_space, decorated::no>(Cs), 16,
                    jm::layout::row_major);
                sycl::group_barrier(sg);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                  const int e = lane + 32 * t, r = e % 16, c = e / 16;
                  const int gi = m0 + wm * TC_BM / 2 + i * 16 + r, gj = n0 + wn * TC_BN / 2 + j * 16 + c;
                  if (gi < a.m && gj < a.n) {
                    char *p = C + (gi + (long long)gj * a.ldc) * csz;
                    float v = alpha * Cs[r * 16 + c];
                    if (beta != 0.f) v = sycl::fma(beta, load_c(p, tc), v);
                    if (a.epi) v = apply_epi(a, v, gi, bi);
                    store_c(D + (gi + (long long)gj * ldd) * csz, tc, v);
                  }
                }
                sycl::group_barrier(sg);
              }
          }
#endif
        });
  });
}


/// 64x128 tiles (2x4 fragments per sub-group: half the local-memory fragment
/// loads per MMA) when there are enough of them to give every compute unit
/// work, else 64x64.
template <class TAB>
inline void launch_gemm_tc_auto(sycl::queue &q, const gemm_args &g) {
  static const std::size_t cus = q.get_device().get_info<sycl::info::device::max_compute_units>();
  const std::size_t wide = (std::size_t)((g.m + 63) / 64) * ((g.n + 127) / 128) * g.batch;
  if (g.n > 64 && wide >= cus) launch_gemm_tc<TAB, 2, 4>(q, g);
  else launch_gemm_tc<TAB, 2, 2>(q, g);
}

#ifdef CU2SYCL_BLAS_LIB_NS
inline bool blas_lib_enabled() {
  static const bool on = [] {
    const char *e = std::getenv("CU2SYCL_BLAS_LIB");
    return !(e && e[0] == '0');
  }();
  return on;
}
inline CU2SYCL_BLAS_LIB_NS::transpose lib_op(cublasOperation_t t) {
  return t == CUBLAS_OP_N ? CU2SYCL_BLAS_LIB_NS::transpose::nontrans
         : t == CUBLAS_OP_T ? CU2SYCL_BLAS_LIB_NS::transpose::trans
                            : CU2SYCL_BLAS_LIB_NS::transpose::conjtrans;
}
template <class TA, class TC, class TS>
inline void lib_gemm(sycl::queue &q, const gemm_args &g) {
  namespace cm = CU2SYCL_BLAS_LIB_NS::blas::column_major;
  const TA *a = static_cast<const TA *>(g.a.base), *b = static_cast<const TA *>(g.b.base);
  TC *c = static_cast<TC *>(const_cast<void *>(g.c.base));
  // gemm_batch requires stride_c >= ldc * n, also for a single matrix
  if (g.batch == 1)
    cm::gemm(q, lib_op(g.ta), lib_op(g.tb), g.m, g.n, g.k, TS(g.alpha.host), a, g.lda, b, g.ldb, TS(g.beta.host), c,
             g.ldc);
  else
    cm::gemm_batch(q, lib_op(g.ta), lib_op(g.tb), g.m, g.n, g.k, TS(g.alpha.host), a, g.lda, g.a.stride, b, g.ldb,
                   g.b.stride, TS(g.beta.host), c, g.ldc, g.c.stride, g.batch);
}
/// The library's GEMM where it covers the call; false: use the kernels.
inline bool try_lib_gemm(sycl::queue &q, const gemm_args &g) {
  if (!blas_lib_enabled() || g.alpha.dev || g.beta.dev || g.a.ptrs || g.b.ptrs || g.c.ptrs) return false;
  // cuBLASLt: a separate D or an epilogue stays with the kernels
  if (g.d.base || g.d.ptrs || g.epi) return false;
  // batches of C that overlap (cuBLAS leaves the result undefined; the kernels keep a defined one)
  if (g.batch > 1 && g.c.stride < g.ldc * (long long)g.n) return false;
  // and the library's own stride rule for A and B (no broadcast stride 0)
  if (g.batch > 1 && (g.a.stride < g.lda * (long long)(g.ta == CUBLAS_OP_N ? g.k : g.m) ||
                      g.b.stride < g.ldb * (long long)(g.tb == CUBLAS_OP_N ? g.n : g.k)))
    return false;
  using half = sycl::half;
  using bf16 = sycl::ext::oneapi::bfloat16;
  if (g.tab == elem::f32 && g.tc == elem::f32) lib_gemm<float, float, float>(q, g);
  else if (g.tab == elem::f16 && g.tc == elem::f16 && g.alpha.type == elem::f16) lib_gemm<half, half, half>(q, g);
  else if (g.tab == elem::f16 && g.tc == elem::f16) lib_gemm<half, half, float>(q, g);
  else if (g.tab == elem::f16 && g.tc == elem::f32) lib_gemm<half, float, float>(q, g);
  else if (g.tab == elem::bf16 && g.tc == elem::f32) lib_gemm<bf16, float, float>(q, g);
  else return false;
  return true;
}
#endif

// ---------------------------------------------------------------------------
// FP32 GEMM, register-blocked: a BM x BN block tile per work-group, 8 x 8
// outputs per work-item (two 4-row by two 4-column float4 sub-blocks, so the
// local-memory reads are float4), BK = 8 deep k slices double-buffered in
// local memory with the next slice prefetched into registers, and float4
// global loads along the contiguous dimension when alignment allows.
// ---------------------------------------------------------------------------
template <int BM, int BN, bool TA, bool TB>
struct sgemm_kernel;

template <int BM, int BN, bool TA, bool TB>
inline void launch_sgemm_rb(sycl::queue &q, const gemm_args &g, bool vec_a, bool vec_b) {
  constexpr int BK = 8, NT = (BM / 8) * (BN / 8);
  constexpr int LA = BM * BK / 4 / NT, LB = BN * BK / 4 / NT;  // float4 groups per work-item
  static_assert(LA >= 1 && LB >= 1 && LA * NT * 4 == BM * BK && LB * NT * 4 == BN * BK, "tile shape");
  const int tiles_m = (g.m + BM - 1) / BM, tiles_n = (g.n + BN - 1) / BN;
  const std::size_t groups = (std::size_t)tiles_m * tiles_n * g.batch;
  const gemm_args a = g;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> As(sycl::range<1>(2 * BK * BM), h);
    sycl::local_accessor<float, 1> Bs(sycl::range<1>(2 * BK * BN), h);
    h.parallel_for<sgemm_kernel<BM, BN, TA, TB>>(
        sycl::nd_range<1>(groups * NT, NT), [=](sycl::nd_item<1> it) {
          const std::size_t grp = it.get_group(0);
          const int tm = (int)(grp % tiles_m);
          const int tn = (int)((grp / tiles_m) % tiles_n);
          const int bi = (int)(grp / ((std::size_t)tiles_m * tiles_n));
          const int lid = (int)it.get_local_id(0);
          const int tx = lid % (BM / 8), ty = lid / (BM / 8);
          const float *A = a.a.ptrs ? static_cast<const float *>(a.a.ptrs[bi])
                                    : static_cast<const float *>(a.a.base) + (long long)bi * a.a.stride;
          const float *B = a.b.ptrs ? static_cast<const float *>(a.b.ptrs[bi])
                                    : static_cast<const float *>(a.b.base) + (long long)bi * a.b.stride;
          const int m0 = tm * BM, n0 = tn * BN, M = a.m, N = a.n, K = a.k;
          const long long lda = a.lda, ldb = a.ldb;
          float *as = &As[0], *bs = &Bs[0];
          sycl::float4 ra[LA], rb[LB];

          // op(A)[m0 + i, k0 + l] -> registers (group e: 4 consecutive elements
          // along A's contiguous dimension)
          auto load_a = [&](int k0) {
#pragma unroll
            for (int u = 0; u < LA; ++u) {
              const int e = lid + u * NT;
              int i, l;
              if constexpr (!TA) { l = e / (BM / 4); i = (e % (BM / 4)) * 4; }   // contiguous in i
              else { i = e / (BK / 4); l = (e % (BK / 4)) * 4; }                 // contiguous in l
              const int gi = m0 + i, gl = k0 + l;
              sycl::float4 v(0.f);
              if constexpr (!TA) {
                const float *p = A + gi + (long long)gl * lda;
                if (gl < K) {
                  if (vec_a && gi + 3 < M) v = *reinterpret_cast<const sycl::float4 *>(p);
                  else
                    for (int c = 0; c < 4; ++c) if (gi + c < M) v[c] = p[c];
                }
              } else {
                const float *p = A + gl + (long long)gi * lda;
                if (gi < M) {
                  if (vec_a && gl + 3 < K) v = *reinterpret_cast<const sycl::float4 *>(p);
                  else
                    for (int c = 0; c < 4; ++c) if (gl + c < K) v[c] = p[c];
                }
              }
              ra[u] = v;
            }
          };
          auto load_b = [&](int k0) {
#pragma unroll
            for (int u = 0; u < LB; ++u) {
              const int e = lid + u * NT;
              int j, l;
              if constexpr (!TB) { j = e / (BK / 4); l = (e % (BK / 4)) * 4; }   // contiguous in l
              else { l = e / (BN / 4); j = (e % (BN / 4)) * 4; }                 // contiguous in j
              const int gj = n0 + j, gl = k0 + l;
              sycl::float4 v(0.f);
              if constexpr (!TB) {
                const float *p = B + gl + (long long)gj * ldb;
                if (gj < N) {
                  if (vec_b && gl + 3 < K) v = *reinterpret_cast<const sycl::float4 *>(p);
                  else
                    for (int c = 0; c < 4; ++c) if (gl + c < K) v[c] = p[c];
                }
              } else {
                const float *p = B + gj + (long long)gl * ldb;
                if (gl < K) {
                  if (vec_b && gj + 3 < N) v = *reinterpret_cast<const sycl::float4 *>(p);
                  else
                    for (int c = 0; c < 4; ++c) if (gj + c < N) v[c] = p[c];
                }
              }
              rb[u] = v;
            }
          };
          // registers -> local slice buf: As[buf][l][i], Bs[buf][l][j]
          auto store = [&](int buf) {
            float *sa = as + buf * BK * BM, *sb = bs + buf * BK * BN;
#pragma unroll
            for (int u = 0; u < LA; ++u) {
              const int e = lid + u * NT;
              if constexpr (!TA) {
                const int l = e / (BM / 4), i = (e % (BM / 4)) * 4;
                *reinterpret_cast<sycl::float4 *>(sa + l * BM + i) = ra[u];
              } else {
                const int i = e / (BK / 4), l = (e % (BK / 4)) * 4;
                for (int c = 0; c < 4; ++c) sa[(l + c) * BM + i] = ra[u][c];
              }
            }
#pragma unroll
            for (int u = 0; u < LB; ++u) {
              const int e = lid + u * NT;
              if constexpr (!TB) {
                const int j = e / (BK / 4), l = (e % (BK / 4)) * 4;
                for (int c = 0; c < 4; ++c) sb[(l + c) * BN + j] = rb[u][c];
              } else {
                const int l = e / (BN / 4), j = (e % (BN / 4)) * 4;
                *reinterpret_cast<sycl::float4 *>(sb + l * BN + j) = rb[u];
              }
            }
          };

          float acc[8][8];
#pragma unroll
          for (int r = 0; r < 8; ++r)
#pragma unroll
            for (int c = 0; c < 8; ++c) acc[r][c] = 0.f;

          load_a(0);
          load_b(0);
          store(0);
          sycl::group_barrier(it.get_group());
          int buf = 0;
          for (int k0 = 0; k0 < K; k0 += BK) {
            const bool more = k0 + BK < K;
            if (more) {
              load_a(k0 + BK);
              load_b(k0 + BK);
            }
            const float *sa = as + buf * BK * BM, *sb = bs + buf * BK * BN;
#pragma unroll
            for (int l = 0; l < BK; ++l) {
              const sycl::float4 a0 = *reinterpret_cast<const sycl::float4 *>(sa + l * BM + tx * 4);
              const sycl::float4 a1 = *reinterpret_cast<const sycl::float4 *>(sa + l * BM + BM / 2 + tx * 4);
              const sycl::float4 b0 = *reinterpret_cast<const sycl::float4 *>(sb + l * BN + ty * 4);
              const sycl::float4 b1 = *reinterpret_cast<const sycl::float4 *>(sb + l * BN + BN / 2 + ty * 4);
              const float av[8] = {a0[0], a0[1], a0[2], a0[3], a1[0], a1[1], a1[2], a1[3]};
              const float bv[8] = {b0[0], b0[1], b0[2], b0[3], b1[0], b1[1], b1[2], b1[3]};
#pragma unroll
              for (int r = 0; r < 8; ++r)
#pragma unroll
                for (int c = 0; c < 8; ++c) acc[r][c] = sycl::fma(av[r], bv[c], acc[r][c]);
            }
            if (more) store(buf ^ 1);
            sycl::group_barrier(it.get_group());
            buf ^= 1;
          }

          const elem tc = a.tc;
          const long long csz = tc == elem::f32 ? 4 : 2;
          char *C = a.c.ptrs ? static_cast<char *>(const_cast<void *>(a.c.ptrs[bi]))
                             : static_cast<char *>(const_cast<void *>(a.c.base)) + (long long)bi * a.c.stride * csz;
          long long ldd;
          char *D = out_ptr(a, C, bi, csz, ldd);
          const float alpha = a.alpha.get(), beta = a.beta.get();
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            const int j = n0 + (c < 4 ? ty * 4 + c : BN / 2 + ty * 4 + c - 4);
            if (j >= N) continue;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
              const int i = m0 + (r < 4 ? tx * 4 + r : BM / 2 + tx * 4 + r - 4);
              if (i >= M) continue;
              float v = alpha * acc[r][c];
              if (beta != 0.f) v = sycl::fma(beta, load_c(C + (i + (long long)j * a.ldc) * csz, tc), v);
              if (a.epi) v = apply_epi(a, v, i, bi);
              store_c(D + (i + (long long)j * ldd) * csz, tc, v);
            }
          }
        });
  });
}

/// float A and B: the register-blocked kernel, with the block tile chosen so
/// that the grid covers the device (128 x 128 tiles once there are enough).
inline void launch_sgemm(sycl::queue &q, const gemm_args &g) {
  static const long long cus = (long long)q.get_device().get_info<sycl::info::device::max_compute_units>();
  auto aligned = [](const operand &o, long long ld) {
    if (ld % 4) return false;
    if (o.ptrs) return false;   // per-batch pointers: alignment unknown on the host
    return (reinterpret_cast<std::uintptr_t>(o.base) % 16) == 0 && (o.stride % 4) == 0;
  };
  const bool va = aligned(g.a, g.lda), vb = aligned(g.b, g.ldb);
  const bool ta = g.ta != CUBLAS_OP_N, tb = g.tb != CUBLAS_OP_N;
  const long long t128 = (long long)((g.m + 127) / 128) * ((g.n + 127) / 128) * g.batch;
  const long long t64 = (long long)((g.m + 127) / 128) * ((g.n + 63) / 64) * g.batch;
  auto go = [&](auto bm, auto bn) {
    constexpr int BM = decltype(bm)::value, BN = decltype(bn)::value;
    if (!ta && !tb) launch_sgemm_rb<BM, BN, false, false>(q, g, va, vb);
    else if (!ta && tb) launch_sgemm_rb<BM, BN, false, true>(q, g, va, vb);
    else if (ta && !tb) launch_sgemm_rb<BM, BN, true, false>(q, g, va, vb);
    else launch_sgemm_rb<BM, BN, true, true>(q, g, va, vb);
  };
  using I128 = std::integral_constant<int, 128>;
  using I64 = std::integral_constant<int, 64>;
  if (t128 >= 2 * cus) go(I128{}, I128{});
  else if (t64 >= 2 * cus) go(I128{}, I64{});
  else go(I64{}, I64{});
}

/// The single GEMM backend entry point (the oneMath seam).
inline cublasStatus_t gemm(cublasContext *h, const gemm_args &g) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (g.m < 0 || g.n < 0 || g.k < 0 || g.batch < 0) return CUBLAS_STATUS_INVALID_VALUE;
  if (g.ta > CUBLAS_OP_C || g.tb > CUBLAS_OP_C) return CUBLAS_STATUS_INVALID_VALUE;
  const long long rows_a = g.ta == CUBLAS_OP_N ? g.m : g.k;
  const long long rows_b = g.tb == CUBLAS_OP_N ? g.k : g.n;
  if (g.lda < (rows_a > 1 ? rows_a : 1) || g.ldb < (rows_b > 1 ? rows_b : 1) ||
      g.ldc < (g.m > 1 ? g.m : 1) || ((g.d.base || g.d.ptrs) && g.ldd < (g.m > 1 ? g.m : 1)))
    return CUBLAS_STATUS_INVALID_VALUE;
  if (g.alpha.type == elem::bad) return CUBLAS_STATUS_NOT_SUPPORTED;
  if (g.tc != elem::f32 && g.tc != elem::f16 && g.tc != elem::bf16) return CUBLAS_STATUS_NOT_SUPPORTED;
  if (g.m == 0 || g.n == 0 || g.batch == 0) return CUBLAS_STATUS_SUCCESS;
  CU2SYCL_TRY {
    sycl::queue &q = cu2sycl::stream(h->stream);
#ifdef CU2SYCL_BLAS_LIB_NS
    if (try_lib_gemm(q, g)) return CUBLAS_STATUS_SUCCESS;
#endif
    if (g.tab == elem::f32 && skinny_gemm_args<float>(q, g)) return CUBLAS_STATUS_SUCCESS;
    if (g.tab == elem::f16 && skinny_gemm_args<sycl::half>(q, g)) return CUBLAS_STATUS_SUCCESS;
    if (g.tab == elem::bf16 && skinny_gemm_args<sycl::ext::oneapi::bfloat16>(q, g)) return CUBLAS_STATUS_SUCCESS;
    switch (g.tab) {
      case elem::f32: launch_sgemm(q, g); return CUBLAS_STATUS_SUCCESS;
      case elem::f16:
        if (tc_arch(q) >= tc_min_arch<sycl::half>()) launch_gemm_tc_auto<sycl::half>(q, g);
        else launch_gemm<sycl::half>(q, g);
        return CUBLAS_STATUS_SUCCESS;
      case elem::bf16:
        if (tc_arch(q) >= tc_min_arch<sycl::ext::oneapi::bfloat16>())
          launch_gemm_tc_auto<sycl::ext::oneapi::bfloat16>(q, g);
        else launch_gemm<sycl::ext::oneapi::bfloat16>(q, g);
        return CUBLAS_STATUS_SUCCESS;
      default: return CUBLAS_STATUS_NOT_SUPPORTED;
    }
  } CU2SYCL_CATCH(const std::exception & cu2sycl_unused_e_) {  // sycl::exception, or the BLAS library's
    return CUBLAS_STATUS_EXECUTION_FAILED;
  }
}

/// Double GEMM (A, B, C and the scalars all double): defined in
/// cublas_level12.hpp, which cublas.hpp includes at its end.
inline cublasStatus_t gemm_f64(cublasContext *h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                               const void *alpha, operand A, long long lda, operand B, long long ldb,
                               const void *beta, operand C, long long ldc, int batch);

inline cublasStatus_t gemm_ex(cublasContext *h, cublasOperation_t ta, cublasOperation_t tb, int m, int n,
                              int k, const void *alpha, operand A, cudaDataType_t Atype, long long lda,
                              operand B, cudaDataType_t Btype, long long ldb, const void *beta, operand C,
                              cudaDataType_t Ctype, long long ldc, int batch, compute_arg compute) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (!alpha || !beta) return CUBLAS_STATUS_INVALID_VALUE;
  const elem ta_ = elem_of(Atype), tb_ = elem_of(Btype), tc_ = elem_of(Ctype);
  const elem st = scalar_type_of(compute.v);
  // cuBLAS: CUBLAS_COMPUTE_64F takes CUDA_R_64F A, B and C (and double alpha / beta)
  if (st == elem::f64 || ta_ == elem::f64 || tb_ == elem::f64 || tc_ == elem::f64) {
    if (st != elem::f64 || ta_ != elem::f64 || tb_ != elem::f64 || tc_ != elem::f64)
      return CUBLAS_STATUS_NOT_SUPPORTED;
    return gemm_f64(h, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, batch);
  }
  if (ta_ != tb_ || ta_ == elem::bad || tc_ == elem::bad || st == elem::bad)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  // cuBLAS: CUBLAS_COMPUTE_16F requires fp16 inputs and output
  if (st == elem::f16 && (ta_ != elem::f16 || tc_ != elem::f16)) return CUBLAS_STATUS_NOT_SUPPORTED;
  gemm_args g{ta, tb, m, n, k, make_scalar(h, alpha, st), make_scalar(h, beta, st), A, B, C,
              ta_, tc_, lda, ldb, ldc, batch};
  return gemm(h, g);
}

inline operand strided(const void *p, long long s) { operand o; o.base = p; o.stride = s; return o; }
inline operand pointers(const void *const *p) { operand o; o.ptrs = p; return o; }

struct trsm_kernel;

}  // namespace detail
}  // namespace blas
}  // namespace cu2sycl

// ---------------------------------------------------------------------------
// handle management
// ---------------------------------------------------------------------------
inline cublasStatus_t cublasCreate(cublasHandle_t *handle) {
  if (!handle) return CUBLAS_STATUS_INVALID_VALUE;
  *handle = new (std::nothrow) cublasContext();
  return *handle ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_ALLOC_FAILED;
}
inline cublasStatus_t cublasCreate_v2(cublasHandle_t *handle) { return cublasCreate(handle); }
inline cublasStatus_t cublasDestroy(cublasHandle_t handle) {
  if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
  // Like cuBLAS, synchronize the device rather than the handle's stream: the
  // stream may already have been destroyed (ggml destroys its streams first).
  CU2SYCL_TRY { cu2sycl::device_synchronize(); } CU2SYCL_CATCH_ALL {}
  if (handle->scratch && handle->scratch_q) {
    CU2SYCL_TRY { sycl::free(handle->scratch, handle->scratch_q->get_context()); } CU2SYCL_CATCH_ALL {}
  }
  delete handle;
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasDestroy_v2(cublasHandle_t handle) { return cublasDestroy(handle); }
inline cublasStatus_t cublasSetStream(cublasHandle_t handle, sycl::queue *stream) {
  if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
  handle->stream = stream;
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSetStream_v2(cublasHandle_t h, sycl::queue *s) { return cublasSetStream(h, s); }
inline cublasStatus_t cublasGetStream(cublasHandle_t handle, sycl::queue **stream) {
  if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (!stream) return CUBLAS_STATUS_INVALID_VALUE;
  *stream = handle->stream;
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasGetStream_v2(cublasHandle_t h, sycl::queue **s) { return cublasGetStream(h, s); }
inline cublasStatus_t cublasSetMathMode(cublasHandle_t handle, cublasMath_t mode) {
  if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
  handle->math = mode;
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasGetMathMode(cublasHandle_t handle, cublasMath_t *mode) {
  if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (!mode) return CUBLAS_STATUS_INVALID_VALUE;
  *mode = handle->math;
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSetPointerMode(cublasHandle_t handle, cublasPointerMode_t mode) {
  if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (mode != CUBLAS_POINTER_MODE_HOST && mode != CUBLAS_POINTER_MODE_DEVICE) return CUBLAS_STATUS_INVALID_VALUE;
  handle->pointer_mode = mode;
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSetPointerMode_v2(cublasHandle_t h, cublasPointerMode_t m) { return cublasSetPointerMode(h, m); }
inline cublasStatus_t cublasGetPointerMode(cublasHandle_t handle, cublasPointerMode_t *mode) {
  if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (!mode) return CUBLAS_STATUS_INVALID_VALUE;
  *mode = handle->pointer_mode;
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasGetPointerMode_v2(cublasHandle_t h, cublasPointerMode_t *m) { return cublasGetPointerMode(h, m); }
inline cublasStatus_t cublasSetAtomicsMode(cublasHandle_t handle, cublasAtomicsMode_t mode) {
  if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
  handle->atomics = mode;
  return CUBLAS_STATUS_SUCCESS;
}
/// The workspace is recorded but not needed by the portable GEMM.
inline cublasStatus_t cublasSetWorkspace(cublasHandle_t handle, void *workspace, std::size_t bytes) {
  if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
  handle->workspace = workspace;
  handle->workspace_bytes = bytes;
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasSetWorkspace_v2(cublasHandle_t h, void *w, std::size_t b) { return cublasSetWorkspace(h, w, b); }
inline cublasStatus_t cublasGetVersion(cublasHandle_t, int *version) {
  if (version) *version = CUBLAS_VERSION;
  return CUBLAS_STATUS_SUCCESS;
}
typedef void (*cublasLogCallback)(const char *msg);
inline cublasStatus_t cublasLoggerConfigure(int, int, int, const char *) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetLoggerCallback(cublasLogCallback) { return CUBLAS_STATUS_SUCCESS; }

inline const char *cublasGetStatusName(cublasStatus_t s) {
  switch (s) {
    case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
    case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
    case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
    case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
    case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
    case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
    case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
    case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
    case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
    case CUBLAS_STATUS_LICENSE_ERROR: return "CUBLAS_STATUS_LICENSE_ERROR";
  }
  return "CUBLAS_STATUS_UNKNOWN";
}
inline const char *cublasGetStatusString(cublasStatus_t s) {
  switch (s) {
    case CUBLAS_STATUS_SUCCESS: return "success";
    case CUBLAS_STATUS_NOT_INITIALIZED: return "the library was not initialized";
    case CUBLAS_STATUS_ALLOC_FAILED: return "the resource allocation failed";
    case CUBLAS_STATUS_INVALID_VALUE: return "an invalid numeric value was used as an argument";
    case CUBLAS_STATUS_ARCH_MISMATCH: return "an absent device architectural feature is required";
    case CUBLAS_STATUS_MAPPING_ERROR: return "an access to GPU memory space failed";
    case CUBLAS_STATUS_EXECUTION_FAILED: return "the GPU program failed to execute";
    case CUBLAS_STATUS_INTERNAL_ERROR: return "an internal operation failed";
    case CUBLAS_STATUS_NOT_SUPPORTED: return "the functionality requested is not supported";
    case CUBLAS_STATUS_LICENSE_ERROR: return "an error was detected when checking the current licensing";
  }
  return "unknown error";
}

// ---------------------------------------------------------------------------
// GEMM
// ---------------------------------------------------------------------------
inline cublasStatus_t cublasGemmEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n,
                                   int k, const void *alpha, const void *A, cudaDataType_t Atype, int lda,
                                   const void *B, cudaDataType_t Btype, int ldb, const void *beta, void *C,
                                   cudaDataType_t Ctype, int ldc, cu2sycl::blas::detail::compute_arg compute,
                                   cublasGemmAlgo_t = CUBLAS_GEMM_DEFAULT) {
  using namespace cu2sycl::blas::detail;
  return gemm_ex(h, ta, tb, m, n, k, alpha, strided(A, 0), Atype, lda, strided(B, 0), Btype, ldb, beta,
                 strided(C, 0), Ctype, ldc, 1, compute);
}

inline cublasStatus_t cublasGemmStridedBatchedEx(
    cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const void *alpha,
    const void *A, cudaDataType_t Atype, int lda, long long strideA, const void *B, cudaDataType_t Btype,
    int ldb, long long strideB, const void *beta, void *C, cudaDataType_t Ctype, int ldc, long long strideC,
    int batchCount, cu2sycl::blas::detail::compute_arg compute, cublasGemmAlgo_t = CUBLAS_GEMM_DEFAULT) {
  using namespace cu2sycl::blas::detail;
  return gemm_ex(h, ta, tb, m, n, k, alpha, strided(A, strideA), Atype, lda, strided(B, strideB), Btype, ldb,
                 beta, strided(C, strideC), Ctype, ldc, batchCount, compute);
}

inline cublasStatus_t cublasGemmBatchedEx(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m,
                                          int n, int k, const void *alpha, const void *const Aarray[],
                                          cudaDataType_t Atype, int lda, const void *const Barray[],
                                          cudaDataType_t Btype, int ldb, const void *beta, void *const Carray[],
                                          cudaDataType_t Ctype, int ldc, int batchCount,
                                          cu2sycl::blas::detail::compute_arg compute,
                                          cublasGemmAlgo_t = CUBLAS_GEMM_DEFAULT) {
  using namespace cu2sycl::blas::detail;
  if (batchCount > 0 && (!Aarray || !Barray || !Carray)) return CUBLAS_STATUS_INVALID_VALUE;
  return gemm_ex(h, ta, tb, m, n, k, alpha, pointers(Aarray), Atype, lda, pointers(Barray), Btype, ldb, beta,
                 pointers((const void *const *)Carray), Ctype, ldc, batchCount, compute);
}

inline cublasStatus_t cublasSgemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n,
                                  int k, const float *alpha, const float *A, int lda, const float *B, int ldb,
                                  const float *beta, float *C, int ldc) {
  return cublasGemmEx(h, ta, tb, m, n, k, alpha, A, CUDA_R_32F, lda, B, CUDA_R_32F, ldb, beta, C, CUDA_R_32F,
                      ldc, CUBLAS_COMPUTE_32F);
}
inline cublasStatus_t cublasSgemm_v2(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n,
                                     int k, const float *alpha, const float *A, int lda, const float *B, int ldb,
                                     const float *beta, float *C, int ldc) {
  return cublasSgemm(h, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
}
inline cublasStatus_t cublasSgemmStridedBatched(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                                                int m, int n, int k, const float *alpha, const float *A, int lda,
                                                long long strideA, const float *B, int ldb, long long strideB,
                                                const float *beta, float *C, int ldc, long long strideC,
                                                int batchCount) {
  return cublasGemmStridedBatchedEx(h, ta, tb, m, n, k, alpha, A, CUDA_R_32F, lda, strideA, B, CUDA_R_32F, ldb,
                                    strideB, beta, C, CUDA_R_32F, ldc, strideC, batchCount, CUBLAS_COMPUTE_32F);
}
inline cublasStatus_t cublasSgemmBatched(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m,
                                         int n, int k, const float *alpha, const float *const Aarray[], int lda,
                                         const float *const Barray[], int ldb, const float *beta,
                                         float *const Carray[], int ldc, int batchCount) {
  return cublasGemmBatchedEx(h, ta, tb, m, n, k, alpha, (const void *const *)Aarray, CUDA_R_32F, lda,
                             (const void *const *)Barray, CUDA_R_32F, ldb, beta, (void *const *)Carray,
                             CUDA_R_32F, ldc, batchCount, CUBLAS_COMPUTE_32F);
}
inline cublasStatus_t cublasHgemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n,
                                  int k, const sycl::half *alpha, const sycl::half *A, int lda,
                                  const sycl::half *B, int ldb, const sycl::half *beta, sycl::half *C, int ldc) {
  return cublasGemmEx(h, ta, tb, m, n, k, alpha, A, CUDA_R_16F, lda, B, CUDA_R_16F, ldb, beta, C, CUDA_R_16F,
                      ldc, CUBLAS_COMPUTE_16F);
}
inline cublasStatus_t cublasHgemmStridedBatched(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb,
                                                int m, int n, int k, const sycl::half *alpha, const sycl::half *A,
                                                int lda, long long strideA, const sycl::half *B, int ldb,
                                                long long strideB, const sycl::half *beta, sycl::half *C, int ldc,
                                                long long strideC, int batchCount) {
  return cublasGemmStridedBatchedEx(h, ta, tb, m, n, k, alpha, A, CUDA_R_16F, lda, strideA, B, CUDA_R_16F, ldb,
                                    strideB, beta, C, CUDA_R_16F, ldc, strideC, batchCount, CUBLAS_COMPUTE_16F);
}
inline cublasStatus_t cublasHgemmBatched(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m,
                                         int n, int k, const sycl::half *alpha, const sycl::half *const Aarray[],
                                         int lda, const sycl::half *const Barray[], int ldb, const sycl::half *beta,
                                         sycl::half *const Carray[], int ldc, int batchCount) {
  return cublasGemmBatchedEx(h, ta, tb, m, n, k, alpha, (const void *const *)Aarray, CUDA_R_16F, lda,
                             (const void *const *)Barray, CUDA_R_16F, ldb, beta, (void *const *)Carray,
                             CUDA_R_16F, ldc, batchCount, CUBLAS_COMPUTE_16F);
}

// ---------------------------------------------------------------------------
// cublas{Set,Get}{Matrix,Vector}[Async]: column-major strided copies between
// host and device memory (the synchronous forms finish before returning)
// ---------------------------------------------------------------------------
namespace cu2sycl::blas::detail {
inline cublasStatus_t copy2d(sycl::queue &q, int rows, int cols, int elemSize, const void *src, int lds,
                             void *dst, int ldd, bool wait) {
  if (rows < 0 || cols < 0 || elemSize <= 0 || lds < rows || ldd < rows) return CUBLAS_STATUS_INVALID_VALUE;
  if (rows == 0 || cols == 0) return CUBLAS_STATUS_SUCCESS;
  CU2SYCL_TRY {
    const std::size_t w = (std::size_t)rows * elemSize;
    if (lds == rows && ldd == rows) {
      q.memcpy(dst, src, w * cols);
    } else {
      for (int c = 0; c < cols; ++c)
        q.memcpy((char *)dst + (std::size_t)c * ldd * elemSize, (const char *)src + (std::size_t)c * lds * elemSize,
                 w);
    }
    if (wait) q.wait_and_throw();
  } CU2SYCL_CATCH(const sycl::exception & cu2sycl_unused_e_) {
    return CUBLAS_STATUS_MAPPING_ERROR;
  }
  return CUBLAS_STATUS_SUCCESS;
}
}  // namespace cu2sycl::blas::detail
inline cublasStatus_t cublasSetMatrix(int rows, int cols, int elemSize, const void *A, int lda, void *B, int ldb) {
  return cu2sycl::blas::detail::copy2d(cu2sycl::default_queue(), rows, cols, elemSize, A, lda, B, ldb, true);
}
inline cublasStatus_t cublasGetMatrix(int rows, int cols, int elemSize, const void *A, int lda, void *B, int ldb) {
  return cu2sycl::blas::detail::copy2d(cu2sycl::default_queue(), rows, cols, elemSize, A, lda, B, ldb, true);
}
inline cublasStatus_t cublasSetMatrixAsync(int rows, int cols, int elemSize, const void *A, int lda, void *B,
                                           int ldb, sycl::queue *stream) {
  return cu2sycl::blas::detail::copy2d(cu2sycl::stream(stream), rows, cols, elemSize, A, lda, B, ldb, false);
}
inline cublasStatus_t cublasGetMatrixAsync(int rows, int cols, int elemSize, const void *A, int lda, void *B,
                                           int ldb, sycl::queue *stream) {
  return cu2sycl::blas::detail::copy2d(cu2sycl::stream(stream), rows, cols, elemSize, A, lda, B, ldb, false);
}
// vectors: element stride incx / incy (a 1 x n matrix with leading dimension inc)
inline cublasStatus_t cublasSetVector(int n, int elemSize, const void *x, int incx, void *y, int incy) {
  if (incx <= 0 || incy <= 0) return CUBLAS_STATUS_INVALID_VALUE;
  return cu2sycl::blas::detail::copy2d(cu2sycl::default_queue(), 1, n, elemSize, x, incx, y, incy, true);
}
inline cublasStatus_t cublasGetVector(int n, int elemSize, const void *x, int incx, void *y, int incy) {
  return cublasSetVector(n, elemSize, x, incx, y, incy);
}
inline cublasStatus_t cublasSetVectorAsync(int n, int elemSize, const void *x, int incx, void *y, int incy,
                                           sycl::queue *stream) {
  if (incx <= 0 || incy <= 0) return CUBLAS_STATUS_INVALID_VALUE;
  return cu2sycl::blas::detail::copy2d(cu2sycl::stream(stream), 1, n, elemSize, x, incx, y, incy, false);
}
inline cublasStatus_t cublasGetVectorAsync(int n, int elemSize, const void *x, int incx, void *y, int incy,
                                           sycl::queue *stream) {
  return cublasSetVectorAsync(n, elemSize, x, incx, y, incy, stream);
}

// ---------------------------------------------------------------------------
// TRSM (batched, float): op(A) X = alpha B (left) or X op(A) = alpha B (right);
// X overwrites B.  One work-item solves one independent row (right side) or
// column (left side) of one batch entry.
// ---------------------------------------------------------------------------
inline cublasStatus_t cublasStrsmBatched(cublasHandle_t h, cublasSideMode_t side, cublasFillMode_t uplo,
                                         cublasOperation_t trans, cublasDiagType_t diag, int m, int n,
                                         const float *alpha, const float *const A[], int lda,
                                         float *const B[], int ldb, int batchCount) {
  using namespace cu2sycl::blas::detail;
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  const int na = side == CUBLAS_SIDE_LEFT ? m : n;
  if (m < 0 || n < 0 || batchCount < 0 || lda < (na > 1 ? na : 1) || ldb < (m > 1 ? m : 1) || !alpha)
    return CUBLAS_STATUS_INVALID_VALUE;
  if (m == 0 || n == 0 || batchCount == 0) return CUBLAS_STATUS_SUCCESS;
  const scalar al = make_scalar(h, alpha, elem::f32);
  const bool left = side == CUBLAS_SIDE_LEFT, tr = trans != CUBLAS_OP_N;
  // triangle of op(A): transposing swaps upper and lower
  const bool upper = (uplo == CUBLAS_FILL_MODE_UPPER) != tr;
  const bool unit = diag == CUBLAS_DIAG_UNIT;
  const int lines = left ? n : m;  // independent right-hand sides
  CU2SYCL_TRY {
    cu2sycl::stream(h->stream).parallel_for<trsm_kernel>(
        sycl::range<1>((std::size_t)batchCount * lines), [=](sycl::id<1> id) {
          const int b = (int)(id[0] / lines), line = (int)(id[0] % lines);
          const float *Ab = A[b];
          float *Bb = B[b];
          const float a = al.get();
          auto opA = [&](int r, int c) { return tr ? Ab[c + (long long)r * lda] : Ab[r + (long long)c * lda]; };
          if (left) {  // op(A) (m x m) * X[:, line] = alpha B[:, line]
            float *x = Bb + (long long)line * ldb;
            for (int s = 0; s < m; ++s) {
              const int r = upper ? m - 1 - s : s;
              float v = a * x[r];
              if (upper) { for (int p = r + 1; p < m; ++p) v -= opA(r, p) * x[p]; }
              else { for (int p = 0; p < r; ++p) v -= opA(r, p) * x[p]; }
              x[r] = unit ? v : v / opA(r, r);
            }
          } else {  // X[line, :] * op(A) (n x n) = alpha B[line, :]
            float *x = Bb + line;
            for (int s = 0; s < n; ++s) {
              const int c = upper ? s : n - 1 - s;
              float v = a * x[(long long)c * ldb];
              if (upper) { for (int p = 0; p < c; ++p) v -= x[(long long)p * ldb] * opA(p, c); }
              else { for (int p = c + 1; p < n; ++p) v -= x[(long long)p * ldb] * opA(p, c); }
              x[(long long)c * ldb] = unit ? v : v / opA(c, c);
            }
          }
        });
  } CU2SYCL_CATCH(const sycl::exception & cu2sycl_unused_e_) {
    return CUBLAS_STATUS_EXECUTION_FAILED;
  }
  return CUBLAS_STATUS_SUCCESS;
}

// ---------------------------------------------------------------------------
// cuBLASLt: cublasLtMatmul on the portable / tensor-core GEMM (see the header
// comment for what is supported)
// ---------------------------------------------------------------------------
struct cublasLtContext { int unused = 0; };
typedef cublasLtContext *cublasLtHandle_t;

typedef enum {
  CUBLASLT_MATMUL_DESC_COMPUTE_TYPE = 0, CUBLASLT_MATMUL_DESC_SCALE_TYPE = 1,
  CUBLASLT_MATMUL_DESC_POINTER_MODE = 2, CUBLASLT_MATMUL_DESC_TRANSA = 3, CUBLASLT_MATMUL_DESC_TRANSB = 4,
  CUBLASLT_MATMUL_DESC_TRANSC = 5, CUBLASLT_MATMUL_DESC_FILL_MODE = 6, CUBLASLT_MATMUL_DESC_EPILOGUE = 7,
  CUBLASLT_MATMUL_DESC_BIAS_POINTER = 8, CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE = 10,
  CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_POINTER = 11, CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_LD = 12,
  CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_BATCH_STRIDE = 13, CUBLASLT_MATMUL_DESC_ALPHA_VECTOR_BATCH_STRIDE = 14,
  CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET = 15, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER = 17,
  CUBLASLT_MATMUL_DESC_B_SCALE_POINTER = 18, CUBLASLT_MATMUL_DESC_C_SCALE_POINTER = 19,
  CUBLASLT_MATMUL_DESC_D_SCALE_POINTER = 20, CUBLASLT_MATMUL_DESC_AMAX_D_POINTER = 21,
  CUBLASLT_MATMUL_DESC_EPILOGUE_AUX_DATA_TYPE = 22, CUBLASLT_MATMUL_DESC_FAST_ACCUM = 25,
  CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE = 26
} cublasLtMatmulDescAttributes_t;
typedef enum {
  CUBLASLT_MATRIX_LAYOUT_TYPE = 0, CUBLASLT_MATRIX_LAYOUT_ORDER = 1, CUBLASLT_MATRIX_LAYOUT_ROWS = 2,
  CUBLASLT_MATRIX_LAYOUT_COLS = 3, CUBLASLT_MATRIX_LAYOUT_LD = 4, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT = 5,
  CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET = 6, CUBLASLT_MATRIX_LAYOUT_PLANE_OFFSET = 7
} cublasLtMatrixLayoutAttribute_t;
typedef enum {
  CUBLASLT_MATMUL_PREF_SEARCH_MODE = 0, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1
} cublasLtMatmulPreferenceAttributes_t;
typedef enum {
  CUBLASLT_ORDER_COL = 0, CUBLASLT_ORDER_ROW = 1, CUBLASLT_ORDER_COL32 = 2, CUBLASLT_ORDER_COL4_4R2_8C = 3,
  CUBLASLT_ORDER_COL32_2R_4R4 = 4
} cublasLtOrder_t;
typedef enum {
  CUBLASLT_POINTER_MODE_HOST = 0, CUBLASLT_POINTER_MODE_DEVICE = 1, CUBLASLT_POINTER_MODE_DEVICE_VECTOR = 2,
  CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_ZERO = 3, CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST = 4
} cublasLtPointerMode_t;
typedef enum {
  CUBLASLT_EPILOGUE_DEFAULT = 1, CUBLASLT_EPILOGUE_RELU = 2, CUBLASLT_EPILOGUE_RELU_AUX = 130,
  CUBLASLT_EPILOGUE_BIAS = 4, CUBLASLT_EPILOGUE_RELU_BIAS = 6, CUBLASLT_EPILOGUE_RELU_AUX_BIAS = 134,
  CUBLASLT_EPILOGUE_DRELU = 136, CUBLASLT_EPILOGUE_DRELU_BGRAD = 152, CUBLASLT_EPILOGUE_GELU = 32,
  CUBLASLT_EPILOGUE_GELU_AUX = 160, CUBLASLT_EPILOGUE_GELU_BIAS = 36, CUBLASLT_EPILOGUE_GELU_AUX_BIAS = 164,
  CUBLASLT_EPILOGUE_DGELU = 192, CUBLASLT_EPILOGUE_DGELU_BGRAD = 208, CUBLASLT_EPILOGUE_BGRADA = 256,
  CUBLASLT_EPILOGUE_BGRADB = 512
} cublasLtEpilogue_t;
typedef enum { CUBLASLT_SEARCH_BEST_FIT = 0, CUBLASLT_SEARCH_LIMITED_BY_ALGO_ID = 1 } cublasLtMatmulSearch_t;

struct cublasLtMatmulDescOpaque_t {
  int compute;
  cudaDataType_t scale;
  int pointer_mode = CUBLASLT_POINTER_MODE_HOST;
  int transa = CUBLAS_OP_N, transb = CUBLAS_OP_N;
  int epilogue = CUBLASLT_EPILOGUE_DEFAULT;
  const void *bias = nullptr;
  std::int64_t bias_stride = 0;
  int bias_type = -1;     // -1: D's type
  bool fp8_scaled = false;  // A/B/C/D scale or amax pointers (fp8 matmul): not supported
};
struct cublasLtMatrixLayoutOpaque_t {
  cudaDataType_t type;
  std::uint64_t rows, cols;
  std::int64_t ld;
  int order = CUBLASLT_ORDER_COL;
  int batch = 1;
  std::int64_t stride = 0;  // elements between batch entries
};
struct cublasLtMatmulPreferenceOpaque_t { int unused; };
typedef cublasLtMatmulDescOpaque_t *cublasLtMatmulDesc_t;
typedef cublasLtMatrixLayoutOpaque_t *cublasLtMatrixLayout_t;
typedef cublasLtMatmulPreferenceOpaque_t *cublasLtMatmulPreference_t;
typedef struct { std::uint64_t data[8]; } cublasLtMatmulAlgo_t;
typedef struct {
  cublasLtMatmulAlgo_t algo;
  std::size_t workspaceSize;
  cublasStatus_t state;
  float wavesCount;
  int reserved[4];
} cublasLtMatmulHeuristicResult_t;

inline cublasStatus_t cublasLtCreate(cublasLtHandle_t *h) {
  if (!h) return CUBLAS_STATUS_INVALID_VALUE;
  *h = new (std::nothrow) cublasLtContext();
  return *h ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_ALLOC_FAILED;
}
inline cublasStatus_t cublasLtDestroy(cublasLtHandle_t h) {
  if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
  delete h;
  return CUBLAS_STATUS_SUCCESS;
}
inline cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t *d, cu2sycl::blas::detail::compute_arg c,
                                               cudaDataType_t scale) {
  if (!d) return CUBLAS_STATUS_INVALID_VALUE;
  *d = new (std::nothrow) cublasLtMatmulDescOpaque_t{c.v, scale};
  return *d ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_ALLOC_FAILED;
}
inline cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t d) { delete d; return CUBLAS_STATUS_SUCCESS; }

namespace cu2sycl::blas::detail {
/// Copy an attribute value of type V in / out of a caller buffer.
template <class V>
inline cublasStatus_t attr_in(V &dst, const void *buf, std::size_t n) {
  if (!buf || n != sizeof(V)) return CUBLAS_STATUS_INVALID_VALUE;
  std::memcpy(&dst, buf, sizeof(V));
  return CUBLAS_STATUS_SUCCESS;
}
template <class V>
inline cublasStatus_t attr_out(const V &src, void *buf, std::size_t n, std::size_t *written) {
  if (written) *written = sizeof(V);
  if (!buf) return n == 0 && written ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_INVALID_VALUE;
  if (n < sizeof(V)) return CUBLAS_STATUS_INVALID_VALUE;
  std::memcpy(buf, &src, sizeof(V));
  return CUBLAS_STATUS_SUCCESS;
}
}  // namespace cu2sycl::blas::detail

inline cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t d, cublasLtMatmulDescAttributes_t a,
                                                     const void *buf, std::size_t n) {
  using cu2sycl::blas::detail::attr_in;
  if (!d || !buf) return CUBLAS_STATUS_INVALID_VALUE;
  switch (a) {
    case CUBLASLT_MATMUL_DESC_COMPUTE_TYPE: return attr_in(d->compute, buf, n);
    case CUBLASLT_MATMUL_DESC_SCALE_TYPE: return attr_in(d->scale, buf, n);
    case CUBLASLT_MATMUL_DESC_POINTER_MODE: return attr_in(d->pointer_mode, buf, n);
    case CUBLASLT_MATMUL_DESC_TRANSA: return attr_in(d->transa, buf, n);
    case CUBLASLT_MATMUL_DESC_TRANSB: return attr_in(d->transb, buf, n);
    case CUBLASLT_MATMUL_DESC_EPILOGUE: return attr_in(d->epilogue, buf, n);
    case CUBLASLT_MATMUL_DESC_BIAS_POINTER: return attr_in(d->bias, buf, n);
    case CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE: return attr_in(d->bias_stride, buf, n);
    case CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE: return attr_in(d->bias_type, buf, n);
    case CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: case CUBLASLT_MATMUL_DESC_B_SCALE_POINTER:
    case CUBLASLT_MATMUL_DESC_C_SCALE_POINTER: case CUBLASLT_MATMUL_DESC_D_SCALE_POINTER:
    case CUBLASLT_MATMUL_DESC_AMAX_D_POINTER: {
      const void *p = nullptr;
      const cublasStatus_t s = attr_in(p, buf, n);
      if (p) d->fp8_scaled = true;
      return s;
    }
    default: return CUBLAS_STATUS_SUCCESS;  // recorded nowhere: no effect on the supported cases
  }
}
inline cublasStatus_t cublasLtMatmulDescGetAttribute(cublasLtMatmulDesc_t d, cublasLtMatmulDescAttributes_t a,
                                                     void *buf, std::size_t n, std::size_t *written) {
  using cu2sycl::blas::detail::attr_out;
  if (!d) return CUBLAS_STATUS_INVALID_VALUE;
  switch (a) {
    case CUBLASLT_MATMUL_DESC_COMPUTE_TYPE: return attr_out(d->compute, buf, n, written);
    case CUBLASLT_MATMUL_DESC_SCALE_TYPE: return attr_out(d->scale, buf, n, written);
    case CUBLASLT_MATMUL_DESC_POINTER_MODE: return attr_out(d->pointer_mode, buf, n, written);
    case CUBLASLT_MATMUL_DESC_TRANSA: return attr_out(d->transa, buf, n, written);
    case CUBLASLT_MATMUL_DESC_TRANSB: return attr_out(d->transb, buf, n, written);
    case CUBLASLT_MATMUL_DESC_EPILOGUE: return attr_out(d->epilogue, buf, n, written);
    case CUBLASLT_MATMUL_DESC_BIAS_POINTER: return attr_out(d->bias, buf, n, written);
    case CUBLASLT_MATMUL_DESC_BIAS_BATCH_STRIDE: return attr_out(d->bias_stride, buf, n, written);
    case CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE: return attr_out(d->bias_type, buf, n, written);
    default: return CUBLAS_STATUS_INVALID_VALUE;
  }
}
inline cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t *l, cudaDataType_t type, std::uint64_t rows,
                                                 std::uint64_t cols, std::int64_t ld) {
  if (!l) return CUBLAS_STATUS_INVALID_VALUE;
  *l = new (std::nothrow) cublasLtMatrixLayoutOpaque_t{type, rows, cols, ld};
  return *l ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_ALLOC_FAILED;
}
inline cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t l) { delete l; return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t l, cublasLtMatrixLayoutAttribute_t a,
                                                       const void *buf, std::size_t n) {
  using cu2sycl::blas::detail::attr_in;
  if (!l || !buf) return CUBLAS_STATUS_INVALID_VALUE;
  switch (a) {
    case CUBLASLT_MATRIX_LAYOUT_TYPE: return attr_in(l->type, buf, n);
    case CUBLASLT_MATRIX_LAYOUT_ORDER: return attr_in(l->order, buf, n);
    case CUBLASLT_MATRIX_LAYOUT_ROWS: return attr_in(l->rows, buf, n);
    case CUBLASLT_MATRIX_LAYOUT_COLS: return attr_in(l->cols, buf, n);
    case CUBLASLT_MATRIX_LAYOUT_LD: return attr_in(l->ld, buf, n);
    case CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT: return attr_in(l->batch, buf, n);
    case CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET: return attr_in(l->stride, buf, n);
    default: return CUBLAS_STATUS_INVALID_VALUE;
  }
}
inline cublasStatus_t cublasLtMatrixLayoutGetAttribute(cublasLtMatrixLayout_t l, cublasLtMatrixLayoutAttribute_t a,
                                                       void *buf, std::size_t n, std::size_t *written) {
  using cu2sycl::blas::detail::attr_out;
  if (!l) return CUBLAS_STATUS_INVALID_VALUE;
  switch (a) {
    case CUBLASLT_MATRIX_LAYOUT_TYPE: return attr_out(l->type, buf, n, written);
    case CUBLASLT_MATRIX_LAYOUT_ORDER: return attr_out(l->order, buf, n, written);
    case CUBLASLT_MATRIX_LAYOUT_ROWS: return attr_out(l->rows, buf, n, written);
    case CUBLASLT_MATRIX_LAYOUT_COLS: return attr_out(l->cols, buf, n, written);
    case CUBLASLT_MATRIX_LAYOUT_LD: return attr_out(l->ld, buf, n, written);
    case CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT: return attr_out(l->batch, buf, n, written);
    case CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET: return attr_out(l->stride, buf, n, written);
    default: return CUBLAS_STATUS_INVALID_VALUE;
  }
}
inline cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t *p) {
  if (!p) return CUBLAS_STATUS_INVALID_VALUE;
  *p = new (std::nothrow) cublasLtMatmulPreferenceOpaque_t{0};
  return *p ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_ALLOC_FAILED;
}
inline cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t p) { delete p; return CUBLAS_STATUS_SUCCESS; }
/// Preferences (search mode, workspace limit) are accepted: the GEMM needs no workspace.
inline cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t p,
                                                           cublasLtMatmulPreferenceAttributes_t, const void *buf,
                                                           std::size_t) {
  return p && buf ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_INVALID_VALUE;
}

namespace cu2sycl::blas::detail {
/// Build the GEMM for a cublasLtMatmul problem; NOT_SUPPORTED outside the
/// implemented subset (fp8 and other types, row-major / tiled orders, aux
/// and gradient epilogues, non-f32 scale types).
inline cublasStatus_t lt_problem(cublasLtMatmulDesc_t d, cublasLtMatrixLayout_t La, cublasLtMatrixLayout_t Lb,
                                 cublasLtMatrixLayout_t Lc, cublasLtMatrixLayout_t Ld, gemm_args &g) {
  if (!d || !La || !Lb || !Lc || !Ld) return CUBLAS_STATUS_INVALID_VALUE;
  if (d->fp8_scaled) return CUBLAS_STATUS_NOT_SUPPORTED;
  if (scalar_type_of(d->compute) != elem::f32 || d->scale != CUDA_R_32F) return CUBLAS_STATUS_NOT_SUPPORTED;
  if (d->pointer_mode != CUBLASLT_POINTER_MODE_HOST && d->pointer_mode != CUBLASLT_POINTER_MODE_DEVICE)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  switch (d->epilogue) {
    case CUBLASLT_EPILOGUE_DEFAULT: case CUBLASLT_EPILOGUE_RELU: case CUBLASLT_EPILOGUE_BIAS:
    case CUBLASLT_EPILOGUE_RELU_BIAS: case CUBLASLT_EPILOGUE_GELU: case CUBLASLT_EPILOGUE_GELU_BIAS: break;
    default: return CUBLAS_STATUS_NOT_SUPPORTED;
  }
  for (auto *l : {La, Lb, Lc, Ld})
    if (l->order != CUBLASLT_ORDER_COL) return CUBLAS_STATUS_NOT_SUPPORTED;
  const elem tab = elem_of(La->type), tc = elem_of(Lc->type);
  if (tab == elem::bad || tab == elem::f64 || elem_of(Lb->type) != tab || tc == elem::bad || tc == elem::f64 ||
      Ld->type != Lc->type)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  if (d->transa > CUBLAS_OP_C || d->transb > CUBLAS_OP_C) return CUBLAS_STATUS_INVALID_VALUE;
  const bool ta = d->transa != CUBLAS_OP_N, tb = d->transb != CUBLAS_OP_N;
  const std::uint64_t m = Ld->rows, n = Ld->cols, k = ta ? La->rows : La->cols;
  if ((ta ? La->cols : La->rows) != m || (tb ? Lb->cols : Lb->rows) != k || (tb ? Lb->rows : Lb->cols) != n ||
      Lc->rows != m || Lc->cols != n)
    return CUBLAS_STATUS_INVALID_VALUE;
  if (m > INT32_MAX || n > INT32_MAX || k > INT32_MAX) return CUBLAS_STATUS_NOT_SUPPORTED;
  const int batch = Ld->batch;
  for (auto *l : {La, Lb, Lc})
    if (l->batch != batch && l->batch != 1) return CUBLAS_STATUS_INVALID_VALUE;
  if (batch < 1) return CUBLAS_STATUS_INVALID_VALUE;
  int epi = d->epilogue & (2 | 4 | 32);
  elem bt = d->bias_type < 0 ? tc : elem_of((cudaDataType_t)d->bias_type);
  if ((epi & 4) && (!d->bias || bt == elem::bad || bt == elem::f64)) return CUBLAS_STATUS_INVALID_VALUE;
  g = gemm_args{};
  g.ta = (cublasOperation_t)d->transa;
  g.tb = (cublasOperation_t)d->transb;
  g.m = (int)m; g.n = (int)n; g.k = (int)k;
  g.tab = tab; g.tc = tc;
  g.lda = La->ld; g.ldb = Lb->ld; g.ldc = Lc->ld; g.ldd = Ld->ld;
  g.a.stride = La->batch == 1 ? 0 : La->stride;
  g.b.stride = Lb->batch == 1 ? 0 : Lb->stride;
  g.c.stride = Lc->batch == 1 ? 0 : Lc->stride;
  g.d.stride = Ld->stride;
  g.batch = batch;
  g.epi = epi;
  g.bias = d->bias;
  g.bias_t = bt;
  g.bias_stride = d->bias_stride;
  return CUBLAS_STATUS_SUCCESS;
}
}  // namespace cu2sycl::blas::detail

/// One algorithm (the built-in GEMM) for every supported problem; none (and
/// CUBLAS_STATUS_NOT_SUPPORTED) otherwise, e.g. for ggml's fp8 matmul, whose
/// callers then take their fallback path.
inline cublasStatus_t cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t lt, cublasLtMatmulDesc_t d,
                                                     cublasLtMatrixLayout_t La, cublasLtMatrixLayout_t Lb,
                                                     cublasLtMatrixLayout_t Lc, cublasLtMatrixLayout_t Ld,
                                                     cublasLtMatmulPreference_t, int requested,
                                                     cublasLtMatmulHeuristicResult_t *results,
                                                     int *returnAlgoCount) {
  if (returnAlgoCount) *returnAlgoCount = 0;
  if (!lt) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (requested < 1 || !results || !returnAlgoCount) return CUBLAS_STATUS_INVALID_VALUE;
  cu2sycl::blas::detail::gemm_args g;
  const cublasStatus_t s = cu2sycl::blas::detail::lt_problem(d, La, Lb, Lc, Ld, g);
  if (s != CUBLAS_STATUS_SUCCESS) return s == CUBLAS_STATUS_INVALID_VALUE ? s : CUBLAS_STATUS_NOT_SUPPORTED;
  std::memset(&results[0], 0, sizeof(results[0]));
  results[0].algo.data[0] = 1;
  results[0].workspaceSize = 0;
  results[0].state = CUBLAS_STATUS_SUCCESS;
  results[0].wavesCount = 1.f;
  *returnAlgoCount = 1;
  return CUBLAS_STATUS_SUCCESS;
}

/// D = epilogue(alpha op(A) op(B) + beta C), D may be C or a separate matrix.
inline cublasStatus_t cublasLtMatmul(cublasLtHandle_t lt, cublasLtMatmulDesc_t d, const void *alpha, const void *A,
                                     cublasLtMatrixLayout_t La, const void *B, cublasLtMatrixLayout_t Lb,
                                     const void *beta, const void *C, cublasLtMatrixLayout_t Lc, void *D,
                                     cublasLtMatrixLayout_t Ld, const cublasLtMatmulAlgo_t *, void *, std::size_t,
                                     sycl::queue *stream) {
  using namespace cu2sycl::blas::detail;
  if (!lt) return CUBLAS_STATUS_NOT_INITIALIZED;
  if (!alpha || !beta || !D) return CUBLAS_STATUS_INVALID_VALUE;
  gemm_args g;
  const cublasStatus_t s = lt_problem(d, La, Lb, Lc, Ld, g);
  if (s != CUBLAS_STATUS_SUCCESS) return s;
  cublasContext ctx;
  ctx.stream = stream;
  ctx.pointer_mode = d->pointer_mode == CUBLASLT_POINTER_MODE_DEVICE ? CUBLAS_POINTER_MODE_DEVICE
                                                                       : CUBLAS_POINTER_MODE_HOST;
  g.alpha = make_scalar(&ctx, alpha, elem::f32);
  g.beta = make_scalar(&ctx, beta, elem::f32);
  g.a.base = A;
  g.b.base = B;
  g.c.base = C ? C : D;
  if (!C) g.ldc = g.ldd;
  g.d.base = D;
  return gemm(&ctx, g);
}

#include "cu2sycl/cublas_level12.hpp"
