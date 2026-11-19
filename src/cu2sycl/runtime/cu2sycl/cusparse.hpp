// cu2sycl/cusparse.hpp — cuSPARSE subset for translated code.
//
// Replaces <cusparse.h> / <cusparse_v2.h> with a pure-SYCL implementation (no
// oneMKL): every routine is a handful of portable kernels enqueued on the
// handle's stream (cudaStream_t is `sycl::queue *`; nullptr = default stream).
//
//   handles      cusparseCreate / Destroy / SetStream / GetStream /
//                SetPointerMode / GetPointerMode / GetVersion,
//                cusparseGetErrorString / cusparseGetErrorName
//   descriptors  sparse matrices (CSR, CSC, COO; 32- or 64-bit indices, zero or
//                one based, strided batches), dense matrices (row / column
//                major, strided batches), dense and sparse vectors, and the
//                legacy cusparseMatDescr_t
//   generic API  SpMV, SpMM, SpGEMM (workEstimation / compute / copy), SDDMM,
//                SpSM, SpSV, SparseToDense, DenseToSparse, Gather, Scatter
//   conversions  Csr2cscEx2, Xcsrsort, CreateIdentityPermutation, Snnz / Dnnz,
//                Sgthr / Dgthr
//   precond.     csrilu02 (S / D: bufferSize, analysis, factorization,
//                Xcsrilu02_zeroPivot), level scheduled
//
// Values are float or double (CUDA_R_32F / CUDA_R_64F); routines that only move
// values (Csr2cscEx2, SparseToDense, Gather, Scatter) accept any element size.
// alpha / beta are read through the handle's pointer mode (host by default).
// beta == 0 means the output is not read.  Routines whose results the host
// needs on return (SpGEMM_compute's nnz, DenseToSparse_analysis' nnz, Snnz's
// total in host pointer mode, SpSM/SpSV_analysis) block; everything else is
// asynchronous on the handle's stream.  Workspace sizes reported by the
// *_bufferSize queries are small; temporary storage lives in the handle (and,
// for SpGEMM and SpSM, in their descriptors).
//
// Algorithms: CSR SpMV/SpMM gather (sub-group per row for long rows), atomic
// scatter for transposed / CSC / COO operands; SpGEMM is row-wise
// expand-sort-compress (sorted column indices, like cuSPARSE); SpSM is level
// scheduled when the dependency graph is shallow and one work-item per
// right-hand side otherwise.  Floating-point results may differ from cuSPARSE
// in the last bits (summation order).
#pragma once
#include "cu2sycl/exceptions.hpp"

#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

#include "cu2sycl/runtime.hpp"

#define CU2SYCL_CUSPARSE 1  // this header, not NVIDIA's
#define CUSPARSE_VER_MAJOR 12
#define CUSPARSE_VER_MINOR 5
#define CUSPARSE_VER_PATCH 10
#define CUSPARSE_VER_BUILD 0
#define CUSPARSE_VERSION (CUSPARSE_VER_MAJOR * 1000 + CUSPARSE_VER_MINOR * 100 + CUSPARSE_VER_PATCH)

// ---------------------------------------------------------------------------
// library_types.h (shared with cu2sycl/cublas.hpp)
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
// cusparse.h enums
// ---------------------------------------------------------------------------
typedef enum {
  CUSPARSE_STATUS_SUCCESS = 0,
  CUSPARSE_STATUS_NOT_INITIALIZED = 1,
  CUSPARSE_STATUS_ALLOC_FAILED = 2,
  CUSPARSE_STATUS_INVALID_VALUE = 3,
  CUSPARSE_STATUS_ARCH_MISMATCH = 4,
  CUSPARSE_STATUS_MAPPING_ERROR = 5,
  CUSPARSE_STATUS_EXECUTION_FAILED = 6,
  CUSPARSE_STATUS_INTERNAL_ERROR = 7,
  CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED = 8,
  CUSPARSE_STATUS_ZERO_PIVOT = 9,
  CUSPARSE_STATUS_NOT_SUPPORTED = 10,
  CUSPARSE_STATUS_INSUFFICIENT_RESOURCES = 11
} cusparseStatus_t;

typedef enum { CUSPARSE_POINTER_MODE_HOST = 0, CUSPARSE_POINTER_MODE_DEVICE = 1 } cusparsePointerMode_t;
typedef enum { CUSPARSE_ACTION_SYMBOLIC = 0, CUSPARSE_ACTION_NUMERIC = 1 } cusparseAction_t;
typedef enum {
  CUSPARSE_MATRIX_TYPE_GENERAL = 0,
  CUSPARSE_MATRIX_TYPE_SYMMETRIC = 1,
  CUSPARSE_MATRIX_TYPE_HERMITIAN = 2,
  CUSPARSE_MATRIX_TYPE_TRIANGULAR = 3
} cusparseMatrixType_t;
typedef enum { CUSPARSE_FILL_MODE_LOWER = 0, CUSPARSE_FILL_MODE_UPPER = 1 } cusparseFillMode_t;
typedef enum { CUSPARSE_DIAG_TYPE_NON_UNIT = 0, CUSPARSE_DIAG_TYPE_UNIT = 1 } cusparseDiagType_t;
typedef enum { CUSPARSE_INDEX_BASE_ZERO = 0, CUSPARSE_INDEX_BASE_ONE = 1 } cusparseIndexBase_t;
typedef enum {
  CUSPARSE_OPERATION_NON_TRANSPOSE = 0,
  CUSPARSE_OPERATION_TRANSPOSE = 1,
  CUSPARSE_OPERATION_CONJUGATE_TRANSPOSE = 2
} cusparseOperation_t;
typedef enum { CUSPARSE_DIRECTION_ROW = 0, CUSPARSE_DIRECTION_COLUMN = 1 } cusparseDirection_t;
typedef enum { CUSPARSE_SOLVE_POLICY_NO_LEVEL = 0, CUSPARSE_SOLVE_POLICY_USE_LEVEL = 1 } cusparseSolvePolicy_t;
typedef enum {
  CUSPARSE_FORMAT_CSR = 1,
  CUSPARSE_FORMAT_CSC = 2,
  CUSPARSE_FORMAT_COO = 3,
  CUSPARSE_FORMAT_BLOCKED_ELL = 5,
  CUSPARSE_FORMAT_BSR = 6,
  CUSPARSE_FORMAT_SLICED_ELLPACK = 7
} cusparseFormat_t;
typedef enum { CUSPARSE_ORDER_COL = 1, CUSPARSE_ORDER_ROW = 2 } cusparseOrder_t;
typedef enum { CUSPARSE_INDEX_16U = 1, CUSPARSE_INDEX_32I = 2, CUSPARSE_INDEX_64I = 3 } cusparseIndexType_t;
typedef enum { CUSPARSE_SPMAT_FILL_MODE = 0, CUSPARSE_SPMAT_DIAG_TYPE = 1 } cusparseSpMatAttribute_t;
typedef enum {
  CUSPARSE_SPMV_ALG_DEFAULT = 0,
  CUSPARSE_SPMV_COO_ALG1 = 1,
  CUSPARSE_SPMV_CSR_ALG1 = 2,
  CUSPARSE_SPMV_CSR_ALG2 = 3,
  CUSPARSE_SPMV_COO_ALG2 = 4,
  CUSPARSE_SPMV_SELL_ALG1 = 5,
  CUSPARSE_SPMV_BSR_ALG1 = 6,
  CUSPARSE_MV_ALG_DEFAULT = 0,
  CUSPARSE_COOMV_ALG = 1,
  CUSPARSE_CSRMV_ALG1 = 2,
  CUSPARSE_CSRMV_ALG2 = 3
} cusparseSpMVAlg_t;
typedef enum {
  CUSPARSE_SPMM_ALG_DEFAULT = 0,
  CUSPARSE_SPMM_COO_ALG1 = 1,
  CUSPARSE_SPMM_COO_ALG2 = 2,
  CUSPARSE_SPMM_COO_ALG3 = 3,
  CUSPARSE_SPMM_COO_ALG4 = 5,
  CUSPARSE_SPMM_CSR_ALG1 = 4,
  CUSPARSE_SPMM_CSR_ALG2 = 6,
  CUSPARSE_SPMM_CSR_ALG3 = 12,
  CUSPARSE_SPMM_BLOCKED_ELL_ALG1 = 13,
  CUSPARSE_SPMM_BSR_ALG1 = 14,
  CUSPARSE_MM_ALG_DEFAULT = 0,
  CUSPARSE_COOMM_ALG1 = 1,
  CUSPARSE_COOMM_ALG2 = 2,
  CUSPARSE_COOMM_ALG3 = 3,
  CUSPARSE_CSRMM_ALG1 = 4
} cusparseSpMMAlg_t;
typedef enum {
  CUSPARSE_SPGEMM_DEFAULT = 0,
  CUSPARSE_SPGEMM_CSR_ALG_DETERMINITIC = 1,
  CUSPARSE_SPGEMM_CSR_ALG_NONDETERMINITIC = 2,
  CUSPARSE_SPGEMM_ALG1 = 3,
  CUSPARSE_SPGEMM_ALG2 = 4,
  CUSPARSE_SPGEMM_ALG3 = 5
} cusparseSpGEMMAlg_t;
typedef enum { CUSPARSE_SDDMM_ALG_DEFAULT = 0 } cusparseSDDMMAlg_t;
typedef enum { CUSPARSE_SPSM_ALG_DEFAULT = 0 } cusparseSpSMAlg_t;
typedef enum { CUSPARSE_SPSV_ALG_DEFAULT = 0 } cusparseSpSVAlg_t;
typedef enum { CUSPARSE_SPARSETODENSE_ALG_DEFAULT = 0 } cusparseSparseToDenseAlg_t;
typedef enum { CUSPARSE_DENSETOSPARSE_ALG_DEFAULT = 0 } cusparseDenseToSparseAlg_t;
typedef enum {
  CUSPARSE_CSR2CSC_ALG_DEFAULT = 1,
  CUSPARSE_CSR2CSC_ALG1 = 1,
  CUSPARSE_CSR2CSC_ALG2 = 2
} cusparseCsr2CscAlg_t;

// ---------------------------------------------------------------------------
// opaque objects
// ---------------------------------------------------------------------------
struct cusparseContext {
  sycl::queue *stream = nullptr;  // nullptr: the default stream
  cusparsePointerMode_t pointer_mode = CUSPARSE_POINTER_MODE_HOST;
  void *scratch = nullptr;        // device scratch, grown on demand
  std::size_t scratch_bytes = 0;
  sycl::queue *scratch_q = nullptr;
};
typedef cusparseContext *cusparseHandle_t;

struct cusparseMatDescr {
  cusparseMatrixType_t type = CUSPARSE_MATRIX_TYPE_GENERAL;
  cusparseIndexBase_t base = CUSPARSE_INDEX_BASE_ZERO;
  cusparseFillMode_t fill = CUSPARSE_FILL_MODE_LOWER;
  cusparseDiagType_t diag = CUSPARSE_DIAG_TYPE_NON_UNIT;
};
typedef cusparseMatDescr *cusparseMatDescr_t;

struct cusparseSpMatDescr {
  cusparseFormat_t format = CUSPARSE_FORMAT_CSR;
  int64_t rows = 0, cols = 0, nnz = 0;
  void *ptr = nullptr;     // CSR row offsets / CSC column offsets
  void *idx = nullptr;     // CSR column indices / CSC row indices / COO column indices
  void *rowidx = nullptr;  // COO row indices
  void *val = nullptr;
  cusparseIndexType_t ptr_type = CUSPARSE_INDEX_32I, idx_type = CUSPARSE_INDEX_32I;
  cusparseIndexBase_t base = CUSPARSE_INDEX_BASE_ZERO;
  cudaDataType dtype = CUDA_R_32F;
  int batch = 1;
  int64_t ptr_stride = 0;  // CSR/CSC offsets batch stride
  int64_t idx_stride = 0;  // indices / values batch stride
  cusparseFillMode_t fill = CUSPARSE_FILL_MODE_LOWER;
  cusparseDiagType_t diag = CUSPARSE_DIAG_TYPE_NON_UNIT;
};
typedef cusparseSpMatDescr *cusparseSpMatDescr_t;
typedef cusparseSpMatDescr *cusparseConstSpMatDescr_t;

struct cusparseDnMatDescr {
  int64_t rows = 0, cols = 0, ld = 0;
  void *val = nullptr;
  cudaDataType dtype = CUDA_R_32F;
  cusparseOrder_t order = CUSPARSE_ORDER_COL;
  int batch = 1;
  int64_t stride = 0;
};
typedef cusparseDnMatDescr *cusparseDnMatDescr_t;
typedef cusparseDnMatDescr *cusparseConstDnMatDescr_t;

struct cusparseDnVecDescr {
  int64_t size = 0;
  void *val = nullptr;
  cudaDataType dtype = CUDA_R_32F;
};
typedef cusparseDnVecDescr *cusparseDnVecDescr_t;
typedef cusparseDnVecDescr *cusparseConstDnVecDescr_t;

struct cusparseSpVecDescr {
  int64_t size = 0, nnz = 0;
  void *idx = nullptr, *val = nullptr;
  cusparseIndexType_t idx_type = CUSPARSE_INDEX_32I;
  cusparseIndexBase_t base = CUSPARSE_INDEX_BASE_ZERO;
  cudaDataType dtype = CUDA_R_32F;
};
typedef cusparseSpVecDescr *cusparseSpVecDescr_t;
typedef cusparseSpVecDescr *cusparseConstSpVecDescr_t;

struct cusparseSpGEMMDescr {
  int64_t m = 0, nnz = 0, flops = 0;
  int64_t *seg = nullptr;   // m+1: start of each row's expanded products
  int64_t *cnt = nullptr;   // m+1: C row offsets (0 based) after compute
  int64_t *keys = nullptr;  // expanded / compressed column indices
  void *vals = nullptr;     // expanded / compressed values
  int64_t cap_m = 0, cap_f = 0;
  std::size_t elem = 0;
  bool computed = false;
};
typedef cusparseSpGEMMDescr *cusparseSpGEMMDescr_t;

struct cusparseSpSMDescr {
  bool analyzed = false;
  bool levels = false;            // level-scheduled solve (else one item per rhs)
  int64_t *order = nullptr;       // rows sorted by level (device)
  int64_t cap = 0;
  std::vector<int64_t> level_ptr; // host
};
typedef cusparseSpSMDescr *cusparseSpSMDescr_t;
typedef cusparseSpSMDescr *cusparseSpSVDescr_t;

namespace cu2sycl {
namespace sparse {
namespace detail {

using i64 = std::int64_t;

/// An index array of either width, read and written as int64.
struct ixp {
  void *p;
  bool w64;
  i64 operator[](i64 i) const {
    return w64 ? static_cast<const i64 *>(p)[i] : (i64) static_cast<const std::int32_t *>(p)[i];
  }
  void set(i64 i, i64 v) const {
    if (w64) static_cast<i64 *>(p)[i] = v;
    else static_cast<std::int32_t *>(p)[i] = (std::int32_t)v;
  }
};
inline ixp mk_ix(void *p, cusparseIndexType_t t) { return ixp{p, t == CUSPARSE_INDEX_64I}; }
inline ixp mk_ix(const void *p, cusparseIndexType_t t) { return mk_ix(const_cast<void *>(p), t); }

template <class T>
struct dmat {
  T *p;
  i64 ld;
  bool row;
  T &operator()(i64 r, i64 c) const { return row ? p[r * ld + c] : p[r + c * ld]; }
  dmat at_batch(i64 off) const { return dmat{p + off, ld, row}; }
};
template <class T>
inline T opget(const dmat<T> &m, bool t, i64 r, i64 c) { return t ? m(c, r) : m(r, c); }

template <class T>
struct scal {
  T h;
  const T *d;
  T get() const { return d ? *d : h; }
};

template <class T>
inline void atomic_add(T &x, T v) {
  sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                   sycl::access::address_space::global_space> a(x);
  a.fetch_add(v);
}

struct raw16 { std::uint64_t a, b; };

inline std::size_t dt_size(cudaDataType t) {
  switch (t) {
    case CUDA_R_8I: case CUDA_R_8U: case CUDA_R_8F_E4M3: case CUDA_R_8F_E5M2: return 1;
    case CUDA_R_16F: case CUDA_R_16BF: case CUDA_R_16I: case CUDA_R_16U: case CUDA_C_8I: case CUDA_C_8U: return 2;
    case CUDA_R_32F: case CUDA_R_32I: case CUDA_R_32U: case CUDA_C_16F: case CUDA_C_16BF: return 4;
    case CUDA_R_64F: case CUDA_C_32F: case CUDA_R_64I: case CUDA_R_64U: case CUDA_C_32I: return 8;
    case CUDA_C_64F: case CUDA_C_64I: return 16;
    default: return 0;
  }
}

template <class F>
inline cusparseStatus_t guarded(F &&f) {
  CU2SYCL_TRY {
    return f();
  } CU2SYCL_CATCH(std::bad_alloc & cu2sycl_unused_e_) {
    return CUSPARSE_STATUS_ALLOC_FAILED;
  } CU2SYCL_CATCH(sycl::exception &e) {
    std::fprintf(stderr, "cu2sycl cusparse: %s\n", e.what());
    return CUSPARSE_STATUS_EXECUTION_FAILED;
  } CU2SYCL_CATCH_ALL {
    return CUSPARSE_STATUS_INTERNAL_ERROR;
  }
}

/// Arithmetic routines: float / double.
template <class F>
inline cusparseStatus_t by_type(cudaDataType t, F &&f) {
  switch (t) {
    case CUDA_R_32F: return f(float());
    case CUDA_R_64F: return f(double());
    default: return CUSPARSE_STATUS_NOT_SUPPORTED;
  }
}
/// Data-movement routines: any element size.
template <class F>
inline cusparseStatus_t by_size(std::size_t s, F &&f) {
  switch (s) {
    case 1: return f(std::uint8_t());
    case 2: return f(std::uint16_t());
    case 4: return f(std::uint32_t());
    case 8: return f(std::uint64_t());
    case 16: return f(raw16());
    default: return CUSPARSE_STATUS_NOT_SUPPORTED;
  }
}

inline bool idx_ok(cusparseIndexType_t t) { return t == CUSPARSE_INDEX_32I || t == CUSPARSE_INDEX_64I; }

template <class T>
inline scal<T> mk_scal(cusparseHandle_t h, const void *p, cudaDataType ct) {
  if (h->pointer_mode == CUSPARSE_POINTER_MODE_DEVICE) return scal<T>{T(0), static_cast<const T *>(p)};
  T v = ct == CUDA_R_64F ? (T) * static_cast<const double *>(p) : (T) * static_cast<const float *>(p);
  return scal<T>{v, nullptr};
}

inline sycl::queue &queue_of(cusparseHandle_t h) { return cu2sycl::stream(h->stream); }

/// Device scratch owned by the handle (grown on demand, reused across calls).
inline void *scratch(cusparseHandle_t h, sycl::queue &q, std::size_t bytes) {
  if (h->scratch_q && h->scratch_q != &q) cu2sycl::device_synchronize();
  h->scratch_q = &q;
  if (bytes < 256) bytes = 256;
  if (bytes > h->scratch_bytes) {
    q.wait();
    if (h->scratch) sycl::free(h->scratch, q.get_context());
    bytes = std::max(bytes, 2 * h->scratch_bytes);
    h->scratch = nullptr;
    h->scratch_bytes = 0;
    h->scratch = sycl::malloc_device(bytes, q);
    if (!h->scratch) CU2SYCL_THROW(std::bad_alloc());
    h->scratch_bytes = bytes;
  }
  return h->scratch;
}
inline std::size_t align8(std::size_t b) { return (b + 255) & ~std::size_t(255); }

template <class T>
inline T *dev_alloc(sycl::queue &q, i64 n) {
  T *p = sycl::malloc_device<T>((std::size_t)std::max<i64>(n, 1), q);
  if (!p) CU2SYCL_THROW(std::bad_alloc());
  return p;
}
inline void dev_free(void *p) {
  if (p) sycl::free(p, cu2sycl::default_queue().get_context());
}

/// Elementwise loop: f(i) for i in [0, n), grid-stride so ids fit in int.
template <class F>
inline void pfor(sycl::queue &q, i64 n, F f) {
  if (n <= 0) return;
  const i64 cap = i64(1) << 22;
  const i64 t = n < cap ? n : cap;
  cu2sycl::launch_range(q, sycl::range<1>((std::size_t)t), [=](sycl::id<1> it) {
    for (i64 i = (i64)it[0]; i < n; i += t) f(i);
  });
}

/// One sub-group per line: f(sub_group, line) for line in [0, n).
template <class F>
inline void sg_for(sycl::queue &q, i64 n, F f) {
  if (n <= 0) return;
  constexpr std::size_t WG = 128;
  i64 groups = (n * 32 + (i64)WG - 1) / (i64)WG;
  if (groups > 65536) groups = 65536;
  q.parallel_for(sycl::nd_range<1>((std::size_t)groups * WG, WG), [=](sycl::nd_item<1> it) {
    auto sg = it.get_sub_group();
    const i64 nsg = (i64)sg.get_group_range()[0];
    const i64 total = (i64)it.get_group_range(0) * nsg;
    for (i64 l = (i64)it.get_group(0) * nsg + (i64)sg.get_group_id()[0]; l < n; l += total) f(sg, l);
  });
}

// Exclusive scan of in[0, n) into out[0, n], out[n] = total (in may be out).
constexpr int SCAN_WG = 256, SCAN_PER = 16;
constexpr i64 SCAN_CHUNK = (i64)SCAN_WG * SCAN_PER;
inline std::size_t scan_tmp_bytes(i64 n) { return (std::size_t)((n + SCAN_CHUNK - 1) / SCAN_CHUNK + 1) * 8; }
inline void scan(sycl::queue &q, const i64 *in, i64 *out, i64 n, i64 *tmp) {
  const i64 nb = (n + SCAN_CHUNK - 1) / SCAN_CHUNK;
  if (nb > 0)
    q.parallel_for(sycl::nd_range<1>((std::size_t)nb * SCAN_WG, SCAN_WG), [=](sycl::nd_item<1> it) {
      const i64 base = (i64)it.get_group(0) * SCAN_CHUNK + (i64)it.get_local_id(0) * SCAN_PER;
      i64 s = 0;
      for (int k = 0; k < SCAN_PER; ++k)
        if (base + k < n) s += in[base + k];
      const i64 t = sycl::reduce_over_group(it.get_group(), s, sycl::plus<i64>());
      if (it.get_local_id(0) == 0) tmp[it.get_group(0)] = t;
    });
  q.single_task([=] {
    i64 run = 0;
    for (i64 b = 0; b < nb; ++b) {
      const i64 v = tmp[b];
      tmp[b] = run;
      run += v;
    }
    tmp[nb] = run;
    out[n] = run;
  });
  if (nb > 0)
    q.parallel_for(sycl::nd_range<1>((std::size_t)nb * SCAN_WG, SCAN_WG), [=](sycl::nd_item<1> it) {
      const i64 base = (i64)it.get_group(0) * SCAN_CHUNK + (i64)it.get_local_id(0) * SCAN_PER;
      i64 v[SCAN_PER];
      i64 s = 0;
      for (int k = 0; k < SCAN_PER; ++k) {
        v[k] = base + k < n ? in[base + k] : 0;
        s += v[k];
      }
      i64 pre = sycl::exclusive_scan_over_group(it.get_group(), s, sycl::plus<i64>()) + tmp[it.get_group(0)];
      for (int k = 0; k < SCAN_PER; ++k)
        if (base + k < n) {
          out[base + k] = pre;
          pre += v[k];
        }
    });
}

inline i64 read_i64(sycl::queue &q, const i64 *p) {
  i64 v = 0;
  q.memcpy(&v, p, sizeof v).wait_and_throw();
  return v;
}

/// In-place sort of n keys (key(i) / swp(i, j) over a segment).
template <class K, class S>
inline void hsort(i64 n, K key, S swp) {
  if (n < 2) return;
  if (n <= 16) {
    for (i64 i = 1; i < n; ++i)
      for (i64 j = i; j > 0 && key(j) < key(j - 1); --j) swp(j, j - 1);
    return;
  }
  auto sift = [&](i64 r, i64 end) {
    for (;;) {
      i64 c = 2 * r + 1;
      if (c >= end) return;
      if (c + 1 < end && key(c) < key(c + 1)) ++c;
      if (key(r) < key(c)) {
        swp(r, c);
        r = c;
      } else {
        return;
      }
    }
  };
  for (i64 s = n / 2 - 1; s >= 0; --s) sift(s, n);
  for (i64 e = n - 1; e > 0; --e) {
    swp(0, e);
    sift(0, e);
  }
}

/// A compressed matrix seen as CSR: CSC is the CSR of the transpose.
struct cview {
  i64 nmaj, nmin;
  ixp ptr, idx;
  bool trans;
  i64 base;
};
inline cview csr_view(const cusparseSpMatDescr *A) {
  const bool csc = A->format == CUSPARSE_FORMAT_CSC;
  return cview{csc ? A->cols : A->rows, csc ? A->rows : A->cols, mk_ix(A->ptr, A->ptr_type),
               mk_ix(A->idx, A->idx_type), csc, (i64)A->base};
}
inline bool sp_ok(const cusparseSpMatDescr *A) {
  if (!A) return false;
  if (A->format != CUSPARSE_FORMAT_CSR && A->format != CUSPARSE_FORMAT_CSC && A->format != CUSPARSE_FORMAT_COO)
    return false;
  if (!idx_ok(A->idx_type)) return false;
  if (A->format != CUSPARSE_FORMAT_COO && !idx_ok(A->ptr_type)) return false;
  return true;
}

template <class T>
inline void scale_dense(sycl::queue &q, dmat<T> C, i64 Cs, i64 M, i64 N, int batch, scal<T> beta) {
  const i64 MN = M * N;
  pfor(q, MN * batch, [=](i64 g) {
    const i64 b = g / MN, r = g % MN, i = r / N, j = r % N;
    T &c = C.at_batch(b * Cs)(i, j);
    const T bt = beta.get();
    c = bt == T(0) ? T(0) : bt * c;
  });
}

inline void set_flag(int *f) {
  sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                   sycl::access::address_space::global_space>(*f).store(1);
}

/// Row-gather product C = alpha A op(B) + beta C over a CSR view (rows of V are
/// rows of C).  With R.p set (COO row indices, V.ptr derived from them by binary
/// search), every entry's row is checked and *flag set if the COO input turns
/// out not to be sorted by row.
template <class T>
inline void gather(sycl::queue &q, cview V, i64 Aps, i64 Ais, const T *Av, bool tB, scal<T> alpha, dmat<T> B, i64 Bs,
                   scal<T> beta, dmat<T> C, i64 Cs, i64 M, i64 N, int batch, i64 nnz, ixp R, int *flag) {
  const i64 base = V.base;
  auto row_ok = [=](i64 i, i64 s0, i64 s1) {
    if (R.p && (s1 < s0 || (i == 0 && s0 != 0) || (i == M - 1 && s1 != nnz))) set_flag(flag);
  };
  if (N == 1 && nnz >= 8 * std::max<i64>(M, 1)) {  // long rows: a sub-group per row
    sg_for(q, M * batch, [=](sycl::sub_group sg, i64 l) {
      const i64 b = l / M, i = l % M;
      const i64 s0 = V.ptr[b * Aps + i] - base, s1 = V.ptr[b * Aps + i + 1] - base;
      const dmat<T> Bb = B.at_batch(b * Bs);
      T acc = T(0);
      bool bad = false;
      for (i64 k = s0 + (i64)sg.get_local_id()[0]; k < s1; k += (i64)sg.get_local_range()[0]) {
        acc += Av[b * Ais + k] * opget(Bb, tB, V.idx[b * Ais + k] - base, 0);
        if (R.p) bad |= R[b * Ais + k] - base != i;
      }
      if (bad) set_flag(flag);
      acc = sycl::reduce_over_group(sg, acc, sycl::plus<T>());
      if (sg.get_local_id()[0] == 0) {
        row_ok(i, s0, s1);
        T &c = C.at_batch(b * Cs)(i, 0);
        const T bt = beta.get();
        c = alpha.get() * acc + (bt == T(0) ? T(0) : bt * c);
      }
    });
    return;
  }
  const i64 MN = M * N;
  pfor(q, MN * batch, [=](i64 g) {
    const i64 b = g / MN, r = g % MN, i = r / N, j = r % N;
    const i64 s0 = V.ptr[b * Aps + i] - base, s1 = V.ptr[b * Aps + i + 1] - base;
    const dmat<T> Bb = B.at_batch(b * Bs);
    T acc = T(0);
    bool bad = false;
    for (i64 k = s0; k < s1; ++k) {
      acc += Av[b * Ais + k] * opget(Bb, tB, V.idx[b * Ais + k] - base, j);
      if (R.p && j == 0) bad |= R[b * Ais + k] - base != i;
    }
    if (bad) set_flag(flag);
    if (j == 0) row_ok(i, s0, s1);
    T &c = C.at_batch(b * Cs)(i, j);
    const T bt = beta.get();
    c = alpha.get() * acc + (bt == T(0) ? T(0) : bt * c);
  });
}

/// C = alpha op(A) op(B) + beta C (C is M x N, op(A) is M x K), strided batches.
template <class T>
inline void spmm(cusparseHandle_t h, sycl::queue &q, bool tA, bool tB, scal<T> alpha, const cusparseSpMatDescr *A,
                 dmat<T> B, i64 Bs, scal<T> beta, dmat<T> C, i64 Cs, i64 M, i64 N, int batch) {
  const T *Av = static_cast<const T *>(A->val);
  const i64 Aps = A->batch > 1 ? A->ptr_stride : 0, Ais = A->batch > 1 ? A->idx_stride : 0;
  const i64 base = (i64)A->base;
  if (A->format == CUSPARSE_FORMAT_COO) {
    const ixp R = mk_ix(A->rowidx, A->idx_type), Ci = mk_ix(A->idx, A->idx_type);
    const i64 nnz = A->nnz;
    if (tA) {  // rows of op(A) are COO columns: atomic scatter
      scale_dense(q, C, Cs, M, N, batch, beta);
      pfor(q, nnz * N * batch, [=](i64 g) {
        const i64 b = g / (nnz * N), r = g % (nnz * N), e = r / N, j = r % N;
        const i64 row = Ci[b * Ais + e] - base, col = R[b * Ais + e] - base;
        atomic_add(C.at_batch(b * Cs)(row, j), alpha.get() * Av[b * Ais + e] * opget(B.at_batch(b * Bs), tB, col, j));
      });
      return;
    }
    // COO sorted by row (what cuSPARSE expects): derive row offsets by binary
    // search and run the deterministic CSR gather into a temporary, checking
    // the order on the way.  Unsorted input falls back to run-accumulated
    // atomics; both outcomes are resolved on the device (no host sync).
    const i64 rpn = (M + 1) * batch, MN = M * N;
    const std::size_t o1 = align8((std::size_t)rpn * 8), o2 = align8((std::size_t)(MN * batch) * sizeof(T));
    char *s = static_cast<char *>(scratch(h, q, o1 + o2 + 8));
    i64 *rp = reinterpret_cast<i64 *>(s);
    T *tmp = reinterpret_cast<T *>(s + o1);
    int *flag = reinterpret_cast<int *>(s + o1 + o2);
    q.memset(flag, 0, sizeof(int));
    pfor(q, rpn, [=](i64 g) {
      const i64 b = g / (M + 1), r = g % (M + 1);
      i64 lo = 0, hi = nnz;
      while (lo < hi) {
        const i64 mid = (lo + hi) / 2;
        if (R[b * Ais + mid] - base < r) lo = mid + 1;
        else hi = mid;
      }
      rp[g] = lo + base;
    });
    const cview V{M, 0, ixp{rp, true}, Ci, false, base};
    gather<T>(q, V, M + 1, Ais, Av, tB, scal<T>{T(1), nullptr}, B, Bs, scal<T>{T(0), nullptr},
              dmat<T>{tmp, N, true}, MN, M, N, batch, nnz, R, flag);
    pfor(q, MN * batch, [=](i64 g) {
      const i64 b = g / MN, r = g % MN, i = r / N, j = r % N;
      T &c = C.at_batch(b * Cs)(i, j);
      const T bt = beta.get();
      const T old = bt == T(0) ? T(0) : bt * c;
      c = *flag ? old : alpha.get() * tmp[g] + old;
    });
    constexpr i64 E = 32;  // unsorted fallback: E consecutive entries per item, one atomic per run
    const i64 chunks = (nnz + E - 1) / E;
    pfor(q, chunks * N * batch, [=](i64 g) {
      if (!*flag) return;
      const i64 b = g / (chunks * N), r = g % (chunks * N), ch = r / N, j = r % N;
      const dmat<T> Bb = B.at_batch(b * Bs), Cb = C.at_batch(b * Cs);
      const i64 e1 = std::min(nnz, (ch + 1) * E);
      i64 cur = -1;
      T acc = T(0);
      for (i64 e = ch * E; e < e1; ++e) {
        const i64 row = R[b * Ais + e] - base;
        if (row != cur) {
          if (cur >= 0) atomic_add(Cb(cur, j), alpha.get() * acc);
          cur = row;
          acc = T(0);
        }
        acc += Av[b * Ais + e] * opget(Bb, tB, Ci[b * Ais + e] - base, j);
      }
      if (cur >= 0) atomic_add(Cb(cur, j), alpha.get() * acc);
    });
    return;
  }
  const cview V = csr_view(A);
  if (V.trans == tA) {  // gather: stored rows are rows of op(A)
    gather<T>(q, V, Aps, Ais, Av, tB, alpha, B, Bs, beta, C, Cs, M, N, batch, A->nnz, ixp{nullptr, false}, nullptr);
    return;
  }
  // scatter: stored row s holds column s of op(A)
  scale_dense(q, C, Cs, M, N, batch, beta);
  const i64 S = V.nmaj;
  pfor(q, S * N * batch, [=](i64 g) {
    const i64 b = g / (S * N), r = g % (S * N), s = r / N, j = r % N;
    const i64 s0 = V.ptr[b * Aps + s] - base, s1 = V.ptr[b * Aps + s + 1] - base;
    const T x = alpha.get() * opget(B.at_batch(b * Bs), tB, s, j);
    const dmat<T> Cb = C.at_batch(b * Cs);
    for (i64 k = s0; k < s1; ++k) atomic_add(Cb(V.idx[b * Ais + k] - base, j), Av[b * Ais + k] * x);
  });
}

/// SDDMM: C = alpha (op(A) op(B)) .* spy(C) + beta C, K = inner dimension.
template <class T>
inline void sddmm(sycl::queue &q, bool tA, bool tB, scal<T> alpha, dmat<T> A, i64 As, dmat<T> B, i64 Bs,
                  scal<T> beta, const cusparseSpMatDescr *C, i64 K, int batch) {
  T *Cv = static_cast<T *>(C->val);
  const i64 Cps = C->batch > 1 ? C->ptr_stride : 0, Cis = C->batch > 1 ? C->idx_stride : 0;
  const i64 base = (i64)C->base, nnz = C->nnz;
  const bool coo = C->format == CUSPARSE_FORMAT_COO, csc = C->format == CUSPARSE_FORMAT_CSC;
  const ixp P = coo ? ixp{nullptr, false} : mk_ix(C->ptr, C->ptr_type);
  const ixp I = mk_ix(C->idx, C->idx_type);
  const ixp R = coo ? mk_ix(C->rowidx, C->idx_type) : ixp{nullptr, false};
  const i64 nmaj = csc ? C->cols : C->rows;
  pfor(q, nnz * batch, [=](i64 g) {
    const i64 b = g / nnz, e = g % nnz;
    i64 row, col;
    if (coo) {
      row = R[b * Cis + e] - base;
      col = I[b * Cis + e] - base;
    } else {
      i64 lo = 0, hi = nmaj;
      while (hi - lo > 1) {
        const i64 mid = (lo + hi) / 2;
        if (P[b * Cps + mid] - base <= e) lo = mid;
        else hi = mid;
      }
      row = lo;
      col = I[b * Cis + e] - base;
      if (csc) std::swap(row, col);
    }
    const dmat<T> Ab = A.at_batch(b * As), Bb = B.at_batch(b * Bs);
    T acc = T(0);
    for (i64 k = 0; k < K; ++k) acc += opget(Ab, tA, row, k) * opget(Bb, tB, k, col);
    T &c = Cv[b * Cis + e];
    const T bt = beta.get();
    c = alpha.get() * acc + (bt == T(0) ? T(0) : bt * c);
  });
}

/// Triangular solve op(A) C = alpha op(B); A is CSR or CSC, C is m x nrhs.
struct tri {
  cview V;
  bool effT, lower, unit;  // in terms of the stored CSR matrix M (A, or A^T for CSC)
};
inline tri tri_of(const cusparseSpMatDescr *A, bool tA) {
  tri t;
  t.V = csr_view(A);
  t.effT = tA != t.V.trans;
  t.lower = (A->fill == CUSPARSE_FILL_MODE_LOWER) != t.V.trans;
  t.unit = A->diag == CUSPARSE_DIAG_TYPE_UNIT;
  return t;
}

inline void tri_analysis(sycl::queue &q, const cusparseSpMatDescr *A, bool tA, cusparseSpSMDescr *d) {
  const tri t = tri_of(A, tA);
  d->analyzed = true;
  d->levels = false;
  if (t.effT) return;  // transposed solves use the per-rhs sweep
  const i64 m = t.V.nmaj, base = t.V.base;
  const std::size_t pw = t.V.ptr.w64 ? 8 : 4, iw = t.V.idx.w64 ? 8 : 4;
  std::vector<unsigned char> pb((std::size_t)(m + 1) * pw);
  q.memcpy(pb.data(), t.V.ptr.p, pb.size()).wait_and_throw();
  const ixp hp{pb.data(), t.V.ptr.w64};
  const i64 nnz = hp[m] - hp[0];
  std::vector<unsigned char> ib((std::size_t)std::max<i64>(nnz, 1) * iw);
  if (nnz > 0)
    q.memcpy(ib.data(), static_cast<const unsigned char *>(t.V.idx.p) + (hp[0] - base) * (i64)iw, (std::size_t)nnz * iw)
        .wait_and_throw();
  const ixp hi{ib.data(), t.V.idx.w64};
  const i64 off = hp[0];
  std::vector<i64> lvl((std::size_t)m, 0);
  i64 nl = 0;
  for (i64 s = 0; s < m; ++s) {
    const i64 i = t.lower ? s : m - 1 - s;
    i64 L = 0;
    for (i64 k = hp[i] - off; k < hp[i + 1] - off; ++k) {
      const i64 c = hi[k] - base;
      if (t.lower ? c < i : c > i) L = std::max(L, lvl[c] + 1);
    }
    lvl[i] = L;
    nl = std::max(nl, L + 1);
  }
  if (!(nl <= 32 || nl * 2000 <= nnz)) return;
  d->level_ptr.assign((std::size_t)nl + 1, 0);
  for (i64 i = 0; i < m; ++i) d->level_ptr[lvl[i] + 1]++;
  for (i64 l = 0; l < nl; ++l) d->level_ptr[l + 1] += d->level_ptr[l];
  std::vector<i64> order((std::size_t)std::max<i64>(m, 1)), pos(d->level_ptr.begin(), d->level_ptr.end() - 1);
  for (i64 i = 0; i < m; ++i) order[pos[lvl[i]]++] = i;
  if (d->cap < m) {
    q.wait();
    dev_free(d->order);
    d->order = nullptr;
    d->order = dev_alloc<i64>(q, m);
    d->cap = m;
  }
  if (m > 0) q.memcpy(d->order, order.data(), (std::size_t)m * sizeof(i64)).wait_and_throw();
  d->levels = true;
}

template <class T>
inline void tri_solve(sycl::queue &q, const cusparseSpMatDescr *A, bool tA, const cusparseSpSMDescr *d, scal<T> alpha,
                      dmat<T> B, bool tB, dmat<T> C, i64 nrhs) {
  const tri t = tri_of(A, tA);
  const cview V = t.V;
  const T *Av = static_cast<const T *>(A->val);
  const i64 m = V.nmaj, base = V.base;
  const bool lower = t.lower, unit = t.unit;
  auto row_solve = [=](i64 i, i64 j) {
    T s = alpha.get() * opget(B, tB, i, j), dg = T(1);
    for (i64 k = V.ptr[i] - base; k < V.ptr[i + 1] - base; ++k) {
      const i64 c = V.idx[k] - base;
      if (lower ? c < i : c > i) s -= Av[k] * C(c, j);
      else if (c == i) dg = Av[k];
    }
    C(i, j) = unit ? s : s / dg;
  };
  if (!t.effT && d && d->levels) {
    const i64 *order = d->order;
    for (std::size_t l = 0; l + 1 < d->level_ptr.size(); ++l) {
      const i64 l0 = d->level_ptr[l], len = d->level_ptr[l + 1] - l0;
      pfor(q, len * nrhs, [=](i64 g) { row_solve(order[l0 + g / nrhs], g % nrhs); });
    }
    return;
  }
  if (!t.effT) {
    pfor(q, nrhs, [=](i64 j) {
      for (i64 s = 0; s < m; ++s) row_solve(lower ? s : m - 1 - s, j);
    });
    return;
  }
  // op(M) = M^T: column sweep (M lower -> M^T upper: backwards)
  pfor(q, nrhs, [=](i64 j) {
    const T al = alpha.get();
    for (i64 i = 0; i < m; ++i) C(i, j) = al * opget(B, tB, i, j);
    for (i64 s = 0; s < m; ++s) {
      const i64 i = lower ? m - 1 - s : s;
      const i64 k0 = V.ptr[i] - base, k1 = V.ptr[i + 1] - base;
      T dg = T(1);
      if (!unit)
        for (i64 k = k0; k < k1; ++k)
          if (V.idx[k] - base == i) dg = Av[k];
      const T x = unit ? C(i, j) : C(i, j) / dg;
      C(i, j) = x;
      for (i64 k = k0; k < k1; ++k) {
        const i64 c = V.idx[k] - base;
        if (lower ? c < i : c > i) C(c, j) -= Av[k] * x;
      }
    }
  });
}

inline cusparseStatus_t spgemm_check(cusparseOperation_t opA, cusparseOperation_t opB, const cusparseSpMatDescr *A,
                                     const cusparseSpMatDescr *B, const cusparseSpMatDescr *C) {
  if (!A || !B || !C) return CUSPARSE_STATUS_INVALID_VALUE;
  if (opA != CUSPARSE_OPERATION_NON_TRANSPOSE || opB != CUSPARSE_OPERATION_NON_TRANSPOSE)
    return CUSPARSE_STATUS_NOT_SUPPORTED;
  if (A->format != CUSPARSE_FORMAT_CSR || B->format != CUSPARSE_FORMAT_CSR || C->format != CUSPARSE_FORMAT_CSR)
    return CUSPARSE_STATUS_NOT_SUPPORTED;
  if (!sp_ok(A) || !sp_ok(B) || !idx_ok(C->ptr_type) || !idx_ok(C->idx_type)) return CUSPARSE_STATUS_NOT_SUPPORTED;
  if (A->cols != B->rows) return CUSPARSE_STATUS_INVALID_VALUE;
  return CUSPARSE_STATUS_SUCCESS;
}

}  // namespace detail
}  // namespace sparse
}  // namespace cu2sycl

// ---------------------------------------------------------------------------
// handle, status
// ---------------------------------------------------------------------------
inline const char *cusparseGetErrorName(cusparseStatus_t s) {
  switch (s) {
    case CUSPARSE_STATUS_SUCCESS: return "CUSPARSE_STATUS_SUCCESS";
    case CUSPARSE_STATUS_NOT_INITIALIZED: return "CUSPARSE_STATUS_NOT_INITIALIZED";
    case CUSPARSE_STATUS_ALLOC_FAILED: return "CUSPARSE_STATUS_ALLOC_FAILED";
    case CUSPARSE_STATUS_INVALID_VALUE: return "CUSPARSE_STATUS_INVALID_VALUE";
    case CUSPARSE_STATUS_ARCH_MISMATCH: return "CUSPARSE_STATUS_ARCH_MISMATCH";
    case CUSPARSE_STATUS_MAPPING_ERROR: return "CUSPARSE_STATUS_MAPPING_ERROR";
    case CUSPARSE_STATUS_EXECUTION_FAILED: return "CUSPARSE_STATUS_EXECUTION_FAILED";
    case CUSPARSE_STATUS_INTERNAL_ERROR: return "CUSPARSE_STATUS_INTERNAL_ERROR";
    case CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED: return "CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED";
    case CUSPARSE_STATUS_ZERO_PIVOT: return "CUSPARSE_STATUS_ZERO_PIVOT";
    case CUSPARSE_STATUS_NOT_SUPPORTED: return "CUSPARSE_STATUS_NOT_SUPPORTED";
    case CUSPARSE_STATUS_INSUFFICIENT_RESOURCES: return "CUSPARSE_STATUS_INSUFFICIENT_RESOURCES";
  }
  return "CUSPARSE_STATUS_UNKNOWN";
}
inline const char *cusparseGetErrorString(cusparseStatus_t s) {
  switch (s) {
    case CUSPARSE_STATUS_SUCCESS: return "success";
    case CUSPARSE_STATUS_NOT_INITIALIZED: return "initialization error";
    case CUSPARSE_STATUS_ALLOC_FAILED: return "out of memory";
    case CUSPARSE_STATUS_INVALID_VALUE: return "invalid value";
    case CUSPARSE_STATUS_ARCH_MISMATCH: return "architecture mismatch";
    case CUSPARSE_STATUS_MAPPING_ERROR: return "mapping error";
    case CUSPARSE_STATUS_EXECUTION_FAILED: return "execution failed";
    case CUSPARSE_STATUS_INTERNAL_ERROR: return "internal operation failed";
    case CUSPARSE_STATUS_MATRIX_TYPE_NOT_SUPPORTED: return "matrix type not supported";
    case CUSPARSE_STATUS_ZERO_PIVOT: return "zero pivot";
    case CUSPARSE_STATUS_NOT_SUPPORTED: return "operation not supported";
    case CUSPARSE_STATUS_INSUFFICIENT_RESOURCES: return "insufficient resources";
  }
  return "unknown error";
}

inline cusparseStatus_t cusparseCreate(cusparseHandle_t *handle) {
  if (!handle) return CUSPARSE_STATUS_INVALID_VALUE;
  *handle = new (std::nothrow) cusparseContext();
  return *handle ? CUSPARSE_STATUS_SUCCESS : CUSPARSE_STATUS_ALLOC_FAILED;
}
inline cusparseStatus_t cusparseDestroy(cusparseHandle_t handle) {
  if (!handle) return CUSPARSE_STATUS_NOT_INITIALIZED;
  CU2SYCL_TRY { cu2sycl::device_synchronize(); } CU2SYCL_CATCH_ALL {}
  cu2sycl::sparse::detail::dev_free(handle->scratch);
  delete handle;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseSetStream(cusparseHandle_t handle, sycl::queue *stream) {
  if (!handle) return CUSPARSE_STATUS_NOT_INITIALIZED;
  handle->stream = stream;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseGetStream(cusparseHandle_t handle, sycl::queue **stream) {
  if (!handle) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!stream) return CUSPARSE_STATUS_INVALID_VALUE;
  *stream = handle->stream;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseSetPointerMode(cusparseHandle_t handle, cusparsePointerMode_t mode) {
  if (!handle) return CUSPARSE_STATUS_NOT_INITIALIZED;
  handle->pointer_mode = mode;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseGetPointerMode(cusparseHandle_t handle, cusparsePointerMode_t *mode) {
  if (!handle) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!mode) return CUSPARSE_STATUS_INVALID_VALUE;
  *mode = handle->pointer_mode;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseGetVersion(cusparseHandle_t handle, int *version) {
  if (!handle) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!version) return CUSPARSE_STATUS_INVALID_VALUE;
  *version = CUSPARSE_VERSION;
  return CUSPARSE_STATUS_SUCCESS;
}

// ---------------------------------------------------------------------------
// legacy matrix descriptor
// ---------------------------------------------------------------------------
inline cusparseStatus_t cusparseCreateMatDescr(cusparseMatDescr_t *d) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  *d = new (std::nothrow) cusparseMatDescr();
  return *d ? CUSPARSE_STATUS_SUCCESS : CUSPARSE_STATUS_ALLOC_FAILED;
}
inline cusparseStatus_t cusparseDestroyMatDescr(cusparseMatDescr_t d) { delete d; return CUSPARSE_STATUS_SUCCESS; }
inline cusparseStatus_t cusparseSetMatType(cusparseMatDescr_t d, cusparseMatrixType_t t) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  d->type = t;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseMatrixType_t cusparseGetMatType(const cusparseMatDescr_t d) { return d->type; }
inline cusparseStatus_t cusparseSetMatIndexBase(cusparseMatDescr_t d, cusparseIndexBase_t b) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  d->base = b;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseIndexBase_t cusparseGetMatIndexBase(const cusparseMatDescr_t d) { return d->base; }
inline cusparseStatus_t cusparseSetMatFillMode(cusparseMatDescr_t d, cusparseFillMode_t f) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  d->fill = f;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseFillMode_t cusparseGetMatFillMode(const cusparseMatDescr_t d) { return d->fill; }
inline cusparseStatus_t cusparseSetMatDiagType(cusparseMatDescr_t d, cusparseDiagType_t t) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  d->diag = t;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseDiagType_t cusparseGetMatDiagType(const cusparseMatDescr_t d) { return d->diag; }

// ---------------------------------------------------------------------------
// generic API descriptors
// ---------------------------------------------------------------------------
inline cusparseStatus_t cusparseCreateCsr(cusparseSpMatDescr_t *d, int64_t rows, int64_t cols, int64_t nnz,
                                          void *offsets, void *colInd, void *values, cusparseIndexType_t offType,
                                          cusparseIndexType_t colType, cusparseIndexBase_t base, cudaDataType dtype) {
  if (!d || rows < 0 || cols < 0 || nnz < 0) return CUSPARSE_STATUS_INVALID_VALUE;
  auto *m = new (std::nothrow) cusparseSpMatDescr();
  if (!m) return CUSPARSE_STATUS_ALLOC_FAILED;
  m->format = CUSPARSE_FORMAT_CSR;
  m->rows = rows; m->cols = cols; m->nnz = nnz;
  m->ptr = offsets; m->idx = colInd; m->val = values;
  m->ptr_type = offType; m->idx_type = colType; m->base = base; m->dtype = dtype;
  *d = m;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseCreateCsc(cusparseSpMatDescr_t *d, int64_t rows, int64_t cols, int64_t nnz,
                                          void *offsets, void *rowInd, void *values, cusparseIndexType_t offType,
                                          cusparseIndexType_t rowType, cusparseIndexBase_t base, cudaDataType dtype) {
  cusparseStatus_t s = cusparseCreateCsr(d, rows, cols, nnz, offsets, rowInd, values, offType, rowType, base, dtype);
  if (s == CUSPARSE_STATUS_SUCCESS) (*d)->format = CUSPARSE_FORMAT_CSC;
  return s;
}
inline cusparseStatus_t cusparseCreateCoo(cusparseSpMatDescr_t *d, int64_t rows, int64_t cols, int64_t nnz,
                                          void *rowInd, void *colInd, void *values, cusparseIndexType_t idxType,
                                          cusparseIndexBase_t base, cudaDataType dtype) {
  cusparseStatus_t s = cusparseCreateCsr(d, rows, cols, nnz, nullptr, colInd, values, idxType, idxType, base, dtype);
  if (s == CUSPARSE_STATUS_SUCCESS) {
    (*d)->format = CUSPARSE_FORMAT_COO;
    (*d)->rowidx = rowInd;
  }
  return s;
}
inline cusparseStatus_t cusparseCreateConstCsr(cusparseSpMatDescr_t *d, int64_t rows, int64_t cols, int64_t nnz,
                                               const void *offsets, const void *colInd, const void *values,
                                               cusparseIndexType_t offType, cusparseIndexType_t colType,
                                               cusparseIndexBase_t base, cudaDataType dtype) {
  return cusparseCreateCsr(d, rows, cols, nnz, const_cast<void *>(offsets), const_cast<void *>(colInd),
                           const_cast<void *>(values), offType, colType, base, dtype);
}
inline cusparseStatus_t cusparseCreateConstCsc(cusparseSpMatDescr_t *d, int64_t rows, int64_t cols, int64_t nnz,
                                               const void *offsets, const void *rowInd, const void *values,
                                               cusparseIndexType_t offType, cusparseIndexType_t rowType,
                                               cusparseIndexBase_t base, cudaDataType dtype) {
  return cusparseCreateCsc(d, rows, cols, nnz, const_cast<void *>(offsets), const_cast<void *>(rowInd),
                           const_cast<void *>(values), offType, rowType, base, dtype);
}
inline cusparseStatus_t cusparseCreateConstCoo(cusparseSpMatDescr_t *d, int64_t rows, int64_t cols, int64_t nnz,
                                               const void *rowInd, const void *colInd, const void *values,
                                               cusparseIndexType_t idxType, cusparseIndexBase_t base,
                                               cudaDataType dtype) {
  return cusparseCreateCoo(d, rows, cols, nnz, const_cast<void *>(rowInd), const_cast<void *>(colInd),
                           const_cast<void *>(values), idxType, base, dtype);
}
inline cusparseStatus_t cusparseDestroySpMat(cusparseSpMatDescr_t d) { delete d; return CUSPARSE_STATUS_SUCCESS; }
inline cusparseStatus_t cusparseSpMatGetSize(cusparseSpMatDescr_t d, int64_t *rows, int64_t *cols, int64_t *nnz) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  if (rows) *rows = d->rows;
  if (cols) *cols = d->cols;
  if (nnz) *nnz = d->nnz;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseSpMatGetFormat(cusparseSpMatDescr_t d, cusparseFormat_t *f) {
  if (!d || !f) return CUSPARSE_STATUS_INVALID_VALUE;
  *f = d->format;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseSpMatGetIndexBase(cusparseSpMatDescr_t d, cusparseIndexBase_t *b) {
  if (!d || !b) return CUSPARSE_STATUS_INVALID_VALUE;
  *b = d->base;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseSpMatGetValues(cusparseSpMatDescr_t d, void **v) {
  if (!d || !v) return CUSPARSE_STATUS_INVALID_VALUE;
  *v = d->val;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseSpMatSetValues(cusparseSpMatDescr_t d, void *v) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  d->val = v;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseCsrSetPointers(cusparseSpMatDescr_t d, void *offsets, void *colInd, void *values) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  d->ptr = offsets; d->idx = colInd; d->val = values;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseCscSetPointers(cusparseSpMatDescr_t d, void *offsets, void *rowInd, void *values) {
  return cusparseCsrSetPointers(d, offsets, rowInd, values);
}
inline cusparseStatus_t cusparseCooSetPointers(cusparseSpMatDescr_t d, void *rowInd, void *colInd, void *values) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  d->rowidx = rowInd; d->idx = colInd; d->val = values;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseCsrGet(cusparseSpMatDescr_t d, int64_t *rows, int64_t *cols, int64_t *nnz,
                                       void **offsets, void **colInd, void **values, cusparseIndexType_t *offType,
                                       cusparseIndexType_t *colType, cusparseIndexBase_t *base, cudaDataType *dtype) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  if (rows) *rows = d->rows;
  if (cols) *cols = d->cols;
  if (nnz) *nnz = d->nnz;
  if (offsets) *offsets = d->ptr;
  if (colInd) *colInd = d->idx;
  if (values) *values = d->val;
  if (offType) *offType = d->ptr_type;
  if (colType) *colType = d->idx_type;
  if (base) *base = d->base;
  if (dtype) *dtype = d->dtype;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseCooGet(cusparseSpMatDescr_t d, int64_t *rows, int64_t *cols, int64_t *nnz,
                                       void **rowInd, void **colInd, void **values, cusparseIndexType_t *idxType,
                                       cusparseIndexBase_t *base, cudaDataType *dtype) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  if (rows) *rows = d->rows;
  if (cols) *cols = d->cols;
  if (nnz) *nnz = d->nnz;
  if (rowInd) *rowInd = d->rowidx;
  if (colInd) *colInd = d->idx;
  if (values) *values = d->val;
  if (idxType) *idxType = d->idx_type;
  if (base) *base = d->base;
  if (dtype) *dtype = d->dtype;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseCsrSetStridedBatch(cusparseSpMatDescr_t d, int batchCount, int64_t offsetsStride,
                                                   int64_t colValStride) {
  if (!d || batchCount < 1) return CUSPARSE_STATUS_INVALID_VALUE;
  d->batch = batchCount; d->ptr_stride = offsetsStride; d->idx_stride = colValStride;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseCscSetStridedBatch(cusparseSpMatDescr_t d, int batchCount, int64_t offsetsStride,
                                                   int64_t rowValStride) {
  return cusparseCsrSetStridedBatch(d, batchCount, offsetsStride, rowValStride);
}
inline cusparseStatus_t cusparseCooSetStridedBatch(cusparseSpMatDescr_t d, int batchCount, int64_t stride) {
  return cusparseCsrSetStridedBatch(d, batchCount, 0, stride);
}
inline cusparseStatus_t cusparseSpMatGetStridedBatch(cusparseSpMatDescr_t d, int *batchCount) {
  if (!d || !batchCount) return CUSPARSE_STATUS_INVALID_VALUE;
  *batchCount = d->batch;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseSpMatSetAttribute(cusparseSpMatDescr_t d, cusparseSpMatAttribute_t attr,
                                                  void *data, std::size_t size) {
  if (!d || !data) return CUSPARSE_STATUS_INVALID_VALUE;
  if (attr == CUSPARSE_SPMAT_FILL_MODE && size >= sizeof(cusparseFillMode_t))
    std::memcpy(&d->fill, data, sizeof(cusparseFillMode_t));
  else if (attr == CUSPARSE_SPMAT_DIAG_TYPE && size >= sizeof(cusparseDiagType_t))
    std::memcpy(&d->diag, data, sizeof(cusparseDiagType_t));
  else
    return CUSPARSE_STATUS_INVALID_VALUE;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseSpMatGetAttribute(cusparseSpMatDescr_t d, cusparseSpMatAttribute_t attr,
                                                  void *data, std::size_t size) {
  if (!d || !data) return CUSPARSE_STATUS_INVALID_VALUE;
  if (attr == CUSPARSE_SPMAT_FILL_MODE && size >= sizeof(cusparseFillMode_t))
    std::memcpy(data, &d->fill, sizeof(cusparseFillMode_t));
  else if (attr == CUSPARSE_SPMAT_DIAG_TYPE && size >= sizeof(cusparseDiagType_t))
    std::memcpy(data, &d->diag, sizeof(cusparseDiagType_t));
  else
    return CUSPARSE_STATUS_INVALID_VALUE;
  return CUSPARSE_STATUS_SUCCESS;
}

inline cusparseStatus_t cusparseCreateDnMat(cusparseDnMatDescr_t *d, int64_t rows, int64_t cols, int64_t ld,
                                            void *values, cudaDataType dtype, cusparseOrder_t order) {
  if (!d || rows < 0 || cols < 0) return CUSPARSE_STATUS_INVALID_VALUE;
  auto *m = new (std::nothrow) cusparseDnMatDescr();
  if (!m) return CUSPARSE_STATUS_ALLOC_FAILED;
  m->rows = rows; m->cols = cols; m->ld = ld; m->val = values; m->dtype = dtype; m->order = order;
  *d = m;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseCreateConstDnMat(cusparseDnMatDescr_t *d, int64_t rows, int64_t cols, int64_t ld,
                                                 const void *values, cudaDataType dtype, cusparseOrder_t order) {
  return cusparseCreateDnMat(d, rows, cols, ld, const_cast<void *>(values), dtype, order);
}
inline cusparseStatus_t cusparseDestroyDnMat(cusparseDnMatDescr_t d) { delete d; return CUSPARSE_STATUS_SUCCESS; }
inline cusparseStatus_t cusparseDnMatGet(cusparseDnMatDescr_t d, int64_t *rows, int64_t *cols, int64_t *ld,
                                         void **values, cudaDataType *dtype, cusparseOrder_t *order) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  if (rows) *rows = d->rows;
  if (cols) *cols = d->cols;
  if (ld) *ld = d->ld;
  if (values) *values = d->val;
  if (dtype) *dtype = d->dtype;
  if (order) *order = d->order;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseDnMatGetValues(cusparseDnMatDescr_t d, void **v) {
  if (!d || !v) return CUSPARSE_STATUS_INVALID_VALUE;
  *v = d->val;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseDnMatSetValues(cusparseDnMatDescr_t d, void *v) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  d->val = v;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseDnMatSetStridedBatch(cusparseDnMatDescr_t d, int batchCount, int64_t stride) {
  if (!d || batchCount < 1) return CUSPARSE_STATUS_INVALID_VALUE;
  d->batch = batchCount; d->stride = stride;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseDnMatGetStridedBatch(cusparseDnMatDescr_t d, int *batchCount, int64_t *stride) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  if (batchCount) *batchCount = d->batch;
  if (stride) *stride = d->stride;
  return CUSPARSE_STATUS_SUCCESS;
}

inline cusparseStatus_t cusparseCreateDnVec(cusparseDnVecDescr_t *d, int64_t size, void *values, cudaDataType dtype) {
  if (!d || size < 0) return CUSPARSE_STATUS_INVALID_VALUE;
  auto *v = new (std::nothrow) cusparseDnVecDescr();
  if (!v) return CUSPARSE_STATUS_ALLOC_FAILED;
  v->size = size; v->val = values; v->dtype = dtype;
  *d = v;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseCreateConstDnVec(cusparseDnVecDescr_t *d, int64_t size, const void *values,
                                                 cudaDataType dtype) {
  return cusparseCreateDnVec(d, size, const_cast<void *>(values), dtype);
}
inline cusparseStatus_t cusparseDestroyDnVec(cusparseDnVecDescr_t d) { delete d; return CUSPARSE_STATUS_SUCCESS; }
inline cusparseStatus_t cusparseDnVecGet(cusparseDnVecDescr_t d, int64_t *size, void **values, cudaDataType *dtype) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  if (size) *size = d->size;
  if (values) *values = d->val;
  if (dtype) *dtype = d->dtype;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseDnVecGetValues(cusparseDnVecDescr_t d, void **v) {
  if (!d || !v) return CUSPARSE_STATUS_INVALID_VALUE;
  *v = d->val;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseDnVecSetValues(cusparseDnVecDescr_t d, void *v) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  d->val = v;
  return CUSPARSE_STATUS_SUCCESS;
}

inline cusparseStatus_t cusparseCreateSpVec(cusparseSpVecDescr_t *d, int64_t size, int64_t nnz, void *indices,
                                            void *values, cusparseIndexType_t idxType, cusparseIndexBase_t base,
                                            cudaDataType dtype) {
  if (!d || size < 0 || nnz < 0) return CUSPARSE_STATUS_INVALID_VALUE;
  auto *v = new (std::nothrow) cusparseSpVecDescr();
  if (!v) return CUSPARSE_STATUS_ALLOC_FAILED;
  v->size = size; v->nnz = nnz; v->idx = indices; v->val = values;
  v->idx_type = idxType; v->base = base; v->dtype = dtype;
  *d = v;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseCreateConstSpVec(cusparseSpVecDescr_t *d, int64_t size, int64_t nnz,
                                                 const void *indices, const void *values, cusparseIndexType_t idxType,
                                                 cusparseIndexBase_t base, cudaDataType dtype) {
  return cusparseCreateSpVec(d, size, nnz, const_cast<void *>(indices), const_cast<void *>(values), idxType, base,
                             dtype);
}
inline cusparseStatus_t cusparseDestroySpVec(cusparseSpVecDescr_t d) { delete d; return CUSPARSE_STATUS_SUCCESS; }
inline cusparseStatus_t cusparseSpVecGet(cusparseSpVecDescr_t d, int64_t *size, int64_t *nnz, void **indices,
                                         void **values, cusparseIndexType_t *idxType, cusparseIndexBase_t *base,
                                         cudaDataType *dtype) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  if (size) *size = d->size;
  if (nnz) *nnz = d->nnz;
  if (indices) *indices = d->idx;
  if (values) *values = d->val;
  if (idxType) *idxType = d->idx_type;
  if (base) *base = d->base;
  if (dtype) *dtype = d->dtype;
  return CUSPARSE_STATUS_SUCCESS;
}

// ---------------------------------------------------------------------------
// SpMV / SpMM
// ---------------------------------------------------------------------------
inline cusparseStatus_t cusparseSpMV_bufferSize(cusparseHandle_t h, cusparseOperation_t, const void *,
                                                cusparseSpMatDescr_t, cusparseDnVecDescr_t, const void *,
                                                cusparseDnVecDescr_t, cudaDataType, cusparseSpMVAlg_t,
                                                std::size_t *bufferSize) {
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!bufferSize) return CUSPARSE_STATUS_INVALID_VALUE;
  *bufferSize = 4;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseSpMV_preprocess(cusparseHandle_t h, cusparseOperation_t, const void *,
                                                cusparseSpMatDescr_t, cusparseDnVecDescr_t, const void *,
                                                cusparseDnVecDescr_t, cudaDataType, cusparseSpMVAlg_t, void *) {
  return h ? CUSPARSE_STATUS_SUCCESS : CUSPARSE_STATUS_NOT_INITIALIZED;
}
inline cusparseStatus_t cusparseSpMV(cusparseHandle_t h, cusparseOperation_t opA, const void *alpha,
                                     cusparseSpMatDescr_t A, cusparseDnVecDescr_t x, const void *beta,
                                     cusparseDnVecDescr_t y, cudaDataType computeType, cusparseSpMVAlg_t, void *) {
  using namespace cu2sycl::sparse::detail;
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!sp_ok(A) || !x || !y || !alpha || !beta) return CUSPARSE_STATUS_INVALID_VALUE;
  return guarded([&] {
    return by_type(A->dtype, [&](auto tag) {
      using T = decltype(tag);
      sycl::queue &q = queue_of(h);
      const bool tA = opA != CUSPARSE_OPERATION_NON_TRANSPOSE;
      const i64 M = tA ? A->cols : A->rows;
      spmm<T>(h, q, tA, false, mk_scal<T>(h, alpha, computeType), A, dmat<T>{static_cast<T *>(x->val), x->size, false}, 0,
              mk_scal<T>(h, beta, computeType), dmat<T>{static_cast<T *>(y->val), y->size, false}, 0, M, 1, 1);
      return CUSPARSE_STATUS_SUCCESS;
    });
  });
}

inline cusparseStatus_t cusparseSpMM_bufferSize(cusparseHandle_t h, cusparseOperation_t, cusparseOperation_t,
                                                const void *, cusparseSpMatDescr_t, cusparseDnMatDescr_t, const void *,
                                                cusparseDnMatDescr_t, cudaDataType, cusparseSpMMAlg_t,
                                                std::size_t *bufferSize) {
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!bufferSize) return CUSPARSE_STATUS_INVALID_VALUE;
  *bufferSize = 4;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseSpMM_preprocess(cusparseHandle_t h, cusparseOperation_t, cusparseOperation_t,
                                                const void *, cusparseSpMatDescr_t, cusparseDnMatDescr_t, const void *,
                                                cusparseDnMatDescr_t, cudaDataType, cusparseSpMMAlg_t, void *) {
  return h ? CUSPARSE_STATUS_SUCCESS : CUSPARSE_STATUS_NOT_INITIALIZED;
}
inline cusparseStatus_t cusparseSpMM(cusparseHandle_t h, cusparseOperation_t opA, cusparseOperation_t opB,
                                     const void *alpha, cusparseSpMatDescr_t A, cusparseDnMatDescr_t B,
                                     const void *beta, cusparseDnMatDescr_t C, cudaDataType computeType,
                                     cusparseSpMMAlg_t, void *) {
  using namespace cu2sycl::sparse::detail;
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!sp_ok(A) || !B || !C || !alpha || !beta) return CUSPARSE_STATUS_INVALID_VALUE;
  return guarded([&] {
    return by_type(A->dtype, [&](auto tag) {
      using T = decltype(tag);
      sycl::queue &q = queue_of(h);
      const int batch = std::max(C->batch, std::max(A->batch, B->batch));
      spmm<T>(h, q, opA != CUSPARSE_OPERATION_NON_TRANSPOSE, opB != CUSPARSE_OPERATION_NON_TRANSPOSE,
              mk_scal<T>(h, alpha, computeType), A,
              dmat<T>{static_cast<T *>(B->val), B->ld, B->order == CUSPARSE_ORDER_ROW}, B->batch > 1 ? B->stride : 0,
              mk_scal<T>(h, beta, computeType),
              dmat<T>{static_cast<T *>(C->val), C->ld, C->order == CUSPARSE_ORDER_ROW}, C->batch > 1 ? C->stride : 0,
              C->rows, C->cols, batch);
      return CUSPARSE_STATUS_SUCCESS;
    });
  });
}

// ---------------------------------------------------------------------------
// SDDMM
// ---------------------------------------------------------------------------
inline cusparseStatus_t cusparseSDDMM_bufferSize(cusparseHandle_t h, cusparseOperation_t, cusparseOperation_t,
                                                 const void *, cusparseDnMatDescr_t, cusparseDnMatDescr_t,
                                                 const void *, cusparseSpMatDescr_t, cudaDataType, cusparseSDDMMAlg_t,
                                                 std::size_t *bufferSize) {
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!bufferSize) return CUSPARSE_STATUS_INVALID_VALUE;
  *bufferSize = 4;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseSDDMM_preprocess(cusparseHandle_t h, cusparseOperation_t, cusparseOperation_t,
                                                 const void *, cusparseDnMatDescr_t, cusparseDnMatDescr_t,
                                                 const void *, cusparseSpMatDescr_t, cudaDataType, cusparseSDDMMAlg_t,
                                                 void *) {
  return h ? CUSPARSE_STATUS_SUCCESS : CUSPARSE_STATUS_NOT_INITIALIZED;
}
inline cusparseStatus_t cusparseSDDMM(cusparseHandle_t h, cusparseOperation_t opA, cusparseOperation_t opB,
                                      const void *alpha, cusparseDnMatDescr_t A, cusparseDnMatDescr_t B,
                                      const void *beta, cusparseSpMatDescr_t C, cudaDataType computeType,
                                      cusparseSDDMMAlg_t, void *) {
  using namespace cu2sycl::sparse::detail;
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!sp_ok(C) || !A || !B || !alpha || !beta) return CUSPARSE_STATUS_INVALID_VALUE;
  return guarded([&] {
    return by_type(C->dtype, [&](auto tag) {
      using T = decltype(tag);
      sycl::queue &q = queue_of(h);
      const bool tA = opA != CUSPARSE_OPERATION_NON_TRANSPOSE;
      const i64 K = tA ? A->rows : A->cols;
      const int batch = std::max(C->batch, std::max(A->batch, B->batch));
      sddmm<T>(q, tA, opB != CUSPARSE_OPERATION_NON_TRANSPOSE, mk_scal<T>(h, alpha, computeType),
               dmat<T>{static_cast<T *>(A->val), A->ld, A->order == CUSPARSE_ORDER_ROW}, A->batch > 1 ? A->stride : 0,
               dmat<T>{static_cast<T *>(B->val), B->ld, B->order == CUSPARSE_ORDER_ROW}, B->batch > 1 ? B->stride : 0,
               mk_scal<T>(h, beta, computeType), C, K, batch);
      return CUSPARSE_STATUS_SUCCESS;
    });
  });
}

// ---------------------------------------------------------------------------
// SpGEMM: C = alpha A B (+ beta C in copy), CSR, non-transposed
// ---------------------------------------------------------------------------
inline cusparseStatus_t cusparseSpGEMM_createDescr(cusparseSpGEMMDescr_t *d) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  *d = new (std::nothrow) cusparseSpGEMMDescr();
  return *d ? CUSPARSE_STATUS_SUCCESS : CUSPARSE_STATUS_ALLOC_FAILED;
}
inline cusparseStatus_t cusparseSpGEMM_destroyDescr(cusparseSpGEMMDescr_t d) {
  if (!d) return CUSPARSE_STATUS_SUCCESS;
  if (d->seg || d->keys) {
    CU2SYCL_TRY { cu2sycl::device_synchronize(); } CU2SYCL_CATCH_ALL {}
  }
  using cu2sycl::sparse::detail::dev_free;
  dev_free(d->seg); dev_free(d->cnt); dev_free(d->keys); dev_free(d->vals);
  delete d;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseSpGEMM_workEstimation(cusparseHandle_t h, cusparseOperation_t opA,
                                                      cusparseOperation_t opB, const void *, cusparseSpMatDescr_t A,
                                                      cusparseSpMatDescr_t B, const void *, cusparseSpMatDescr_t C,
                                                      cudaDataType, cusparseSpGEMMAlg_t, cusparseSpGEMMDescr_t d,
                                                      std::size_t *bufferSize1, void *externalBuffer1) {
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!d || !bufferSize1) return CUSPARSE_STATUS_INVALID_VALUE;
  cusparseStatus_t s = cu2sycl::sparse::detail::spgemm_check(opA, opB, A, B, C);
  if (s != CUSPARSE_STATUS_SUCCESS) return s;
  if (!externalBuffer1) *bufferSize1 = 256;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseSpGEMM_compute(cusparseHandle_t h, cusparseOperation_t opA, cusparseOperation_t opB,
                                               const void *alpha, cusparseSpMatDescr_t A, cusparseSpMatDescr_t B,
                                               const void *, cusparseSpMatDescr_t C, cudaDataType computeType,
                                               cusparseSpGEMMAlg_t, cusparseSpGEMMDescr_t d, std::size_t *bufferSize2,
                                               void *externalBuffer2) {
  using namespace cu2sycl::sparse::detail;
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!d || !bufferSize2 || !alpha) return CUSPARSE_STATUS_INVALID_VALUE;
  cusparseStatus_t st = spgemm_check(opA, opB, A, B, C);
  if (st != CUSPARSE_STATUS_SUCCESS) return st;
  if (!externalBuffer2) {
    *bufferSize2 = 256;
    return CUSPARSE_STATUS_SUCCESS;
  }
  return guarded([&] {
    return by_type(A->dtype, [&](auto tag) {
      using T = decltype(tag);
      sycl::queue &q = queue_of(h);
      const i64 m = A->rows;
      if (d->cap_m < m + 1) {
        q.wait();
        dev_free(d->seg); dev_free(d->cnt);
        d->seg = d->cnt = nullptr;
        d->seg = dev_alloc<i64>(q, m + 1);
        d->cnt = dev_alloc<i64>(q, m + 1);
        d->cap_m = m + 1;
      }
      i64 *seg = d->seg, *cnt = d->cnt;
      const ixp Ap = mk_ix(A->ptr, A->ptr_type), Ai = mk_ix(A->idx, A->idx_type);
      const ixp Bp = mk_ix(B->ptr, B->ptr_type), Bi = mk_ix(B->idx, B->idx_type);
      const i64 ab = (i64)A->base, bb = (i64)B->base;
      const T *Av = static_cast<const T *>(A->val), *Bv = static_cast<const T *>(B->val);
      i64 *tmp = static_cast<i64 *>(scratch(h, q, scan_tmp_bytes(m + 1)));
      pfor(q, m, [=](i64 i) {
        i64 u = 0;
        for (i64 k = Ap[i] - ab; k < Ap[i + 1] - ab; ++k) {
          const i64 c = Ai[k] - ab;
          u += Bp[c + 1] - Bp[c];
        }
        seg[i] = u;
      });
      scan(q, seg, seg, m, tmp);
      const i64 F = read_i64(q, seg + m);
      if (d->cap_f < F || d->elem < sizeof(T)) {
        q.wait();
        dev_free(d->keys); dev_free(d->vals);
        d->keys = nullptr; d->vals = nullptr;
        d->keys = dev_alloc<i64>(q, F);
        d->vals = dev_alloc<T>(q, F);
        d->cap_f = F;
        d->elem = sizeof(T);
      }
      i64 *keys = d->keys;
      T *vals = static_cast<T *>(d->vals);
      const scal<T> al = mk_scal<T>(h, alpha, computeType);
      pfor(q, m, [=](i64 i) {
        const i64 s = seg[i];
        i64 p = s;
        const T a0 = al.get();
        for (i64 k = Ap[i] - ab; k < Ap[i + 1] - ab; ++k) {
          const i64 c = Ai[k] - ab;
          const T a = a0 * Av[k];
          for (i64 t = Bp[c] - bb; t < Bp[c + 1] - bb; ++t) {
            keys[p] = Bi[t] - bb;
            vals[p] = a * Bv[t];
            ++p;
          }
        }
        const i64 n = p - s;
        i64 *ks = keys + s;
        T *vs = vals + s;
        hsort(n, [=](i64 x) { return ks[x]; }, [=](i64 x, i64 y) {
          std::swap(ks[x], ks[y]);
          std::swap(vs[x], vs[y]);
        });
        i64 w = -1;
        for (i64 x = 0; x < n; ++x) {
          if (w >= 0 && ks[w] == ks[x]) {
            vs[w] += vs[x];
          } else {
            ++w;
            ks[w] = ks[x];
            vs[w] = vs[x];
          }
        }
        cnt[i] = w + 1;
      });
      scan(q, cnt, cnt, m, tmp);
      d->nnz = read_i64(q, cnt + m);
      d->m = m;
      d->flops = F;
      d->computed = true;
      C->rows = m;
      C->cols = B->cols;
      C->nnz = d->nnz;
      return CUSPARSE_STATUS_SUCCESS;
    });
  });
}
inline cusparseStatus_t cusparseSpGEMM_copy(cusparseHandle_t h, cusparseOperation_t opA, cusparseOperation_t opB,
                                            const void *, cusparseSpMatDescr_t A, cusparseSpMatDescr_t B,
                                            const void *beta, cusparseSpMatDescr_t C, cudaDataType computeType,
                                            cusparseSpGEMMAlg_t, cusparseSpGEMMDescr_t d) {
  using namespace cu2sycl::sparse::detail;
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!d || !d->computed) return CUSPARSE_STATUS_INVALID_VALUE;
  cusparseStatus_t st = spgemm_check(opA, opB, A, B, C);
  if (st != CUSPARSE_STATUS_SUCCESS) return st;
  return guarded([&] {
    return by_type(A->dtype, [&](auto tag) {
      using T = decltype(tag);
      sycl::queue &q = queue_of(h);
      const i64 m = d->m, cb = (i64)C->base;
      const i64 *seg = d->seg, *cnt = d->cnt, *keys = d->keys;
      const T *vals = static_cast<const T *>(d->vals);
      const ixp Cp = mk_ix(C->ptr, C->ptr_type), Ci = mk_ix(C->idx, C->idx_type);
      T *Cv = static_cast<T *>(C->val);
      const scal<T> bt = beta ? mk_scal<T>(h, beta, computeType) : scal<T>{T(0), nullptr};
      if (Cp.p) pfor(q, m + 1, [=](i64 i) { Cp.set(i, cnt[i] + cb); });
      pfor(q, m, [=](i64 i) {
        const i64 o = cnt[i], n = cnt[i + 1] - o, s = seg[i];
        const T b = bt.get();
        for (i64 x = 0; x < n; ++x) {
          if (Ci.p) Ci.set(o + x, keys[s + x] + cb);
          if (Cv) Cv[o + x] = b == T(0) ? vals[s + x] : vals[s + x] + b * Cv[o + x];
        }
      });
      return CUSPARSE_STATUS_SUCCESS;
    });
  });
}

// ---------------------------------------------------------------------------
// SpSM / SpSV: triangular solves
// ---------------------------------------------------------------------------
inline cusparseStatus_t cusparseSpSM_createDescr(cusparseSpSMDescr_t *d) {
  if (!d) return CUSPARSE_STATUS_INVALID_VALUE;
  *d = new (std::nothrow) cusparseSpSMDescr();
  return *d ? CUSPARSE_STATUS_SUCCESS : CUSPARSE_STATUS_ALLOC_FAILED;
}
inline cusparseStatus_t cusparseSpSM_destroyDescr(cusparseSpSMDescr_t d) {
  if (!d) return CUSPARSE_STATUS_SUCCESS;
  if (d->order) {
    CU2SYCL_TRY { cu2sycl::device_synchronize(); } CU2SYCL_CATCH_ALL {}
    cu2sycl::sparse::detail::dev_free(d->order);
  }
  delete d;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseSpSM_bufferSize(cusparseHandle_t h, cusparseOperation_t, cusparseOperation_t,
                                                const void *, cusparseSpMatDescr_t, cusparseDnMatDescr_t,
                                                cusparseDnMatDescr_t, cudaDataType, cusparseSpSMAlg_t,
                                                cusparseSpSMDescr_t, std::size_t *bufferSize) {
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!bufferSize) return CUSPARSE_STATUS_INVALID_VALUE;
  *bufferSize = 4;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseSpSM_analysis(cusparseHandle_t h, cusparseOperation_t opA, cusparseOperation_t,
                                              const void *, cusparseSpMatDescr_t A, cusparseDnMatDescr_t,
                                              cusparseDnMatDescr_t, cudaDataType, cusparseSpSMAlg_t,
                                              cusparseSpSMDescr_t d, void *) {
  using namespace cu2sycl::sparse::detail;
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!sp_ok(A) || !d) return CUSPARSE_STATUS_INVALID_VALUE;
  if (A->format == CUSPARSE_FORMAT_COO) return CUSPARSE_STATUS_NOT_SUPPORTED;
  return guarded([&] {
    tri_analysis(queue_of(h), A, opA != CUSPARSE_OPERATION_NON_TRANSPOSE, d);
    return CUSPARSE_STATUS_SUCCESS;
  });
}
inline cusparseStatus_t cusparseSpSM_solve(cusparseHandle_t h, cusparseOperation_t opA, cusparseOperation_t opB,
                                           const void *alpha, cusparseSpMatDescr_t A, cusparseDnMatDescr_t B,
                                           cusparseDnMatDescr_t C, cudaDataType computeType, cusparseSpSMAlg_t,
                                           cusparseSpSMDescr_t d) {
  using namespace cu2sycl::sparse::detail;
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!sp_ok(A) || !B || !C || !alpha || !d) return CUSPARSE_STATUS_INVALID_VALUE;
  if (A->format == CUSPARSE_FORMAT_COO) return CUSPARSE_STATUS_NOT_SUPPORTED;
  return guarded([&] {
    return by_type(A->dtype, [&](auto tag) {
      using T = decltype(tag);
      sycl::queue &q = queue_of(h);
      const bool tA = opA != CUSPARSE_OPERATION_NON_TRANSPOSE;
      if (!d->analyzed) tri_analysis(q, A, tA, d);
      tri_solve<T>(q, A, tA, d, mk_scal<T>(h, alpha, computeType),
                   dmat<T>{static_cast<T *>(B->val), B->ld, B->order == CUSPARSE_ORDER_ROW},
                   opB != CUSPARSE_OPERATION_NON_TRANSPOSE,
                   dmat<T>{static_cast<T *>(C->val), C->ld, C->order == CUSPARSE_ORDER_ROW}, C->cols);
      return CUSPARSE_STATUS_SUCCESS;
    });
  });
}

inline cusparseStatus_t cusparseSpSV_createDescr(cusparseSpSVDescr_t *d) { return cusparseSpSM_createDescr(d); }
inline cusparseStatus_t cusparseSpSV_destroyDescr(cusparseSpSVDescr_t d) { return cusparseSpSM_destroyDescr(d); }
inline cusparseStatus_t cusparseSpSV_bufferSize(cusparseHandle_t h, cusparseOperation_t, const void *,
                                                cusparseSpMatDescr_t, cusparseDnVecDescr_t, cusparseDnVecDescr_t,
                                                cudaDataType, cusparseSpSVAlg_t, cusparseSpSVDescr_t,
                                                std::size_t *bufferSize) {
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!bufferSize) return CUSPARSE_STATUS_INVALID_VALUE;
  *bufferSize = 4;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseSpSV_analysis(cusparseHandle_t h, cusparseOperation_t opA, const void *,
                                              cusparseSpMatDescr_t A, cusparseDnVecDescr_t, cusparseDnVecDescr_t,
                                              cudaDataType, cusparseSpSVAlg_t, cusparseSpSVDescr_t d, void *) {
  return cusparseSpSM_analysis(h, opA, CUSPARSE_OPERATION_NON_TRANSPOSE, nullptr, A, nullptr, nullptr, CUDA_R_32F,
                               CUSPARSE_SPSM_ALG_DEFAULT, d, nullptr);
}
inline cusparseStatus_t cusparseSpSV_solve(cusparseHandle_t h, cusparseOperation_t opA, const void *alpha,
                                           cusparseSpMatDescr_t A, cusparseDnVecDescr_t x, cusparseDnVecDescr_t y,
                                           cudaDataType computeType, cusparseSpSVAlg_t, cusparseSpSVDescr_t d) {
  if (!x || !y) return CUSPARSE_STATUS_INVALID_VALUE;
  cusparseDnMatDescr X, Y;
  X.rows = x->size; X.cols = 1; X.ld = x->size; X.val = x->val; X.dtype = x->dtype; X.order = CUSPARSE_ORDER_COL;
  Y.rows = y->size; Y.cols = 1; Y.ld = y->size; Y.val = y->val; Y.dtype = y->dtype; Y.order = CUSPARSE_ORDER_COL;
  return cusparseSpSM_solve(h, opA, CUSPARSE_OPERATION_NON_TRANSPOSE, alpha, A, &X, &Y, computeType,
                            CUSPARSE_SPSM_ALG_DEFAULT, d);
}

// ---------------------------------------------------------------------------
// SparseToDense / DenseToSparse
// ---------------------------------------------------------------------------
inline cusparseStatus_t cusparseSparseToDense_bufferSize(cusparseHandle_t h, cusparseSpMatDescr_t,
                                                         cusparseDnMatDescr_t, cusparseSparseToDenseAlg_t,
                                                         std::size_t *bufferSize) {
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!bufferSize) return CUSPARSE_STATUS_INVALID_VALUE;
  *bufferSize = 4;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseSparseToDense(cusparseHandle_t h, cusparseSpMatDescr_t A, cusparseDnMatDescr_t B,
                                              cusparseSparseToDenseAlg_t, void *) {
  using namespace cu2sycl::sparse::detail;
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!sp_ok(A) || !B) return CUSPARSE_STATUS_INVALID_VALUE;
  return guarded([&] {
    return by_size(dt_size(A->dtype), [&](auto tag) {
      using T = decltype(tag);
      sycl::queue &q = queue_of(h);
      const dmat<T> D{static_cast<T *>(B->val), B->ld, B->order == CUSPARSE_ORDER_ROW};
      const i64 R = B->rows, Cn = B->cols, base = (i64)A->base;
      pfor(q, R * Cn, [=](i64 g) { D(g / Cn, g % Cn) = T{}; });
      const T *Av = static_cast<const T *>(A->val);
      if (A->format == CUSPARSE_FORMAT_COO) {
        const ixp Ri = mk_ix(A->rowidx, A->idx_type), Ci = mk_ix(A->idx, A->idx_type);
        pfor(q, A->nnz, [=](i64 e) { D(Ri[e] - base, Ci[e] - base) = Av[e]; });
      } else {
        const cview V = csr_view(A);
        pfor(q, V.nmaj, [=](i64 s) {
          for (i64 k = V.ptr[s] - base; k < V.ptr[s + 1] - base; ++k) {
            const i64 c = V.idx[k] - base;
            if (V.trans) D(c, s) = Av[k];
            else D(s, c) = Av[k];
          }
        });
      }
      return CUSPARSE_STATUS_SUCCESS;
    });
  });
}

inline cusparseStatus_t cusparseDenseToSparse_bufferSize(cusparseHandle_t h, cusparseDnMatDescr_t A,
                                                         cusparseSpMatDescr_t B, cusparseDenseToSparseAlg_t,
                                                         std::size_t *bufferSize) {
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!A || !B || !bufferSize) return CUSPARSE_STATUS_INVALID_VALUE;
  const int64_t nmaj = B->format == CUSPARSE_FORMAT_CSC ? A->cols : A->rows;
  *bufferSize = (std::size_t)(nmaj + 1) * 8 + 256;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseDenseToSparse_analysis(cusparseHandle_t h, cusparseDnMatDescr_t A,
                                                       cusparseSpMatDescr_t B, cusparseDenseToSparseAlg_t,
                                                       void *buffer) {
  using namespace cu2sycl::sparse::detail;
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!A || !sp_ok(B) || !buffer) return CUSPARSE_STATUS_INVALID_VALUE;
  return guarded([&] {
    return by_type(A->dtype, [&](auto tag) {
      using T = decltype(tag);
      sycl::queue &q = queue_of(h);
      const bool csc = B->format == CUSPARSE_FORMAT_CSC;
      const i64 nmaj = csc ? A->cols : A->rows, nmin = csc ? A->rows : A->cols;
      const dmat<T> D{static_cast<T *>(A->val), A->ld, A->order == CUSPARSE_ORDER_ROW};
      i64 *off = static_cast<i64 *>(buffer);
      sg_for(q, nmaj, [=](sycl::sub_group sg, i64 l) {
        i64 c = 0;
        for (i64 x = sg.get_local_id()[0]; x < nmin; x += sg.get_local_range()[0])
          c += (csc ? D(x, l) : D(l, x)) != T(0);
        c = sycl::reduce_over_group(sg, c, sycl::plus<i64>());
        if (sg.get_local_id()[0] == 0) off[l] = c;
      });
      i64 *tmp = static_cast<i64 *>(scratch(h, q, scan_tmp_bytes(nmaj)));
      scan(q, off, off, nmaj, tmp);
      if (B->format != CUSPARSE_FORMAT_COO && B->ptr) {
        const ixp P = mk_ix(B->ptr, B->ptr_type);
        const i64 base = (i64)B->base;
        pfor(q, nmaj + 1, [=](i64 i) { P.set(i, off[i] + base); });
      }
      B->nnz = read_i64(q, off + nmaj);
      return CUSPARSE_STATUS_SUCCESS;
    });
  });
}
inline cusparseStatus_t cusparseDenseToSparse_convert(cusparseHandle_t h, cusparseDnMatDescr_t A,
                                                      cusparseSpMatDescr_t B, cusparseDenseToSparseAlg_t,
                                                      void *buffer) {
  using namespace cu2sycl::sparse::detail;
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!A || !sp_ok(B) || !buffer) return CUSPARSE_STATUS_INVALID_VALUE;
  return guarded([&] {
    return by_type(A->dtype, [&](auto tag) {
      using T = decltype(tag);
      sycl::queue &q = queue_of(h);
      const bool csc = B->format == CUSPARSE_FORMAT_CSC, coo = B->format == CUSPARSE_FORMAT_COO;
      const i64 nmaj = csc ? A->cols : A->rows, nmin = csc ? A->rows : A->cols, base = (i64)B->base;
      const dmat<T> D{static_cast<T *>(A->val), A->ld, A->order == CUSPARSE_ORDER_ROW};
      const i64 *off = static_cast<const i64 *>(buffer);
      const ixp I = mk_ix(B->idx, B->idx_type);
      const ixp R = coo ? mk_ix(B->rowidx, B->idx_type) : ixp{nullptr, false};
      T *V = static_cast<T *>(B->val);
      sg_for(q, nmaj, [=](sycl::sub_group sg, i64 l) {
        i64 pos = off[l];
        const i64 W = (i64)sg.get_local_range()[0], lane = (i64)sg.get_local_id()[0];
        for (i64 x0 = 0; x0 < nmin; x0 += W) {
          const i64 x = x0 + lane;
          T v = T(0);
          if (x < nmin) v = csc ? D(x, l) : D(l, x);
          const i64 nz = v != T(0) ? 1 : 0;
          const i64 p = pos + sycl::exclusive_scan_over_group(sg, nz, sycl::plus<i64>());
          if (nz) {
            if (I.p) I.set(p, x + base);
            if (R.p) R.set(p, l + base);
            if (V) V[p] = v;
          }
          pos += sycl::reduce_over_group(sg, nz, sycl::plus<i64>());
        }
      });
      return CUSPARSE_STATUS_SUCCESS;
    });
  });
}

// ---------------------------------------------------------------------------
// Csr2cscEx2
// ---------------------------------------------------------------------------
inline cusparseStatus_t cusparseCsr2cscEx2_bufferSize(cusparseHandle_t h, int, int, int, const void *, const int *,
                                                      const int *, void *, int *, int *, cudaDataType,
                                                      cusparseAction_t, cusparseIndexBase_t, cusparseCsr2CscAlg_t,
                                                      std::size_t *bufferSize) {
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!bufferSize) return CUSPARSE_STATUS_INVALID_VALUE;
  *bufferSize = 4;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseCsr2cscEx2(cusparseHandle_t h, int m, int n, int nnz, const void *csrVal,
                                           const int *csrRowPtr, const int *csrColInd, void *cscVal, int *cscColPtr,
                                           int *cscRowInd, cudaDataType valType, cusparseAction_t action,
                                           cusparseIndexBase_t idxBase, cusparseCsr2CscAlg_t, void *) {
  using namespace cu2sycl::sparse::detail;
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (m < 0 || n < 0 || nnz < 0 || !csrRowPtr || !cscColPtr) return CUSPARSE_STATUS_INVALID_VALUE;
  const bool numeric = action == CUSPARSE_ACTION_NUMERIC && csrVal && cscVal;
  return guarded([&] {
    return by_size(numeric ? dt_size(valType) : 4, [&](auto tag) {
      using T = decltype(tag);
      sycl::queue &q = queue_of(h);
      const std::size_t cb = align8((std::size_t)(n + 1) * 8);
      char *s = static_cast<char *>(scratch(h, q, 2 * cb + scan_tmp_bytes(n)));
      i64 *colp = reinterpret_cast<i64 *>(s), *cur = reinterpret_cast<i64 *>(s + cb);
      i64 *tmp = reinterpret_cast<i64 *>(s + 2 * cb);
      const i64 base = (i64)idxBase;
      q.memset(colp, 0, (std::size_t)(n + 1) * 8);
      pfor(q, m, [=](i64 i) {
        for (i64 k = csrRowPtr[i] - base; k < csrRowPtr[i + 1] - base; ++k) atomic_add(colp[csrColInd[k] - base], i64(1));
      });
      scan(q, colp, colp, n, tmp);
      pfor(q, (i64)n + 1, [=](i64 j) {
        cscColPtr[j] = (int)(colp[j] + base);
        if (j < n) cur[j] = colp[j];
      });
      const T *cv = static_cast<const T *>(csrVal);
      T *sv = static_cast<T *>(cscVal);
      pfor(q, m, [=](i64 i) {
        for (i64 k = csrRowPtr[i] - base; k < csrRowPtr[i + 1] - base; ++k) {
          sycl::atomic_ref<i64, sycl::memory_order::relaxed, sycl::memory_scope::device,
                           sycl::access::address_space::global_space> a(cur[csrColInd[k] - base]);
          const i64 p = a.fetch_add(i64(1));
          if (cscRowInd) cscRowInd[p] = (int)(i + base);
          if (numeric) sv[p] = cv[k];
        }
      });
      if (cscRowInd)
        pfor(q, n, [=](i64 j) {
          const i64 s0 = colp[j], len = colp[j + 1] - s0;
          int *r = cscRowInd + s0;
          T *v = numeric ? sv + s0 : nullptr;
          hsort(len, [=](i64 x) { return r[x]; }, [=](i64 x, i64 y) {
            std::swap(r[x], r[y]);
            if (v) std::swap(v[x], v[y]);
          });
        });
      return CUSPARSE_STATUS_SUCCESS;
    });
  });
}

// ---------------------------------------------------------------------------
// csrsort, identity permutation, gather / scatter
// ---------------------------------------------------------------------------
inline cusparseStatus_t cusparseXcsrsort_bufferSizeExt(cusparseHandle_t h, int, int, int, const int *, const int *,
                                                       std::size_t *bufferSize) {
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!bufferSize) return CUSPARSE_STATUS_INVALID_VALUE;
  *bufferSize = 4;
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseXcsrsort(cusparseHandle_t h, int m, int, int, const cusparseMatDescr_t descr,
                                         const int *rowPtr, int *colInd, int *P, void *) {
  using namespace cu2sycl::sparse::detail;
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (m < 0 || !rowPtr || !colInd) return CUSPARSE_STATUS_INVALID_VALUE;
  return guarded([&] {
    sycl::queue &q = queue_of(h);
    const i64 base = descr ? (i64)descr->base : 0;
    pfor(q, m, [=](i64 i) {
      const i64 s0 = rowPtr[i] - base, len = rowPtr[i + 1] - rowPtr[i];
      int *c = colInd + s0;
      int *p = P ? P + s0 : nullptr;
      hsort(len, [=](i64 x) { return c[x]; }, [=](i64 x, i64 y) {
        std::swap(c[x], c[y]);
        if (p) std::swap(p[x], p[y]);
      });
    });
    return CUSPARSE_STATUS_SUCCESS;
  });
}
inline cusparseStatus_t cusparseCreateIdentityPermutation(cusparseHandle_t h, int n, int *p) {
  using namespace cu2sycl::sparse::detail;
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (n < 0 || (n > 0 && !p)) return CUSPARSE_STATUS_INVALID_VALUE;
  return guarded([&] {
    pfor(queue_of(h), n, [=](i64 i) { p[i] = (int)i; });
    return CUSPARSE_STATUS_SUCCESS;
  });
}

/// x.values[i] = y[x.indices[i]]
inline cusparseStatus_t cusparseGather(cusparseHandle_t h, cusparseDnVecDescr_t y, cusparseSpVecDescr_t x) {
  using namespace cu2sycl::sparse::detail;
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!y || !x || !idx_ok(x->idx_type)) return CUSPARSE_STATUS_INVALID_VALUE;
  return guarded([&] {
    return by_size(dt_size(x->dtype), [&](auto tag) {
      using T = decltype(tag);
      const ixp I = mk_ix(x->idx, x->idx_type);
      const T *yv = static_cast<const T *>(y->val);
      T *xv = static_cast<T *>(x->val);
      const i64 base = (i64)x->base;
      pfor(queue_of(h), x->nnz, [=](i64 i) { xv[i] = yv[I[i] - base]; });
      return CUSPARSE_STATUS_SUCCESS;
    });
  });
}
/// y = alpha * x + beta * y (x sparse, y dense; float / double)
inline cusparseStatus_t cusparseAxpby(cusparseHandle_t h, const void *alpha, cusparseSpVecDescr_t x, const void *beta,
                                      cusparseDnVecDescr_t y) {
  using namespace cu2sycl::sparse::detail;
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!y || !x || !alpha || !beta || !idx_ok(x->idx_type)) return CUSPARSE_STATUS_INVALID_VALUE;
  return guarded([&] {
    return by_type(y->dtype, [&](auto tag) {
      using T = decltype(tag);
      const scal<T> a = mk_scal<T>(h, alpha, y->dtype), b = mk_scal<T>(h, beta, y->dtype);
      const ixp I = mk_ix(x->idx, x->idx_type);
      T *yv = static_cast<T *>(y->val);
      const T *xv = static_cast<const T *>(x->val);
      const i64 base = (i64)x->base;
      sycl::queue &q = queue_of(h);
      pfor(q, y->size, [=](i64 i) { yv[i] = b.get() * yv[i]; });
      pfor(q, x->nnz, [=](i64 i) { yv[I[i] - base] += a.get() * xv[i]; });   // indices are distinct
      return CUSPARSE_STATUS_SUCCESS;
    });
  });
}
/// y[x.indices[i]] = x.values[i]
inline cusparseStatus_t cusparseScatter(cusparseHandle_t h, cusparseSpVecDescr_t x, cusparseDnVecDescr_t y) {
  using namespace cu2sycl::sparse::detail;
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!y || !x || !idx_ok(x->idx_type)) return CUSPARSE_STATUS_INVALID_VALUE;
  return guarded([&] {
    return by_size(dt_size(x->dtype), [&](auto tag) {
      using T = decltype(tag);
      const ixp I = mk_ix(x->idx, x->idx_type);
      T *yv = static_cast<T *>(y->val);
      const T *xv = static_cast<const T *>(x->val);
      const i64 base = (i64)x->base;
      pfor(queue_of(h), x->nnz, [=](i64 i) { yv[I[i] - base] = xv[i]; });
      return CUSPARSE_STATUS_SUCCESS;
    });
  });
}

namespace cu2sycl {
namespace sparse {
namespace detail {
template <class T>
inline cusparseStatus_t gthr(cusparseHandle_t h, int nnz, const T *y, T *xVal, const int *xInd,
                             cusparseIndexBase_t idxBase) {
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (nnz < 0) return CUSPARSE_STATUS_INVALID_VALUE;
  return guarded([&] {
    const i64 base = (i64)idxBase;
    pfor(queue_of(h), nnz, [=](i64 i) { xVal[i] = y[xInd[i] - base]; });
    return CUSPARSE_STATUS_SUCCESS;
  });
}
template <class T>
inline cusparseStatus_t nnz_dense(cusparseHandle_t h, cusparseDirection_t dir, int m, int n,
                                  const cusparseMatDescr_t, const T *A, int lda, int *perRowCol, int *total) {
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (m < 0 || n < 0 || lda < std::max(1, m) || !A) return CUSPARSE_STATUS_INVALID_VALUE;
  return guarded([&] {
    sycl::queue &q = queue_of(h);
    const bool row = dir == CUSPARSE_DIRECTION_ROW;
    const i64 nl = row ? m : n, nmin = row ? n : m;
    const dmat<const T> D{A, lda, false};
    i64 *acc = static_cast<i64 *>(scratch(h, q, 8));
    q.memset(acc, 0, 8);
    sg_for(q, nl, [=](sycl::sub_group sg, i64 l) {
      i64 c = 0;
      for (i64 x = sg.get_local_id()[0]; x < nmin; x += sg.get_local_range()[0]) c += (row ? D(l, x) : D(x, l)) != T(0);
      c = sycl::reduce_over_group(sg, c, sycl::plus<i64>());
      if (sg.get_local_id()[0] == 0) {
        if (perRowCol) perRowCol[l] = (int)c;
        atomic_add(*acc, c);
      }
    });
    if (total) {
      if (h->pointer_mode == CUSPARSE_POINTER_MODE_DEVICE) {
        q.single_task([=] { *total = (int)*acc; });
      } else {
        *total = (int)read_i64(q, acc);
      }
    }
    return CUSPARSE_STATUS_SUCCESS;
  });
}
}  // namespace detail
}  // namespace sparse
}  // namespace cu2sycl

inline cusparseStatus_t cusparseSgthr(cusparseHandle_t h, int nnz, const float *y, float *xVal, const int *xInd,
                                      cusparseIndexBase_t idxBase) {
  return cu2sycl::sparse::detail::gthr(h, nnz, y, xVal, xInd, idxBase);
}
inline cusparseStatus_t cusparseDgthr(cusparseHandle_t h, int nnz, const double *y, double *xVal, const int *xInd,
                                      cusparseIndexBase_t idxBase) {
  return cu2sycl::sparse::detail::gthr(h, nnz, y, xVal, xInd, idxBase);
}

// ---------------------------------------------------------------------------
// nnz of a dense (column-major) matrix per row / column
// ---------------------------------------------------------------------------
inline cusparseStatus_t cusparseSnnz(cusparseHandle_t h, cusparseDirection_t dir, int m, int n,
                                     const cusparseMatDescr_t descr, const float *A, int lda, int *nnzPerRowCol,
                                     int *nnzTotalDevHostPtr) {
  return cu2sycl::sparse::detail::nnz_dense(h, dir, m, n, descr, A, lda, nnzPerRowCol, nnzTotalDevHostPtr);
}
inline cusparseStatus_t cusparseDnnz(cusparseHandle_t h, cusparseDirection_t dir, int m, int n,
                                     const cusparseMatDescr_t descr, const double *A, int lda, int *nnzPerRowCol,
                                     int *nnzTotalDevHostPtr) {
  return cu2sycl::sparse::detail::nnz_dense(h, dir, m, n, descr, A, lda, nnzPerRowCol, nnzTotalDevHostPtr);
}

// ---------------------------------------------------------------------------
// csrilu02: incomplete LU with zero fill-in, A ~ L U in place (L unit lower,
// U upper, the sparsity pattern of A; CSR with sorted column indices).
// Analysis (blocking) finds the diagonal of each row and the row levels of
// the dependency graph on the host; the factorization then runs level by
// level, one work-item per row (IKJ order).  Zero pivots: a missing diagonal
// (structural, found by the analysis) or U(i,i) == 0 (numerical); the
// smallest such row is reported by cusparseXcsrilu02_zeroPivot.
// ---------------------------------------------------------------------------
struct csrilu02Info {
  sycl::queue *q = nullptr;
  int m = 0;
  int *diag = nullptr;            // device: index of the diagonal entry of row i, -1 if none
  int *order = nullptr;           // device: rows grouped by level
  int *zero = nullptr;            // device: smallest zero-pivot row, INT_MAX if none
  std::vector<int> level_start;   // host: offsets of the levels in `order`
  void release() {
    if (q) {
      CU2SYCL_TRY {
        q->wait();
      } CU2SYCL_CATCH_ALL {
      }
      for (int *p : {diag, order, zero})
        if (p) sycl::free(p, *q);
    }
    diag = order = zero = nullptr;
    level_start.clear();
  }
  ~csrilu02Info() { release(); }
};
typedef csrilu02Info *csrilu02Info_t;

inline cusparseStatus_t cusparseCreateCsrilu02Info(csrilu02Info_t *info) {
  if (!info) return CUSPARSE_STATUS_INVALID_VALUE;
  *info = new csrilu02Info();
  return CUSPARSE_STATUS_SUCCESS;
}
inline cusparseStatus_t cusparseDestroyCsrilu02Info(csrilu02Info_t info) {
  delete info;
  return CUSPARSE_STATUS_SUCCESS;
}

namespace cu2sycl {
namespace sparse {
namespace detail {
inline cusparseStatus_t ilu0_analysis(cusparseHandle_t h, int m, int nnz, const cusparseMatDescr_t descr,
                                      const int *rowPtr, const int *colInd, csrilu02Info_t info) {
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!info || !descr || m < 0 || nnz < 0) return CUSPARSE_STATUS_INVALID_VALUE;
  return guarded([&] {
    sycl::queue &q = queue_of(h);
    const int base = (int)descr->base;
    std::vector<int> rp(m + 1), ci(nnz > 0 ? nnz : 1);
    q.memcpy(rp.data(), rowPtr, sizeof(int) * (m + 1));
    if (nnz) q.memcpy(ci.data(), colInd, sizeof(int) * nnz);
    q.wait();
    std::vector<int> diag(m, -1), level(m, 0), cnt;
    int zero = std::numeric_limits<int>::max(), nlev = 0;
    for (int i = 0; i < m; ++i) {
      int lv = 0;
      for (int p = rp[i] - base; p < rp[i + 1] - base; ++p) {
        const int c = ci[p] - base;
        if (c < i) lv = std::max(lv, level[c] + 1);
        else if (c == i) diag[i] = p;
      }
      level[i] = lv;
      nlev = std::max(nlev, lv + 1);
      if (diag[i] < 0) zero = std::min(zero, i);
    }
    cnt.assign(nlev + 1, 0);
    for (int i = 0; i < m; ++i) cnt[level[i] + 1]++;
    for (int l = 0; l < nlev; ++l) cnt[l + 1] += cnt[l];
    std::vector<int> order(m > 0 ? m : 1), pos(cnt.begin(), cnt.end() - 1);
    for (int i = 0; i < m; ++i) order[pos[level[i]]++] = i;
    info->release();
    info->q = &q;
    info->m = m;
    info->level_start = cnt;
    info->diag = sycl::malloc_device<int>(m > 0 ? m : 1, q);
    info->order = sycl::malloc_device<int>(m > 0 ? m : 1, q);
    info->zero = sycl::malloc_device<int>(1, q);
    if (m) {
      q.memcpy(info->diag, diag.data(), sizeof(int) * m);
      q.memcpy(info->order, order.data(), sizeof(int) * m);
    }
    q.memcpy(info->zero, &zero, sizeof(int)).wait();
    return CUSPARSE_STATUS_SUCCESS;
  });
}

template <class T>
inline cusparseStatus_t ilu0(cusparseHandle_t h, int m, const cusparseMatDescr_t descr, T *val, const int *rowPtr,
                             const int *colInd, csrilu02Info_t info) {
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!info || !descr || m < 0 || info->m != m || !info->diag) return CUSPARSE_STATUS_INVALID_VALUE;
  return guarded([&] {
    sycl::queue &q = queue_of(h);
    const int base = (int)descr->base;
    const int *dg = info->diag, *ord = info->order;
    int *zero = info->zero;
    const auto &ls = info->level_start;
    for (std::size_t l = 0; l + 1 < ls.size(); ++l) {
      const int a = ls[l], n = ls[l + 1] - ls[l];
      if (n <= 0) continue;
      cu2sycl::launch_range(q, sycl::range<1>((std::size_t)n), [=](sycl::id<1> it) {
        const int i = ord[a + (int)it[0]];
        const int r0 = rowPtr[i] - base, r1 = rowPtr[i + 1] - base;
        for (int p = r0; p < r1; ++p) {
          const int k = colInd[p] - base;
          if (k >= i) break;
          const int dk = dg[k];
          if (dk < 0) continue;  // structural zero pivot (reported by the analysis)
          const T piv = val[dk];
          if (piv == T(0)) {
            sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device>(*zero).fetch_min(k);
            continue;
          }
          const T lik = val[p] / piv;
          val[p] = lik;
          // a_ij -= l_ik u_kj for the j > k present in both rows (both sorted)
          int qk = dk + 1;
          const int k1 = rowPtr[k + 1] - base;
          for (int pj = p + 1; pj < r1 && qk < k1; ++pj) {
            const int j = colInd[pj];
            while (qk < k1 && colInd[qk] < j) ++qk;
            if (qk < k1 && colInd[qk] == j) val[pj] -= lik * val[qk];
          }
        }
        const int di = dg[i];
        if (di >= 0 && val[di] == T(0))
          sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device>(*zero).fetch_min(i);
      });
    }
    return CUSPARSE_STATUS_SUCCESS;
  });
}
}  // namespace detail
}  // namespace sparse
}  // namespace cu2sycl

inline cusparseStatus_t cusparseXcsrilu02_zeroPivot(cusparseHandle_t h, csrilu02Info_t info, int *position) {
  if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;
  if (!info || !info->zero || !position) return CUSPARSE_STATUS_INVALID_VALUE;
  int z = std::numeric_limits<int>::max();
  cu2sycl::sparse::detail::queue_of(h).memcpy(&z, info->zero, sizeof z).wait();
  if (z == std::numeric_limits<int>::max()) {
    *position = -1;
    return CUSPARSE_STATUS_SUCCESS;
  }
  *position = z;
  return CUSPARSE_STATUS_ZERO_PIVOT;
}

#define CU2SYCL_ILU0(P, T)                                                                                        \
  inline cusparseStatus_t cusparse##P##csrilu02_bufferSize(cusparseHandle_t h, int m, int nnz,                    \
                                                            const cusparseMatDescr_t descrA, T *csrVal,           \
                                                            const int *csrRowPtr, const int *csrColInd,           \
                                                            csrilu02Info_t info, int *bufferSize) {               \
    (void)m; (void)nnz; (void)descrA; (void)csrVal; (void)csrRowPtr; (void)csrColInd; (void)info;                 \
    if (!h) return CUSPARSE_STATUS_NOT_INITIALIZED;                                                               \
    if (bufferSize) *bufferSize = 256;                                                                            \
    return CUSPARSE_STATUS_SUCCESS;                                                                               \
  }                                                                                                               \
  inline cusparseStatus_t cusparse##P##csrilu02_analysis(cusparseHandle_t h, int m, int nnz,                      \
                                                          const cusparseMatDescr_t descrA, const T *csrVal,       \
                                                          const int *csrRowPtr, const int *csrColInd,             \
                                                          csrilu02Info_t info, cusparseSolvePolicy_t policy,      \
                                                          void *pBuffer) {                                        \
    (void)csrVal; (void)policy; (void)pBuffer;                                                                    \
    return cu2sycl::sparse::detail::ilu0_analysis(h, m, nnz, descrA, csrRowPtr, csrColInd, info);                 \
  }                                                                                                               \
  inline cusparseStatus_t cusparse##P##csrilu02(cusparseHandle_t h, int m, int nnz,                               \
                                                const cusparseMatDescr_t descrA, T *csrVal, const int *csrRowPtr, \
                                                const int *csrColInd, csrilu02Info_t info,                        \
                                                cusparseSolvePolicy_t policy, void *pBuffer) {                    \
    (void)nnz; (void)policy; (void)pBuffer;                                                                       \
    return cu2sycl::sparse::detail::ilu0<T>(h, m, descrA, csrVal, csrRowPtr, csrColInd, info);                    \
  }
CU2SYCL_ILU0(S, float)
CU2SYCL_ILU0(D, double)
#undef CU2SYCL_ILU0
