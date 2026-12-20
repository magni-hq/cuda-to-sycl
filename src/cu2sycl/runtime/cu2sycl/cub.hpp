// cu2sycl/cub.hpp — CUB subset for translated code.
//
// Replaces <cub/cub.cuh> (and every <cub/...> header) and <cuda/iterator>.
// It provides what llama.cpp's ggml-cuda backend uses, with CUB's semantics:
//
// Block-level (inside kernels):
//   cub::BlockScan<T, BLOCK_DIM_X, ALG, BLOCK_DIM_Y, BLOCK_DIM_Z>
//       InclusiveSum / ExclusiveSum / InclusiveScan / ExclusiveScan, scalar and
//       per-thread-array (ITEMS_PER_THREAD) forms, with optional block aggregate
//   cub::BlockReduce<T, BLOCK_DIM_X, ...>   Sum / Reduce (optionally num_valid)
//   cub::WarpReduce<T, LOGICAL_WARP_THREADS>   Sum / Reduce (optionally valid_items)
//   cub::BlockRadixSort<K, BLOCK_DIM_X, ITEMS, V>   Sort / SortDescending (+ BlockedToStriped)
//   cub::BlockAdjacentDifference / BlockDiscontinuity   SubtractLeft/Right(+PartialTile), FlagHeads/Tails
//   cub::BlockLoad<T, BLOCK_DIM_X, ITEMS, ALG> / cub::BlockStore<...>
//       all algorithms; *_TRANSPOSE variants stage through TempStorage (WARP_TRANSPOSE
//       per warp with a sub-group barrier, as in CUB) so the
//       global accesses stay coalesced, the others access memory directly.
//   CUB's collectives need the work-group: the cu2sycl translator passes the
//   kernel's item as an extra trailing constructor argument
//   (`BlockScanT(temp_storage)` -> `BlockScanT(temp_storage, item)`).
//   With TempStorage, scans and reductions are CUB's warp-based algorithms
//   (sub-group scan / reduce + one shared-memory pass) for any type and
//   associative operator, including BlockScan's block prefix callback.
//   Without TempStorage only arithmetic sum/max/min are supported (SYCL group
//   algorithms).  As in CUB, a __syncthreads() is needed before TempStorage is
//   reused.  cub::KeyValuePair, cub::ArgMax and cub::ArgMin are provided.
//
// Device-wide (host API, CUB's two-phase temp-storage protocol: a call with
// d_temp_storage == nullptr only sets temp_storage_bytes):
//   cub::DeviceReduce::Sum / Max / Min / Reduce (Reduce: sum/max/min ops)
//   cub::DeviceScan::InclusiveSum / ExclusiveSum / InclusiveScan / ExclusiveScan
//       (scan ops: sum/max/min)
//   cub::DeviceRadixSort::SortPairs / SortKeys (+ Descending, + DoubleBuffer)
//   cub::DeviceSegmentedRadixSort::SortPairs / SortKeys (+ Descending)
//   cub::DeviceSegmentedSort::SortPairs / SortKeys / StableSort* (+ Descending)
//   cub::DeviceSelect::Flagged / If
//   They return cudaError_t (int, 0 = success) and enqueue on the given stream
//   (`sycl::queue *`, nullptr = default stream) without blocking the host.
//   Sorts are stable LSD radix sorts (4-bit digits) on the order-preserving bit
//   pattern of the key; -0.0 and +0.0 compare equal, as in CUB.  The segmented
//   sorts use one work-group per segment.  sum reductions/scans of half/bf16
//   accumulate in float.
//
// Not provided: DeviceTopK / DeviceSelect::Unique / DevicePartition / DeviceHistogram, WarpScan,
// BlockExchange, cuda::execution environments.  The CCCL version macros below
// report CCCL 2.8, so ggml takes its pointer-offset path (no strided_iterator)
// and does not use DeviceTopK.
#pragma once
#include "cu2sycl/exceptions.hpp"

#include <sycl/sycl.hpp>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <type_traits>

#include "cu2sycl/runtime.hpp"
#include "cu2sycl/algo.hpp"
#include <cstdio>
#include <cstdlib>
// CUB's error-check helpers
#ifndef CubDebug
#define CubDebug(e) (e)
#endif
#ifndef CubDebugExit
#define CubDebugExit(e)                                              \
  do {                                                               \
    if (int cub_err_ = (int)(e)) {                                   \
      std::fprintf(stderr, "CUB error %d at %s:%d\n", cub_err_, __FILE__, __LINE__); \
      std::exit(1);                                                  \
    }                                                                \
  } while (0)
#endif


#ifndef CCCL_MAJOR_VERSION
#define CCCL_MAJOR_VERSION 2
#define CCCL_MINOR_VERSION 8
#define CCCL_PATCH_VERSION 0
#define CCCL_VERSION (CCCL_MAJOR_VERSION * 1000000 + CCCL_MINOR_VERSION * 1000 + CCCL_PATCH_VERSION)
#endif
#ifndef CUB_VERSION
#define CUB_VERSION 200800
#define CUB_MAJOR_VERSION 2
#define CUB_MINOR_VERSION 8
#define CUB_SUBMINOR_VERSION 0
#define CUB_PATCH_NUMBER 0
#endif

namespace cub {
// cache modifiers of loads and stores (cub/thread/thread_load.cuh): hints with
// no SYCL spelling; ThreadLoad / ThreadStore are plain accesses
enum CacheLoadModifier { LOAD_DEFAULT, LOAD_CA, LOAD_CG, LOAD_CS, LOAD_CV, LOAD_LDG, LOAD_VOLATILE };
enum CacheStoreModifier { STORE_DEFAULT, STORE_WB, STORE_CG, STORE_CS, STORE_WT, STORE_VOLATILE };
template <CacheLoadModifier M = LOAD_DEFAULT, class It>
inline auto ThreadLoad(It it) -> std::remove_cv_t<std::remove_reference_t<decltype(*it)>> { return *it; }
template <CacheStoreModifier M = STORE_DEFAULT, class It, class T>
inline void ThreadStore(It it, T v) { *it = v; }

// ---------------------------------------------------------------------------
// operators
// ---------------------------------------------------------------------------
struct Sum { template <class T> T operator()(const T &a, const T &b) const { return a + b; } };
struct Max { template <class T> T operator()(const T &a, const T &b) const { return a < b ? b : a; } };
struct Min { template <class T> T operator()(const T &a, const T &b) const { return b < a ? b : a; } };
struct NullType {};

/// Key-value pair (CUB: thread/thread_operators.cuh, util_type.cuh)
template <class K, class V>
struct KeyValuePair {
  using Key = K;
  using Value = V;
  Key key;
  Value value;
  KeyValuePair() {}
  KeyValuePair(const Key &k, const Value &v) : key(k), value(v) {}
  bool operator!=(const KeyValuePair &b) const { return (value != b.value) || (key != b.key); }
};
/// Largest value; on ties the smaller key (CUB's ArgMax / ArgMin)
struct ArgMax {
  template <class T, class OffsetT>
  KeyValuePair<OffsetT, T> operator()(const KeyValuePair<OffsetT, T> &a, const KeyValuePair<OffsetT, T> &b) const {
    if ((b.value > a.value) || ((a.value == b.value) && (b.key < a.key))) return b;
    return a;
  }
};
struct ArgMin {
  template <class T, class OffsetT>
  KeyValuePair<OffsetT, T> operator()(const KeyValuePair<OffsetT, T> &a, const KeyValuePair<OffsetT, T> &b) const {
    if ((b.value < a.value) || ((a.value == b.value) && (b.key < a.key))) return b;
    return a;
  }
};

namespace detail {

template <class T>
using value_t = typename std::iterator_traits<T>::value_type;

template <class T>
inline constexpr bool is_lowp = std::is_same_v<std::remove_cv_t<T>, sycl::half> ||
                                std::is_same_v<std::remove_cv_t<T>, sycl::ext::oneapi::bfloat16>;
/// Accumulator for device-wide sums: float for half / bf16, else the type itself.
template <class T>
using acc_t = std::conditional_t<is_lowp<T>, float, std::conditional_t<std::is_same_v<T, bool>, int, T>>;   // bool sums count

// op kinds with a known identity and a SYCL function object
enum class op_kind { sum, max, min, other };
template <class Op>
constexpr op_kind kind_of() {
  using O = std::remove_cv_t<Op>;
  if constexpr (std::is_same_v<O, Sum> || std::is_same_v<O, std::plus<>>) return op_kind::sum;
  else if constexpr (std::is_same_v<O, Max>) return op_kind::max;
  else if constexpr (std::is_same_v<O, Min>) return op_kind::min;
  else return op_kind::other;
}
template <class Op, class T>
constexpr op_kind kind_of_t() {
  using O = std::remove_cv_t<Op>;
  if constexpr (std::is_same_v<O, std::plus<T>> || std::is_same_v<O, sycl::plus<T>> ||
                std::is_same_v<O, sycl::plus<>>) return op_kind::sum;
  else if constexpr (std::is_same_v<O, sycl::maximum<T>> || std::is_same_v<O, sycl::maximum<>>) return op_kind::max;
  else if constexpr (std::is_same_v<O, sycl::minimum<T>> || std::is_same_v<O, sycl::minimum<>>) return op_kind::min;
  else return kind_of<Op>();
}
/// SYCL group algorithms: arithmetic types with sum / max / min
template <class Op, class T>
inline constexpr bool group_native = std::is_arithmetic_v<T> && kind_of_t<Op, T>() != op_kind::other;

template <class T, op_kind K>
auto sycl_op() {
  if constexpr (K == op_kind::sum) return sycl::plus<T>();
  else if constexpr (K == op_kind::max) return sycl::maximum<T>();
  else return sycl::minimum<T>();
}
template <class T, op_kind K>
T identity() {
  if constexpr (K == op_kind::sum) return T(0);
  else if constexpr (K == op_kind::max) return std::numeric_limits<T>::lowest();
  else return std::numeric_limits<T>::max();
}
template <class T, op_kind K>
T apply(const T &a, const T &b) {
  if constexpr (K == op_kind::sum) return a + b;
  else if constexpr (K == op_kind::max) return a < b ? b : a;
  else return b < a ? b : a;
}

// ---------------------------------------------------------------------------
// The work-group of the calling kernel, from the item the translator passes.
// ---------------------------------------------------------------------------
// The kind dispatch below must constant-fold after inlining: if LLVM keeps
// these as calls (it does for the 6-way switch), the item and the lambda
// captures go through a local-memory stack frame on every collective.
#define CU2SYCL_CUB_INLINE __attribute__((always_inline))
// The block-level collectives below are per-thread wrappers (CUB marks them
// __forceinline__): inline all of them, so the collective's state stays in
// registers and the group dispatch folds away.
#pragma clang attribute push(__attribute__((always_inline)), apply_to = function)
struct group_ref {
  const void *it = nullptr;
  int kind = 0;  // 1..3: sycl::nd_item<D>; 4..6: cu2sycl::warp_item<D - 3>
  group_ref() = default;
  template <int D>
  group_ref(const sycl::nd_item<D> &i) : it(&i), kind(D) {}
  template <int D>
  group_ref(const cu2sycl::warp_item<D> &i) : it(&i), kind(3 + D) {}

  template <class F>
  CU2SYCL_CUB_INLINE auto with_group(F &&f) const {
    switch (kind) {
      case 2: return f(static_cast<const sycl::nd_item<2> *>(it)->get_group());
      case 3: return f(static_cast<const sycl::nd_item<3> *>(it)->get_group());
      case 4: return f(static_cast<const cu2sycl::warp_item<1> *>(it)->get_group());
      case 5: return f(static_cast<const cu2sycl::warp_item<2> *>(it)->get_group());
      case 6: return f(static_cast<const cu2sycl::warp_item<3> *>(it)->get_group());
      default: return f(static_cast<const sycl::nd_item<1> *>(it)->get_group());
    }
  }
  /// f(item): the nd_item / warp_item itself (for its sub-group)
  template <class F>
  CU2SYCL_CUB_INLINE auto with_item(F &&f) const {
    switch (kind) {
      case 2: return f(*static_cast<const sycl::nd_item<2> *>(it));
      case 3: return f(*static_cast<const sycl::nd_item<3> *>(it));
      case 4: return f(*static_cast<const cu2sycl::warp_item<1> *>(it));
      case 5: return f(*static_cast<const cu2sycl::warp_item<2> *>(it));
      case 6: return f(*static_cast<const cu2sycl::warp_item<3> *>(it));
      default: return f(*static_cast<const sycl::nd_item<1> *>(it));
    }
  }
  CU2SYCL_CUB_INLINE void barrier() const {
    with_group([](const auto &g) CU2SYCL_CUB_INLINE { sycl::group_barrier(g); return 0; });
  }
  CU2SYCL_CUB_INLINE unsigned tid() const {
    return with_group([](const auto &g) CU2SYCL_CUB_INLINE { return (unsigned)g.get_local_linear_id(); });
  }
};

// Warp (sub-group) building blocks of CUB's warp-based block algorithms.
// Sub-groups partition the work-group's linear ids in order, so sub-group w,
// lane l is thread w * max_local_range + l, as warps are in CUDA.
//
// Upper bound on warps per block for TempStorage sizing: NVPTX sub-groups are
// 32 wide; smaller sub-groups (other backends) are covered down to 4 lanes.
#ifndef CU2SYCL_CUB_MIN_WARP
#define CU2SYCL_CUB_MIN_WARP 4
#endif
constexpr int max_warps(int threads) { return (threads + CU2SYCL_CUB_MIN_WARP - 1) / CU2SYCL_CUB_MIN_WARP; }

/// Sub-group shifts of any trivially copyable T.  Structs (float2, key-value
/// pairs, ...) move as 32-bit words through registers, like CUB's ShuffleUp /
/// ShuffleDown, instead of SYCL's generic path (which goes through a stack
/// temporary).
template <class T>
inline constexpr bool word_shuffle = !std::is_arithmetic_v<T> && sizeof(T) % 4 == 0 && sizeof(T) <= 64 &&
                                     std::is_trivially_copyable_v<T>;
template <bool UP, class SG, class T>
CU2SYCL_CUB_INLINE T shift1(const SG &sg, const T &v, unsigned d) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  // one shfl.sync.up/down (the lanes shifted in from outside the warp are
  // unspecified in SYCL; every caller masks them)
  if constexpr (std::is_same_v<SG, sycl::sub_group> && cu2sycl::warp_detail::shfl_words<T>)
    return cu2sycl::warp_detail::shfl<UP ? cu2sycl::warp_detail::up : cu2sycl::warp_detail::down>(v, (int)d, UP ? 0 : 0x1f);
#endif
  if constexpr (UP) return sycl::shift_group_right(sg, v, d);
  else return sycl::shift_group_left(sg, v, d);
}
template <bool UP, class SG, class T>
CU2SYCL_CUB_INLINE T shift(const SG &sg, const T &v, unsigned d) {
  if constexpr (word_shuffle<T>) {
    struct words { unsigned w[sizeof(T) / 4]; };
    words a = sycl::bit_cast<words>(v), r;
#pragma unroll
    for (unsigned i = 0; i < sizeof(T) / 4; ++i) r.w[i] = shift1<UP>(sg, a.w[i], d);
    return sycl::bit_cast<T>(r);
  } else {
    return shift1<UP>(sg, v, d);
  }
}

/// Inclusive scan within the sub-group, any associative op and any trivially
/// copyable T (Kogge-Stone over shuffles; SYCL's sub-group scan for arithmetic
/// sum / max / min).
template <class T, class Op, class SG>
CU2SYCL_CUB_INLINE T warp_inclusive(const SG &sg, T v, Op op) {
  if constexpr (group_native<Op, T>) {
    return sycl::inclusive_scan_over_group(sg, v, sycl_op<T, kind_of_t<Op, T>()>());
  } else {
    const unsigned lane = (unsigned)sg.get_local_linear_id();
    const unsigned n = (unsigned)sg.get_local_linear_range();
#pragma unroll
    for (unsigned off = 1; off < 32; off <<= 1) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
      // every shuffle outside any branch, as in CUB: ptxas cannot tell that
      // 'off < n' is uniform in the warp, and a shfl.sync it cannot prove
      // converged gets a called slow path whose call sites keep every live
      // value in registers (mamba's scan: 155 instead of nvcc's 128).
      // lane < n, so 'lane >= off' already implies 'off < n'.
      const T o = shift<true>(sg, v, off);
      if (lane >= off) v = op(o, v);
#else
      if (off < n) {
        const T o = shift<true>(sg, v, off);
        if (lane >= off) v = op(o, v);
      }
#endif
    }
    for (unsigned off = 32; off < n; off <<= 1) {  // sub-groups wider than 32
      const T o = shift<true>(sg, v, off);
      if (lane >= off) v = op(o, v);
    }
    return v;
  }
}

}  // namespace detail

// ---------------------------------------------------------------------------
// BlockScan.  With TempStorage, every ALGORITHM runs CUB's
// BLOCK_SCAN_WARP_SCANS: a sub-group scan, one aggregate per warp in
// TempStorage, one barrier, then each thread folds the aggregates of the warps
// before its own.  A block prefix callback is called, as in CUB, by every lane
// of warp 0 with the block aggregate; lane 0's return value is the prefix of
// the whole block, published through TempStorage with a second barrier.
// Without TempStorage (`BlockScan(item)`), arithmetic sum / max / min use the
// SYCL work-group scans; other types and operators need TempStorage.
// ---------------------------------------------------------------------------
enum BlockScanAlgorithm { BLOCK_SCAN_RAKING, BLOCK_SCAN_RAKING_MEMOIZE, BLOCK_SCAN_WARP_SCANS };

namespace detail {
struct no_prefix_callback {};
}  // namespace detail

template <class T, int BLOCK_DIM_X, BlockScanAlgorithm ALGORITHM = BLOCK_SCAN_RAKING, int BLOCK_DIM_Y = 1,
          int BLOCK_DIM_Z = 1, int LEGACY_PTX_ARCH = 0>
class BlockScan {
  using NoCb = detail::no_prefix_callback;

 public:
  static constexpr int BLOCK_THREADS = BLOCK_DIM_X * BLOCK_DIM_Y * BLOCK_DIM_Z;
  struct TempStorage {
    T warp_aggregates[detail::max_warps(BLOCK_THREADS)];
    T block_prefix;
  };

  template <class Item>
  BlockScan(TempStorage &ts, const Item &it) : ts_(&ts), g_(it) {}
  template <class Item>
  // no TempStorage ('BlockScan<..>().X(..)'): work-group memory of its own
  explicit BlockScan(const Item &it)
      : ts_((TempStorage *)sycl::ext::oneapi::group_local_memory_for_overwrite<TempStorage>(it.get_group()).get()), g_(it) {}

  // -- scalar forms --------------------------------------------------------
  void InclusiveSum(T in, T &out) { T agg; scan<true>(in, out, Sum(), nullptr, agg, (NoCb *)nullptr); }
  void InclusiveSum(T in, T &out, T &aggregate) { scan<true>(in, out, Sum(), nullptr, aggregate, (NoCb *)nullptr); }
  template <class Cb> void InclusiveSum(T in, T &out, Cb &cb) { T agg; scan<true>(in, out, Sum(), nullptr, agg, &cb); }
  void ExclusiveSum(T in, T &out) { T z(0), agg; scan<false>(in, out, Sum(), &z, agg, (NoCb *)nullptr); }
  void ExclusiveSum(T in, T &out, T &aggregate) { T z(0); scan<false>(in, out, Sum(), &z, aggregate, (NoCb *)nullptr); }
  template <class Cb> void ExclusiveSum(T in, T &out, Cb &cb) { T agg; scan<false>(in, out, Sum(), nullptr, agg, &cb); }
  template <class Op> void InclusiveScan(T in, T &out, Op op) { T agg; scan<true>(in, out, op, nullptr, agg, (NoCb *)nullptr); }
  template <class Op> void InclusiveScan(T in, T &out, Op op, T &aggregate) { scan<true>(in, out, op, nullptr, aggregate, (NoCb *)nullptr); }
  template <class Op, class Cb> void InclusiveScan(T in, T &out, Op op, Cb &cb) { T agg; scan<true>(in, out, op, nullptr, agg, &cb); }
  template <class Op> void ExclusiveScan(T in, T &out, T init, Op op) { T agg; scan<false>(in, out, op, &init, agg, (NoCb *)nullptr); }
  template <class Op> void ExclusiveScan(T in, T &out, T init, Op op, T &aggregate) { scan<false>(in, out, op, &init, aggregate, (NoCb *)nullptr); }
  template <class Op, class Cb> void ExclusiveScan(T in, T &out, Op op, Cb &cb) { T agg; scan<false>(in, out, op, nullptr, agg, &cb); }
  /// without an initial value thread 0's output is undefined (left unchanged here)
  template <class Op> void ExclusiveScan(T in, T &out, Op op) { T agg; scan<false>(in, out, op, nullptr, agg, (NoCb *)nullptr); }

  // -- per-thread arrays (blocked arrangement) -------------------------------
  template <int N> void InclusiveSum(const T (&in)[N], T (&out)[N]) { T agg; arr<true>(in, out, Sum(), nullptr, agg, (NoCb *)nullptr); }
  template <int N> void InclusiveSum(const T (&in)[N], T (&out)[N], T &aggregate) { arr<true>(in, out, Sum(), nullptr, aggregate, (NoCb *)nullptr); }
  template <int N, class Cb> void InclusiveSum(const T (&in)[N], T (&out)[N], Cb &cb) { T agg; arr<true>(in, out, Sum(), nullptr, agg, &cb); }
  template <int N> void ExclusiveSum(const T (&in)[N], T (&out)[N]) { T z(0), agg; arr<false>(in, out, Sum(), &z, agg, (NoCb *)nullptr); }
  template <int N> void ExclusiveSum(const T (&in)[N], T (&out)[N], T &aggregate) { T z(0); arr<false>(in, out, Sum(), &z, aggregate, (NoCb *)nullptr); }
  template <int N, class Cb> void ExclusiveSum(const T (&in)[N], T (&out)[N], Cb &cb) { T agg; arr<false>(in, out, Sum(), nullptr, agg, &cb); }
  template <int N, class Op> void InclusiveScan(const T (&in)[N], T (&out)[N], Op op) { T agg; arr<true>(in, out, op, nullptr, agg, (NoCb *)nullptr); }
  template <int N, class Op> void InclusiveScan(const T (&in)[N], T (&out)[N], Op op, T &aggregate) { arr<true>(in, out, op, nullptr, aggregate, (NoCb *)nullptr); }
  template <int N, class Op, class Cb> void InclusiveScan(const T (&in)[N], T (&out)[N], Op op, Cb &cb) { T agg; arr<true>(in, out, op, nullptr, agg, &cb); }
  template <int N, class Op> void ExclusiveScan(const T (&in)[N], T (&out)[N], T init, Op op) { T agg; arr<false>(in, out, op, &init, agg, (NoCb *)nullptr); }
  template <int N, class Op> void ExclusiveScan(const T (&in)[N], T (&out)[N], T init, Op op, T &aggregate) { arr<false>(in, out, op, &init, aggregate, (NoCb *)nullptr); }
  template <int N, class Op, class Cb> void ExclusiveScan(const T (&in)[N], T (&out)[N], Op op, Cb &cb) { T agg; arr<false>(in, out, op, nullptr, agg, &cb); }

 private:
  TempStorage *ts_;
  detail::group_ref g_;

  /// Block-wide scan of one value per thread.  The leading prefix (exclusive
  /// `init`, or the callback's return value) is combined in front of every
  /// result; `aggregate` excludes it.
  template <bool INCL, class Op, class Cb>
  void scan(T in, T &out, Op op, const T *init, T &aggregate, Cb *cb) {
    constexpr bool CB = !std::is_same_v<Cb, NoCb>;
    if constexpr (!CB && detail::group_native<Op, T>) {
      if (ts_ == nullptr) {  // no TempStorage: SYCL work-group scans
        constexpr detail::op_kind K = detail::kind_of_t<Op, T>();
        auto sop = detail::sycl_op<T, K>();
        g_.with_group([&](const auto &g) CU2SYCL_CUB_INLINE {
          T incl = sycl::inclusive_scan_over_group(g, in, sop);
          aggregate = sycl::group_broadcast(g, incl, BLOCK_THREADS - 1);
          if constexpr (INCL) {
            out = incl;
          } else {
            T excl = sycl::exclusive_scan_over_group(g, in, sop);
            if (init) out = g.get_local_linear_id() == 0 ? *init : detail::apply<T, K>(*init, excl);
            else if (g.get_local_linear_id() != 0) out = excl;
          }
          return 0;
        });
        return;
      }
    }
    g_.with_item([&](const auto &it) CU2SYCL_CUB_INLINE {
      const auto g = it.get_group();
      const auto sg = it.get_sub_group();
      const unsigned lane = (unsigned)sg.get_local_linear_id();
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
      // NVPTX sub-groups are the 32-wide warps, so the warp geometry of the
      // BLOCK_THREADS block is known at compile time, as in CUB: the warp
      // aggregate loop unrolls (and disappears for a one-warp block)
      constexpr unsigned NW = (BLOCK_THREADS + 31) / 32;
      const unsigned n = BLOCK_THREADS % 32 == 0 ? 32u : (unsigned)sg.get_local_linear_range();
      const unsigned w = NW == 1 ? 0u : (unsigned)sg.get_group_linear_id();
      const unsigned nw = NW;
#else
      const unsigned n = (unsigned)sg.get_local_linear_range();
      const unsigned w = (unsigned)sg.get_group_linear_id();
      const unsigned nw = (unsigned)sg.get_group_linear_range();
#endif
      TempStorage &s = *ts_;
      const T incl = detail::warp_inclusive(sg, in, op);
      if (lane == n - 1) s.warp_aggregates[w] = incl;
      sycl::group_barrier(g);
      // prefix of this warp (aggregates of warps 0..w-1) and the block aggregate
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
      // many warps (CUB's raking idea): warp 0 scans the warp aggregates with
      // shuffles and publishes the inclusive prefixes, instead of every warp
      // folding all NW aggregates (NW loads and selects in each warp)
      constexpr bool RAKE = NW >= 8 && BLOCK_THREADS % 32 == 0;
      if constexpr (RAKE) {
        if (w == 0) {
          const T a = s.warp_aggregates[lane < NW ? lane : 0u];
          const T sc = detail::warp_inclusive(sg, a, op);   // lanes >= NW unused
          if (lane < NW) s.warp_aggregates[lane] = sc;
        }
        sycl::group_barrier(g);
      }
#else
      constexpr bool RAKE = false;
#endif
      T agg = s.warp_aggregates[RAKE ? nw - 1 : 0u];
      T wprefix = RAKE ? s.warp_aggregates[w == 0 ? 0u : w - 1] : agg;
      if constexpr (!RAKE) {
#pragma unroll
        for (unsigned i = 1; i < nw; ++i) {
          if (i == w) wprefix = agg;
          agg = op(agg, s.warp_aggregates[i]);
        }
      }
      aggregate = agg;
      // this thread's result without the leading prefix; the exclusive result
      // of thread 0 is empty (has_local == false)
      bool has_local = true;
      T local;
      if constexpr (INCL) {
        local = w == 0 ? incl : op(wprefix, incl);
      } else {
        const T wexcl = detail::shift<true>(sg, incl, 1);  // undefined in lane 0
        if (lane == 0) {
          has_local = w != 0;
          local = wprefix;
        } else {
          local = w == 0 ? wexcl : op(wprefix, wexcl);
        }
      }
      if constexpr (CB) {
        if (w == 0) {
          const T bp = (*cb)(agg);
          if (lane == 0) s.block_prefix = bp;
        }
        sycl::group_barrier(g);
        const T bp = s.block_prefix;
        out = has_local ? op(bp, local) : bp;
      } else {
        if (init) out = has_local ? op(*init, local) : *init;
        else if (has_local) out = local;
      }
      return 0;
    });
  }

  template <bool INCL, int N, class Op, class Cb>
  void arr(const T (&in)[N], T (&out)[N], Op op, const T *init, T &aggregate, Cb *cb) {
    // thread-local reduction, block exclusive scan of thread totals, local rescan
    T tot = in[0];
    for (int i = 1; i < N; ++i) tot = op(tot, in[i]);
    T prefix;
    scan<false>(tot, prefix, op, init, aggregate, cb);
    const bool has_prefix = init != nullptr || !std::is_same_v<Cb, NoCb> || g_.tid() != 0;
    T run = prefix;
    for (int i = 0; i < N; ++i) {
      const T x = in[i];
      if constexpr (INCL) {
        run = (has_prefix || i > 0) ? op(run, x) : x;
        out[i] = run;
      } else {
        if (has_prefix || i > 0) out[i] = run;
        run = (has_prefix || i > 0) ? op(run, x) : x;
      }
    }
  }
};

// ---------------------------------------------------------------------------
// BlockReduce (the result is returned to every thread; CUB defines it for thread 0)
// CUB's BLOCK_REDUCE_WARP_REDUCTIONS: a sub-group reduction, one partial per
// warp in TempStorage, one barrier, then every thread combines the partials
// in warp order (so non-commutative operators such as ArgMax tie-breaking
// keep CUB's order).
// ---------------------------------------------------------------------------
enum BlockReduceAlgorithm { BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY, BLOCK_REDUCE_RAKING, BLOCK_REDUCE_WARP_REDUCTIONS };

template <class T, int BLOCK_DIM_X, BlockReduceAlgorithm ALGORITHM = BLOCK_REDUCE_WARP_REDUCTIONS,
          int BLOCK_DIM_Y = 1, int BLOCK_DIM_Z = 1, int LEGACY_PTX_ARCH = 0>
class BlockReduce {
 public:
  static constexpr int BLOCK_THREADS = BLOCK_DIM_X * BLOCK_DIM_Y * BLOCK_DIM_Z;
  struct TempStorage { T buf[detail::max_warps(BLOCK_THREADS)]; };

  template <class Item>
  BlockReduce(TempStorage &ts, const Item &it) : ts_(&ts), g_(it) {}
  template <class Item>
  // no TempStorage ('BlockReduce<..>().X(..)'): work-group memory of its own
  explicit BlockReduce(const Item &it)
      : ts_((TempStorage *)sycl::ext::oneapi::group_local_memory_for_overwrite<TempStorage>(it.get_group()).get()), g_(it) {}

  T Sum(T in) { return Reduce(in, cub::Sum()); }
  T Sum(T in, int num_valid) { return Reduce(in, cub::Sum(), num_valid); }
  template <int N> T Sum(const T (&in)[N]) { return Reduce(in, cub::Sum()); }
  template <class Op> T Reduce(T in, Op op) { return Reduce(in, op, BLOCK_THREADS); }
  template <int N, class Op> T Reduce(const T (&in)[N], Op op) {
    T t = in[0];
    for (int i = 1; i < N; ++i) t = op(t, in[i]);
    return Reduce(t, op, BLOCK_THREADS);
  }
  template <class Op>
  T Reduce(T in, Op op, int num_valid) {
    constexpr detail::op_kind K = detail::kind_of_t<Op, T>();
    if constexpr (detail::group_native<Op, T>) {
      if (ts_ == nullptr) {
        return g_.with_group([&](const auto &g) CU2SYCL_CUB_INLINE {
          const T v = (int)g.get_local_linear_id() < num_valid ? in : detail::identity<T, K>();
          return sycl::reduce_over_group(g, v, detail::sycl_op<T, K>());
        });
      }
      // with the caller's TempStorage: shuffle-reduce within each warp, one
      // partial per warp, a single barrier, then every warp reduces the
      // partials (one shared load per lane + shuffles), so all threads get the
      // result.  (sycl::reduce_over_group on the work-group takes two barrier
      // rounds on NVPTX.)
      return g_.with_item([&](const auto &it) CU2SYCL_CUB_INLINE {
        const auto g = it.get_group();
        const auto sg = it.get_sub_group();
        const auto op_ = detail::sycl_op<T, K>();
        const T v = (int)g.get_local_linear_id() < num_valid ? in : detail::identity<T, K>();
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
        if constexpr (cu2sycl::warp_detail::shfl_words<T>) {
          if (sg.get_group_linear_range() == 1) {
            // a block of one warp (vLLM's q/k norm: 16 threads): CUB's warp
            // reduction (shfl.down steps clamped to the warp's last present
            // lane, a source past it not combined) and lane 0's result
            // broadcast -- no shared memory, no barrier.  SYCL's sub-group
            // reduce does a partial warp as a scan plus a broadcast, and the
            // barrier and the second reduction of the partials below then
            // double the shuffles on the critical path of a short block.
            const int lanes = (int)sg.get_local_linear_range();
            const int lane = (int)sg.get_local_linear_id();
            T w = v;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
              const T o = cu2sycl::warp_detail::shfl<cu2sycl::warp_detail::down>(w, off, lanes - 1);
              if (lane + off < lanes) w = detail::apply<T, K>(w, o);
            }
            return cu2sycl::warp_detail::shfl<cu2sycl::warp_detail::idx>(w, 0, 0x1f);
          }
        }
#endif
        // a full warp of floating-point values: the butterfly (see allreduce32)
        auto warp_reduce = [&](T x) CU2SYCL_CUB_INLINE {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
          if constexpr ((std::is_floating_point_v<T> || std::is_same_v<T, sycl::half>) &&
                        cu2sycl::warp_detail::shfl_words<T>)
            if (sg.get_local_linear_range() == 32) return cu2sycl::warp_detail::allreduce32(x, op_);
#endif
          return sycl::reduce_over_group(sg, x, op_);
        };
        const T w = warp_reduce(v);
        const int nw = (int)sg.get_group_linear_range();
        const int lane = (int)sg.get_local_linear_id();
        if (lane == 0) ts_->buf[sg.get_group_linear_id()] = w;
        sycl::group_barrier(g);
        const int width = (int)sg.get_local_linear_range();
        T p = lane < nw ? ts_->buf[lane] : detail::identity<T, K>();
        for (int i = lane + width; i < nw; i += width) p = op_(p, ts_->buf[i]);
        return warp_reduce(p);
      });
    } else {
      // any type / operator: a sub-group scan gives each warp's partial over
      // its valid lanes (no identity needed); partials are combined in order
      return g_.with_item([&](const auto &it) CU2SYCL_CUB_INLINE {
        const auto g = it.get_group();
        const auto sg = it.get_sub_group();
        const int lane = (int)sg.get_local_linear_id();
        const int n = (int)sg.get_local_linear_range();
        const int w = (int)sg.get_group_linear_id();
        const int nw = (int)sg.get_group_linear_range();
        const int msz = (int)sg.get_max_local_range()[0];
        int m = num_valid - w * msz;  // valid lanes in this warp (uniform in the warp)
        m = m < 0 ? 0 : (m > n ? n : m);
        if (m == n && (n & (n - 1)) == 0) {
          // a full warp: CUB's shift-down reduction (lane order kept for
          // non-commutative operators); lane 0 holds the warp's partial
          T v = in;
#pragma unroll
          for (int off = 1; off < 32; off <<= 1) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
            const T o = detail::shift<false>(sg, v, (unsigned)off);  // unconditional: see warp_inclusive
            if (off < n) v = op(v, o);
#else
            if (off < n) v = op(v, detail::shift<false>(sg, v, (unsigned)off));
#endif
          }
          for (int off = 32; off < n; off <<= 1) v = op(v, detail::shift<false>(sg, v, (unsigned)off));
          if (lane == 0) ts_->buf[w] = v;
        } else {
          const T incl = detail::warp_inclusive(sg, in, op);
          if (lane == m - 1) ts_->buf[w] = incl;
        }
        sycl::group_barrier(g);
        int vw = (num_valid + msz - 1) / msz;  // warps with valid lanes
        vw = vw > nw ? nw : vw;
        T r = ts_->buf[0];
        for (int i = 1; i < vw; ++i) r = op(r, ts_->buf[i]);
        return r;
      });
    }
  }

 private:
  TempStorage *ts_;
  detail::group_ref g_;
};

// ---------------------------------------------------------------------------
// Traits (KeyValuePair / ArgMax / ArgMin are defined above)
// ---------------------------------------------------------------------------
template <class T>
struct Traits {
  using UnsignedBits = std::conditional_t<sizeof(T) == 1, unsigned char,
                       std::conditional_t<sizeof(T) == 2, unsigned short,
                       std::conditional_t<sizeof(T) == 4, unsigned int, unsigned long long>>>;
  static constexpr bool PRIMITIVE = std::is_arithmetic_v<T>;
  static T Max() { return std::numeric_limits<T>::max(); }
  static T Lowest() { return std::numeric_limits<T>::lowest(); }
};

// ---------------------------------------------------------------------------
// WarpReduce: logical warps of LOGICAL_WARP_THREADS (a power of two up to the
// sub-group size) lanes of the sub-group.  CUB's shuffle reduction: shift-down
// steps in lane order (non-commutative operators keep CUB's order), the result
// is valid in lane 0 of each logical warp, as in CUB.  No shared memory.
// ---------------------------------------------------------------------------
template <class T, int LOGICAL_WARP_THREADS = 32, int LEGACY_PTX_ARCH = 0>
class WarpReduce {
  static_assert(LOGICAL_WARP_THREADS > 0 && LOGICAL_WARP_THREADS <= 32 &&
                    (LOGICAL_WARP_THREADS & (LOGICAL_WARP_THREADS - 1)) == 0,
                "cu2sycl: WarpReduce supports power-of-two logical warps of up to 32 threads");

 public:
  struct TempStorage { char unused; };

  template <class Item>
  WarpReduce(TempStorage &, const Item &it) : g_(it) {}
  template <class Item>
  explicit WarpReduce(const Item &it) : g_(it) {}

  T Sum(T in) { return Reduce(in, cub::Sum(), LOGICAL_WARP_THREADS); }
  T Sum(T in, int valid_items) { return Reduce(in, cub::Sum(), valid_items); }
  template <class Op> T Reduce(T in, Op op) { return Reduce(in, op, LOGICAL_WARP_THREADS); }
  template <class Op>
  T Reduce(T in, Op op, int valid_items) {
    return g_.with_item([&](const auto &it) CU2SYCL_CUB_INLINE {
      const auto sg = it.get_sub_group();
      const int lane = (int)sg.get_local_linear_id() & (LOGICAL_WARP_THREADS - 1);
      T v = in;
#pragma unroll
      for (int off = 1; off < LOGICAL_WARP_THREADS; off <<= 1) {
        const T o = detail::shift<false>(sg, v, off);
        if (lane + off < valid_items) v = op(v, o);
      }
      return v;
    });
  }

 private:
  detail::group_ref g_;
};

// ---------------------------------------------------------------------------
// BlockLoad / BlockStore
// ---------------------------------------------------------------------------
enum BlockLoadAlgorithm {
  BLOCK_LOAD_DIRECT, BLOCK_LOAD_STRIPED, BLOCK_LOAD_VECTORIZE, BLOCK_LOAD_TRANSPOSE,
  BLOCK_LOAD_WARP_TRANSPOSE, BLOCK_LOAD_WARP_TRANSPOSE_TIMESLICED
};
enum BlockStoreAlgorithm {
  BLOCK_STORE_DIRECT, BLOCK_STORE_STRIPED, BLOCK_STORE_VECTORIZE, BLOCK_STORE_TRANSPOSE,
  BLOCK_STORE_WARP_TRANSPOSE, BLOCK_STORE_WARP_TRANSPOSE_TIMESLICED
};

namespace detail {
// Element moves of BlockLoad / BlockStore: 16- and 8-byte aligned trivially
// copyable values (uint4, float2, ...) move as one vector access, as nvcc
// emits for CUDA's builtin vector types (an aggregate copy is otherwise split
// into 64-bit halves).
typedef unsigned v4u_t __attribute__((ext_vector_type(4), __may_alias__));
typedef unsigned v2u_t __attribute__((ext_vector_type(2), __may_alias__));
template <class T>
struct ident { using type = T; };
template <class T>
CU2SYCL_CUB_INLINE void vcopy(T &dst, const typename ident<T>::type &src) {  // src converts to T
  if constexpr (std::is_trivially_copyable_v<T> && sizeof(T) % 16 == 0 && alignof(T) >= 16) {
#pragma unroll
    for (unsigned i = 0; i < sizeof(T) / 16; ++i)
      reinterpret_cast<v4u_t *>(&dst)[i] = reinterpret_cast<const v4u_t *>(&src)[i];
  } else if constexpr (std::is_trivially_copyable_v<T> && sizeof(T) % 8 == 0 && alignof(T) >= 8 &&
                       !std::is_arithmetic_v<T>) {
#pragma unroll
    for (unsigned i = 0; i < sizeof(T) / 8; ++i)
      reinterpret_cast<v2u_t *>(&dst)[i] = reinterpret_cast<const v2u_t *>(&src)[i];
  } else {
    dst = src;
  }
}
// a volatile source (BlockLoad from a 'volatile int *') is read as such
template <class T>
CU2SYCL_CUB_INLINE void vcopy(T &dst, const volatile T &src) { dst = src; }
/// out[e] = v, vectorized when the output is a plain T pointer
template <class T, class OutIt>
CU2SYCL_CUB_INLINE void put(OutIt out, int e, const T &v) {
  if constexpr (std::is_pointer_v<OutIt> &&
                std::is_same_v<std::remove_cv_t<std::remove_pointer_t<OutIt>>, T>) vcopy(out[e], v);
  else out[e] = v;
}
}  // namespace detail

namespace detail {
template <class T, int N>
struct staging { T buf[N]; };
struct no_staging { char unused; };
/// The calling thread's warp geometry for the warp-transposed block
/// algorithms.  NVPTX sub-groups are the 32-wide warps, so for a block of
/// whole warps the width is a constant (the striped offsets fold into the
/// addressing, as in CUB) and a one-warp block has no warp index at all.
template <int BLOCK_THREADS>
struct warp_geom {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
  static constexpr bool whole_warps = BLOCK_THREADS % 32 == 0;
#else
  static constexpr bool whole_warps = false;
#endif
  int lane, n, warp, stride;
  template <class SG>
  CU2SYCL_CUB_INLINE explicit warp_geom(const SG &sg) {
    lane = (int)sg.get_local_linear_id();
    if constexpr (whole_warps) {
      n = stride = 32;
      warp = BLOCK_THREADS == 32 ? 0 : (int)sg.get_group_linear_id();
    } else {
      n = (int)sg.get_local_linear_range();
      stride = (int)sg.get_max_local_range()[0];
      warp = (int)sg.get_group_linear_id();
    }
  }
};
}  // namespace detail

template <class T, int BLOCK_DIM_X, int ITEMS_PER_THREAD, BlockLoadAlgorithm ALGORITHM = BLOCK_LOAD_DIRECT,
          int BLOCK_DIM_Y = 1, int BLOCK_DIM_Z = 1, int LEGACY_PTX_ARCH = 0>
class BlockLoad {
 public:
  static constexpr int BLOCK_THREADS = BLOCK_DIM_X * BLOCK_DIM_Y * BLOCK_DIM_Z;
  static constexpr bool TRANSPOSE = ALGORITHM == BLOCK_LOAD_TRANSPOSE || ALGORITHM == BLOCK_LOAD_WARP_TRANSPOSE ||
                                    ALGORITHM == BLOCK_LOAD_WARP_TRANSPOSE_TIMESLICED;
  using TempStorage = std::conditional_t<TRANSPOSE, detail::staging<T, BLOCK_THREADS * ITEMS_PER_THREAD>,
                                         detail::no_staging>;

  template <class Item>
  BlockLoad(TempStorage &ts, const Item &it) : ts_(&ts), g_(it) {}
  template <class Item>
  // no TempStorage ('BlockLoad<..>().X(..)'): work-group memory of its own
  explicit BlockLoad(const Item &it)
      : ts_((TempStorage *)sycl::ext::oneapi::group_local_memory_for_overwrite<TempStorage>(it.get_group()).get()), g_(it) {}

  template <class InIt>
  void Load(InIt in, T (&items)[ITEMS_PER_THREAD]) { load<true>(in, items, BLOCK_THREADS * ITEMS_PER_THREAD, nullptr); }
  template <class InIt>
  void Load(InIt in, T (&items)[ITEMS_PER_THREAD], int valid) { load<false>(in, items, valid, nullptr); }
  template <class InIt, class D>
  void Load(InIt in, T (&items)[ITEMS_PER_THREAD], int valid, D oob) { const T o = (T)oob; load<false>(in, items, valid, &o); }

 private:
  TempStorage *ts_;
  detail::group_ref g_;

  /// FULL: the whole tile is valid (the overload without 'valid'), so no
  /// element is guarded, as in CUB's unguarded loads
  template <bool FULL, class InIt>
  void load(InIt in, T (&items)[ITEMS_PER_THREAD], int valid, const T *oob) {
    const int tid = (int)g_.tid();
    constexpr int N = ITEMS_PER_THREAD;
    if constexpr (ALGORITHM == BLOCK_LOAD_WARP_TRANSPOSE) {
      // CUB: each warp reads its own segment warp-striped (coalesced) and
      // transposes it to blocked through its slice of TempStorage; only a
      // sub-group barrier, no block barrier
      g_.with_item([&](const auto &it) CU2SYCL_CUB_INLINE {
        const auto sg = it.get_sub_group();
        const detail::warp_geom<BLOCK_THREADS> wg(sg);
        const int lane = wg.lane, n = wg.n, base = wg.warp * wg.stride * N;
        // (sub-groups narrower than the block's last warp: still guarded)
        constexpr bool ALL = FULL && detail::warp_geom<BLOCK_THREADS>::whole_warps;
#pragma unroll
        for (int i = 0; i < N; ++i) {
          const int e = base + i * n + lane;
          if (ALL || e < valid) detail::vcopy(ts_->buf[e], in[e]);
        }
        sycl::group_barrier(sg);
#pragma unroll
        for (int i = 0; i < N; ++i) {
          const int e = base + lane * N + i;
          if (ALL || e < valid) detail::vcopy(items[i], ts_->buf[e]);
          else if (oob) items[i] = *oob;
        }
        return 0;
      });
    } else if constexpr (TRANSPOSE) {
      for (int i = 0; i < N; ++i) {  // coalesced striped read
        const int e = i * BLOCK_THREADS + tid;
        if (FULL || e < valid) detail::vcopy(ts_->buf[e], in[e]);
      }
      g_.barrier();
      for (int i = 0; i < N; ++i) {
        const int e = tid * N + i;
        if (FULL || e < valid) detail::vcopy(items[i], ts_->buf[e]);
        else if (oob) items[i] = *oob;
      }
    } else if constexpr (ALGORITHM == BLOCK_LOAD_STRIPED) {
      for (int i = 0; i < N; ++i) {
        const int e = i * BLOCK_THREADS + tid;
        if (FULL || e < valid) detail::vcopy(items[i], in[e]);
        else if (oob) items[i] = *oob;
      }
    } else {
      for (int i = 0; i < N; ++i) {
        const int e = tid * N + i;
        if (FULL || e < valid) detail::vcopy(items[i], in[e]);
        else if (oob) items[i] = *oob;
      }
    }
  }
};

template <class T, int BLOCK_DIM_X, int ITEMS_PER_THREAD, BlockStoreAlgorithm ALGORITHM = BLOCK_STORE_DIRECT,
          int BLOCK_DIM_Y = 1, int BLOCK_DIM_Z = 1, int LEGACY_PTX_ARCH = 0>
class BlockStore {
 public:
  static constexpr int BLOCK_THREADS = BLOCK_DIM_X * BLOCK_DIM_Y * BLOCK_DIM_Z;
  static constexpr bool TRANSPOSE = ALGORITHM == BLOCK_STORE_TRANSPOSE || ALGORITHM == BLOCK_STORE_WARP_TRANSPOSE ||
                                    ALGORITHM == BLOCK_STORE_WARP_TRANSPOSE_TIMESLICED;
  using TempStorage = std::conditional_t<TRANSPOSE, detail::staging<T, BLOCK_THREADS * ITEMS_PER_THREAD>,
                                         detail::no_staging>;

  template <class Item>
  BlockStore(TempStorage &ts, const Item &it) : ts_(&ts), g_(it) {}
  template <class Item>
  // no TempStorage ('BlockStore<..>().X(..)'): work-group memory of its own
  explicit BlockStore(const Item &it)
      : ts_((TempStorage *)sycl::ext::oneapi::group_local_memory_for_overwrite<TempStorage>(it.get_group()).get()), g_(it) {}

  template <class OutIt>
  void Store(OutIt out, T (&items)[ITEMS_PER_THREAD]) { store<true>(out, items, BLOCK_THREADS * ITEMS_PER_THREAD); }
  template <class OutIt>
  void Store(OutIt out, T (&items)[ITEMS_PER_THREAD], int valid) { store<false>(out, items, valid); }

 private:
  TempStorage *ts_;
  detail::group_ref g_;

  template <bool FULL, class OutIt>
  void store(OutIt out, T (&items)[ITEMS_PER_THREAD], int valid) {
    const int tid = (int)g_.tid();
    constexpr int N = ITEMS_PER_THREAD;
    if constexpr (ALGORITHM == BLOCK_STORE_WARP_TRANSPOSE) {
      g_.with_item([&](const auto &it) CU2SYCL_CUB_INLINE {  // per-warp transpose, as in CUB
        const auto sg = it.get_sub_group();
        const detail::warp_geom<BLOCK_THREADS> wg(sg);
        const int lane = wg.lane, n = wg.n, base = wg.warp * wg.stride * N;
        // (sub-groups narrower than the block's last warp: still guarded)
        constexpr bool ALL = FULL && detail::warp_geom<BLOCK_THREADS>::whole_warps;
#pragma unroll
        for (int i = 0; i < N; ++i) detail::vcopy(ts_->buf[base + lane * N + i], items[i]);
        sycl::group_barrier(sg);
#pragma unroll
        for (int i = 0; i < N; ++i) {
          const int e = base + i * n + lane;
          if (ALL || e < valid) detail::put(out, e, ts_->buf[e]);
        }
        return 0;
      });
    } else if constexpr (TRANSPOSE) {
      for (int i = 0; i < N; ++i) detail::vcopy(ts_->buf[tid * N + i], items[i]);
      g_.barrier();
      for (int i = 0; i < N; ++i) {  // coalesced striped write
        const int e = i * BLOCK_THREADS + tid;
        if (FULL || e < valid) detail::put(out, e, ts_->buf[e]);
      }
    } else if constexpr (ALGORITHM == BLOCK_STORE_STRIPED) {
      for (int i = 0; i < N; ++i) {
        const int e = i * BLOCK_THREADS + tid;
        if (FULL || e < valid) detail::put(out, e, items[i]);
      }
    } else {
      for (int i = 0; i < N; ++i) {
        const int e = tid * N + i;
        if (FULL || e < valid) detail::put(out, e, items[i]);
      }
    }
  }
};
// ---------------------------------------------------------------------------
// BlockAdjacentDifference / BlockDiscontinuity: each thread publishes its edge
// item in TempStorage, one barrier, then reads its neighbour's (CUB's scheme).
// ---------------------------------------------------------------------------
template <class T, int BLOCK_DIM_X, int BLOCK_DIM_Y = 1, int BLOCK_DIM_Z = 1, int LEGACY_PTX_ARCH = 0>
class BlockAdjacentDifference {
 public:
  static constexpr int BLOCK_THREADS = BLOCK_DIM_X * BLOCK_DIM_Y * BLOCK_DIM_Z;
  struct TempStorage { T items[BLOCK_THREADS]; };

  template <class Item>
  BlockAdjacentDifference(TempStorage &ts, const Item &it) : ts_(&ts), g_(it) {}
  template <class Item>
  explicit BlockAdjacentDifference(const Item &it)
      : ts_((TempStorage *)sycl::ext::oneapi::group_local_memory_for_overwrite<TempStorage>(it.get_group()).get()), g_(it) {}

  // output[i] = op(input[i], input[i - 1]); thread 0's first item is copied
  // (or differenced against tile_predecessor_item)
  template <int N, class OutT, class Op>
  void SubtractLeft(T (&input)[N], OutT (&output)[N], Op op) { left<N, false>(input, output, op, N * BLOCK_THREADS, nullptr); }
  template <int N, class OutT, class Op>
  void SubtractLeft(T (&input)[N], OutT (&output)[N], Op op, T tile_predecessor_item) {
    left<N, false>(input, output, op, N * BLOCK_THREADS, &tile_predecessor_item);
  }
  template <int N, class OutT, class Op>
  void SubtractLeftPartialTile(T (&input)[N], OutT (&output)[N], Op op, int valid_items) {
    left<N, false>(input, output, op, valid_items, nullptr);
  }
  template <int N, class OutT, class Op>
  void SubtractLeftPartialTile(T (&input)[N], OutT (&output)[N], Op op, int valid_items, T tile_predecessor_item) {
    left<N, false>(input, output, op, valid_items, &tile_predecessor_item);
  }
  // output[i] = op(input[i], input[i + 1]); the last item of the tile is copied
  // (or differenced against tile_successor_item)
  template <int N, class OutT, class Op>
  void SubtractRight(T (&input)[N], OutT (&output)[N], Op op) { right<N, false>(input, output, op, N * BLOCK_THREADS, nullptr); }
  template <int N, class OutT, class Op>
  void SubtractRight(T (&input)[N], OutT (&output)[N], Op op, T tile_successor_item) {
    right<N, false>(input, output, op, N * BLOCK_THREADS, &tile_successor_item);
  }
  template <int N, class OutT, class Op>
  void SubtractRightPartialTile(T (&input)[N], OutT (&output)[N], Op op, int valid_items) {
    right<N, false>(input, output, op, valid_items, nullptr);
  }
  // flags[i] = flag_op(input[i - 1], input[i]); the tile's first flag is 1
  template <int N, class FlagT, class Op>
  void FlagHeads(FlagT (&flags)[N], T (&input)[N], Op op) { left<N, true>(input, flags, op, N * BLOCK_THREADS, nullptr); }
  template <int N, class FlagT, class Op>
  void FlagHeads(FlagT (&flags)[N], T (&input)[N], Op op, T tile_predecessor_item) {
    left<N, true>(input, flags, op, N * BLOCK_THREADS, &tile_predecessor_item);
  }
  // flags[i] = flag_op(input[i], input[i + 1]); the tile's last flag is 1
  template <int N, class FlagT, class Op>
  void FlagTails(FlagT (&flags)[N], T (&input)[N], Op op) { right<N, true>(input, flags, op, N * BLOCK_THREADS, nullptr); }
  template <int N, class FlagT, class Op>
  void FlagTails(FlagT (&flags)[N], T (&input)[N], Op op, T tile_successor_item) {
    right<N, true>(input, flags, op, N * BLOCK_THREADS, &tile_successor_item);
  }

 private:
  TempStorage *ts_;
  detail::group_ref g_;

  template <int N, bool FLAG, class OutT, class Op>
  void left(T (&input)[N], OutT (&output)[N], Op op, int valid, const T *pred) {
    const int tid = (int)g_.tid();
    ts_->items[tid] = input[N - 1];
    g_.barrier();
    T prev = tid > 0 ? ts_->items[tid - 1] : (pred ? *pred : input[0]);
    // back to front: input and output may be the same array
#pragma unroll
    for (int i = N - 1; i > 0; --i) {
      const int idx = tid * N + i;
      if constexpr (FLAG) output[i] = op(input[i - 1], input[i]) ? 1 : 0;
      else output[i] = idx < valid ? op(input[i], input[i - 1]) : input[i];
    }
    const bool has_prev = tid > 0 || pred != nullptr;
    if constexpr (FLAG) output[0] = has_prev ? (op(prev, input[0]) ? 1 : 0) : 1;
    else output[0] = (has_prev && tid * N < valid) ? op(input[0], prev) : input[0];
  }
  template <int N, bool FLAG, class OutT, class Op>
  void right(T (&input)[N], OutT (&output)[N], Op op, int valid, const T *succ) {
    const int tid = (int)g_.tid();
    ts_->items[tid] = input[0];
    g_.barrier();
    const bool last = tid == BLOCK_THREADS - 1;
    T next = !last ? ts_->items[tid + 1] : (succ ? *succ : input[N - 1]);
#pragma unroll
    for (int i = 0; i < N - 1; ++i) {
      const int idx = tid * N + i;
      if constexpr (FLAG) output[i] = op(input[i], input[i + 1]) ? 1 : 0;
      else output[i] = idx < valid - 1 ? op(input[i], input[i + 1]) : input[i];
    }
    const bool has_next = !last || succ != nullptr;
    if constexpr (FLAG) output[N - 1] = has_next ? (op(input[N - 1], next) ? 1 : 0) : 1;
    else output[N - 1] = (has_next && tid * N + N - 1 < valid - 1) ? op(input[N - 1], next) : input[N - 1];
  }
};
template <class T, int BLOCK_DIM_X, int BLOCK_DIM_Y = 1, int BLOCK_DIM_Z = 1, int LEGACY_PTX_ARCH = 0>
class BlockDiscontinuity : public BlockAdjacentDifference<T, BLOCK_DIM_X, BLOCK_DIM_Y, BLOCK_DIM_Z> {
  using Base = BlockAdjacentDifference<T, BLOCK_DIM_X, BLOCK_DIM_Y, BLOCK_DIM_Z>;

 public:
  using typename Base::TempStorage;
  template <class Item>
  BlockDiscontinuity(TempStorage &ts, const Item &it) : Base(ts, it) {}
};

// ---------------------------------------------------------------------------
// BlockRadixSort: stable LSD radix sort of a blocked tile (CUB's
// BlockRadixRank + BlockExchange).  Per RADIX_BITS digit: each thread counts
// its items in its own column of 16-bit counters (digit-major), a raking
// block-wide exclusive scan over the counters (sub-group scans + one shared
// pass) gives every item its rank, and keys / values are scattered through
// shared memory and read back blocked (or striped after the last pass).
// ---------------------------------------------------------------------------
namespace detail {
template <class K>
struct block_radix_traits {
  using bits_t = std::conditional_t<sizeof(K) == 1, std::uint8_t,
                 std::conditional_t<sizeof(K) == 2, std::uint16_t,
                 std::conditional_t<sizeof(K) == 4, std::uint32_t, std::uint64_t>>>;
  static constexpr bits_t high = bits_t(bits_t(1) << (sizeof(K) * 8 - 1));
  static constexpr bool is_float = !std::is_integral_v<K>;  // float, double, half, bf16
  static constexpr bool is_signed = std::is_integral_v<K> && std::is_signed_v<K>;
  CU2SYCL_CUB_INLINE static bits_t in(K k) {
    bits_t b = sycl::bit_cast<bits_t>(k);
    if constexpr (is_float) return (b & high) ? bits_t(~b) : bits_t(b ^ high);
    else if constexpr (is_signed) return bits_t(b ^ high);
    else return b;
  }
  CU2SYCL_CUB_INLINE static K out(bits_t b) {
    if constexpr (is_float) b = (b & high) ? bits_t(b ^ high) : bits_t(~b);
    else if constexpr (is_signed) b = bits_t(b ^ high);
    return sycl::bit_cast<K>(b);
  }
};
}  // namespace detail

template <class KeyT, int BLOCK_DIM_X, int ITEMS_PER_THREAD, class ValueT = NullType, int RADIX_BITS = 4,
          bool MEMOIZE_OUTER_SCAN = true, BlockScanAlgorithm INNER_SCAN_ALGORITHM = BLOCK_SCAN_WARP_SCANS,
          auto SMEM_CONFIG = 0, int BLOCK_DIM_Y = 1, int BLOCK_DIM_Z = 1, int LEGACY_PTX_ARCH = 0>
class BlockRadixSort {
  using Tr = detail::block_radix_traits<KeyT>;
  using Bits = typename Tr::bits_t;
  static constexpr bool KEYS_ONLY = std::is_same_v<ValueT, NullType>;
  static constexpr int N = ITEMS_PER_THREAD;
  static constexpr int DIGITS = 1 << RADIX_BITS;

 public:
  static constexpr int BLOCK_THREADS = BLOCK_DIM_X * BLOCK_DIM_Y * BLOCK_DIM_Z;
  static constexpr int TILE = BLOCK_THREADS * ITEMS_PER_THREAD;
  static_assert(TILE < 65536, "cu2sycl: BlockRadixSort tiles are ranked with 16-bit counters");
  struct TempStorage {
    union {
      std::uint16_t counters[DIGITS * BLOCK_THREADS];  // [digit][thread]
      Bits keys[TILE];
      std::conditional_t<KEYS_ONLY, char, ValueT> values[KEYS_ONLY ? 1 : TILE];
    } u;
    unsigned warp_sums[detail::max_warps(BLOCK_THREADS)];
  };

  template <class Item>
  BlockRadixSort(TempStorage &ts, const Item &it) : ts_(&ts), g_(it) {}

  void Sort(KeyT (&keys)[N], int begin_bit = 0, int end_bit = sizeof(KeyT) * 8) {
    ValueT *v = nullptr;
    sort<false, false>(keys, v, begin_bit, end_bit);
  }
  void Sort(KeyT (&keys)[N], ValueT (&values)[N], int begin_bit = 0, int end_bit = sizeof(KeyT) * 8) {
    sort<false, false>(keys, values, begin_bit, end_bit);
  }
  void SortDescending(KeyT (&keys)[N], int begin_bit = 0, int end_bit = sizeof(KeyT) * 8) {
    ValueT *v = nullptr;
    sort<true, false>(keys, v, begin_bit, end_bit);
  }
  void SortDescending(KeyT (&keys)[N], ValueT (&values)[N], int begin_bit = 0, int end_bit = sizeof(KeyT) * 8) {
    sort<true, false>(keys, values, begin_bit, end_bit);
  }
  void SortBlockedToStriped(KeyT (&keys)[N], int begin_bit = 0, int end_bit = sizeof(KeyT) * 8) {
    ValueT *v = nullptr;
    sort<false, true>(keys, v, begin_bit, end_bit);
  }
  void SortBlockedToStriped(KeyT (&keys)[N], ValueT (&values)[N], int begin_bit = 0, int end_bit = sizeof(KeyT) * 8) {
    sort<false, true>(keys, values, begin_bit, end_bit);
  }
  void SortDescendingBlockedToStriped(KeyT (&keys)[N], int begin_bit = 0, int end_bit = sizeof(KeyT) * 8) {
    ValueT *v = nullptr;
    sort<true, true>(keys, v, begin_bit, end_bit);
  }
  void SortDescendingBlockedToStriped(KeyT (&keys)[N], ValueT (&values)[N], int begin_bit = 0,
                                      int end_bit = sizeof(KeyT) * 8) {
    sort<true, true>(keys, values, begin_bit, end_bit);
  }

 private:
  TempStorage *ts_;
  detail::group_ref g_;

  template <bool DESC, bool STRIPED, class V>
  void sort(KeyT (&keys)[N], V &values, int begin_bit, int end_bit) {
    constexpr bool HAS_V = !KEYS_ONLY && !std::is_pointer_v<V>;
    g_.with_item([&](const auto &it) CU2SYCL_CUB_INLINE {
      const auto g = it.get_group();
      const auto sg = it.get_sub_group();
      const int tid = (int)g.get_local_linear_id();
      Bits b[N];
#pragma unroll
      for (int i = 0; i < N; ++i) {
        b[i] = Tr::in(keys[i]);
        if constexpr (DESC) b[i] = Bits(~b[i]);
      }
      std::uint16_t *cnt = ts_->u.counters;
      for (int bit = begin_bit; bit < end_bit; bit += RADIX_BITS) {
        const int nbits = end_bit - bit < RADIX_BITS ? end_bit - bit : RADIX_BITS;
        const unsigned mask = (1u << nbits) - 1u;
        const bool last_pass = bit + RADIX_BITS >= end_bit;
        // 1. per-thread counts in this thread's column (private: no conflicts)
#pragma unroll
        for (int d = 0; d < DIGITS; ++d) cnt[d * BLOCK_THREADS + tid] = 0;
        std::uint16_t local[N];
        unsigned digit[N];
#pragma unroll
        for (int i = 0; i < N; ++i) {
          digit[i] = (unsigned)(b[i] >> bit) & mask;
          std::uint16_t &c = cnt[digit[i] * BLOCK_THREADS + tid];
          local[i] = c;
          c = std::uint16_t(c + 1);
        }
        sycl::group_barrier(g);
        // 2. exclusive scan of the counters in digit-major order: thread t
        //    rakes DIGITS consecutive counters, sub-group scan of the rake
        //    totals, one shared pass over the warp totals
        std::uint16_t *seg = cnt + tid * DIGITS;
        unsigned run[DIGITS];
        unsigned tot = 0;
#pragma unroll
        for (int j = 0; j < DIGITS; ++j) {
          run[j] = tot;
          tot += seg[j];
        }
        const unsigned lane = (unsigned)sg.get_local_linear_id();
        const unsigned w = (unsigned)sg.get_group_linear_id();
        const unsigned incl = sycl::inclusive_scan_over_group(sg, tot, sycl::plus<unsigned>());
        if (lane == (unsigned)sg.get_local_linear_range() - 1) ts_->warp_sums[w] = incl;
        sycl::group_barrier(g);
        unsigned prefix = incl - tot;
        for (unsigned i = 0; i < w; ++i) prefix += ts_->warp_sums[i];
#pragma unroll
        for (int j = 0; j < DIGITS; ++j) seg[j] = std::uint16_t(prefix + run[j]);
        sycl::group_barrier(g);
        int rank[N];
#pragma unroll
        for (int i = 0; i < N; ++i) rank[i] = cnt[digit[i] * BLOCK_THREADS + tid] + local[i];
        sycl::group_barrier(g);  // counters and the exchange buffer share storage
        // 3. scatter by rank, read back blocked (striped after the last pass if asked)
#pragma unroll
        for (int i = 0; i < N; ++i) ts_->u.keys[rank[i]] = b[i];
        sycl::group_barrier(g);
#pragma unroll
        for (int i = 0; i < N; ++i) b[i] = ts_->u.keys[STRIPED && last_pass ? i * BLOCK_THREADS + tid : tid * N + i];
        if constexpr (HAS_V) {
          sycl::group_barrier(g);
#pragma unroll
          for (int i = 0; i < N; ++i) ts_->u.values[rank[i]] = values[i];
          sycl::group_barrier(g);
#pragma unroll
          for (int i = 0; i < N; ++i)
            values[i] = ts_->u.values[STRIPED && last_pass ? i * BLOCK_THREADS + tid : tid * N + i];
        }
        sycl::group_barrier(g);  // before the next pass reuses the storage
      }
#pragma unroll
      for (int i = 0; i < N; ++i) {
        if constexpr (DESC) b[i] = Bits(~b[i]);
        keys[i] = Tr::out(b[i]);
      }
      return 0;
    });
  }
};
#pragma clang attribute pop

// ---------------------------------------------------------------------------
// iterators
// ---------------------------------------------------------------------------
template <class T, class OffsetT = std::ptrdiff_t>
struct CountingInputIterator {
  using value_type = T;
  using difference_type = OffsetT;
  using reference = T;
  using pointer = void;
  using iterator_category = std::random_access_iterator_tag;
  T v;
  CountingInputIterator(T x = T()) : v(x) {}
  T operator*() const { return v; }
  T operator[](OffsetT i) const { return v + (T)i; }
  CountingInputIterator operator+(OffsetT i) const { return CountingInputIterator(v + (T)i); }
  CountingInputIterator &operator++() { ++v; return *this; }
};

template <class T, class OffsetT = std::ptrdiff_t>
struct ConstantInputIterator {
  using value_type = T;
  using difference_type = OffsetT;
  using reference = T;
  using pointer = void;
  using iterator_category = std::random_access_iterator_tag;
  T v;
  ConstantInputIterator(T x = T()) : v(x) {}
  T operator*() const { return v; }
  T operator[](OffsetT) const { return v; }
  ConstantInputIterator operator+(OffsetT) const { return *this; }
  ConstantInputIterator &operator++() { return *this; }
};

// TransformInputIterator<ValueType, ConversionOp, InputIt>: op(it[i])
template <class ValueType, class ConversionOp, class InputIt, class OffsetT = std::ptrdiff_t>
struct TransformInputIterator {
  using value_type = ValueType;
  using difference_type = OffsetT;
  using reference = ValueType;
  using pointer = void;
  using iterator_category = std::random_access_iterator_tag;
  InputIt it;
  mutable ConversionOp op;
  TransformInputIterator(InputIt i, ConversionOp o) : it(i), op(o) {}
  ValueType operator*() const { return op(it[0]); }
  ValueType operator[](OffsetT i) const { return op(it[i]); }
  TransformInputIterator operator+(OffsetT i) const { return TransformInputIterator(it + i, op); }
  TransformInputIterator &operator++() { ++it; return *this; }
};

template <class T>
struct DoubleBuffer {
  T *d_buffers[2] = {nullptr, nullptr};
  int selector = 0;
  DoubleBuffer() = default;
  DoubleBuffer(T *current, T *alternate) : d_buffers{current, alternate}, selector(0) {}
  T *Current() const { return d_buffers[selector]; }
  T *Alternate() const { return d_buffers[selector ^ 1]; }
};



// ---------------------------------------------------------------------------
// device-wide algorithms
// ---------------------------------------------------------------------------
namespace detail {

constexpr int WG = 256;

inline std::size_t align_up(std::size_t x) { return (x + 255) & ~std::size_t(255); }
inline sycl::queue &q_of(sycl::queue *s) { return cu2sycl::stream(s); }

template <class F>
inline int guarded(F &&f) {
  CU2SYCL_TRY {
    f();
    return 0;
  } CU2SYCL_CATCH(const sycl::exception & cu2sycl_unused_e_) {
    return 1;  // cudaErrorInvalidValue
  }
}

// -- reduce ------------------------------------------------------------------
template <op_kind K, class InIt, class OutIt, class Init>
int reduce(void *temp, std::size_t &bytes, InIt in, OutIt out, long long n, Init init, bool has_init,
           sycl::queue *stream) {
  using In = value_t<InIt>;
  using A = acc_t<In>;
  const long long G = std::min<long long>(std::max<long long>((n + WG * 8 - 1) / (WG * 8), 1), 1024);
  const std::size_t need = align_up(sizeof(A) * G);
  if (!temp) { bytes = need; return 0; }
  if (bytes < need) return 1;
  A *part = static_cast<A *>(temp);
  const A ainit = (A)init;
  return guarded([&] {
    sycl::queue &q = q_of(stream);
    auto e1 = q.parallel_for(sycl::nd_range<1>(G * WG, WG), [=](sycl::nd_item<1> it) {
      A v = identity<A, K>();
      for (long long i = (long long)it.get_global_id(0); i < n; i += G * WG) v = apply<A, K>(v, (A)in[i]);
      v = sycl::reduce_over_group(it.get_group(), v, sycl_op<A, K>());
      if (it.get_local_id(0) == 0) part[it.get_group(0)] = v;
    });
    q.submit([&](sycl::handler &h) {
      h.depends_on(e1);
      h.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) {
        A v = identity<A, K>();
        for (long long i = it.get_local_id(0); i < G; i += WG) v = apply<A, K>(v, part[i]);
        v = sycl::reduce_over_group(it.get_group(), v, sycl_op<A, K>());
        if (it.get_local_id(0) == 0) {
          if (has_init) v = apply<A, K>(ainit, v);
          *out = (value_t<OutIt>)v;
        }
      });
    });
  });
}

// -- scan ----------------------------------------------------------------------
constexpr int SCAN_IPT = 8, SCAN_TILE = WG * SCAN_IPT;

template <op_kind K, bool INCL, class InIt, class OutIt, class Init>
int scan(void *temp, std::size_t &bytes, InIt in, OutIt out, long long n, Init init, bool has_init,
         sycl::queue *stream) {
  using In = value_t<InIt>;
  using A = acc_t<In>;
  const long long T = std::max<long long>((n + SCAN_TILE - 1) / SCAN_TILE, 1);
  const std::size_t need = align_up(sizeof(A) * T);
  if (!temp) { bytes = need; return 0; }
  if (bytes < need) return 1;
  if (n <= 0) return 0;
  A *pre = static_cast<A *>(temp);
  const A ainit = has_init ? (A)init : identity<A, K>();
  return guarded([&] {
    sycl::queue &q = q_of(stream);
    // 1. tile aggregates
    auto e1 = q.parallel_for(sycl::nd_range<1>(T * WG, WG), [=](sycl::nd_item<1> it) {
      const long long base = (long long)it.get_group(0) * SCAN_TILE;
      A v = identity<A, K>();
      for (int i = 0; i < SCAN_IPT; ++i) {
        const long long e = base + i * WG + (long long)it.get_local_id(0);
        if (e < n) v = apply<A, K>(v, (A)in[e]);
      }
      v = sycl::reduce_over_group(it.get_group(), v, sycl_op<A, K>());
      if (it.get_local_id(0) == 0) pre[it.get_group(0)] = v;
    });
    // 2. exclusive scan of the aggregates (one work-group, carried in chunks)
    auto e2 = q.submit([&](sycl::handler &h) {
      h.depends_on(e1);
      h.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) {
        A carry = ainit;
        for (long long c = 0; c < T; c += WG) {
          const long long i = c + (long long)it.get_local_id(0);
          const A v = i < T ? pre[i] : identity<A, K>();
          const A ex = sycl::exclusive_scan_over_group(it.get_group(), v, sycl_op<A, K>());
          const A tot = sycl::reduce_over_group(it.get_group(), v, sycl_op<A, K>());
          sycl::group_barrier(it.get_group());
          if (i < T) pre[i] = apply<A, K>(carry, ex);
          carry = apply<A, K>(carry, tot);
        }
      });
    });
    // 3. scan each tile from its prefix (blocked items per thread)
    q.submit([&](sycl::handler &h) {
      h.depends_on(e2);
      h.parallel_for(sycl::nd_range<1>(T * WG, WG), [=](sycl::nd_item<1> it) {
        const long long base = (long long)it.get_group(0) * SCAN_TILE + (long long)it.get_local_id(0) * SCAN_IPT;
        A x[SCAN_IPT];
        A tot = identity<A, K>();
        for (int i = 0; i < SCAN_IPT; ++i) {
          x[i] = base + i < n ? (A)in[base + i] : identity<A, K>();
          tot = apply<A, K>(tot, x[i]);
        }
        A run = apply<A, K>(pre[it.get_group(0)],
                            sycl::exclusive_scan_over_group(it.get_group(), tot, sycl_op<A, K>()));
        sycl::group_barrier(it.get_group());  // all inputs read before any (in-place) write
        for (int i = 0; i < SCAN_IPT; ++i) {
          if constexpr (INCL) run = apply<A, K>(run, x[i]);
          if (base + i < n) out[base + i] = (value_t<OutIt>)run;
          if constexpr (!INCL) run = apply<A, K>(run, x[i]);
        }
      });
    });
  });
}

// -- radix sort ----------------------------------------------------------------
constexpr int RADIX_BITS = 4, RADIX = 1 << RADIX_BITS;

template <class K>
struct radix_traits {
  static_assert(std::is_integral_v<K> || std::is_floating_point_v<K> || is_lowp<K>, "unsupported radix sort key");
  using U = std::conditional_t<sizeof(K) == 1, std::uint8_t,
            std::conditional_t<sizeof(K) == 2, std::uint16_t,
            std::conditional_t<sizeof(K) == 4, std::uint32_t, std::uint64_t>>>;
  static constexpr U HIGH = U(U(1) << (sizeof(K) * 8 - 1));
  /// order-preserving unsigned bit pattern
  static U to_bits(K k) {
    U b = sycl::bit_cast<U>(k);
    if constexpr (std::is_floating_point_v<K> || is_lowp<K>) {
      if (b == HIGH) b = 0;  // -0.0 == +0.0
      return (b & HIGH) ? U(~b) : U(b | HIGH);
    } else if constexpr (std::is_signed_v<K>) {
      return U(b ^ HIGH);
    } else {
      return b;
    }
  }
};

/// Stable rank of each work-item's element among the elements of its
/// work-group that have the same digit (work-items in order), and the
/// per-digit totals of the work-group.  Digit counts are packed four to a
/// 64-bit word (16 bits each; WG <= 65535).
template <class G>
inline unsigned rank_digit(const G &g, int digit, bool valid, unsigned (&totals)[RADIX]) {
  std::uint64_t mine[RADIX / 4];
  unsigned rank = 0;
#pragma unroll
  for (int w = 0; w < RADIX / 4; ++w) {
    const std::uint64_t one = valid && digit / 4 == w ? std::uint64_t(1) << (16 * (digit % 4)) : 0;
    const std::uint64_t ex = sycl::exclusive_scan_over_group(g, one, sycl::plus<std::uint64_t>());
    const std::uint64_t tot = sycl::reduce_over_group(g, one, sycl::plus<std::uint64_t>());
    mine[w] = ex;
#pragma unroll
    for (int f = 0; f < 4; ++f) totals[w * 4 + f] = (unsigned)((tot >> (16 * f)) & 0xffff);
  }
  if (valid) rank = (unsigned)((mine[digit / 4] >> (16 * (digit % 4))) & 0xffff);
  return rank;
}

template <class K, bool DESC>
inline int digit_of(K k, int shift, int width) {
  using U = typename radix_traits<K>::U;
  U u = radix_traits<K>::to_bits(k);
  if constexpr (DESC) u = U(~u);
  return (int)((u >> shift) & U((1u << width) - 1));
}

inline int num_passes(int begin_bit, int end_bit) {
  return end_bit > begin_bit ? (end_bit - begin_bit + RADIX_BITS - 1) / RADIX_BITS : 0;
}

constexpr int SORT_SUBTILES = 16, SORT_TILE = WG * SORT_SUBTILES;

/// Device-wide LSD radix sort, 8-bit digits.  Per pass over tiles of
/// WG * R8_IPT keys: (1) digit histogram of every tile (local atomics),
/// (2) exclusive scan of each digit's tile counts and of the digit totals,
/// (3) stable scatter: keys are ranked round by round (key j*WG + lid in round
/// j) with a warp multi-split: 8 ballots give each key's same-digit peers in
/// its sub-group, a per-round column scan over the sub-groups gives the base,
/// so equal digits keep their input order.
constexpr int R8_BITS = 8, R8 = 1 << R8_BITS, R8_IPT = 16, R8_TILE = WG * R8_IPT, R8_SG = 32, R8_NSG = WG / R8_SG;
static_assert(WG == R8, "the radix sort kernels use one work-item per digit");

inline int num_passes8(int begin_bit, int end_bit) {
  return end_bit > begin_bit ? (end_bit - begin_bit + R8_BITS - 1) / R8_BITS : 0;
}

template <bool DESC, bool PAIRS, class K, class V>
int radix_sort(void *temp, std::size_t &bytes, const K *kin, K *kout, const V *vin, V *vout, long long n,
               int begin_bit, int end_bit, sycl::queue *stream) {
  const long long T = std::max<long long>((n + R8_TILE - 1) / R8_TILE, 1);
  const std::size_t kb = align_up(sizeof(K) * std::max<long long>(n, 1));
  const std::size_t vb = PAIRS ? align_up(sizeof(V) * std::max<long long>(n, 1)) : 0;
  const std::size_t hb = align_up(sizeof(unsigned) * R8 * T);
  const std::size_t db = align_up(sizeof(unsigned) * R8 * 2);
  if (!temp) { bytes = kb + vb + hb + db; return 0; }
  if (bytes < kb + vb + hb + db) return 1;
  if (n <= 0) return 0;
  K *kalt = static_cast<K *>(temp);
  V *valt = PAIRS ? reinterpret_cast<V *>(static_cast<char *>(temp) + kb) : nullptr;
  unsigned *hist = reinterpret_cast<unsigned *>(static_cast<char *>(temp) + kb + vb);
  unsigned *tot = reinterpret_cast<unsigned *>(static_cast<char *>(temp) + kb + vb + hb);
  unsigned *dbase = tot + R8;
  const int P = num_passes8(begin_bit, end_bit);
  return guarded([&] {
    sycl::queue &q = q_of(stream);
    if (P == 0) {
      auto e = q.memcpy(kout, kin, sizeof(K) * n);
      if constexpr (PAIRS) q.submit([&](sycl::handler &h) { h.depends_on(e); h.memcpy(vout, vin, sizeof(V) * n); });
      return;
    }
    for (int p = 0; p < P; ++p) {
      const bool to_out = ((P - 1 - p) % 2) == 0;   // the last pass writes kout
      const K *ks = p == 0 ? kin : (to_out ? kalt : kout);
      K *kd = to_out ? kout : kalt;
      const V *vs = p == 0 ? vin : (to_out ? valt : vout);
      V *vd = to_out ? vout : valt;
      const int shift = begin_bit + p * R8_BITS;
      const int width = std::min(R8_BITS, end_bit - shift);
      // (1) tile histograms, digit-major: hist[d * T + t]
      q.submit([&](sycl::handler &h) {
        sycl::local_accessor<unsigned, 1> cnt(R8, h);
        h.parallel_for(sycl::nd_range<1>(T * WG, WG), [=](sycl::nd_item<1> it) {
          const int lid = (int)it.get_local_id(0);
          cnt[lid] = 0;   // WG == R8
          sycl::group_barrier(it.get_group());
          const long long tb = (long long)it.get_group(0) * R8_TILE;
          for (int j = 0; j < R8_IPT; ++j) {
            const long long e = tb + (long long)j * WG + lid;
            if (e < n) {
              sycl::atomic_ref<unsigned, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                               sycl::access::address_space::local_space>
                  a(cnt[digit_of<K, DESC>(ks[e], shift, width)]);
              a.fetch_add(1u);
            }
          }
          sycl::group_barrier(it.get_group());
          hist[(long long)lid * T + it.get_group(0)] = cnt[lid];
        });
      });
      // (2a) per digit: exclusive scan over the tiles, and the digit total
      q.parallel_for(sycl::nd_range<1>(R8 * WG, WG), [=](sycl::nd_item<1> it) {
        const long long d = it.get_group(0);
        const int lid = (int)it.get_local_id(0);
        unsigned carry = 0;
        for (long long c = 0; c < T; c += WG) {
          const long long i = c + lid;
          const unsigned v = i < T ? hist[d * T + i] : 0u;
          const unsigned ex = sycl::exclusive_scan_over_group(it.get_group(), v, sycl::plus<unsigned>());
          const unsigned s = sycl::reduce_over_group(it.get_group(), v, sycl::plus<unsigned>());
          if (i < T) hist[d * T + i] = carry + ex;
          carry += s;
        }
        if (lid == 0) tot[d] = carry;
      });
      // (2b) exclusive scan of the digit totals
      q.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) {
        const int lid = (int)it.get_local_id(0);
        dbase[lid] = sycl::exclusive_scan_over_group(it.get_group(), tot[lid], sycl::plus<unsigned>());
      });
      // (3) stable scatter
      q.submit([&](sycl::handler &h) {
        sycl::local_accessor<unsigned, 1> base(R8, h);           // global offset of the tile's next key of digit d
        sycl::local_accessor<unsigned, 1> wcnt(R8 * R8_NSG, h);  // [sub-group][digit] counts, then bases
        h.parallel_for(sycl::nd_range<1>(T * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(R8_SG)]] {
          const int lid = (int)it.get_local_id(0);
          const sycl::sub_group sg = it.get_sub_group();
          const int w = (int)sg.get_group_linear_id(), lane = (int)sg.get_local_linear_id();
          const long long t = it.get_group(0), tb = t * R8_TILE;
          base[lid] = dbase[lid] + hist[(long long)lid * T + t];
          const std::uint32_t lt_mask = (lane == 0) ? 0u : (0xffffffffu >> (32 - lane));
          for (int j = 0; j < R8_IPT; ++j) {
            for (int x = 0; x < R8_NSG; ++x) wcnt[x * R8 + lid] = 0;
            sycl::group_barrier(it.get_group());
            const long long e = tb + (long long)j * WG + lid;
            const bool valid = e < n;
            K k{};
            int d = 0;
            if (valid) { k = ks[e]; d = digit_of<K, DESC>(k, shift, width); }
            std::uint32_t peers;
            sycl::ext::oneapi::group_ballot(sg, valid).extract_bits(peers);
            for (int b = 0; b < R8_BITS; ++b) {
              const bool bit = (d >> b) & 1;
              std::uint32_t m;
              sycl::ext::oneapi::group_ballot(sg, valid && bit).extract_bits(m);
              peers &= bit ? m : ~m;
            }
            const unsigned lrank = (unsigned)sycl::popcount(peers & lt_mask);
            if (valid && lrank == 0) wcnt[w * R8 + d] = (unsigned)sycl::popcount(peers);
            sycl::group_barrier(it.get_group());
            {   // column scan for digit lid over the sub-groups
              unsigned run = base[lid];
              for (int x = 0; x < R8_NSG; ++x) {
                const unsigned c = wcnt[x * R8 + lid];
                wcnt[x * R8 + lid] = run;
                run += c;
              }
              base[lid] = run;
            }
            sycl::group_barrier(it.get_group());
            if (valid) {
              const unsigned dst = wcnt[w * R8 + d] + lrank;
              kd[dst] = k;
              if constexpr (PAIRS) vd[dst] = vs[e];
            }
            sycl::group_barrier(it.get_group());   // wcnt is cleared next round
          }
        });
      });
    }
  });
}

/// Segmented LSD radix sort: one work-group per segment, passes inside the group.
template <bool DESC, bool PAIRS, class K, class V, class BeginIt, class EndIt>
int segmented_sort(void *temp, std::size_t &bytes, const K *kin, K *kout, const V *vin, V *vout, long long n,
                   long long nseg, BeginIt begins, EndIt ends, int begin_bit, int end_bit, sycl::queue *stream) {
  const std::size_t kb = align_up(sizeof(K) * std::max<long long>(n, 1));
  const std::size_t vb = PAIRS ? align_up(sizeof(V) * std::max<long long>(n, 1)) : 0;
  if (!temp) { bytes = kb + vb; return 0; }
  if (bytes < kb + vb) return 1;
  if (n <= 0 || nseg <= 0) return 0;
  K *kalt = static_cast<K *>(temp);
  V *valt = PAIRS ? reinterpret_cast<V *>(static_cast<char *>(temp) + kb) : nullptr;
  const int P = num_passes(begin_bit, end_bit);
  return guarded([&] {
    cu2sycl::stream(stream).submit([&](sycl::handler &h) {
      sycl::local_accessor<unsigned, 1> cnt(RADIX, h);
      h.parallel_for(sycl::nd_range<1>(nseg * WG, WG), [=](sycl::nd_item<1> it) {
        const auto g = it.get_group();
        const int lid = (int)it.get_local_id(0);
        const long long sb = (long long)begins[it.get_group(0)], se = (long long)ends[it.get_group(0)];
        if (se <= sb) return;  // uniform per work-group
        if (P == 0) {
          for (long long e = sb + lid; e < se; e += WG) {
            kout[e] = kin[e];
            if constexpr (PAIRS) vout[e] = vin[e];
          }
          return;
        }
        for (int p = 0; p < P; ++p) {
          const bool to_out = ((P - 1 - p) % 2) == 0;
          const K *ks = p == 0 ? kin : (to_out ? kalt : kout);
          K *kd = to_out ? kout : kalt;
          const V *vs = p == 0 ? vin : (to_out ? valt : vout);
          V *vd = to_out ? vout : valt;
          const int shift = begin_bit + p * RADIX_BITS;
          const int width = sycl::min(RADIX_BITS, end_bit - shift);
          if (lid < RADIX) cnt[lid] = 0;
          sycl::group_barrier(g);
          for (long long e = sb + lid; e < se; e += WG) {
            sycl::atomic_ref<unsigned, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                             sycl::access::address_space::local_space>
                a(cnt[digit_of<K, DESC>(ks[e], shift, width)]);
            a.fetch_add(1u);
          }
          sycl::group_barrier(g);
          unsigned basev[RADIX];
          unsigned acc = 0;
          for (int d = 0; d < RADIX; ++d) { basev[d] = acc; acc += cnt[d]; }
          for (long long c = sb; c < se; c += WG) {
            const long long e = c + lid;
            const bool valid = e < se;
            K k{};
            int d = 0;
            if (valid) { k = ks[e]; d = digit_of<K, DESC>(k, shift, width); }
            unsigned totals[RADIX];
            const unsigned r = rank_digit(g, d, valid, totals);
            if (valid) {
              const long long dst = sb + basev[d] + r;
              kd[dst] = k;
              if constexpr (PAIRS) vd[dst] = vs[e];
            }
            for (int x = 0; x < RADIX; ++x) basev[x] += totals[x];
          }
          sycl::group_barrier(g);  // this pass's writes are the next pass's reads
        }
      });
    });
  });
}

/// Stable stream compaction (DeviceSelect): the generic multi-work-group
/// compaction of cu2sycl/algo.hpp (scan of the keep flags, then a scatter).
template <class InIt, class Keep, class OutIt, class NumSelT>
int select(void *temp, std::size_t &bytes, InIt in, Keep keep, OutIt out, NumSelT *num_selected, long long n,
           sycl::queue *stream) {
  if (!temp) { bytes = 1; return 0; }
  return guarded([&] {
    sycl::queue &q = q_of(stream);
    const long long c = cu2sycl::algo::compact_n(
        q, n, [=](long long i) mutable { return (bool)keep(i); }, [=](long long i, long long k) { OutIt o = out; o[k] = in[i]; });
    const NumSelT cv = (NumSelT)c;
    q.memcpy(num_selected, &cv, sizeof(NumSelT)).wait();
  });
}

}  // namespace detail

/// DeviceSelect::Flagged / If (stable, like CUB).  Unique and the partition
/// variants are not provided.
struct DeviceSelect {
  template <class InIt, class FlagIt, class OutIt, class NumSelIt, class NumItemsT>
  static int Flagged(void *t, std::size_t &b, InIt d_in, FlagIt d_flags, OutIt d_out, NumSelIt d_num_selected,
                     NumItemsT num_items, sycl::queue *stream = nullptr) {
    return detail::select(t, b, d_in, [=](long long e) { return (bool)d_flags[e]; }, d_out, &d_num_selected[0],
                          (long long)num_items, stream);
  }
  template <class InIt, class OutIt, class NumSelIt, class NumItemsT, class Op>
  static int If(void *t, std::size_t &b, InIt d_in, OutIt d_out, NumSelIt d_num_selected, NumItemsT num_items,
                Op op, sycl::queue *stream = nullptr) {
    return detail::select(t, b, d_in, [=](long long e) { return (bool)op(d_in[e]); }, d_out, &d_num_selected[0],
                          (long long)num_items, stream);
  }
};

struct DeviceReduce {
  template <class InIt, class OutIt, class NumItemsT>
  static int Sum(void *d_temp_storage, std::size_t &temp_storage_bytes, InIt d_in, OutIt d_out, NumItemsT num_items,
                 sycl::queue *stream = nullptr) {
    return detail::reduce<detail::op_kind::sum>(d_temp_storage, temp_storage_bytes, d_in, d_out, (long long)num_items,
                                                0, false, stream);
  }
  template <class InIt, class OutIt, class NumItemsT>
  static int Max(void *d_temp_storage, std::size_t &temp_storage_bytes, InIt d_in, OutIt d_out, NumItemsT num_items,
                 sycl::queue *stream = nullptr) {
    return detail::reduce<detail::op_kind::max>(d_temp_storage, temp_storage_bytes, d_in, d_out, (long long)num_items,
                                                0, false, stream);
  }
  template <class InIt, class OutIt, class NumItemsT>
  static int Min(void *d_temp_storage, std::size_t &temp_storage_bytes, InIt d_in, OutIt d_out, NumItemsT num_items,
                 sycl::queue *stream = nullptr) {
    return detail::reduce<detail::op_kind::min>(d_temp_storage, temp_storage_bytes, d_in, d_out, (long long)num_items,
                                                0, false, stream);
  }
  template <class InIt, class OutIt, class NumItemsT, class Op, class T>
  static int Reduce(void *d_temp_storage, std::size_t &temp_storage_bytes, InIt d_in, OutIt d_out,
                    NumItemsT num_items, Op op, T init, sycl::queue *stream = nullptr) {
    constexpr auto K = detail::kind_of_t<Op, detail::value_t<InIt>>();
    if constexpr (K == detail::op_kind::other) {
      // any associative operator: the generic left-to-right reduction
      if (!d_temp_storage) { temp_storage_bytes = 1; return 0; }
      return detail::guarded([&] {
        sycl::queue &q = detail::q_of(stream);
        const T r = cu2sycl::algo::reduce_n<T>(q, (long long)num_items, [=](long long i) { return d_in[i]; }, init, op);
        q.single_task([=]() { OutIt o = d_out; o[0] = r; }).wait();
      });
    } else {
      return detail::reduce<K>(d_temp_storage, temp_storage_bytes, d_in, d_out, (long long)num_items, init, true,
                               stream);
    }
  }
};

// DeviceSegmentedReduce: one work-group per segment [begin[s], end[s]),
// out[s] = init op (elements of the segment); an empty segment gives init
struct DeviceSegmentedReduce {
  template <class InIt, class OutIt, class NumSegT, class BeginIt, class EndIt, class Op, class T>
  static int Reduce(void *d_temp_storage, std::size_t &temp_storage_bytes, InIt d_in, OutIt d_out,
                    NumSegT num_segments, BeginIt d_begin, EndIt d_end, Op op, T init, sycl::queue *stream = nullptr) {
    if (!d_temp_storage) { temp_storage_bytes = 1; return 0; }
    const long long ns = (long long)num_segments;
    if (ns <= 0) return 0;
    using A = T;
    namespace al = cu2sycl::algo;
    using blk = typename al::slots<A>::blk;
    constexpr std::size_t W = al::slots<A>::words;
    constexpr int WGS = al::WG;
    return detail::guarded([&] {
      detail::q_of(stream).submit([&](sycl::handler &h) {
        sycl::local_accessor<blk, 1> lv(sycl::range<1>(WGS * W), h);
        sycl::local_accessor<int, 1> lh(sycl::range<1>(WGS), h);
        h.parallel_for(sycl::nd_range<1>(ns * WGS, WGS), [=](sycl::nd_item<1> it) {
          Op o_ = op;
          const int l = static_cast<int>(it.get_local_id(0));
          const long long s = it.get_group(0);
          const long long b = (long long)d_begin[s], e = (long long)d_end[s];
          A *sv = reinterpret_cast<A *>(&lv[0]);
          int *hv = &lh[0];
          int has = 0;
          if (b + l < e) {
            A v = static_cast<A>(d_in[b + l]);
            for (long long i = b + l + WGS; i < e; i += WGS) v = o_(v, d_in[i]);
            new (&sv[l]) A(v);
            has = 1;
          }
          hv[l] = has;
          al::wg_reduce<A>(it, sv, hv, o_);
          if (l == 0) {
            OutIt out = d_out;
            out[s] = hv[0] ? static_cast<A>(o_(init, sv[0])) : init;
          }
        });
      }).wait();
    });
  }
  template <class InIt, class OutIt, class NumSegT, class BeginIt, class EndIt>
  static int Sum(void *t, std::size_t &b, InIt in, OutIt out, NumSegT ns, BeginIt begin, EndIt end,
                 sycl::queue *stream = nullptr) {
    using V = detail::value_t<InIt>;
    return Reduce(t, b, in, out, ns, begin, end, cub::Sum(), V(0), stream);
  }
  template <class InIt, class OutIt, class NumSegT, class BeginIt, class EndIt>
  static int Min(void *t, std::size_t &b, InIt in, OutIt out, NumSegT ns, BeginIt begin, EndIt end,
                 sycl::queue *stream = nullptr) {
    using V = detail::value_t<InIt>;
    return Reduce(t, b, in, out, ns, begin, end, cub::Min(), std::numeric_limits<V>::max(), stream);
  }
  template <class InIt, class OutIt, class NumSegT, class BeginIt, class EndIt>
  static int Max(void *t, std::size_t &b, InIt in, OutIt out, NumSegT ns, BeginIt begin, EndIt end,
                 sycl::queue *stream = nullptr) {
    using V = detail::value_t<InIt>;
    return Reduce(t, b, in, out, ns, begin, end, cub::Max(), std::numeric_limits<V>::lowest(), stream);
  }
};

// DeviceRunLengthEncode: Encode (one entry per run of equal items: the item and
// the run length) and NonTrivialRuns (offset and length of each run longer
// than one), through the compaction of the run heads.
struct DeviceRunLengthEncode {
  template <class InIt, class UniqueOutIt, class LengthsOutIt, class NumRunsOutIt, class NumItemsT>
  static int Encode(void *t, std::size_t &b, InIt in, UniqueOutIt unique_out, LengthsOutIt lengths_out,
                    NumRunsOutIt num_runs_out, NumItemsT num_items, sycl::queue *stream = nullptr) {
    if (!t) { b = 1; return 0; }
    const long long n = (long long)num_items;
    return detail::guarded([&] {
      sycl::queue &q = detail::q_of(stream);
      using L = detail::value_t<LengthsOutIt>;
      if (n <= 0) {
        q.single_task([=]() { NumRunsOutIt r = num_runs_out; r[0] = 0; }).wait();
        return;
      }
      long long *heads = cu2sycl::algo::tmp<long long>(q, n);
      const long long c = cu2sycl::algo::compact_n(
          q, n, [=](long long i) mutable { return i == 0 || !(in[i] == in[i - 1]); },
          [=](long long i, long long k) { heads[k] = i; });
      cu2sycl::algo::for_n(q, c, [=](long long k) {
        UniqueOutIt u = unique_out;
        LengthsOutIt l = lengths_out;
        u[k] = in[heads[k]];
        l[k] = (L)((k + 1 < c ? heads[k + 1] : n) - heads[k]);
      });
      q.single_task([=]() { NumRunsOutIt r = num_runs_out; r[0] = c; }).wait();
      cu2sycl::algo::tmp_free(q, heads);
    });
  }
  template <class InIt, class OffsetsOutIt, class LengthsOutIt, class NumRunsOutIt, class NumItemsT>
  static int NonTrivialRuns(void *t, std::size_t &b, InIt in, OffsetsOutIt offsets_out, LengthsOutIt lengths_out,
                            NumRunsOutIt num_runs_out, NumItemsT num_items, sycl::queue *stream = nullptr) {
    if (!t) { b = 1; return 0; }
    const long long n = (long long)num_items;
    return detail::guarded([&] {
      sycl::queue &q = detail::q_of(stream);
      using O = detail::value_t<OffsetsOutIt>;
      using L = detail::value_t<LengthsOutIt>;
      if (n <= 0) {
        q.single_task([=]() { NumRunsOutIt r = num_runs_out; r[0] = 0; }).wait();
        return;
      }
      long long *heads = cu2sycl::algo::tmp<long long>(q, n);
      const long long c = cu2sycl::algo::compact_n(
          q, n, [=](long long i) mutable { return i == 0 || !(in[i] == in[i - 1]); },
          [=](long long i, long long k) { heads[k] = i; });
      // runs longer than one, in order
      const long long m = cu2sycl::algo::compact_n(
          q, c, [=](long long k) mutable { return (k + 1 < c ? heads[k + 1] : n) - heads[k] > 1; },
          [=](long long k, long long j) {
            OffsetsOutIt o = offsets_out;
            LengthsOutIt l = lengths_out;
            o[j] = (O)heads[k];
            l[j] = (L)((k + 1 < c ? heads[k + 1] : n) - heads[k]);
          });
      q.single_task([=]() { NumRunsOutIt r = num_runs_out; r[0] = m; }).wait();
      cu2sycl::algo::tmp_free(q, heads);
    });
  }
};

// CachingDeviceAllocator: device allocations on the default queue (the CUB
// allocator's caching is an optimization; blocks are freed directly)
struct CachingDeviceAllocator {
  explicit CachingDeviceAllocator(bool = false) {}
  CachingDeviceAllocator(unsigned, unsigned = 1, unsigned = 0, std::size_t = 0, bool = false, bool = false) {}
  int DeviceAllocate(void **p, std::size_t bytes, sycl::queue *stream = nullptr) {
    *p = sycl::malloc_device(bytes ? bytes : 1, detail::q_of(stream));
    return *p ? 0 : 2;
  }
  int DeviceAllocate(int /*device*/, void **p, std::size_t bytes, sycl::queue *stream = nullptr) {
    return DeviceAllocate(p, bytes, stream);
  }
  int DeviceFree(void *p) {
    if (p) { cu2sycl::default_queue().wait(); sycl::free(p, cu2sycl::default_queue()); }
    return 0;
  }
  int DeviceFree(int /*device*/, void *p) { return DeviceFree(p); }
  int FreeAllCached() { return 0; }
  int SetMaxCachedBytes(std::size_t) { return 0; }
};

struct DeviceScan {
  template <class InIt, class OutIt, class NumItemsT>
  static int InclusiveSum(void *d_temp_storage, std::size_t &temp_storage_bytes, InIt d_in, OutIt d_out,
                          NumItemsT num_items, sycl::queue *stream = nullptr) {
    return detail::scan<detail::op_kind::sum, true>(d_temp_storage, temp_storage_bytes, d_in, d_out,
                                                    (long long)num_items, 0, false, stream);
  }
  template <class InIt, class OutIt, class NumItemsT>
  static int ExclusiveSum(void *d_temp_storage, std::size_t &temp_storage_bytes, InIt d_in, OutIt d_out,
                          NumItemsT num_items, sycl::queue *stream = nullptr) {
    return detail::scan<detail::op_kind::sum, false>(d_temp_storage, temp_storage_bytes, d_in, d_out,
                                                     (long long)num_items, 0, false, stream);
  }
  template <class InIt, class OutIt, class Op, class NumItemsT>
  static int InclusiveScan(void *d_temp_storage, std::size_t &temp_storage_bytes, InIt d_in, OutIt d_out, Op op,
                           NumItemsT num_items, sycl::queue *stream = nullptr) {
    constexpr auto K = detail::kind_of_t<Op, detail::value_t<InIt>>();
    if constexpr (K == detail::op_kind::other) {
      using A = detail::value_t<InIt>;
      if (!d_temp_storage) { temp_storage_bytes = 1; return 0; }
      return detail::guarded([&] {
        cu2sycl::algo::scan_n<A>(detail::q_of(stream), (long long)num_items, [=](long long i) { return d_in[i]; },
                                 [=](long long i, const A &v) { OutIt o = d_out; o[i] = v; }, op, true, false, A());
      });
    } else {
      return detail::scan<K, true>(d_temp_storage, temp_storage_bytes, d_in, d_out, (long long)num_items, 0, false,
                                   stream);
    }
  }
  template <class InIt, class OutIt, class Op, class Init, class NumItemsT>
  static int ExclusiveScan(void *d_temp_storage, std::size_t &temp_storage_bytes, InIt d_in, OutIt d_out, Op op,
                           Init init, NumItemsT num_items, sycl::queue *stream = nullptr) {
    constexpr auto K = detail::kind_of_t<Op, detail::value_t<InIt>>();
    if constexpr (K == detail::op_kind::other) {
      using A = Init;
      if (!d_temp_storage) { temp_storage_bytes = 1; return 0; }
      return detail::guarded([&] {
        cu2sycl::algo::scan_n<A>(detail::q_of(stream), (long long)num_items, [=](long long i) { return d_in[i]; },
                                 [=](long long i, const A &v) { OutIt o = d_out; o[i] = v; }, op, false, true, init);
      });
    } else {
      return detail::scan<K, false>(d_temp_storage, temp_storage_bytes, d_in, d_out, (long long)num_items, init, true,
                                    stream);
    }
  }
};

struct DeviceRadixSort {
  template <class K, class V, class NumItemsT>
  static int SortPairs(void *t, std::size_t &b, const K *kin, K *kout, const V *vin, V *vout, NumItemsT n,
                       int begin_bit = 0, int end_bit = sizeof(K) * 8, sycl::queue *stream = nullptr) {
    return detail::radix_sort<false, true>(t, b, kin, kout, vin, vout, (long long)n, begin_bit, end_bit, stream);
  }
  template <class K, class V, class NumItemsT>
  static int SortPairsDescending(void *t, std::size_t &b, const K *kin, K *kout, const V *vin, V *vout, NumItemsT n,
                                 int begin_bit = 0, int end_bit = sizeof(K) * 8, sycl::queue *stream = nullptr) {
    return detail::radix_sort<true, true>(t, b, kin, kout, vin, vout, (long long)n, begin_bit, end_bit, stream);
  }
  template <class K, class NumItemsT>
  static int SortKeys(void *t, std::size_t &b, const K *kin, K *kout, NumItemsT n, int begin_bit = 0,
                      int end_bit = sizeof(K) * 8, sycl::queue *stream = nullptr) {
    return detail::radix_sort<false, false, K, NullType>(t, b, kin, kout, nullptr, nullptr, (long long)n, begin_bit,
                                                         end_bit, stream);
  }
  template <class K, class NumItemsT>
  static int SortKeysDescending(void *t, std::size_t &b, const K *kin, K *kout, NumItemsT n, int begin_bit = 0,
                                int end_bit = sizeof(K) * 8, sycl::queue *stream = nullptr) {
    return detail::radix_sort<true, false, K, NullType>(t, b, kin, kout, nullptr, nullptr, (long long)n, begin_bit,
                                                        end_bit, stream);
  }
  // DoubleBuffer forms: sort Current() into Alternate() and flip the selectors
  template <class K, class V, class NumItemsT>
  static int SortPairs(void *t, std::size_t &b, DoubleBuffer<K> &keys, DoubleBuffer<V> &vals, NumItemsT n,
                       int begin_bit = 0, int end_bit = sizeof(K) * 8, sycl::queue *stream = nullptr) {
    int r = SortPairs(t, b, keys.Current(), keys.Alternate(), vals.Current(), vals.Alternate(), n, begin_bit,
                      end_bit, stream);
    if (t && r == 0) { keys.selector ^= 1; vals.selector ^= 1; }
    return r;
  }
  template <class K, class V, class NumItemsT>
  static int SortPairsDescending(void *t, std::size_t &b, DoubleBuffer<K> &keys, DoubleBuffer<V> &vals, NumItemsT n,
                                 int begin_bit = 0, int end_bit = sizeof(K) * 8, sycl::queue *stream = nullptr) {
    int r = SortPairsDescending(t, b, keys.Current(), keys.Alternate(), vals.Current(), vals.Alternate(), n,
                                begin_bit, end_bit, stream);
    if (t && r == 0) { keys.selector ^= 1; vals.selector ^= 1; }
    return r;
  }
  template <class K, class NumItemsT>
  static int SortKeys(void *t, std::size_t &b, DoubleBuffer<K> &keys, NumItemsT n, int begin_bit = 0,
                      int end_bit = sizeof(K) * 8, sycl::queue *stream = nullptr) {
    int r = SortKeys(t, b, keys.Current(), keys.Alternate(), n, begin_bit, end_bit, stream);
    if (t && r == 0) keys.selector ^= 1;
    return r;
  }
};

struct DeviceSegmentedRadixSort {
  template <class K, class V, class NumItemsT, class NumSegT, class BeginIt, class EndIt>
  static int SortPairs(void *t, std::size_t &b, const K *kin, K *kout, const V *vin, V *vout, NumItemsT n,
                       NumSegT nseg, BeginIt begins, EndIt ends, int begin_bit = 0, int end_bit = sizeof(K) * 8,
                       sycl::queue *stream = nullptr) {
    return detail::segmented_sort<false, true>(t, b, kin, kout, vin, vout, (long long)n, (long long)nseg, begins,
                                               ends, begin_bit, end_bit, stream);
  }
  template <class K, class V, class NumItemsT, class NumSegT, class BeginIt, class EndIt>
  static int SortPairsDescending(void *t, std::size_t &b, const K *kin, K *kout, const V *vin, V *vout, NumItemsT n,
                                 NumSegT nseg, BeginIt begins, EndIt ends, int begin_bit = 0,
                                 int end_bit = sizeof(K) * 8, sycl::queue *stream = nullptr) {
    return detail::segmented_sort<true, true>(t, b, kin, kout, vin, vout, (long long)n, (long long)nseg, begins,
                                              ends, begin_bit, end_bit, stream);
  }
  template <class K, class NumItemsT, class NumSegT, class BeginIt, class EndIt>
  static int SortKeys(void *t, std::size_t &b, const K *kin, K *kout, NumItemsT n, NumSegT nseg, BeginIt begins,
                      EndIt ends, int begin_bit = 0, int end_bit = sizeof(K) * 8, sycl::queue *stream = nullptr) {
    return detail::segmented_sort<false, false, K, NullType>(t, b, kin, kout, nullptr, nullptr, (long long)n,
                                                             (long long)nseg, begins, ends, begin_bit, end_bit,
                                                             stream);
  }
  template <class K, class NumItemsT, class NumSegT, class BeginIt, class EndIt>
  static int SortKeysDescending(void *t, std::size_t &b, const K *kin, K *kout, NumItemsT n, NumSegT nseg,
                                BeginIt begins, EndIt ends, int begin_bit = 0, int end_bit = sizeof(K) * 8,
                                sycl::queue *stream = nullptr) {
    return detail::segmented_sort<true, false, K, NullType>(t, b, kin, kout, nullptr, nullptr, (long long)n,
                                                            (long long)nseg, begins, ends, begin_bit, end_bit,
                                                            stream);
  }
};

/// Comparison-sort API; implemented with the (stable) segmented radix sort.
struct DeviceSegmentedSort {
  template <class K, class V, class NumItemsT, class NumSegT, class BeginIt, class EndIt>
  static int SortPairs(void *t, std::size_t &b, const K *kin, K *kout, const V *vin, V *vout, NumItemsT n,
                       NumSegT nseg, BeginIt begins, EndIt ends, sycl::queue *stream = nullptr) {
    return detail::segmented_sort<false, true>(t, b, kin, kout, vin, vout, (long long)n, (long long)nseg, begins,
                                               ends, 0, (int)sizeof(K) * 8, stream);
  }
  template <class K, class V, class NumItemsT, class NumSegT, class BeginIt, class EndIt>
  static int SortPairsDescending(void *t, std::size_t &b, const K *kin, K *kout, const V *vin, V *vout, NumItemsT n,
                                 NumSegT nseg, BeginIt begins, EndIt ends, sycl::queue *stream = nullptr) {
    return detail::segmented_sort<true, true>(t, b, kin, kout, vin, vout, (long long)n, (long long)nseg, begins,
                                              ends, 0, (int)sizeof(K) * 8, stream);
  }
  template <class K, class NumItemsT, class NumSegT, class BeginIt, class EndIt>
  static int SortKeys(void *t, std::size_t &b, const K *kin, K *kout, NumItemsT n, NumSegT nseg, BeginIt begins,
                      EndIt ends, sycl::queue *stream = nullptr) {
    return detail::segmented_sort<false, false, K, NullType>(t, b, kin, kout, nullptr, nullptr, (long long)n,
                                                             (long long)nseg, begins, ends, 0, (int)sizeof(K) * 8,
                                                             stream);
  }
  template <class K, class NumItemsT, class NumSegT, class BeginIt, class EndIt>
  static int SortKeysDescending(void *t, std::size_t &b, const K *kin, K *kout, NumItemsT n, NumSegT nseg,
                                BeginIt begins, EndIt ends, sycl::queue *stream = nullptr) {
    return detail::segmented_sort<true, false, K, NullType>(t, b, kin, kout, nullptr, nullptr, (long long)n,
                                                            (long long)nseg, begins, ends, 0, (int)sizeof(K) * 8,
                                                            stream);
  }
  template <class... A> static int StableSortPairs(A &&...a) { return SortPairs(std::forward<A>(a)...); }
  template <class... A> static int StableSortPairsDescending(A &&...a) { return SortPairsDescending(std::forward<A>(a)...); }
  template <class... A> static int StableSortKeys(A &&...a) { return SortKeys(std::forward<A>(a)...); }
  template <class... A> static int StableSortKeysDescending(A &&...a) { return SortKeysDescending(std::forward<A>(a)...); }
};

}  // namespace cub

// <cuda/iterator> (CCCL 3.x): counting and strided iterators
namespace cuda {
template <class T>
struct counting_iterator {
  using value_type = T;
  using difference_type = std::ptrdiff_t;
  using reference = T;
  using pointer = void;
  using iterator_category = std::random_access_iterator_tag;
  T v;
  T operator*() const { return v; }
  T operator[](difference_type i) const { return v + (T)i; }
  counting_iterator operator+(difference_type i) const { return {T(v + (T)i)}; }
  counting_iterator &operator++() { ++v; return *this; }
};
template <class T>
counting_iterator<T> make_counting_iterator(T v) { return {v}; }

template <class It, class S>
struct strided_iterator {
  using value_type = typename std::iterator_traits<It>::value_type;
  using difference_type = std::ptrdiff_t;
  using reference = value_type;
  using pointer = void;
  using iterator_category = std::random_access_iterator_tag;
  It it;
  S stride;
  value_type operator*() const { return it[0]; }
  value_type operator[](difference_type i) const { return it[i * (difference_type)stride]; }
  strided_iterator operator+(difference_type i) const { return {it + i * (difference_type)stride, stride}; }
};
template <class It, class S>
strided_iterator<It, S> make_strided_iterator(It it, S stride) { return {it, stride}; }
}  // namespace cuda
