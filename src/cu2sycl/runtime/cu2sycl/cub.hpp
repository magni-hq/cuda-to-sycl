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
//   cub::BlockLoad<T, BLOCK_DIM_X, ITEMS, ALG> / cub::BlockStore<...>
//       all algorithms; *_TRANSPOSE variants stage through TempStorage so the
//       global accesses stay coalesced, the others access memory directly.
//   CUB's collectives need the work-group: the cu2sycl translator passes the
//   kernel's item as an extra trailing constructor argument
//   (`BlockScanT(temp_storage)` -> `BlockScanT(temp_storage, item)`).
//   Arithmetic types with sum/max/min use SYCL group algorithms; other types
//   (sycl::half, bfloat16, user structs) or other operators use TempStorage.
//   As in CUB, a __syncthreads() is needed before TempStorage is reused.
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
// Not provided: DeviceTopK / DeviceSelect::Unique / DevicePartition / DeviceHistogram, Warp*, BlockRadixSort,
// BlockExchange, cuda::execution environments.  The CCCL version macros below
// report CCCL 2.8, so ggml takes its pointer-offset path (no strided_iterator)
// and does not use DeviceTopK.
#pragma once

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

// ---------------------------------------------------------------------------
// operators
// ---------------------------------------------------------------------------
struct Sum { template <class T> T operator()(const T &a, const T &b) const { return a + b; } };
struct Max { template <class T> T operator()(const T &a, const T &b) const { return a < b ? b : a; } };
struct Min { template <class T> T operator()(const T &a, const T &b) const { return b < a ? b : a; } };
struct NullType {};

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
struct group_ref {
  const void *it = nullptr;
  int kind = 0;  // 1..3: sycl::nd_item<D>; 4..6: cu2sycl::warp_item<D - 3>
  group_ref() = default;
  template <int D>
  group_ref(const sycl::nd_item<D> &i) : it(&i), kind(D) {}
  template <int D>
  group_ref(const cu2sycl::warp_item<D> &i) : it(&i), kind(3 + D) {}

  template <class F>
  auto with_group(F &&f) const {
    switch (kind) {
      case 2: return f(static_cast<const sycl::nd_item<2> *>(it)->get_group());
      case 3: return f(static_cast<const sycl::nd_item<3> *>(it)->get_group());
      case 4: return f(static_cast<const cu2sycl::warp_item<1> *>(it)->get_group());
      case 5: return f(static_cast<const cu2sycl::warp_item<2> *>(it)->get_group());
      case 6: return f(static_cast<const cu2sycl::warp_item<3> *>(it)->get_group());
      default: return f(static_cast<const sycl::nd_item<1> *>(it)->get_group());
    }
  }
  void barrier() const {
    with_group([](const auto &g) { sycl::group_barrier(g); return 0; });
  }
  unsigned tid() const {
    return with_group([](const auto &g) { return (unsigned)g.get_local_linear_id(); });
  }
};

}  // namespace detail

// ---------------------------------------------------------------------------
// BlockScan
// ---------------------------------------------------------------------------
enum BlockScanAlgorithm { BLOCK_SCAN_RAKING, BLOCK_SCAN_RAKING_MEMOIZE, BLOCK_SCAN_WARP_SCANS };

template <class T, int BLOCK_DIM_X, BlockScanAlgorithm ALGORITHM = BLOCK_SCAN_RAKING, int BLOCK_DIM_Y = 1,
          int BLOCK_DIM_Z = 1, int LEGACY_PTX_ARCH = 0>
class BlockScan {
 public:
  static constexpr int BLOCK_THREADS = BLOCK_DIM_X * BLOCK_DIM_Y * BLOCK_DIM_Z;
  struct TempStorage { T buf[2][BLOCK_THREADS]; };

  template <class Item>
  BlockScan(TempStorage &ts, const Item &it) : ts_(&ts), g_(it) {}
  template <class Item>
  // no TempStorage ('BlockScan<..>().X(..)'): work-group memory of its own
  explicit BlockScan(const Item &it)
      : ts_((TempStorage *)sycl::ext::oneapi::group_local_memory_for_overwrite<TempStorage>(it.get_group()).get()), g_(it) {}

  // -- scalar forms --------------------------------------------------------
  void InclusiveSum(T in, T &out) { T agg; scan<true>(in, out, Sum(), nullptr, agg); }
  void InclusiveSum(T in, T &out, T &aggregate) { scan<true>(in, out, Sum(), nullptr, aggregate); }
  void ExclusiveSum(T in, T &out) { T z(0), agg; scan<false>(in, out, Sum(), &z, agg); }
  void ExclusiveSum(T in, T &out, T &aggregate) { T z(0); scan<false>(in, out, Sum(), &z, aggregate); }
  template <class Op> void InclusiveScan(T in, T &out, Op op) { T agg; scan<true>(in, out, op, nullptr, agg); }
  template <class Op> void InclusiveScan(T in, T &out, Op op, T &aggregate) { scan<true>(in, out, op, nullptr, aggregate); }
  template <class Op> void ExclusiveScan(T in, T &out, T init, Op op) { T agg; scan<false>(in, out, op, &init, agg); }
  template <class Op> void ExclusiveScan(T in, T &out, T init, Op op, T &aggregate) { scan<false>(in, out, op, &init, aggregate); }
  /// without an initial value thread 0's output is undefined (left unchanged here)
  template <class Op> void ExclusiveScan(T in, T &out, Op op) { T agg; scan<false>(in, out, op, nullptr, agg); }

  // -- per-thread arrays (blocked arrangement) -------------------------------
  template <int N> void InclusiveSum(const T (&in)[N], T (&out)[N]) { T agg; arr<true>(in, out, Sum(), nullptr, agg); }
  template <int N> void InclusiveSum(const T (&in)[N], T (&out)[N], T &aggregate) { arr<true>(in, out, Sum(), nullptr, aggregate); }
  template <int N> void ExclusiveSum(const T (&in)[N], T (&out)[N]) { T z(0), agg; arr<false>(in, out, Sum(), &z, agg); }
  template <int N> void ExclusiveSum(const T (&in)[N], T (&out)[N], T &aggregate) { T z(0); arr<false>(in, out, Sum(), &z, aggregate); }
  template <int N, class Op> void InclusiveScan(const T (&in)[N], T (&out)[N], Op op) { T agg; arr<true>(in, out, op, nullptr, agg); }
  template <int N, class Op> void ExclusiveScan(const T (&in)[N], T (&out)[N], T init, Op op) { T agg; arr<false>(in, out, op, &init, agg); }

 private:
  TempStorage *ts_;
  detail::group_ref g_;

  /// Block-wide scan of one value per thread.  `init` (exclusive only) is
  /// combined in front of every prefix; aggregate excludes it.
  template <bool INCL, class Op>
  void scan(T in, T &out, Op op, const T *init, T &aggregate) {
    constexpr detail::op_kind K = detail::kind_of_t<Op, T>();
    if constexpr (detail::group_native<Op, T>) {
      auto sop = detail::sycl_op<T, K>();
      g_.with_group([&](const auto &g) {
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
    } else {
      // Hillis-Steele in TempStorage (double-buffered); works for any
      // associative op and any copyable T
      const unsigned tid = g_.tid();
      T(*buf)[BLOCK_THREADS] = ts_->buf;
      buf[0][tid] = in;
      g_.barrier();
      int pin = 0;
      for (int off = 1; off < BLOCK_THREADS; off *= 2) {
        T v = buf[pin][tid];
        if ((int)tid >= off) v = op(buf[pin][tid - off], v);
        buf[1 - pin][tid] = v;
        g_.barrier();
        pin = 1 - pin;
      }
      const T incl = buf[pin][tid];
      aggregate = buf[pin][BLOCK_THREADS - 1];
      if constexpr (INCL) {
        out = incl;
      } else {
        if (tid == 0) {
          if (init) out = *init;
        } else {
          const T prev = buf[pin][tid - 1];
          out = init ? op(*init, prev) : prev;
        }
      }
      g_.barrier();  // TempStorage may be reused after return
    }
  }

  template <bool INCL, int N, class Op>
  void arr(const T (&in)[N], T (&out)[N], Op op, const T *init, T &aggregate) {
    // thread-local reduction, block exclusive scan of thread totals, local rescan
    T tot = in[0];
    for (int i = 1; i < N; ++i) tot = op(tot, in[i]);
    T prefix;
    scan<false>(tot, prefix, op, init, aggregate);
    const bool has_prefix = init != nullptr || g_.tid() != 0;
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
// ---------------------------------------------------------------------------
enum BlockReduceAlgorithm { BLOCK_REDUCE_RAKING_COMMUTATIVE_ONLY, BLOCK_REDUCE_RAKING, BLOCK_REDUCE_WARP_REDUCTIONS };

template <class T, int BLOCK_DIM_X, BlockReduceAlgorithm ALGORITHM = BLOCK_REDUCE_WARP_REDUCTIONS,
          int BLOCK_DIM_Y = 1, int BLOCK_DIM_Z = 1, int LEGACY_PTX_ARCH = 0>
class BlockReduce {
 public:
  static constexpr int BLOCK_THREADS = BLOCK_DIM_X * BLOCK_DIM_Y * BLOCK_DIM_Z;
  struct TempStorage { T buf[BLOCK_THREADS]; };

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
      return g_.with_group([&](const auto &g) {
        const T v = (int)g.get_local_linear_id() < num_valid ? in : detail::identity<T, K>();
        return sycl::reduce_over_group(g, v, detail::sycl_op<T, K>());
      });
    } else {
      TempStorage *ts = ts_;
      const unsigned tid = g_.tid();
      ts->buf[tid] = in;
      g_.barrier();
      const int n = num_valid < BLOCK_THREADS ? num_valid : BLOCK_THREADS;
      for (int s = 1; s < n; s *= 2) {  // pairwise tree, order preserving
        if ((int)tid % (2 * s) == 0 && (int)tid + s < n) ts->buf[tid] = op(ts->buf[tid], ts->buf[tid + s]);
        g_.barrier();
      }
      const T r = ts->buf[0];
      g_.barrier();
      return r;
    }
  }

 private:
  TempStorage *ts_;
  detail::group_ref g_;
};

// ---------------------------------------------------------------------------
// KeyValuePair / ArgMax / ArgMin / Traits
// ---------------------------------------------------------------------------
template <class K, class V>
struct KeyValuePair {
  using Key = K;
  using Value = V;
  K key;
  V value;
  KeyValuePair() = default;
  KeyValuePair(const K &k, const V &v) : key(k), value(v) {}
};
/// the pair with the larger (smaller) value; the lower key on ties, like CUB
struct ArgMax {
  template <class K, class V>
  KeyValuePair<K, V> operator()(const KeyValuePair<K, V> &a, const KeyValuePair<K, V> &b) const {
    return (b.value > a.value || (b.value == a.value && b.key < a.key)) ? b : a;
  }
};
struct ArgMin {
  template <class K, class V>
  KeyValuePair<K, V> operator()(const KeyValuePair<K, V> &a, const KeyValuePair<K, V> &b) const {
    return (b.value < a.value || (b.value == a.value && b.key < a.key)) ? b : a;
  }
};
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
// WarpReduce (a logical warp of N <= 32 lanes; the result reaches every lane,
// CUB defines it for lane 0)
// ---------------------------------------------------------------------------
template <class T, int LOGICAL_WARP_THREADS = 32, int LEGACY_PTX_ARCH = 0>
class WarpReduce {
 public:
  struct TempStorage {};
  template <class Item>
  WarpReduce(TempStorage &, const Item &it) : sg_(it.get_sub_group()) {}
  template <class Item>
  explicit WarpReduce(const Item &it) : sg_(it.get_sub_group()) {}
  T Sum(T in) { return Reduce(in, cub::Sum()); }
  T Sum(T in, int valid) { return Reduce(in, cub::Sum(), valid); }
  template <class Op> T Reduce(T in, Op op) { return Reduce(in, op, LOGICAL_WARP_THREADS); }
  template <class Op>
  T Reduce(T in, Op op, int valid) {
    constexpr int N = LOGICAL_WARP_THREADS;
    const int lane = (int)sg_.get_local_linear_id() % N;
    T v = in;
    for (int off = 1; off < N; off *= 2) {   // tree in lane order, invalid lanes skipped
      const T o = cu2sycl::shfl_down(sg_, v, (unsigned)off, N);
      if (lane % (2 * off) == 0 && lane + off < valid) v = op(v, o);
    }
    return cu2sycl::shfl(sg_, v, 0, N);
  }

 private:
  sycl::sub_group sg_;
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
template <class T, int N>
struct staging { T buf[N]; };
struct no_staging { char unused; };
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
  void Load(InIt in, T (&items)[ITEMS_PER_THREAD]) { load(in, items, BLOCK_THREADS * ITEMS_PER_THREAD, nullptr); }
  template <class InIt>
  void Load(InIt in, T (&items)[ITEMS_PER_THREAD], int valid) { load(in, items, valid, nullptr); }
  template <class InIt, class D>
  void Load(InIt in, T (&items)[ITEMS_PER_THREAD], int valid, D oob) { const T o = (T)oob; load(in, items, valid, &o); }

 private:
  TempStorage *ts_;
  detail::group_ref g_;

  template <class InIt>
  void load(InIt in, T (&items)[ITEMS_PER_THREAD], int valid, const T *oob) {
    const int tid = (int)g_.tid();
    constexpr int N = ITEMS_PER_THREAD;
    if constexpr (TRANSPOSE) {
      for (int i = 0; i < N; ++i) {  // coalesced striped read
        const int e = i * BLOCK_THREADS + tid;
        if (e < valid) ts_->buf[e] = in[e];
      }
      g_.barrier();
      for (int i = 0; i < N; ++i) {
        const int e = tid * N + i;
        if (e < valid) items[i] = ts_->buf[e];
        else if (oob) items[i] = *oob;
      }
    } else if constexpr (ALGORITHM == BLOCK_LOAD_STRIPED) {
      for (int i = 0; i < N; ++i) {
        const int e = i * BLOCK_THREADS + tid;
        if (e < valid) items[i] = in[e];
        else if (oob) items[i] = *oob;
      }
    } else {
      for (int i = 0; i < N; ++i) {
        const int e = tid * N + i;
        if (e < valid) items[i] = in[e];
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
  void Store(OutIt out, T (&items)[ITEMS_PER_THREAD]) { store(out, items, BLOCK_THREADS * ITEMS_PER_THREAD); }
  template <class OutIt>
  void Store(OutIt out, T (&items)[ITEMS_PER_THREAD], int valid) { store(out, items, valid); }

 private:
  TempStorage *ts_;
  detail::group_ref g_;

  template <class OutIt>
  void store(OutIt out, T (&items)[ITEMS_PER_THREAD], int valid) {
    const int tid = (int)g_.tid();
    constexpr int N = ITEMS_PER_THREAD;
    if constexpr (TRANSPOSE) {
      for (int i = 0; i < N; ++i) ts_->buf[tid * N + i] = items[i];
      g_.barrier();
      for (int i = 0; i < N; ++i) {  // coalesced striped write
        const int e = i * BLOCK_THREADS + tid;
        if (e < valid) out[e] = ts_->buf[e];
      }
    } else if constexpr (ALGORITHM == BLOCK_STORE_STRIPED) {
      for (int i = 0; i < N; ++i) {
        const int e = i * BLOCK_THREADS + tid;
        if (e < valid) out[e] = items[i];
      }
    } else {
      for (int i = 0; i < N; ++i) {
        const int e = tid * N + i;
        if (e < valid) out[e] = items[i];
      }
    }
  }
};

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
// BlockAdjacentDifference: SubtractLeft(in, out, op): out[i] = op(in[i], in[i-1])
// across the block's items in order (the block's first item keeps its value,
// or uses the given predecessor); SubtractRight: out[i] = op(in[i], in[i+1]).
// ---------------------------------------------------------------------------
template <class T, int BLOCK_DIM_X, int BLOCK_DIM_Y = 1, int BLOCK_DIM_Z = 1, int LEGACY_PTX_ARCH = 0>
class BlockAdjacentDifference {
 public:
  static constexpr int BLOCK_THREADS = BLOCK_DIM_X * BLOCK_DIM_Y * BLOCK_DIM_Z;
  struct TempStorage { T edge[BLOCK_THREADS]; };

  template <class Item>
  BlockAdjacentDifference(TempStorage &ts, const Item &it) : ts_(&ts), g_(it) {}
  template <class Item>
  explicit BlockAdjacentDifference(const Item &it)
      : ts_((TempStorage *)sycl::ext::oneapi::group_local_memory_for_overwrite<TempStorage>(it.get_group()).get()), g_(it) {}

  template <int N, class O, class Op>
  void SubtractLeft(T (&in)[N], O (&out)[N], Op op) { left(in, out, op, nullptr, BLOCK_THREADS * N); }
  template <int N, class O, class Op>
  void SubtractLeft(T (&in)[N], O (&out)[N], Op op, T pred) { left(in, out, op, &pred, BLOCK_THREADS * N); }
  template <int N, class O, class Op>
  void SubtractLeftPartialTile(T (&in)[N], O (&out)[N], Op op, int valid) { left(in, out, op, nullptr, valid); }
  template <int N, class O, class Op>
  void SubtractLeftPartialTile(T (&in)[N], O (&out)[N], Op op, int valid, T pred) { left(in, out, op, &pred, valid); }
  template <int N, class O, class Op>
  void SubtractRight(T (&in)[N], O (&out)[N], Op op) { right(in, out, op, nullptr, BLOCK_THREADS * N); }
  template <int N, class O, class Op>
  void SubtractRight(T (&in)[N], O (&out)[N], Op op, T succ) { right(in, out, op, &succ, BLOCK_THREADS * N); }
  template <int N, class O, class Op>
  void SubtractRightPartialTile(T (&in)[N], O (&out)[N], Op op, int valid) { right(in, out, op, nullptr, valid); }

 private:
  TempStorage *ts_;
  detail::group_ref g_;

  template <int N, class O, class Op>
  void left(T (&in)[N], O (&out)[N], Op &op, const T *pred, int valid) {
    const int tid = (int)g_.tid();
    T v[N];
    for (int i = 0; i < N; ++i) v[i] = in[i];
    ts_->edge[tid] = v[N - 1];
    g_.barrier();
    const T prev = tid > 0 ? ts_->edge[tid - 1] : (pred ? *pred : v[0]);
    for (int i = 0; i < N; ++i) {
      const int e = tid * N + i;
      if (e >= valid) out[i] = static_cast<O>(v[i]);
      else if (i > 0) out[i] = static_cast<O>(op(v[i], v[i - 1]));
      else if (tid > 0 || pred) out[i] = static_cast<O>(op(v[0], prev));
      else out[i] = static_cast<O>(v[0]);
    }
    g_.barrier();
  }
  template <int N, class O, class Op>
  void right(T (&in)[N], O (&out)[N], Op &op, const T *succ, int valid) {
    const int tid = (int)g_.tid();
    T v[N];
    for (int i = 0; i < N; ++i) v[i] = in[i];
    ts_->edge[tid] = v[0];
    g_.barrier();
    for (int i = 0; i < N; ++i) {
      const int e = tid * N + i;
      if (e >= valid) { out[i] = static_cast<O>(v[i]); continue; }
      const bool last = e == valid - 1;
      if (last) out[i] = (succ && valid == BLOCK_THREADS * N) ? static_cast<O>(op(v[i], *succ)) : static_cast<O>(v[i]);
      else if (i + 1 < N) out[i] = static_cast<O>(op(v[i], v[i + 1]));
      else out[i] = static_cast<O>(op(v[i], ts_->edge[tid + 1]));
    }
    g_.barrier();
  }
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
  try {
    f();
    return 0;
  } catch (const sycl::exception &) {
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
