// cu2sycl/algo.hpp — device-wide building blocks shared by cub.hpp and thrust.hpp.
//
// Plain SYCL, any value type (it need not be default-constructible) and any
// functor (functors are copied into each work-item, so a non-const operator()
// is fine):
//   for_n(q, n, f)                       f(i) for i in [0, n)
//   reduce_n<A>(q, n, get, init, op)     init op get(0) op get(1) ... (op associative and commutative)
//   scan_n<A>(q, n, get, put, op, inclusive, has_init, init)
//                                        p_(i, prefix) in order; in place is fine
//   compact_n(q, n, flag, write)         write(i, k) for the k-th element with flag(i)
// Each call blocks until its result is ready (reduce_n, compact_n) or its work
// is enqueued and finished (scan_n).
#pragma once

#include <sycl/sycl.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <new>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cu2sycl {
namespace algo {
// Temporary device storage.  Small blocks are cached (by size class and
// context) because USM allocation is slow on the CUDA backend and the
// algorithms allocate a few small buffers per call; every tmp_free happens
// after the queue has finished with the block.
namespace detail {
struct tmp_pool {
  struct blk {
    void *p;
    std::size_t bytes;
    sycl::context ctx;
  };
  std::mutex m;
  std::vector<blk> free_list;
  std::unordered_map<void *, std::size_t> live;   // cacheable blocks handed out
  std::size_t cached = 0;
  static tmp_pool &get() {
    static tmp_pool *pool = new tmp_pool();   // never destroyed: blocks outlive static destructors
    return *pool;
  }
};
inline std::size_t size_class(std::size_t b) {
  std::size_t c = 256;
  while (c < b) c <<= 1;
  return c;
}
constexpr std::size_t kCacheLimit = std::size_t(512) << 20;  // at most 512 MiB cached
constexpr std::size_t kCacheBlock = std::size_t(256) << 20;  // blocks of at most 256 MiB
}  // namespace detail

inline void *tmp_bytes(sycl::queue &q, std::size_t bytes) {
  if (!bytes) bytes = 1;
  if (bytes > detail::kCacheBlock) return sycl::malloc_device(bytes, q);
  const std::size_t c = detail::size_class(bytes);
  auto &pool = detail::tmp_pool::get();
  const sycl::context ctx = q.get_context();
  {
    std::lock_guard<std::mutex> g(pool.m);
    for (std::size_t i = 0; i < pool.free_list.size(); ++i) {
      if (pool.free_list[i].bytes == c && pool.free_list[i].ctx == ctx) {
        void *p = pool.free_list[i].p;
        pool.free_list[i] = pool.free_list.back();
        pool.free_list.pop_back();
        pool.cached -= c;
        pool.live[p] = c;
        return p;
      }
    }
  }
  void *p = sycl::malloc_device(c, q);
  if (p) {
    std::lock_guard<std::mutex> g(pool.m);
    pool.live[p] = c;
  }
  return p;
}
template <class T>
T *tmp(sycl::queue &q, long long n) {
  return static_cast<T *>(tmp_bytes(q, sizeof(T) * static_cast<std::size_t>(n > 0 ? n : 1)));
}
inline void tmp_free(sycl::queue &q, void *p) {
  if (!p) return;
  auto &pool = detail::tmp_pool::get();
  {
    std::lock_guard<std::mutex> g(pool.m);
    auto it = pool.live.find(p);
    if (it != pool.live.end()) {
      const std::size_t c = it->second;
      pool.live.erase(it);
      if (pool.cached + c <= detail::kCacheLimit) {
        pool.free_list.push_back({p, c, q.get_context()});
        pool.cached += c;
        return;
      }
    }
  }
  sycl::free(p, q);
}

/// f(i) for i in [0, n): an nd_range of 256-wide work-groups with a bounds
/// guard (a plain range launch pays DPC++'s range-rounding device queries on
/// every call, several microseconds), without an event on an in-order queue.
template <class F>
void for_n(sycl::queue &q, long long n, F f) {
  if (n <= 0) return;
  const std::size_t un = static_cast<std::size_t>(n), g = (un + 255) / 256 * 256;
  const sycl::nd_range<1> r{sycl::range<1>(g), sycl::range<1>(256)};
  auto k = [=](sycl::nd_item<1> it) {
    const std::size_t i = it.get_global_id(0);
    if (i < un) {
      F h = f;
      h(static_cast<long long>(i));
    }
  };
#if defined(SYCL_EXT_ONEAPI_ENQUEUE_FUNCTIONS)
  if (q.is_in_order()) {
    sycl::ext::oneapi::experimental::nd_launch(q, r, k);
    return;
  }
#endif
  q.parallel_for(r, k);
}

template <class T>
T read1(sycl::queue &q, const T *p) {
  alignas(T) unsigned char buf[sizeof(T)];
  q.memcpy(buf, p, sizeof(T)).wait();
  return *reinterpret_cast<T *>(buf);
}

constexpr int WG = 256;
template <class A> struct slots {
  // raw local storage for WG objects of A (A need not be default-constructible)
  static constexpr std::size_t words = (sizeof(A) + 15) / 16;
  using blk = sycl::vec<std::uint32_t, 4>;
};

// ordered tree reduction of WG (value, has) pairs in local memory; result in sv[0], lh[0]
template <class A, class Op, class It>
inline void wg_reduce(const It &it, A *sv, int *lh, Op &op) {
  const int l = static_cast<int>(it.get_local_id(0));
  for (int s = 1; s < WG; s <<= 1) {
    sycl::group_barrier(it.get_group());
    if ((l & (2 * s - 1)) == 0 && l + s < WG && lh[l + s]) {
      if (lh[l]) sv[l] = op(sv[l], sv[l + s]);
      else { new (&sv[l]) A(sv[l + s]); lh[l] = 1; }
    }
  }
  sycl::group_barrier(it.get_group());
}

// reduce get(0..n) with op, starting from init: init op x0 op x1 ...
template <class A, class Get, class Op>
A reduce_n(sycl::queue &q, long long n, Get get, A init, Op op) {
  if (n <= 0) return init;
  using blk = typename slots<A>::blk;
  constexpr std::size_t W = slots<A>::words;
  long long G = (n + WG * 16LL - 1) / (WG * 16LL);
  G = std::max<long long>(1, std::min<long long>(G, 1024));
  const long long total = G * WG;
  A *part = tmp<A>(q, G);
  int *hpart = tmp<int>(q, G);
  A *res = tmp<A>(q, 1);
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<blk, 1> lv(sycl::range<1>(WG * W), h);
    sycl::local_accessor<int, 1> lh(sycl::range<1>(WG), h);
    h.parallel_for(sycl::nd_range<1>(total, WG), [=](sycl::nd_item<1> it) {
      Get g_ = get;
      Op o_ = op;
      const int l = static_cast<int>(it.get_local_id(0));
      A *sv = reinterpret_cast<A *>(&lv[0]);
      int *hv = &lh[0];
      // grid-strided (coalesced): like CUB / Thrust, op is taken to be
      // associative and commutative
      const long long b = static_cast<long long>(it.get_global_id(0));
      int has = 0;
      if (b < n) {
        A v = static_cast<A>(g_(b));
        for (long long i = b + total; i < n; i += total) v = o_(v, g_(i));
        new (&sv[l]) A(v);
        has = 1;
      }
      hv[l] = has;
      wg_reduce<A>(it, sv, hv, o_);
      if (l == 0) {
        hpart[it.get_group(0)] = hv[0];
        if (hv[0]) new (&part[it.get_group(0)]) A(sv[0]);
      }
    });
  });
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<blk, 1> lv(sycl::range<1>(WG * W), h);
    sycl::local_accessor<int, 1> lh(sycl::range<1>(WG), h);
    h.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) {
      Get g_ = get;
      Op o_ = op;
      const int l = static_cast<int>(it.get_local_id(0));
      A *sv = reinterpret_cast<A *>(&lv[0]);
      int *hv = &lh[0];
      const long long c = (G + WG - 1) / WG, b = l * c, e = std::min(G, b + c);
      int has = 0;
      for (long long i = b; i < e; ++i) {
        if (!hpart[i]) continue;
        if (has) sv[l] = o_(sv[l], part[i]);
        else { new (&sv[l]) A(part[i]); has = 1; }
      }
      hv[l] = has;
      wg_reduce<A>(it, sv, hv, o_);
      if (l == 0) new (res) A(hv[0] ? static_cast<A>(o_(init, sv[0])) : init);
    });
  });
  const A out = read1(q, res);
  tmp_free(q, part);
  tmp_free(q, hpart);
  tmp_free(q, res);
  return out;
}

// scan: p_(i, value) receives the inclusive (or exclusive) prefix of get(0..n)
// combined with op, starting from init when has_init (always for exclusive)
template <class A, class Get, class Put, class Op>
void scan_n(sycl::queue &q, long long n, Get get, Put put, Op op, bool inclusive, bool has_init, A init) {
  if (n <= 0) return;
  using blk = typename slots<A>::blk;
  constexpr std::size_t W = slots<A>::words;
  // items per work-item: the staged tile stays within ~24 KB of local memory
  constexpr int IPT = std::max<int>(1, std::min<int>(8, int(24576 / (WG * sizeof(A)))));
  constexpr long long TILE = (long long)WG * IPT;
  const long long T = (n + TILE - 1) / TILE;
  A *agg = tmp<A>(q, T);
  int *hag = tmp<int>(q, T);
  A *pre = tmp<A>(q, T);
  int *hpre = tmp<int>(q, T);
  // 1. tile aggregates: coalesced loads into local memory, then each item
  //    reduces IPT consecutive elements, then an ordered tree over the items
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<blk, 1> lt(sycl::range<1>(TILE * W), h);
    sycl::local_accessor<blk, 1> lv(sycl::range<1>(WG * W), h);
    sycl::local_accessor<int, 1> lh(sycl::range<1>(WG), h);
    h.parallel_for(sycl::nd_range<1>(T * WG, WG), [=](sycl::nd_item<1> it) {
      Get g_ = get;
      Op o_ = op;
      const int l = static_cast<int>(it.get_local_id(0));
      A *tile = reinterpret_cast<A *>(&lt[0]);
      A *sv = reinterpret_cast<A *>(&lv[0]);
      int *hv = &lh[0];
      const long long tb = it.get_group(0) * TILE;
      const long long cnt = std::min<long long>(TILE, n - tb);
      for (int j = 0; j < IPT; ++j) {
        const long long k = (long long)j * WG + l;
        if (k < cnt) new (&tile[k]) A(static_cast<A>(g_(tb + k)));
      }
      sycl::group_barrier(it.get_group());
      const long long b = (long long)l * IPT, e = std::min<long long>(cnt, b + IPT);
      int has = 0;
      if (b < e) {
        A v = tile[b];
        for (long long i = b + 1; i < e; ++i) v = o_(v, tile[i]);
        new (&sv[l]) A(v);
        has = 1;
      }
      hv[l] = has;
      wg_reduce<A>(it, sv, hv, o_);
      if (l == 0) {
        hag[it.get_group(0)] = hv[0];
        if (hv[0]) new (&agg[it.get_group(0)]) A(sv[0]);
      }
    });
  });
  // 2. exclusive prefix of the tile aggregates (one work-item)
  q.single_task([=]() {
    Op o_ = op;
    int hc = has_init ? 1 : 0;
    alignas(A) unsigned char buf[sizeof(A)];
    A *carry = reinterpret_cast<A *>(buf);
    if (hc) new (carry) A(init);
    for (long long t = 0; t < T; ++t) {
      hpre[t] = hc;
      if (hc) new (&pre[t]) A(*carry);
      if (hag[t]) {
        if (hc) *carry = o_(*carry, agg[t]);
        else { new (carry) A(agg[t]); hc = 1; }
      }
    }
  });
  // 3. scan inside the tiles: stage the tile, scan the item totals, write each
  //    item's prefixes back into the tile, then store it coalesced
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<blk, 1> lt(sycl::range<1>(TILE * W), h);
    sycl::local_accessor<blk, 1> lv(sycl::range<1>(2 * WG * W), h);
    sycl::local_accessor<int, 1> lh(sycl::range<1>(2 * WG), h);
    h.parallel_for(sycl::nd_range<1>(T * WG, WG), [=](sycl::nd_item<1> it) {
      Get g_ = get;
      Op o_ = op;
      Put p_ = put;
      const int l = static_cast<int>(it.get_local_id(0));
      A *tile = reinterpret_cast<A *>(&lt[0]);
      A *s0 = reinterpret_cast<A *>(&lv[0]);
      A *s1 = s0 + WG;
      int *h0 = &lh[0], *h1 = h0 + WG;
      const long long t = it.get_group(0), tb = t * TILE;
      const long long cnt = std::min<long long>(TILE, n - tb);
      for (int j = 0; j < IPT; ++j) {
        const long long k = (long long)j * WG + l;
        if (k < cnt) new (&tile[k]) A(static_cast<A>(g_(tb + k)));
      }
      sycl::group_barrier(it.get_group());
      const long long b = (long long)l * IPT, e = std::min<long long>(cnt, b + IPT);
      int has = 0;
      if (b < e) {
        A v = tile[b];
        for (long long i = b + 1; i < e; ++i) v = o_(v, tile[i]);
        new (&s0[l]) A(v);
        has = 1;
      }
      h0[l] = has;
      // inclusive scan of the item totals (Hillis-Steele, order preserving)
      for (int d = 1; d < WG; d <<= 1) {
        sycl::group_barrier(it.get_group());
        if (l >= d && h0[l - d]) {
          if (h0[l]) new (&s1[l]) A(o_(s0[l - d], s0[l]));
          else new (&s1[l]) A(s0[l - d]);
          h1[l] = 1;
        } else {
          if (h0[l]) new (&s1[l]) A(s0[l]);
          h1[l] = h0[l];
        }
        sycl::group_barrier(it.get_group());
        std::swap(s0, s1);
        std::swap(h0, h1);
      }
      alignas(A) unsigned char buf[sizeof(A)];
      A *carry = reinterpret_cast<A *>(buf);
      int hc = hpre[t];
      if (hc) new (carry) A(pre[t]);
      if (l > 0 && h0[l - 1]) {
        if (hc) *carry = o_(*carry, s0[l - 1]);
        else { new (carry) A(s0[l - 1]); hc = 1; }
      }
      for (long long i = b; i < e; ++i) {
        const A x = tile[i];
        if (inclusive) {
          if (hc) *carry = o_(*carry, x);
          else { new (carry) A(x); hc = 1; }
          tile[i] = *carry;
        } else {
          tile[i] = *carry;
          *carry = o_(*carry, x);
        }
      }
      sycl::group_barrier(it.get_group());
      for (int j = 0; j < IPT; ++j) {
        const long long k = (long long)j * WG + l;
        if (k < cnt) p_(tb + k, tile[k]);
      }
    });
  });
  q.wait();
  tmp_free(q, agg);
  tmp_free(q, hag);
  tmp_free(q, pre);
  tmp_free(q, hpre);
}

// Integer sums (compaction offsets, counts): native group scans, rounds of
// WG consecutive elements, exact and order preserving.
template <class A, class Get, class Put>
void scan_plus_n(sycl::queue &q, long long n, Get get, Put put, bool inclusive, A init) {
  constexpr int IPT = 8;
  constexpr long long TILE = (long long)WG * IPT;
  const long long T = (n + TILE - 1) / TILE;
  A *agg = tmp<A>(q, T);
  q.parallel_for(sycl::nd_range<1>(T * WG, WG), [=](sycl::nd_item<1> it) {
    Get g_ = get;
    const int l = static_cast<int>(it.get_local_id(0));
    const long long tb = it.get_group(0) * TILE;
    A s = 0;
    for (int j = 0; j < IPT; ++j) {
      const long long e = tb + (long long)j * WG + l;
      if (e < n) s += static_cast<A>(g_(e));
    }
    s = sycl::reduce_over_group(it.get_group(), s, sycl::plus<A>());
    if (l == 0) agg[it.get_group(0)] = s;
  });
  q.single_task([=]() {
    A c = init;
    for (long long t = 0; t < T; ++t) {
      const A v = agg[t];
      agg[t] = c;
      c += v;
    }
  });
  q.parallel_for(sycl::nd_range<1>(T * WG, WG), [=](sycl::nd_item<1> it) {
    Get g_ = get;
    Put p_ = put;
    const int l = static_cast<int>(it.get_local_id(0));
    const long long tb = it.get_group(0) * TILE;
    A carry = agg[it.get_group(0)];
    for (int j = 0; j < IPT; ++j) {
      const long long e = tb + (long long)j * WG + l;
      const A v = e < n ? static_cast<A>(g_(e)) : A(0);
      const A incl = sycl::inclusive_scan_over_group(it.get_group(), v, sycl::plus<A>());
      if (e < n) p_(e, carry + (inclusive ? incl : incl - v));
      carry += sycl::group_broadcast(it.get_group(), incl, WG - 1);
    }
  });
  q.wait();
  tmp_free(q, agg);
}

// stream compaction: positions of the elements with flag(i), then write(i, pos)
template <class Flag, class Write>
long long compact_n(sycl::queue &q, long long n, Flag flag, Write write) {
  if (n <= 0) return 0;
  long long *pos = tmp<long long>(q, n);
  scan_plus_n<long long>(
      q, n, [=](long long i) mutable { return flag(i) ? 1LL : 0LL; }, [=](long long i, long long v) { pos[i] = v; },
      false, 0LL);
  long long *cnt = tmp<long long>(q, 1);
  q.single_task([=]() { Flag fl = flag; *cnt = pos[n - 1] + (fl(n - 1) ? 1 : 0); });
  for_n(q, n, [=](long long i) mutable {
    if (flag(i)) write(i, pos[i]);
  });
  const long long c = read1(q, cnt);
  tmp_free(q, pos);
  tmp_free(q, cnt);
  return c;
}


}  // namespace algo
}  // namespace cu2sycl
