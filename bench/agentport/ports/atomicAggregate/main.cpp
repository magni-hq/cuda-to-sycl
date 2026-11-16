#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sycl/sycl.hpp>

// reference
// https://stackoverflow.com/questions/59879285/whats-the-alternative-for-match-any-sync-on-compute-capability-6

// increment the value at ptr by 1 and return the old value
// (warp-aggregated atomic; the sub-group plays the role of the warp)
inline int atomicAggInc(int* ptr, const sycl::sub_group &sg) {
  const unsigned lane_id = sg.get_local_linear_id();
  const std::uintptr_t my_ptr = reinterpret_cast<std::uintptr_t>(ptr);

  // match-any: mask of lanes in the sub-group with the same ptr value
  unsigned mask = 0;
  bool done = false;
  while (sycl::any_of_group(sg, !done)) {
    // pick the lowest unprocessed lane as the representative of a new group
    const unsigned cand = sycl::reduce_over_group(
        sg, done ? 0xFFFFFFFFu : lane_id, sycl::minimum<unsigned>());
    const std::uintptr_t cptr = sycl::select_from_group(sg, my_ptr, cand);
    const bool match = !done && (cptr == my_ptr);
    const unsigned ballot = sycl::reduce_over_group(
        sg, match ? (1u << lane_id) : 0u, sycl::bit_or<unsigned>());
    if (match) {
      mask = ballot;
      done = true;
    }
  }

  const int leader = sycl::ctz(mask);  // select a leader
  const int cnt = sycl::popcount(mask);
  int res = 0;
  if (lane_id == (unsigned)leader) {   // leader does the update
    sycl::atomic_ref<int, sycl::memory_order::relaxed,
                     sycl::memory_scope::device,
                     sycl::access::address_space::global_space> ref(*ptr);
    res = ref.fetch_add(cnt);
  }
  res = sycl::select_from_group(sg, res, (unsigned)leader);  // get leader's old value
  return res + sycl::popcount(mask & ((1u << lane_id) - 1u)); // compute old value
}

int main(int argc, char* argv[]) {
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  const int repeat = atoi(argv[1]);

  const int nBlocks = 65536;
  const int blockSize = 256;

  sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order()};

  for (int ds = 32; ds >= 1; ds = ds / 2) {
    int *d_d, *h_d;
    h_d = new int[ds];
    d_d = sycl::malloc_device<int>(ds, q);
    q.memset(d_d, 0, ds * sizeof(int));

    q.wait();

    auto start = std::chrono::steady_clock::now();

    const sycl::nd_range<1> range(sycl::range<1>((size_t)nBlocks * blockSize),
                                  sycl::range<1>(blockSize));
    for (int i = 0; i < repeat; i++) {
      q.parallel_for(range, [=](sycl::nd_item<1> item)
                                [[sycl::reqd_sub_group_size(32)]] {
        int *ptr = d_d + (int)item.get_local_id(0) % ds;
        atomicAggInc(ptr, item.get_sub_group());
      });
    }
    q.wait();

    auto end = std::chrono::steady_clock::now();
    std::chrono::duration<float> time = end - start;
    printf("Total kernel time (%d locations): %f (s)\n", ds, time.count());

    q.memcpy(h_d, d_d, ds * sizeof(int)).wait();

    bool ok = true;
    for (int i = 0; i < ds; i++) {
      if (h_d[i] != blockSize / ds * nBlocks * repeat) {
        ok = false;
        break;
      }
    }
    printf("%s\n", ok ? "PASS" : "FAIL");
    sycl::free(d_d, q);
    delete [] h_d;
  }
  return 0;
}
