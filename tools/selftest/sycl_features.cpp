// Feature probe for the SYCL device(s) used to run translated CUDA code.
// Exercises: work-group local memory, barriers, reqd_sub_group_size(32),
// shift_group_left, permute_group_by_xor, select_from_group, reduce_over_group,
// atomic_ref on local and global memory, USM.
// Build: clang++ -fsycl [-fsycl-targets=...] sycl_features.cpp -o sycl_features
#include <sycl/sycl.hpp>
#include <cstdio>
#include <vector>

namespace sg_ns = sycl;
constexpr int WG = 128;
constexpr int NWG = 4;
constexpr int N = WG * NWG;

int main() {
  sycl::queue q;
  auto dev = q.get_device();
  std::printf("device: %s | backend: %d\n",
              dev.get_info<sycl::info::device::name>().c_str(),
              (int)q.get_backend());
  auto sgs = dev.get_info<sycl::info::device::sub_group_sizes>();
  std::printf("sub_group_sizes:");
  for (auto s : sgs) std::printf(" %zu", s);
  std::printf("\n");

  int *in = sycl::malloc_shared<int>(N, q);
  int *shl = sycl::malloc_shared<int>(N, q);
  int *xr = sycl::malloc_shared<int>(N, q);
  int *sel = sycl::malloc_shared<int>(N, q);
  int *rev = sycl::malloc_shared<int>(N, q);
  int *sgsz = sycl::malloc_shared<int>(N, q);
  int *red = sycl::malloc_shared<int>(N, q);
  int *wgsum = sycl::malloc_shared<int>(NWG, q);
  int *gcount = sycl::malloc_shared<int>(1, q);
  for (int i = 0; i < N; ++i) in[i] = i;
  *gcount = 0;

  q.submit([&](sycl::handler &h) {
     sycl::local_accessor<int, 1> tile(WG, h);
     sycl::local_accessor<int, 1> lsum(1, h);
     h.parallel_for(
         sycl::nd_range<1>(N, WG),
         [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
           int gid = it.get_global_id(0);
           int lid = it.get_local_id(0);
           auto sg = it.get_sub_group();
           int v = in[gid];
           sgsz[gid] = sg.get_local_linear_range();
           shl[gid] = sycl::shift_group_left(sg, v, 1);
           xr[gid] = sycl::permute_group_by_xor(sg, v, 1);
           sel[gid] = sycl::select_from_group(sg, v, 0);
           red[gid] = sycl::reduce_over_group(sg, v, sycl::plus<int>());
           // local memory + barrier: reverse within work-group
           if (lid == 0) lsum[0] = 0;
           tile[lid] = v;
           sycl::group_barrier(it.get_group());
           rev[gid] = tile[WG - 1 - lid];
           // atomic on local memory
           sycl::atomic_ref<int, sycl::memory_order::relaxed,
                            sycl::memory_scope::work_group,
                            sycl::access::address_space::local_space>
               la(lsum[0]);
           la.fetch_add(v);
           // atomic on global memory
           sycl::atomic_ref<int, sycl::memory_order::relaxed,
                            sycl::memory_scope::device,
                            sycl::access::address_space::global_space>
               ga(*gcount);
           ga.fetch_add(1);
           sycl::group_barrier(it.get_group());
           if (lid == 0) wgsum[it.get_group(0)] = lsum[0];
         });
   }).wait();

  int errors = 0;
  auto check = [&](const char *what, int i, int got, int exp) {
    if (got != exp && errors++ < 10)
      std::printf("FAIL %s[%d]: got %d expected %d\n", what, i, got, exp);
  };
  for (int i = 0; i < N; ++i) {
    int lane = i % 32, base = i - lane;
    check("sg_size", i, sgsz[i], 32);
    if (lane < 31) check("shift_group_left", i, shl[i], i + 1);
    check("permute_group_by_xor", i, xr[i], base + (lane ^ 1));
    check("select_from_group", i, sel[i], base);
    check("reduce_over_group", i, red[i], 32 * base + 31 * 32 / 2);
    int wbase = i - i % WG;
    check("local_reverse", i, rev[i], wbase + WG - 1 - i % WG);
  }
  for (int g = 0; g < NWG; ++g)
    check("local_atomic", g, wgsum[g], WG * g * WG + WG * (WG - 1) / 2);
  check("global_atomic", 0, *gcount, N);

  std::printf(errors ? "RESULT: FAIL (%d errors)\n" : "RESULT: PASS\n", errors);
  for (void *p : {(void *)in, (void *)shl, (void *)xr, (void *)sel, (void *)rev,
                  (void *)sgsz, (void *)red, (void *)wgsum, (void *)gcount})
    sycl::free(p, q);
  return errors ? 1 : 0;
}
