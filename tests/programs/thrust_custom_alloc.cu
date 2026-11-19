// Thrust containers with a user allocator (derived from
// thrust::device_malloc_allocator, constructed as 'device_vector(n, alloc)')
// and the thrust::cuda / thrust::system::cuda memory names.
#include <thrust/device_malloc_allocator.h>
#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <thrust/reduce.h>
#include <thrust/sequence.h>
#include <thrust/system/cuda/memory.h>
#include <thrust/system_error.h>
#include <thrust/system/cuda/error.h>
#include <cstdio>

static int g_allocs = 0;

template <class T>
struct CountingAllocator : public thrust::device_malloc_allocator<T> {
  using Base = thrust::device_malloc_allocator<T>;
  using pointer = typename Base::pointer;
  using size_type = typename Base::size_type;
  template <class U> struct rebind { using other = CountingAllocator<U>; };
  CountingAllocator() = default;
  explicit CountingAllocator(int tag) : tag_(tag) {}
  template <class U> CountingAllocator(const CountingAllocator<U> &o) : tag_(o.tag_) {}
  pointer allocate(size_type n) { ++g_allocs; return Base::allocate(n); }
  void deallocate(pointer p, size_type n) { Base::deallocate(p, n); }
  int tag_ = 0;
};

template <class T> using gpu_array = thrust::device_vector<T, CountingAllocator<T>>;

int main() {
  int fails = 0;
  CountingAllocator<int> alloc(7);
  gpu_array<int> a{0, alloc};          // empty, with an allocator
  a.resize(100);
  thrust::sequence(a.begin(), a.end());
  gpu_array<int> b(50, alloc);
  thrust::fill(b.begin(), b.end(), 2);
  long long sa = thrust::reduce(a.begin(), a.end(), 0LL);
  long long sb = thrust::reduce(b.begin(), b.end(), 0LL);
  if (sa != 4950 || sb != 100) { printf("FAIL sums %lld %lld\n", sa, sb); ++fails; }
  if (a.get_allocator().tag_ != 7) { printf("FAIL allocator not kept\n"); ++fails; }

  thrust::cuda::pointer<float> p = thrust::cuda::malloc<float>(16);
  thrust::fill(p, p + 16, 1.5f);
  float s = thrust::reduce(p, p + 16, 0.f);
  thrust::system::cuda::reference<float> r = *p;
  float first = r;
  thrust::cuda::free(p);
  if (s != 24.f || first != 1.5f) { printf("FAIL cuda::pointer %g %g\n", s, first); ++fails; }
  try {
    throw thrust::system_error(cudaErrorInvalidValue, thrust::cuda_category(), "deliberate");
  } catch (const thrust::system_error &e) {
    if (e.code().value() != (int)cudaErrorInvalidValue) { printf("FAIL system_error code\n"); ++fails; }
  }
  if (fails) return 1;
  printf("OK\n");
  return 0;
}
