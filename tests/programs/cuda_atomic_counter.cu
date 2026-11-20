// libcu++ <cuda/atomic>: a cuda::atomic<int, thread_scope_system> progress counter bumped by
// kernels with fetch_add (pbrt-minus's preview counter) and read on the host; cuda::atomic_ref
// at device scope over plain memory; cuda::std::pair next to it (the same translation unit
// also includes <cuda/std/utility>).
#include <cstdio>
#include <cuda/atomic>
#include <cuda/std/utility>
#include <cuda_runtime.h>

using Counter = cuda::atomic<int, cuda::thread_scope_system>;

__global__ void work(Counter *counter, int *sum, cuda::std::pair<int, int> range) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= range.second - range.first) return;
  cuda::atomic_ref<int, cuda::thread_scope_device> s(*sum);
  s.fetch_add(range.first + i, cuda::memory_order_relaxed);
  if (threadIdx.x == 0) counter->fetch_add(1, cuda::memory_order_release);
}

int main() {
  Counter *counter;
  int *sum;
  cudaMallocManaged(&counter, sizeof(Counter));
  cudaMallocManaged(&sum, sizeof(int));
  new (counter) Counter(0);
  *sum = 0;
  const int n = 1000, threads = 128, blocks = (n + threads - 1) / threads;
  work<<<blocks, threads>>>(counter, sum, cuda::std::pair<int, int>(5, 5 + n));
  cudaDeviceSynchronize();
  int done = counter->load(cuda::memory_order_acquire);
  long long want = 0;
  for (int i = 0; i < n; ++i) want += 5 + i;
  int bad = (done != blocks) + (*sum != want);
  if (bad) printf("blocks %d (expected %d), sum %d (expected %lld)\n", done, blocks, *sum, want);
  cudaFree(counter);
  cudaFree(sum);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad;
}
