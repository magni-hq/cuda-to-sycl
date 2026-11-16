// cudaSetDevice semantics (per host thread, invalid ordinals rejected, queue
// looked up after a device switch inside a helper), cudaStreamPerThread,
// peer copies, mapped host memory and host registration.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <thread>

#define EXPECT(c)                                              \
  do {                                                         \
    if (!(c)) { printf("check failed: %s\n", #c); bad++; }     \
  } while (0)

__global__ void scale(int *p, int n, int f) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] *= f;
}

static void set_device(int device) {
  int cur;
  cudaGetDevice(&cur);
  if (cur != device) cudaSetDevice(device);
}

// queue use after a device switch in a helper (ggml_cuda_device_malloc shape)
static cudaError_t alloc_on(int **p, size_t n, int device) {
  set_device(device);
  return cudaMalloc(p, n * sizeof(int));
}

int main() {
  int bad = 0;
  int count = 0;
  cudaGetDeviceCount(&count);
  const int last = count - 1;

  EXPECT(cudaSetDevice(count) == cudaErrorInvalidDevice);
  EXPECT(cudaSetDevice(-1) == cudaErrorInvalidDevice);
  EXPECT(cudaSetDevice(last) == cudaSuccess);
  int cur = -1;
  cudaGetDevice(&cur);
  EXPECT(cur == last);

  // the current device is per host thread: a new thread starts on device 0
  int in_thread = -1;
  std::thread t([&] {
    cudaGetDevice(&in_thread);
    cudaSetDevice(0);
  });
  t.join();
  EXPECT(in_thread == 0);
  cudaGetDevice(&cur);
  EXPECT(cur == last);   // unaffected by the other thread

  const int n = 1000;
  int *d0 = nullptr, *d1 = nullptr;
  EXPECT(alloc_on(&d0, n, 0) == cudaSuccess);
  EXPECT(alloc_on(&d1, n, last) == cudaSuccess);
  int h[n];
  for (int i = 0; i < n; ++i) h[i] = i;

  cudaSetDevice(0);
  EXPECT(cudaMemcpyAsync(d0, h, sizeof(h), cudaMemcpyHostToDevice, cudaStreamPerThread) == cudaSuccess);
  scale<<<(n + 127) / 128, 128, 0, cudaStreamPerThread>>>(d0, n, 3);
  EXPECT(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);
  // device 0 -> last device (the same device when there is only one)
  EXPECT(cudaMemcpyPeerAsync(d1, last, d0, 0, sizeof(h), cudaStreamPerThread) == cudaSuccess);
  EXPECT(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);
  cudaSetDevice(last);
  int back[n];
  EXPECT(cudaMemcpy(back, d1, sizeof(back), cudaMemcpyDeviceToHost) == cudaSuccess);
  for (int i = 0; i < n; ++i)
    if (back[i] != 3 * i) { printf("peer[%d]=%d\n", i, back[i]); bad++; break; }
  int *d2 = nullptr;
  EXPECT(cudaMalloc(&d2, sizeof(h)) == cudaSuccess);
  EXPECT(cudaMemcpyPeer(d2, last, d1, last, sizeof(h)) == cudaSuccess);
  EXPECT(cudaMemcpy(back, d2, sizeof(back), cudaMemcpyDeviceToHost) == cudaSuccess);
  EXPECT(back[n - 1] == 3 * (n - 1));
  cudaFree(d2);
  cudaFree(d1);
  cudaSetDevice(0);
  cudaFree(d0);

  // mapped pinned memory: the device pointer reaches the same bytes
  int *hm = nullptr, *dm = nullptr;
  EXPECT(cudaHostAlloc((void **)&hm, n * sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
  EXPECT(cudaHostGetDevicePointer((void **)&dm, hm, 0) == cudaSuccess && dm != nullptr);
  for (int i = 0; i < n; ++i) hm[i] = i;
  scale<<<(n + 127) / 128, 128>>>(dm, n, 2);
  cudaDeviceSynchronize();
  EXPECT(hm[n - 1] == 2 * (n - 1));
  cudaFreeHost(hm);

  // registration of pageable memory: copies keep working; a second
  // registration and unregistering unknown memory are errors like in CUDA
  int *pg = (int *)malloc(n * sizeof(int));
  EXPECT(cudaHostRegister(pg, n * sizeof(int), cudaHostRegisterPortable) == cudaSuccess);
  EXPECT(cudaHostRegister(pg, n * sizeof(int), cudaHostRegisterPortable) == cudaErrorHostMemoryAlreadyRegistered);
  int *dp = nullptr;
  cudaMalloc(&dp, n * sizeof(int));
  cudaMemcpy(dp, h, n * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(pg, dp, n * sizeof(int), cudaMemcpyDeviceToHost);
  EXPECT(pg[n - 1] == n - 1);
  void *mapped = nullptr;
  cudaError_t me = cudaHostGetDevicePointer(&mapped, pg, 0);   // only where the device can address host memory
  EXPECT((me == cudaSuccess && mapped == pg) || (me != cudaSuccess && mapped == nullptr));
  EXPECT(cudaHostUnregister(pg) == cudaSuccess);
  EXPECT(cudaHostUnregister(pg) == cudaErrorHostMemoryNotRegistered);
  cudaFree(dp);
  free(pg);

  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
