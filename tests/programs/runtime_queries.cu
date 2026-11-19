// Runtime and device queries as programs use them to size launches and to
// report the device: function attributes, occupancy, device attributes and
// properties, versions, memory info, pointer attributes.  Values differ by
// backend, so the checks are the documented invariants between them.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

static int fails = 0;
#define CHECK(c)                                              \
  do {                                                        \
    if (!(c)) {                                               \
      printf("FAIL line %d: %s\n", __LINE__, #c);             \
      ++fails;                                                \
    }                                                         \
  } while (0)

__global__ void scale(float *x, float a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] *= a;
}

__global__ void __launch_bounds__(128) bounded(float *x, int n) {
  __shared__ float tile[128];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  tile[threadIdx.x] = i < n ? x[i] : 0.f;
  __syncthreads();
  if (i < n) x[i] = tile[blockDim.x - 1 - threadIdx.x];
}

extern __shared__ float dyn[];
__global__ void dynamic_smem(float *x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  dyn[threadIdx.x] = i < n ? x[i] : 0.f;
  __syncthreads();
  if (i < n) x[i] = dyn[threadIdx.x] + 1.f;
}

int main() {
  int count = 0;
  CHECK(cudaGetDeviceCount(&count) == cudaSuccess);
  CHECK(count >= 1);
  int dev = -1;
  CHECK(cudaGetDevice(&dev) == cudaSuccess && dev == 0);

  // versions
  int drv = 0, rt = 0;
  CHECK(cudaDriverGetVersion(&drv) == cudaSuccess && drv > 0);
  CHECK(cudaRuntimeGetVersion(&rt) == cudaSuccess && rt > 0);

  // properties vs attributes: the same quantities through both APIs
  cudaDeviceProp p;
  memset(&p, 0, sizeof p);
  CHECK(cudaGetDeviceProperties(&p, 0) == cudaSuccess);
  CHECK(strlen(p.name) > 0);
  CHECK(p.totalGlobalMem > 0);
  CHECK(p.multiProcessorCount > 0);
  CHECK(p.warpSize > 0);
  CHECK(p.maxThreadsPerBlock >= 128);
  CHECK(p.maxThreadsDim[0] >= 128 && p.maxThreadsDim[1] >= 1 && p.maxThreadsDim[2] >= 1);
  CHECK(p.maxGridSize[0] >= 65535 && p.maxGridSize[1] >= 1 && p.maxGridSize[2] >= 1);
  CHECK(p.sharedMemPerBlock >= 16384);
  CHECK(p.sharedMemPerMultiprocessor >= p.sharedMemPerBlock);
  CHECK(p.sharedMemPerBlockOptin >= p.sharedMemPerBlock);
  CHECK(p.regsPerBlock > 0 && p.regsPerMultiprocessor >= p.regsPerBlock);
  CHECK(p.maxThreadsPerMultiProcessor >= p.maxThreadsPerBlock);
  CHECK(p.maxBlocksPerMultiProcessor > 0);
  CHECK(p.major >= 1 && p.minor >= 0);
  CHECK(p.totalConstMem >= 65536);
  CHECK(p.l2CacheSize >= 0);
  CHECK(p.memoryBusWidth >= 0);
  CHECK(p.clockRate >= 0 && p.memoryClockRate >= 0);
  CHECK(p.memPitch > 0);
  CHECK(p.textureAlignment > 0);
  CHECK(p.unifiedAddressing == 0 || p.unifiedAddressing == 1);
  CHECK(p.managedMemory == 0 || p.managedMemory == 1);
  CHECK(p.concurrentKernels == 0 || p.concurrentKernels == 1);
  CHECK(p.asyncEngineCount >= 0);
  CHECK(p.pciBusID >= 0 && p.pciDeviceID >= 0);
  int v = 0;
  CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, 0) == cudaSuccess && v == p.multiProcessorCount);
  CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrWarpSize, 0) == cudaSuccess && v == p.warpSize);
  CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxThreadsPerBlock, 0) == cudaSuccess && v == p.maxThreadsPerBlock);
  CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxBlockDimX, 0) == cudaSuccess && v == p.maxThreadsDim[0]);
  CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxGridDimX, 0) == cudaSuccess && v == p.maxGridSize[0]);
  CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlock, 0) == cudaSuccess &&
        v == (int)p.sharedMemPerBlock);
  CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0) == cudaSuccess &&
        v == (int)p.sharedMemPerBlockOptin);
  CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0) == cudaSuccess &&
        v == (int)p.sharedMemPerMultiprocessor);
  CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxRegistersPerBlock, 0) == cudaSuccess && v == p.regsPerBlock);
  CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxThreadsPerMultiProcessor, 0) == cudaSuccess &&
        v == p.maxThreadsPerMultiProcessor);
  CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrComputeCapabilityMajor, 0) == cudaSuccess && v == p.major);
  CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrComputeCapabilityMinor, 0) == cudaSuccess && v == p.minor);
  CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrL2CacheSize, 0) == cudaSuccess && v == p.l2CacheSize);
  CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrGlobalMemoryBusWidth, 0) == cudaSuccess && v == p.memoryBusWidth);
  CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrTotalConstantMemory, 0) == cudaSuccess && v == (int)p.totalConstMem);
  CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrClockRate, 0) == cudaSuccess && v >= 0);
  CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMemoryClockRate, 0) == cudaSuccess && v >= 0);
  CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrConcurrentManagedAccess, 0) == cudaSuccess && (v == 0 || v == 1));
  CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrCooperativeLaunch, 0) == cudaSuccess && (v == 0 || v == 1));
  CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxBlocksPerMultiprocessor, 0) == cudaSuccess &&
        v == p.maxBlocksPerMultiProcessor);
  CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxPitch, 0) == cudaSuccess && v > 0);
  CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlock, 99) != cudaSuccess);  // no such device
  cudaGetLastError();

  // an attribute kept in a variable and passed on (as wrapper code does)
  const auto get = [](int *dst, cudaDeviceAttr attr) { return cudaDeviceGetAttribute(dst, attr, 0); };
  int cc_major = -1, sms = -1, unknown = -1;
  CHECK(get(&cc_major, cudaDevAttrComputeCapabilityMajor) == cudaSuccess && cc_major == p.major);
  CHECK(get(&sms, cudaDevAttrMultiProcessorCount) == cudaSuccess && sms == p.multiProcessorCount);
  CHECK(get(&unknown, cudaDevAttrMaxTexture2DLayeredWidth) == cudaSuccess && unknown >= 0);
  cudaDeviceAttr held = cudaDevAttrWarpSize;
  CHECK(cudaDeviceGetAttribute(&v, held, 0) == cudaSuccess && v == p.warpSize);

  // function attributes
  cudaFuncAttributes fa;
  memset(&fa, 0, sizeof fa);
  CHECK(cudaFuncGetAttributes(&fa, scale) == cudaSuccess);
  CHECK(fa.maxThreadsPerBlock > 0 && fa.maxThreadsPerBlock <= p.maxThreadsPerBlock);
  CHECK(fa.numRegs >= 0 && fa.numRegs <= p.regsPerBlock);
  CHECK(fa.sharedSizeBytes == 0);
  CHECK(fa.localSizeBytes >= 0 && fa.constSizeBytes >= 0);
  CHECK(fa.ptxVersion >= 0 && fa.binaryVersion >= 0);
  CHECK(cudaFuncGetAttributes(&fa, bounded) == cudaSuccess);
  CHECK(fa.maxThreadsPerBlock <= 128 && fa.maxThreadsPerBlock > 0);   // __launch_bounds__(128)
  // static shared memory: exact under CUDA; SYCL does not expose it (0)
  CHECK(fa.sharedSizeBytes == 0 || fa.sharedSizeBytes >= 128 * sizeof(float));
  CHECK(cudaFuncSetAttribute(dynamic_smem, cudaFuncAttributeMaxDynamicSharedMemorySize, 8192) == cudaSuccess);
  CHECK(cudaFuncGetAttributes(&fa, dynamic_smem) == cudaSuccess);
  CHECK(fa.maxDynamicSharedSizeBytes >= 8192);
  CHECK(cudaFuncSetCacheConfig(scale, cudaFuncCachePreferL1) == cudaSuccess);

  // occupancy
  int blocks = 0;
  CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, scale, 256, 0) == cudaSuccess);
  CHECK(blocks >= 1 && blocks * 256 <= p.maxThreadsPerMultiProcessor);
  CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, dynamic_smem, 128, 128 * sizeof(float)) ==
        cudaSuccess);
  CHECK(blocks >= 1);
  int grid = 0, block = 0;
  CHECK(cudaOccupancyMaxPotentialBlockSize(&grid, &block, scale, 0, 0) == cudaSuccess);
  CHECK(block > 0 && block <= p.maxThreadsPerBlock && grid > 0);
  CHECK(cudaOccupancyMaxPotentialBlockSize(&grid, &block, bounded) == cudaSuccess);
  CHECK(block > 0 && block <= 128);

  // a launch sized from the queries still computes the right thing
  const int n = 100000;
  float *d;
  CHECK(cudaMalloc(&d, n * sizeof(float)) == cudaSuccess);
  float *h = new float[n];
  for (int i = 0; i < n; ++i) h[i] = (float)i;
  cudaMemcpy(d, h, n * sizeof(float), cudaMemcpyHostToDevice);
  cudaOccupancyMaxPotentialBlockSize(&grid, &block, scale, 0, n);
  scale<<<(n + block - 1) / block, block>>>(d, 2.f, n);
  CHECK(cudaGetLastError() == cudaSuccess);
  cudaMemcpy(h, d, n * sizeof(float), cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; i += 997) CHECK(h[i] == 2.f * i);

  // memory info and pointer attributes
  size_t fr = 0, tot = 0;
  CHECK(cudaMemGetInfo(&fr, &tot) == cudaSuccess);
  CHECK(tot > 0 && fr <= tot);
  cudaPointerAttributes pa;
  CHECK(cudaPointerGetAttributes(&pa, d) == cudaSuccess);
  CHECK(pa.type == cudaMemoryTypeDevice && pa.device == 0 && pa.devicePointer == d);
  float *hp;
  CHECK(cudaMallocHost(&hp, 64) == cudaSuccess);
  CHECK(cudaPointerGetAttributes(&pa, hp) == cudaSuccess && pa.type == cudaMemoryTypeHost);
  float *mp;
  CHECK(cudaMallocManaged(&mp, 64) == cudaSuccess);
  CHECK(cudaPointerGetAttributes(&pa, mp) == cudaSuccess && pa.type == cudaMemoryTypeManaged);
  CHECK(cudaPointerGetAttributes(&pa, h) == cudaSuccess && pa.type == cudaMemoryTypeUnregistered);

  // PCI bus id round trip
  char bus[32];
  CHECK(cudaDeviceGetPCIBusId(bus, sizeof bus, 0) == cudaSuccess && strlen(bus) > 0);
  int byid = -1;
  CHECK(cudaDeviceGetByPCIBusId(&byid, bus) == cudaSuccess && byid == 0);

  // limits
  size_t lim = 0;
  CHECK(cudaDeviceGetLimit(&lim, cudaLimitStackSize) == cudaSuccess);
  CHECK(cudaDeviceSetLimit(cudaLimitPrintfFifoSize, 1 << 20) == cudaSuccess);
  CHECK(cudaDeviceGetLimit(&lim, cudaLimitPrintfFifoSize) == cudaSuccess && lim >= (1u << 20));

  cudaFree(d);
  cudaFreeHost(hp);
  cudaFree(mp);
  delete[] h;
  if (fails) return 1;
  printf("OK\n");
  return 0;
}
