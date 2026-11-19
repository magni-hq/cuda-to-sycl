// Device properties and attributes as ggml_cuda_init() reads them, the PCI
// bus id, runtime version, function attributes, stream-capture status and
// peer-access queries.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

#define EXPECT(c)                                              \
  do {                                                         \
    if (!(c)) { printf("check failed: %s\n", #c); bad++; }     \
  } while (0)

__global__ void k(int *p) { p[threadIdx.x] = threadIdx.x; }

int main() {
  int bad = 0;
  int count = 0;
  EXPECT(cudaGetDeviceCount(&count) == cudaSuccess && count >= 1);

  cudaDeviceProp prop;
  EXPECT(cudaGetDeviceProperties(&prop, 0) == cudaSuccess);
  printf("%s: cc %d.%d, %d SMs, warp %d, smpb %zu, smpbo %zu, vram %zu MiB, l2 %d, bus %d, integrated %d\n",
         prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.warpSize, prop.sharedMemPerBlock,
         prop.sharedMemPerBlockOptin, prop.totalGlobalMem >> 20, prop.l2CacheSize, prop.memoryBusWidth,
         prop.integrated);
  EXPECT(strlen(prop.name) > 0);
  EXPECT(prop.totalGlobalMem > 0);
  EXPECT(prop.multiProcessorCount > 0);
  EXPECT(prop.warpSize == 32);
  EXPECT(prop.major >= 5);
  EXPECT(prop.sharedMemPerBlock > 0 && prop.sharedMemPerBlock <= 48 * 1024);
  EXPECT(prop.sharedMemPerBlockOptin >= prop.sharedMemPerBlock);
  EXPECT(prop.maxThreadsPerBlock >= 256);
  EXPECT(prop.l2CacheSize >= 0 && prop.clockRate >= 0);
  EXPECT(prop.integrated == 0 || prop.integrated == 1);

  int v = -1;
  // cu2sycl does not translate cooperative launches, so it reports none
  // (ggml then avoids its cooperative softmax path)
  EXPECT(cudaDeviceGetAttribute(&v, cudaDevAttrCooperativeLaunch, 0) == cudaSuccess && v == 0);
  EXPECT(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, 0) == cudaSuccess &&
         v == prop.multiProcessorCount);
  EXPECT(cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0) == cudaSuccess &&
         (size_t)v == prop.sharedMemPerBlockOptin);

  char pci[32] = {};
  EXPECT(cudaDeviceGetPCIBusId(pci, sizeof(pci), 0) == cudaSuccess);
  unsigned dom, bus, dev, fn;
  // "DDDD:BB:DD.F" like CUDA 12 (e.g. "0000:80:02.0" on a Modal L4)
  EXPECT(sscanf(pci, "%x:%x:%x.%x", &dom, &bus, &dev, &fn) == 4 && strlen(pci) == 12);
  printf("pci %s\n", pci);
  EXPECT(cudaDeviceGetPCIBusId(pci, sizeof(pci), count) == cudaErrorInvalidDevice);
  // each GPU is listed once, as by CUDA (an Intel GPU is both a Level Zero and
  // an OpenCL device): no two devices with the same PCI address
  for (int i = 0; i < count; ++i)
    for (int j = i + 1; j < count; ++j) {
      char a[32] = {}, b[32] = {};
      cudaDeviceGetPCIBusId(a, sizeof(a), i);
      cudaDeviceGetPCIBusId(b, sizeof(b), j);
      EXPECT(strcmp(a, b) != 0);
    }

  int rt = 0, drv = 0;
  EXPECT(cudaRuntimeGetVersion(&rt) == cudaSuccess && rt >= 11000);
  EXPECT(cudaDriverGetVersion(&drv) == cudaSuccess && drv >= rt);

  cudaFuncAttributes attr = {};
  EXPECT(cudaFuncGetAttributes(&attr, k) == cudaSuccess);
  EXPECT(attr.maxThreadsPerBlock > 0 && attr.ptxVersion == prop.major * 10 + prop.minor);

  cudaStream_t s;
  cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusActive;
  EXPECT(cudaStreamIsCapturing(s, &st) == cudaSuccess && st == cudaStreamCaptureStatusNone);
  cudaStreamDestroy(s);

  int can = -1;
  EXPECT(cudaDeviceCanAccessPeer(&can, 0, 0) == cudaSuccess && can == 0);
  EXPECT(cudaDeviceCanAccessPeer(&can, 0, count) == cudaErrorInvalidDevice);
  EXPECT(cudaDeviceEnablePeerAccess(0, 0) != cudaSuccess);   // a device is not its own peer
  if (count > 1) {
    EXPECT(cudaDeviceCanAccessPeer(&can, 0, 1) == cudaSuccess);
    if (can) {
      EXPECT(cudaDeviceEnablePeerAccess(1, 0) == cudaSuccess);
      EXPECT(cudaDeviceEnablePeerAccess(1, 0) == cudaErrorPeerAccessAlreadyEnabled);
    }
  }

  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
