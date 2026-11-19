// Zero-copy through cudaHostRegister(cudaHostRegisterMapped): pageable malloc
// memory, registered, then used by a kernel through cudaHostGetDevicePointer
// (also for a pointer into the middle of the registered range).
#include <cstdint>
#include <cstdio>
#include <cstdlib>

__global__ void add(const float *a, const float *b, float *c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

static float *aligned(void *p) { return (float *)(((uintptr_t)p + 4095) & ~(uintptr_t)4095); }

int main() {
  const int n = 1 << 20;
  const size_t bytes = n * sizeof(float);
  void *ua = malloc(bytes + 4096), *ub = malloc(bytes + 4096), *uc = malloc(bytes + 4096);
  float *a = aligned(ua), *b = aligned(ub), *c = aligned(uc);
  for (int i = 0; i < n; ++i) { a[i] = (float)i; b[i] = 0.5f * i; c[i] = -1.f; }
  int bad = 0;
  if (cudaHostRegister(a, bytes, cudaHostRegisterMapped) != cudaSuccess ||
      cudaHostRegister(b, bytes, cudaHostRegisterMapped) != cudaSuccess ||
      cudaHostRegister(c, bytes, cudaHostRegisterMapped) != cudaSuccess) {
    printf("cudaHostRegister failed\n");
    return 1;
  }
  float *da = nullptr, *db = nullptr, *dc = nullptr, *dmid = nullptr;
  if (cudaHostGetDevicePointer((void **)&da, a, 0) != cudaSuccess ||
      cudaHostGetDevicePointer((void **)&db, b, 0) != cudaSuccess ||
      cudaHostGetDevicePointer((void **)&dc, c, 0) != cudaSuccess ||
      cudaHostGetDevicePointer((void **)&dmid, c + n / 2, 0) != cudaSuccess || !da || !db || !dc || !dmid) {
    printf("cudaHostGetDevicePointer failed\n");
    return 1;
  }
  if (dmid != dc + n / 2) { printf("interior pointer maps to %p, want %p\n", (void *)dmid, (void *)(dc + n / 2)); ++bad; }
  add<<<(n + 255) / 256, 256>>>(da, db, dc, n);
  cudaDeviceSynchronize();
  for (int i = 0; i < n && bad < 10; ++i)
    if (c[i] != 1.5f * i) { printf("c[%d] = %g, want %g\n", i, c[i], 1.5f * i); ++bad; }
  // the kernel on the second half only, through the interior pointer
  for (int i = 0; i < n; ++i) c[i] = -1.f;
  add<<<(n / 2 + 255) / 256, 256>>>(da + n / 2, db + n / 2, dmid, n / 2);
  cudaDeviceSynchronize();
  for (int i = 0; i < n && bad < 10; ++i) {
    const float want = i < n / 2 ? -1.f : 1.5f * i;
    if (c[i] != want) { printf("half c[%d] = %g, want %g\n", i, c[i], want); ++bad; }
  }
  cudaHostUnregister(a);
  cudaHostUnregister(b);
  cudaHostUnregister(c);
  free(ua); free(ub); free(uc);
  printf(bad ? "FAILED\n" : "OK\n");
  return bad != 0;
}
