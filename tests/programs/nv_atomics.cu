// CUDA 12 '__nv_atomic_*' builtins with explicit memory order and scope, a
// CUDA_VERSION-guarded atomic helper (a float atomicMin built from a relaxed
// load and atomicCAS), and f-suffixed C math inside a template kernel.
// Synthetic reproduction of the bug classes "untranslated __nv_atomic_load_n
// behind a CUDA_VERSION guard" and "unqualified sqrtf in device code".
#include <cuda_runtime.h>
#include <cstdio>

__device__ float atomic_min_float(float *addr, float v) {
#if CUDA_VERSION >= 12000
  float old = __nv_atomic_load_n(addr, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
#else
  float old = *(volatile float *)addr;
#endif
  while (v < old) {
    int prev = atomicCAS((int *)addr, __float_as_int(old), __float_as_int(v));
    if (prev == __float_as_int(old)) break;
    old = __int_as_float(prev);
  }
  return old;
}

__global__ void ops(int *c, float *m, const float *x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  __nv_atomic_fetch_add(&c[0], 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
  __nv_atomic_add(&c[1], 2, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
  __nv_atomic_fetch_max(&c[2], i, __NV_ATOMIC_ACQ_REL, __NV_THREAD_SCOPE_DEVICE);
  __nv_atomic_fetch_min(&c[3], i, __NV_ATOMIC_SEQ_CST);
  __nv_atomic_fetch_or(&c[4], 1 << (i % 8), __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_BLOCK);
  int expected = i;
  __nv_atomic_compare_exchange_n(&c[5], &expected, i + 1, false, __NV_ATOMIC_ACQ_REL, __NV_ATOMIC_RELAXED,
                                 __NV_THREAD_SCOPE_DEVICE);   // c[5] counts 0..n
  atomic_min_float(m, x[i]);
  __nv_atomic_thread_fence(__NV_ATOMIC_SEQ_CST, __NV_THREAD_SCOPE_DEVICE);
}

__global__ void readback(int *c, int *out) {
  out[0] = __nv_atomic_load_n(&c[0], __NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_DEVICE);
  __nv_atomic_store_n(&c[6], 77, __NV_ATOMIC_RELEASE, __NV_THREAD_SCOPE_DEVICE);
  out[1] = __nv_atomic_exchange_n(&c[6], 5, __NV_ATOMIC_ACQ_REL, __NV_THREAD_SCOPE_DEVICE);
}

template <typename T>
__global__ void norms(const T *x, T *y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = sqrtf(x[i]) + expf(T(0));
}

int main() {
  const int n = 256;
  int hc[8] = {0, 0, -1, 1 << 30, 0, 0, 0, 0};
  float hx[n], hm = 1e30f;
  for (int i = 0; i < n; i++) hx[i] = (float)((i * 37) % 101) + 0.5f;
  int *c, *out;
  float *x, *m, *y;
  cudaMalloc(&c, sizeof(hc));
  cudaMalloc(&out, 2 * sizeof(int));
  cudaMalloc(&x, sizeof(hx));
  cudaMalloc(&y, sizeof(hx));
  cudaMalloc(&m, sizeof(float));
  cudaMemcpy(c, hc, sizeof(hc), cudaMemcpyHostToDevice);
  cudaMemcpy(x, hx, sizeof(hx), cudaMemcpyHostToDevice);
  cudaMemcpy(m, &hm, sizeof(float), cudaMemcpyHostToDevice);
  ops<<<n / 64, 64>>>(c, m, x, n);
  readback<<<1, 1>>>(c, out);
  norms<float><<<n / 64, 64>>>(x, y, n);
  int rc[8], ro[2];
  float ry[n];
  cudaMemcpy(rc, c, sizeof(rc), cudaMemcpyDeviceToHost);
  cudaMemcpy(ro, out, sizeof(ro), cudaMemcpyDeviceToHost);
  cudaMemcpy(&hm, m, sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(ry, y, sizeof(ry), cudaMemcpyDeviceToHost);
  float want_min = 1e30f;
  for (int i = 0; i < n; i++) want_min = hx[i] < want_min ? hx[i] : want_min;
  bool ok = rc[0] == n && rc[1] == 2 * n && rc[2] == n - 1 && rc[3] == 0 && rc[4] == 0xff &&
            rc[6] == 5 && ro[0] == n && ro[1] == 77 && hm == want_min && rc[5] >= 1 && rc[5] <= n;
  for (int i = 0; i < n; i++) {
    float want = sqrtf(hx[i]) + 1.0f;
    float d = ry[i] - want;
    ok &= (d < 1e-5f && d > -1e-5f);
  }
  if (!ok)
    printf("c=%d %d %d %d %x %d %d out=%d %d min=%g/%g\n", rc[0], rc[1], rc[2], rc[3], rc[4], rc[5], rc[6], ro[0],
           ro[1], hm, want_min);
  printf("%s\n", ok ? "OK" : "FAIL");
  return ok ? 0 : 1;
}
