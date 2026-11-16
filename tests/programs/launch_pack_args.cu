// Pack-expansion kernel arguments that read host data (the ggml binbcast
// pattern): '(const int *) srcs[I]->data...' must be evaluated on the host at
// launch, like every CUDA kernel argument, and unpacked in the kernel.  Also
// a launch with an empty pack and one through a plain parameter pack.
#include <cuda_runtime.h>
#include <cstdio>
#include <utility>

struct tensor {
  int *data;
  int scale;
};

template <typename... P>
__global__ void sum_k(int *out, int n, P... ps) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int s = 1000;
  ((s += ps[i]), ...);
  out[i] = s;
}

template <typename... S>
__global__ void scaled(int *out, int n, S... scales) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = (scales * ... * 1) + i;
}

template <int... I>
static void launch_sum(int *out, int n, tensor *const *srcs, std::integer_sequence<int, I...>) {
  sum_k<<<(n + 63) / 64, 64>>>(out, n, (const int *)srcs[I]->data...);
}

template <typename... Args>
static void launch_scaled(int *out, int n, Args... args) {
  scaled<<<(n + 63) / 64, 64>>>(out, n, args...);
}

template <int... I>
static void launch_scales(int *out, int n, tensor *const *srcs, std::integer_sequence<int, I...>) {
  scaled<<<(n + 63) / 64, 64>>>(out, n, srcs[I]->scale...);
}

int main() {
  bool ok = true;
  const int n = 200;
  // host-side tensor structs (plain new: not device-accessible in CUDA)
  tensor *t[3];
  for (int k = 0; k < 3; ++k) {
    t[k] = new tensor;
    cudaMallocManaged(&t[k]->data, n * sizeof(int));
    t[k]->scale = k + 2;
    for (int i = 0; i < n; ++i) t[k]->data[i] = (k + 1) * i;
  }
  int *out;
  cudaMallocManaged(&out, n * sizeof(int));

  launch_sum(out, n, t, std::make_integer_sequence<int, 3>{});
  cudaDeviceSynchronize();
  for (int i = 0; i < n; ++i)
    if (out[i] != 1000 + 6 * i) { ok = false; printf("sum3[%d] = %d\n", i, out[i]); break; }

  launch_sum(out, n, t, std::make_integer_sequence<int, 0>{});
  cudaDeviceSynchronize();
  for (int i = 0; i < n; ++i)
    if (out[i] != 1000) { ok = false; printf("sum0[%d] = %d\n", i, out[i]); break; }

  launch_scaled(out, n, 3, 5);
  cudaDeviceSynchronize();
  for (int i = 0; i < n; ++i)
    if (out[i] != 15 + i) { ok = false; printf("scaled[%d] = %d\n", i, out[i]); break; }

  launch_scales(out, n, t, std::make_integer_sequence<int, 3>{});
  cudaDeviceSynchronize();
  for (int i = 0; i < n; ++i)
    if (out[i] != 24 + i) { ok = false; printf("scales[%d] = %d\n", i, out[i]); break; }

  for (int k = 0; k < 3; ++k) { cudaFree(t[k]->data); delete t[k]; }
  cudaFree(out);
  printf(ok ? "OK\n" : "FAIL\n");
  return ok ? 0 : 1;
}
