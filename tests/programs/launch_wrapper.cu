// Kernels launched through generic launch wrappers (the ggml pattern): a
// variadic template wrapper forwarding its arguments, a PDL branch guarded by a
// macro only defined for new CUDA toolkits, a helper that takes the kernel as a
// function pointer and passes it on, a kernel picked by a ternary, a call
// inside a macro, a template kernel with static and dynamic shared memory, and
// a member argument of a non-copyable host object.
#include <cuda_runtime.h>
#include <cstdio>
#include <utility>

#if CUDART_VERSION >= 12030
#define USE_PDL
#endif

struct launch_params {
  dim3 block_nums;
  dim3 block_dims;
  size_t shmem;
  cudaStream_t stream;
  launch_params(const dim3 &g, const dim3 &b, size_t s, cudaStream_t q)
      : block_nums(g), block_dims(b), shmem(s), stream(q) {}
};

template <typename Kernel, typename... Args>
static void kernel_launch(Kernel kernel, const launch_params &lp, Args &&...args) {
#if defined(USE_PDL)
  if (lp.shmem == 12345) {
    cudaLaunchConfig_t cfg = {};
    cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
    return;
  }
#endif
  kernel<<<lp.block_nums, lp.block_dims, lp.shmem, lp.stream>>>(std::forward<Args>(args)...);
}

// block-wide sum of x[row, :] with static shared memory (B threads)
template <typename T, int B>
__global__ void row_sum(const T *x, T *out, int ncols) {
  __shared__ T buf[B];
  const int row = blockIdx.x;
  T s = 0;
  for (int c = threadIdx.x; c < ncols; c += B) s += x[row * ncols + c];
  buf[threadIdx.x] = s;
  __syncthreads();
  for (int o = B / 2; o > 0; o /= 2) {
    if (threadIdx.x < o) buf[threadIdx.x] += buf[threadIdx.x + o];
    __syncthreads();
  }
  if (threadIdx.x == 0) out[row] = buf[0];
}

// copies through dynamic shared memory
__global__ void via_dyn(const int *in, int *out) {
  extern __shared__ int tmp[];
  tmp[threadIdx.x] = in[blockIdx.x * blockDim.x + threadIdx.x];
  __syncthreads();
  out[blockIdx.x * blockDim.x + threadIdx.x] = tmp[blockDim.x - 1 - threadIdx.x] * 2;
}

template <bool neg>
__global__ void fill(int *a, int v) {
  a[blockIdx.y * gridDim.x * blockDim.x + blockIdx.x * blockDim.x + threadIdx.x] = neg ? -v : v;
}

typedef void (*fill_t)(int *, int);

// host helper taking the kernel as a function pointer
template <int BS>
static void launch_fill(fill_t k, int *a, int n, int v) {
  v = v + 1;  // modified parameter: must not touch the caller's variable
  const launch_params lp(dim3(n / BS / 2, 2), dim3(BS), 0, 0);
  kernel_launch(k, lp, a, v);
}

struct device_buffer {
  int *ptr = nullptr;
  device_buffer() = default;
  device_buffer(const device_buffer &) = delete;
  device_buffer &operator=(const device_buffer &) = delete;
};

#define SUM_ROWS(T, B)                                                  \
  {                                                                     \
    const launch_params lp(dim3(rows), dim3(B), 0, 0);                 \
    kernel_launch(row_sum<T, B>, lp, (const T *)x, (T *)sums, ncols);  \
  }

int main() {
  bool ok = true;
  const int rows = 6, ncols = 300;
  float *x, *sums;
  cudaMallocManaged(&x, rows * ncols * sizeof(float));
  cudaMallocManaged(&sums, rows * sizeof(float));
  for (int i = 0; i < rows * ncols; ++i) x[i] = (float)(i % 7);

  {
    const launch_params lp(dim3(rows), dim3(64), 0, 0);
    kernel_launch(row_sum<float, 64>, lp, (const float *)x, sums, ncols);
  }
  cudaDeviceSynchronize();
  for (int r = 0; r < rows; ++r) {
    float ref = 0;
    for (int c = 0; c < ncols; ++c) ref += x[r * ncols + c];
    if (sums[r] != ref) { ok = false; printf("row_sum<64> row %d: %f vs %f\n", r, sums[r], ref); }
  }

  for (int r = 0; r < rows; ++r) sums[r] = -1;
  SUM_ROWS(float, 128)
  cudaDeviceSynchronize();
  for (int r = 0; r < rows; ++r) {
    float ref = 0;
    for (int c = 0; c < ncols; ++c) ref += x[r * ncols + c];
    if (sums[r] != ref) { ok = false; printf("row_sum<128> row %d: %f vs %f\n", r, sums[r], ref); }
  }

  const int n = 256;
  int *in, *out;
  cudaMallocManaged(&in, n * sizeof(int));
  cudaMallocManaged(&out, n * sizeof(int));
  for (int i = 0; i < n; ++i) in[i] = i;
  device_buffer buf;
  buf.ptr = out;
  {
    const launch_params lp(dim3(n / 64), dim3(64), 64 * sizeof(int), 0);
    kernel_launch(via_dyn, lp, (const int *)in, buf.ptr);
  }
  cudaDeviceSynchronize();
  for (int i = 0; i < n; ++i) {
    int b = i / 64, t = i % 64;
    if (out[i] != in[b * 64 + 63 - t] * 2) { ok = false; printf("via_dyn %d: %d\n", i, out[i]); break; }
  }

  for (int pass = 0; pass < 2; ++pass) {
    const bool negate = pass == 1;
    int v = 7;
    auto k = negate ? fill<true> : fill<false>;
    launch_fill<32>(k, out, n, v);
    cudaDeviceSynchronize();
    if (v != 7) { ok = false; printf("caller variable modified\n"); }
    for (int i = 0; i < n; ++i)
      if (out[i] != (negate ? -8 : 8)) { ok = false; printf("fill pass %d [%d] = %d\n", pass, i, out[i]); break; }
  }

  cudaFree(x); cudaFree(sums); cudaFree(in); cudaFree(out);
  printf(ok ? "OK\n" : "FAIL\n");
  return ok ? 0 : 1;
}
