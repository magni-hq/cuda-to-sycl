// cudaLaunchKernelEx with a programmatic-stream-serialization (PDL) attribute:
// a direct call with dynamic shared memory and a stream, one through a
// variadic wrapper (ggml's ggml_cuda_kernel_launch pattern, PDL path and
// fallback), one returning its status, and the device-side PDL calls.
#include <cuda_runtime.h>
#include <cstdio>
#include <utility>

#define CHECK(x)                                                            \
  do {                                                                      \
    cudaError_t e_ = (x);                                                   \
    if (e_ != cudaSuccess) {                                                \
      printf("error %d at line %d\n", (int)e_, __LINE__);                   \
      return 1;                                                             \
    }                                                                       \
  } while (0)
#define CHECK_VOID(x) \
  if ((x) != cudaSuccess) printf("launch error at line %d\n", __LINE__)

// defined unconditionally, so the inlined wrapper copies keep the PDL path
#define USE_PDL

// reverses each block's slice through dynamic shared memory, then adds 'add'
__global__ void rev_add(const int *in, int *out, int add) {
  extern __shared__ int tmp[];
  cudaGridDependencySynchronize();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  tmp[threadIdx.x] = in[i];
  __syncthreads();
  cudaTriggerProgrammaticLaunchCompletion();
  out[i] = tmp[blockDim.x - 1 - threadIdx.x] + add;
}

template <typename T>
__global__ void scale(T *x, T f, int n) {
  cudaGridDependencySynchronize();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] *= f;
}

struct launch_params {
  dim3 grid;
  dim3 block;
  size_t smem;
  cudaStream_t stream;
};

struct pdl_config {
  cudaLaunchAttribute attr;
  cudaLaunchConfig_t cfg;
  pdl_config(const launch_params &p) {
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg = {};
    cfg.gridDim = p.grid;
    cfg.blockDim = p.block;
    cfg.dynamicSmemBytes = p.smem;
    cfg.stream = p.stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
  }
};

static bool use_pdl = true;

template <typename Kernel, typename... Args>
static void kernel_launch(Kernel kernel, const launch_params &lp, Args &&...args) {
#if defined(USE_PDL)
  if (use_pdl) {
    auto pc = pdl_config(lp);
    CHECK_VOID(cudaLaunchKernelEx(&pc.cfg, kernel, std::forward<Args>(args)...));
    return;
  }
#endif
  kernel<<<lp.grid, lp.block, lp.smem, lp.stream>>>(std::forward<Args>(args)...);
}

static cudaError_t launch_scale(float *x, float f, int n, cudaStream_t s) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((n + 63) / 64);
  cfg.blockDim = dim3(64);
  cfg.stream = s;
  return cudaLaunchKernelEx(&cfg, scale<float>, x, f, n);
}

int main() {
  const int B = 128, G = 4, N = B * G;
  int h_in[N], h_out[N];
  for (int i = 0; i < N; ++i) h_in[i] = i * 3;
  int *d_in, *d_out, *d_out2;
  float *d_f;
  cudaStream_t s;
  CHECK(cudaStreamCreate(&s));
  CHECK(cudaMalloc(&d_in, N * sizeof(int)));
  CHECK(cudaMalloc(&d_out, N * sizeof(int)));
  CHECK(cudaMalloc(&d_out2, N * sizeof(int)));
  CHECK(cudaMalloc(&d_f, N * sizeof(float)));
  CHECK(cudaMemcpy(d_in, h_in, sizeof(h_in), cudaMemcpyHostToDevice));

  // 1. direct call with a PDL attribute, dynamic shared memory and a stream
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(G);
  cfg.blockDim = dim3(B);
  cfg.dynamicSmemBytes = B * sizeof(int);
  cfg.stream = s;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  CHECK(cudaLaunchKernelEx(&cfg, rev_add, (const int *)d_in, d_out, 7));

  // 2. through the wrapper, both paths (dependent on d_out from launch 1)
  launch_params lp{dim3(G), dim3(B), B * sizeof(int), s};
  kernel_launch(rev_add, lp, (const int *)d_out, d_out2, 1);
  CHECK(cudaStreamSynchronize(s));
  CHECK(cudaMemcpy(h_out, d_out2, sizeof(h_out), cudaMemcpyDeviceToHost));
  int bad = 0;
  for (int i = 0; i < N; ++i)
    if (h_out[i] != h_in[i] + 8) ++bad;   // reversed twice, +7 +1
  use_pdl = false;
  kernel_launch(rev_add, lp, (const int *)d_in, d_out, 2);

  // 3. status-returning helper with a template kernel and no dynamic smem
  float h_f[N];
  for (int i = 0; i < N; ++i) h_f[i] = (float)i;
  CHECK(cudaMemcpyAsync(d_f, h_f, sizeof(h_f), cudaMemcpyHostToDevice, s));
  CHECK(launch_scale(d_f, 0.5f, N, s));
  CHECK(cudaStreamSynchronize(s));
  CHECK(cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(h_f, d_f, sizeof(h_f), cudaMemcpyDeviceToHost));
  for (int i = 0; i < N; ++i) {
    const int blk = i / B, t = i % B;
    if (h_out[i] != h_in[blk * B + B - 1 - t] + 2) ++bad;
    if (h_f[i] != 0.5f * (float)i) ++bad;
  }
  cudaFree(d_in);
  cudaFree(d_out);
  cudaFree(d_out2);
  cudaFree(d_f);
  cudaStreamDestroy(s);
  printf(bad ? "FAIL (%d)\n" : "OK\n", bad);
  return bad ? 1 : 0;
}
