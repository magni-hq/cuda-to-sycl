// Launches deferred in by-copy lambdas (std::function), with dynamic shared
// memory and a stream; a kernel selector whose returns come from a
// function-like macro; a user type loaded through __ldg in a macro (nvcc
// accepts it through the user's overload under '#if defined(__CUDACC__)');
// an __align__'d extern shared array; index builtins in default arguments.
#include <cuda_runtime.h>
#include <cstdio>
#include <functional>

struct Q16 {
  unsigned short x;
  __host__ __device__ float f() const { return (float)x; }
};

#if defined(__CUDACC__)
__device__ inline Q16 __ldg(const Q16 *p) {
  Q16 r;
  r.x = __ldg(&p->x);
  return r;
}
#endif

#define LOAD(p) __ldg(p)

// execution-space qualifiers behind a macro
#define DEV_INLINE inline __attribute__((always_inline)) __device__

// index builtins as default arguments (evaluated in the calling thread),
// and the whole builtin as a dim3 value
DEV_INLINE void publish(float *buf, float v, const unsigned tx = threadIdx.x, const dim3 tid = threadIdx) {
  buf[tx] = v;
  __syncthreads();
  if (tid.x != tx || tid.y != 0) buf[tx] = -1.f;
}

template <int M>
__global__ void scale_smem(const Q16 *a, float *c, int n) {
  extern __shared__ __align__(sizeof(float)) char raw[];
  float *buf = reinterpret_cast<float *>(raw);
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  publish(buf, i < n ? LOAD(a + i).f() * M : 0.f);
  if (i < n) c[i] = buf[threadIdx.x];
}

__global__ void zero(float *c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = 0.f;
}

typedef void (*fp_k)(const Q16 *, float *, int);

fp_k pick(int m) {
#define SELECT(M)                  \
  if (m == M) {                    \
    return scale_smem<M>;          \
  }
  SELECT(1);
  SELECT(2);
  SELECT(3);
#undef SELECT
  return NULL;
}

int main() {
  const int n = 300, threads = 128;
  Q16 h[n];
  for (int i = 0; i < n; ++i) h[i].x = (unsigned short)(i % 17);
  Q16 *a;
  float *c;
  cudaMalloc(&a, sizeof(h));
  cudaMalloc(&c, n * sizeof(float));
  cudaMemcpy(a, h, sizeof(h), cudaMemcpyHostToDevice);
  cudaStream_t stream;
  cudaStreamCreate(&stream);
  const int smem = threads * sizeof(float);
  dim3 grid((n + threads - 1) / threads), block(threads);
  int bad = 0;
  float out[n];
  for (int m = 1; m <= 3; ++m) {
    std::function<void()> launch;
    if (m == 2) {
      launch = [=] { scale_smem<2><<<grid, block, smem, stream>>>(a, c, n); };
    } else if (m == 1) {
      // default stream: the launch uses the queue captured by copy (const)
      launch = [=] {
        zero<<<grid, block>>>(c, n);
        scale_smem<1><<<grid, block, smem>>>(a, c, n);
      };
    } else {
      fp_k k = pick(m);
      launch = [=] { k<<<grid, block, smem, stream>>>(a, c, n); };
    }
    launch();
    cudaStreamSynchronize(stream);
    cudaMemcpy(out, c, sizeof(out), cudaMemcpyDeviceToHost);
    for (int i = 0; i < n; ++i)
      if (out[i] != (float)(m * (i % 17))) {
        if (bad < 5) printf("m=%d c[%d]=%f\n", m, i, out[i]);
        bad++;
      }
  }
  if (pick(4) != NULL) bad++;
  cudaStreamDestroy(stream);
  cudaFree(a);
  cudaFree(c);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
