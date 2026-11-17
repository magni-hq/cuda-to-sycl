// A kernel pointer taken with '&Kernel<Traits, flag>' inside nested lambdas
// (BOOL_SWITCH-style dispatch macros), a by-value params struct, more than
// 48 KB of dynamic shared memory enabled with cudaFuncSetAttribute on the
// pointer, and a <<<>>> launch through it.
#include <cuda_runtime.h>
#include <cstdio>

#define BOOL_SWITCH(COND, CONST_NAME, ...)      \
  [&] {                                         \
    if (COND) {                                 \
      constexpr static bool CONST_NAME = true;  \
      return __VA_ARGS__();                     \
    } else {                                    \
      constexpr static bool CONST_NAME = false; \
      return __VA_ARGS__();                     \
    }                                           \
  }()

struct Params {
  const float *x;
  float *y;
  int n;
  int chunk;      // floats of shared memory each block uses
};

template <int kNThreads_>
struct Ktraits {
  static constexpr int kNThreads = kNThreads_;
};

template <typename KT, bool kNeg, bool kSquare>
__global__ void chunk_sum(const Params params) {
  extern __shared__ char smem_[];
  float *buf = reinterpret_cast<float *>(smem_);
  const int b = blockIdx.x;
  // stage a whole chunk (larger than 48 KB) in shared memory
  for (int i = threadIdx.x; i < params.chunk; i += KT::kNThreads) {
    float v = params.x[(b * params.chunk + i) % params.n];
    buf[i] = kSquare ? v * v : v;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float s = 0.f;
    for (int i = 0; i < params.chunk; ++i) s += buf[i];
    params.y[b] = kNeg ? -s : s;
  }
}

template <typename KT>
void launch(Params &params, bool neg, bool square, cudaStream_t stream) {
  BOOL_SWITCH(neg, kNeg, [&] {
    BOOL_SWITCH(square, kSquare, [&] {
      const int kSmemSize = params.chunk * (int)sizeof(float);
      dim3 grid(4);
      auto kernel = &chunk_sum<KT, kNeg, kSquare>;
      if (kSmemSize >= 48 * 1024) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemSize);
      }
      kernel<<<grid, KT::kNThreads, kSmemSize, stream>>>(params);
    });
  });
}

int main() {
  const int n = 1000;
  float hx[n], hy[4], *x, *y;
  for (int i = 0; i < n; ++i) hx[i] = (float)(i % 5);
  cudaMalloc(&x, n * sizeof(float));
  cudaMalloc(&y, 4 * sizeof(float));
  cudaMemcpy(x, hx, sizeof(hx), cudaMemcpyHostToDevice);
  cudaStream_t stream;
  cudaStreamCreate(&stream);
  Params params{x, y, n, 16 * 1024};   // 64 KB of shared memory per block
  int bad = 0;
  for (int c = 0; c < 4; ++c) {
    bool neg = c & 1, square = c & 2;
    launch<Ktraits<128>>(params, neg, square, stream);
    cudaStreamSynchronize(stream);
    cudaMemcpy(hy, y, sizeof(hy), cudaMemcpyDeviceToHost);
    for (int b = 0; b < 4; ++b) {
      double s = 0;
      for (int i = 0; i < params.chunk; ++i) {
        float v = hx[(b * params.chunk + i) % n];
        s += square ? v * v : v;
      }
      float want = (float)(neg ? -s : s);
      if (hy[b] != want) { if (bad < 5) printf("c=%d y[%d]=%f want %f\n", c, b, hy[b], want); bad++; }
    }
  }
  cudaStreamDestroy(stream);
  cudaFree(x);
  cudaFree(y);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
