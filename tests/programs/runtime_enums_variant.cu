// Runtime enumerations kept in variables and template parameters, and
// cuda::std::visit on a variant inside a kernel (no exceptions in kernels).
#include <cuda/std/variant>
#include <cstdio>

template <enum cudaFuncCache C = cudaFuncCachePreferNone>
struct CacheTraits { static constexpr int value = (int)C; };

struct Circle { float r; __host__ __device__ float area() const { return 3.f * r * r; } };
struct Square { float s; __host__ __device__ float area() const { return s * s; } };
using Shape = cuda::std::variant<Circle, Square>;

__global__ void areas(const Shape *in, float *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = cuda::std::visit([](const auto &s) { return s.area(); }, in[i]);
}

// CUDA integer min/max in a macro body (left as written by the translator)
#define CLAMP_ID(t, n) (umin((unsigned)(t), (n)) + (unsigned)llmax((long long)(t) - 60, 0LL))
__global__ void ids(unsigned *o, unsigned n) { o[threadIdx.x] = CLAMP_ID(threadIdx.x, n); }

int main() {
  int fails = 0;
  enum cudaFuncCache c = cudaFuncCachePreferL1;
  if (CacheTraits<>::value != 0 || CacheTraits<cudaFuncCachePreferShared>::value != 1 || (int)c != 2) ++fails;
  cudaSharedMemConfig sc = cudaSharedMemBankSizeEightByte;
  if ((int)sc != 2) ++fails;
  cudaFuncSetCacheConfig(areas, c);

  const int n = 64;
  Shape h[n];
  for (int i = 0; i < n; ++i) h[i] = (i % 2) ? Shape(Square{(float)i}) : Shape(Circle{(float)i});
  Shape *d;
  float *o;
  cudaMalloc(&d, sizeof h);
  cudaMalloc(&o, n * sizeof(float));
  cudaMemcpy(d, h, sizeof h, cudaMemcpyHostToDevice);
  areas<<<1, n>>>(d, o, n);
  float r[n];
  cudaMemcpy(r, o, sizeof r, cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; ++i) {
    const float want = (i % 2) ? (float)i * i : 3.f * i * i;
    if (r[i] != want) { if (fails < 5) printf("FAIL %d: %g vs %g\n", i, r[i], want); ++fails; }
  }
  unsigned *u;
  cudaMalloc(&u, 64 * sizeof(unsigned));
  ids<<<1, 64>>>(u, 40u);
  unsigned hu[64];
  cudaMemcpy(hu, u, sizeof hu, cudaMemcpyDeviceToHost);
  for (unsigned t = 0; t < 64; ++t)
    if (hu[t] != (t < 40u ? t : 40u) + (t > 60u ? t - 60u : 0u)) { printf("FAIL ids %u: %u\n", t, hu[t]); ++fails; }
  cudaFree(u);
  cudaFree(d);
  cudaFree(o);
  if (fails) return 1;
  printf("OK\n");
  return 0;
}
