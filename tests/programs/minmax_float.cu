// CUDA's min/max on floating point are fminf/fmaxf: a NaN operand yields the
// other operand.  Checked through the rewritten calls (cu2sycl::min/max), the
// global overloads beside a namespaced template max (as CuTe has), and
// mixed-type integer calls.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>

namespace lib {
template <class A, class B>
__host__ __device__ A max(A const &a, B const &b) { return a < b ? b : a; }
}  // namespace lib

namespace user {
using namespace lib;
struct MaxOp {
  __device__ float operator()(float x, float y) const { return max(x, y); }  // ::max(float, float)
};
}  // namespace user

__global__ void k(const float *in, float *of, int *oi) {
  const float nan = in[0], one = in[1], two = in[2];
  of[0] = max(nan, one);
  of[1] = max(one, nan);
  of[2] = min(nan, two);
  of[3] = min(two, nan);
  of[4] = max(one, two);
  of[5] = min(one, two);
  of[6] = user::MaxOp()(nan, two);
  of[7] = user::MaxOp()(two, nan);
  double d = max((double)nan, 3.0);
  of[8] = (float)d;
  oi[0] = max(-3, 2u > 1 ? 4 : 0);
  oi[1] = min(7, 5);
}

int main() {
  float h_in[3] = {NAN, 1.f, 2.f};
  float *in, *of;
  int *oi;
  cudaMalloc(&in, sizeof(h_in));
  cudaMalloc(&of, 9 * sizeof(float));
  cudaMalloc(&oi, 2 * sizeof(int));
  cudaMemcpy(in, h_in, sizeof(h_in), cudaMemcpyHostToDevice);
  k<<<1, 1>>>(in, of, oi);
  float f[9];
  int i[2];
  cudaMemcpy(f, of, sizeof(f), cudaMemcpyDeviceToHost);
  cudaMemcpy(i, oi, sizeof(i), cudaMemcpyDeviceToHost);
  const float want[9] = {1.f, 1.f, 2.f, 2.f, 2.f, 1.f, 2.f, 2.f, 3.f};
  int bad = 0;
  for (int j = 0; j < 9; ++j)
    if (!(f[j] == want[j])) { printf("of[%d]=%f want %f\n", j, f[j], want[j]); bad++; }
  if (i[0] != 4 || i[1] != 5) { printf("oi=%d,%d\n", i[0], i[1]); bad++; }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
