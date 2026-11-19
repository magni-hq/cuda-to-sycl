// Vector-type operators found the way CUDA finds them: the CUDA samples'
// helper_math.h (included from the samples, not part of the toolkit), and a
// program's own global operators for double3 called from inside its own
// namespace, which declares an operator of its own (so ordinary lookup stops
// there and only argument-dependent lookup reaches the global ones).
// (nvcc needs the samples' include directory for this test; the SYCL side
// checks the values itself.)
#include <helper_math.h>
#include <cstdio>
#include <cmath>

// the program's own operators for double3, in the global namespace
inline __host__ __device__ double3 operator+(const double3 &a, const double3 &b) {
  return make_double3(a.x + b.x, a.y + b.y, a.z + b.z);
}
inline __host__ __device__ double3 operator*(const double3 &a, const double3 &b) {
  return make_double3(a.x * b.x, a.y * b.y, a.z * b.z);
}

namespace sim {
struct Tag {};
inline __host__ __device__ Tag operator+(Tag, Tag) { return Tag{}; }   // hides the global ones
using real3 = double3;
struct Box {
  real3 size, inv;
  __host__ __device__ real3 wrap(real3 r) const { return r * inv + size; }
};
}  // namespace sim

__global__ void kernel(float3 *f, int2 *i, double3 *d, sim::Box box) {
  float3 v = f[0];
  f[1] = fminf(v, make_float3(2.f)) + normalize(make_float3(3.f, 0.f, 4.f)) * 5.f;
  f[2] = cross(make_float3(1, 0, 0), make_float3(0, 1, 0)) + clamp(v, 0.f, 1.f) + lerp(v, make_float3(0.f), 0.5f);
  i[0] = min(i[0], make_int2(1, 7)) + max(i[0], make_int2(3)) + clamp(i[0], 0, 4);
  d[0] = box.wrap(d[0]);
}

int main() {
  float3 hf[3] = {make_float3(4.f, -1.f, 0.5f), {}, {}};
  int2 hi = make_int2(2, 9);
  double3 hd = make_double3(1.0, 2.0, 3.0);
  sim::Box box{make_double3(10, 20, 30), make_double3(2, 3, 4)};
  float3 *f; int2 *i; double3 *d;
  cudaMalloc(&f, sizeof hf); cudaMalloc(&i, sizeof hi); cudaMalloc(&d, sizeof hd);
  cudaMemcpy(f, hf, sizeof hf, cudaMemcpyHostToDevice);
  cudaMemcpy(i, &hi, sizeof hi, cudaMemcpyHostToDevice);
  cudaMemcpy(d, &hd, sizeof hd, cudaMemcpyHostToDevice);
  kernel<<<1, 1>>>(f, i, d, box);
  cudaMemcpy(hf, f, sizeof hf, cudaMemcpyDeviceToHost);
  cudaMemcpy(&hi, i, sizeof hi, cudaMemcpyDeviceToHost);
  cudaMemcpy(&hd, d, sizeof hd, cudaMemcpyDeviceToHost);
  int fails = 0;
  auto near = [](float a, float b) { return std::fabs(a - b) < 1e-5f; };
  // fminf(v, 2) = (2, -1, 0.5) + normalize(3,0,4)*5 = (3, 0, 4)
  if (!near(hf[1].x, 5.f) || !near(hf[1].y, -1.f) || !near(hf[1].z, 4.5f)) ++fails;
  // cross = (0,0,1); clamp(v,0,1) = (1, 0, 0.5); lerp(v, 0, .5) = (2, -0.5, 0.25)
  if (!near(hf[2].x, 3.f) || !near(hf[2].y, -0.5f) || !near(hf[2].z, 1.75f)) ++fails;
  // min((2,9),(1,7)) = (1,7); max((2,9),3) = (3,9); clamp((2,9),0,4) = (2,4)
  if (hi.x != 6 || hi.y != 20) ++fails;
  // (1,2,3) * (2,3,4) + (10,20,30) = (12, 26, 42)
  if (hd.x != 12.0 || hd.y != 26.0 || hd.z != 42.0) ++fails;
  cudaFree(f); cudaFree(i); cudaFree(d);
  if (fails) { printf("FAIL %d\n", fails); return 1; }
  printf("OK\n");
  return 0;
}
