// cuda::std::visit over two variants in device code (pbrt-minus's Film::merge / add_splats),
// a class derived from a variant, and a member declared with its own class as qualifier
// ('Shape::Shape(...)' inside class Shape, which nvcc accepts).
#include <cstdio>
#include <cuda/std/variant>
#include <cuda_runtime.h>

struct Box {
  float w;
  __host__ __device__ float area() const { return w * w; }
};
struct Disk {
  float r;
  __host__ __device__ float area() const { return 3.0f * r * r; }
};

class Shape : public cuda::std::variant<Box, Disk> {
  using cuda::std::variant<Box, Disk>::variant;

 public:
  __host__ __device__ Shape::Shape(float side) : cuda::std::variant<Box, Disk>(Box{side}) {}
  __host__ __device__ float area() const {
    return cuda::std::visit([&](const auto &s) { return s.area(); }, *this);
  }
  __host__ __device__ float combined(const Shape &o) const {
    // the alternative pair decides the formula
    return cuda::std::visit([&](const auto &a, const auto &b) { return a.area() + 2.0f * b.area(); }, *this, o);
  }
};

__global__ void k(float *out) {
  int i = threadIdx.x;
  Shape a = (i & 1) ? Shape(Disk{float(i)}) : Shape(float(i));
  Shape b = (i & 2) ? Shape(Disk{1.0f}) : Shape(Box{2.0f});
  out[i] = a.combined(b) + a.area();
}

int main() {
  const int n = 8;
  float *d, h[n];
  cudaMalloc(&d, n * sizeof(float));
  k<<<1, n>>>(d);
  cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < n; ++i) {
    float a = (i & 1) ? 3.0f * i * i : float(i) * i;
    float b = (i & 2) ? 3.0f : 4.0f;
    float want = a + 2.0f * b + a;
    if (h[i] != want) {
      printf("%d: %g, expected %g\n", i, h[i], want);
      ++bad;
    }
  }
  cudaFree(d);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad != 0;
}
