// abs/fabs/fabsf in device code with known and template-dependent argument
// types: floating results must be IEEE fabs (-0.0 -> +0.0, NaN stays NaN),
// integer abs stays integer, fabs of an int is the double overload.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>

#define SCALE 2.0f

template <typename T>
__device__ T mag(T v) { return fabs(v) + abs(v) + std::fabs(v); }   // 3|v|

__global__ void k(const float *x, const double *y, const int *n, float *of, double *od, int *oi) {
  int i = threadIdx.x;
  of[i] = fabsf(SCALE * x[i]);                  // macro: type not visible to the translator
  of[8 + i] = abs(x[i]) + std::abs(x[i]);       // float abs
  of[16 + i] = mag(x[i]);
  od[i] = fabs(y[i]) + mag(y[i]);
  oi[i] = abs(n[i]) + mag(n[i]);
  od[8 + i] = fabs(n[i]);                       // double overload of an int
}

int main() {
  const float hx[8] = {-1.5f, 2.f, -0.f, 0.f, -1e30f, 3.25f, -7.f, NAN};
  const double hy[8] = {-1.5, 2., -0., 0., -1e300, 3.25, -7., -2.5};
  const int hn[8] = {-3, 4, 0, -1, 7, -8, 9, -10};
  float *x, *of;
  double *y, *od;
  int *n, *oi;
  cudaMalloc(&x, sizeof(hx));
  cudaMalloc(&y, sizeof(hy));
  cudaMalloc(&n, sizeof(hn));
  cudaMalloc(&of, 24 * sizeof(float));
  cudaMalloc(&od, 16 * sizeof(double));
  cudaMalloc(&oi, 8 * sizeof(int));
  cudaMemcpy(x, hx, sizeof(hx), cudaMemcpyHostToDevice);
  cudaMemcpy(y, hy, sizeof(hy), cudaMemcpyHostToDevice);
  cudaMemcpy(n, hn, sizeof(hn), cudaMemcpyHostToDevice);
  k<<<1, 8>>>(x, y, n, of, od, oi);
  float rf[24];
  double rd[16];
  int ri[8];
  cudaMemcpy(rf, of, sizeof(rf), cudaMemcpyDeviceToHost);
  cudaMemcpy(rd, od, sizeof(rd), cudaMemcpyDeviceToHost);
  cudaMemcpy(ri, oi, sizeof(ri), cudaMemcpyDeviceToHost);
  int bad = 0;
  auto same = [](float a, float b) { return std::memcmp(&a, &b, sizeof a) == 0 || (std::isnan(a) && std::isnan(b)); };
  for (int i = 0; i < 8; ++i) {
    const float a = std::fabs(hx[i]);
    if (!same(rf[i], std::fabs(2.0f * hx[i])) || !same(rf[8 + i], a + a) || !same(rf[16 + i], a + a + a)) {
      printf("float %d: %g %g %g\n", i, rf[i], rf[8 + i], rf[16 + i]);
      bad++;
    }
    if (std::isnan(rf[i]) && std::signbit(rf[i])) { printf("nan sign %d\n", i); bad++; }
    const double b = std::fabs(hy[i]);
    if (rd[i] != 4 * b || std::signbit(rd[i])) { printf("double %d: %g\n", i, rd[i]); bad++; }
    const int c = hn[i] < 0 ? -hn[i] : hn[i];
    if (ri[i] != 4 * c || rd[8 + i] != (double)c) { printf("int %d: %d %g\n", i, ri[i], rd[8 + i]); bad++; }
  }
  if (std::signbit(rf[2]) || std::signbit(rf[10])) { printf("-0 not cleared\n"); bad++; }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
