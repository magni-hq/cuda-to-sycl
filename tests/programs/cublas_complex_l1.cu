// cuBLAS complex level 1 (Caxpy, Cscal, Csscal, Ccopy, Cswap, Cdotu, Cdotc,
// Zdotc, Scnrm2, Scasum, Icamax, Icamin), Srot / Srotg, and libcu++
// cuda::std functional objects and limits in device code.
#include <cublas_v2.h>
#include <cuComplex.h>
#include <cuda/std/functional>
#include <cuda/std/limits>
#include <cmath>
#include <complex>
#include <cstdio>

static int bad = 0;
static void check(const char *what, double got, double want, double tol = 1e-4) {
  if (!(std::fabs(got - want) <= tol * (1 + std::fabs(want)))) {
    if (bad < 20) printf("%s: %g vs %g\n", what, got, want);
    bad++;
  }
}

__global__ void stdk(int *o) {
  cuda::std::plus<int> p;
  o[threadIdx.x] = cuda::std::max(p((int)threadIdx.x, 3), 5) +(cuda::std::numeric_limits<short>::max() == 32767 ? 0 : 1000);
}

int main() {
  const int n = 6;
  std::complex<float> hx[n], hy[n];
  for (int i = 0; i < n; ++i) { hx[i] = {1.0f + i, 0.5f * i - 1}; hy[i] = {0.25f * i, 2.0f - i}; }
  cuComplex *dx, *dy, *dz;
  cudaMalloc(&dx, sizeof hx); cudaMalloc(&dy, sizeof hy); cudaMalloc(&dz, sizeof hx);
  cudaMemcpy(dx, hx, sizeof hx, cudaMemcpyHostToDevice);
  cudaMemcpy(dy, hy, sizeof hy, cudaMemcpyHostToDevice);
  cublasHandle_t h;
  cublasCreate(&h);

  cuComplex du, dc;
  cublasCdotu(h, n, dx, 1, dy, 1, &du);
  cublasCdotc(h, n, dx, 1, dy, 1, &dc);
  std::complex<double> ru = 0, rc = 0;
  for (int i = 0; i < n; ++i) {
    ru += std::complex<double>(hx[i]) * std::complex<double>(hy[i]);
    rc += std::conj(std::complex<double>(hx[i])) * std::complex<double>(hy[i]);
  }
  check("cdotu re", cuCrealf(du), ru.real()); check("cdotu im", cuCimagf(du), ru.imag());
  check("cdotc re", cuCrealf(dc), rc.real()); check("cdotc im", cuCimagf(dc), rc.imag());

  float nrm, asum;
  int imax, imin;
  cublasScnrm2(h, n, dx, 1, &nrm);
  cublasScasum(h, n, dx, 1, &asum);
  cublasIcamax(h, n, dx, 1, &imax);
  cublasIcamin(h, n, dx, 1, &imin);
  double rn = 0, ra = 0, bmx = -1, bmn = 1e30;
  int rmx = 0, rmn = 0;
  for (int i = 0; i < n; ++i) {
    rn += std::norm(std::complex<double>(hx[i]));
    const double m = std::fabs(hx[i].real()) + std::fabs(hx[i].imag());
    ra += m;
    if (m > bmx) { bmx = m; rmx = i + 1; }
    if (m < bmn) { bmn = m; rmn = i + 1; }
  }
  check("scnrm2", nrm, std::sqrt(rn)); check("scasum", asum, ra);
  check("icamax", imax, rmx); check("icamin", imin, rmn);

  // y = alpha x + y, then x *= beta (complex), x *= 2 (real), copy, swap
  const cuComplex alpha = make_cuComplex(0.5f, -1.0f), beta = make_cuComplex(0.0f, 1.0f);
  const float two = 2.0f;
  cublasCaxpy(h, n, &alpha, dx, 1, dy, 1);
  cublasCscal(h, n, &beta, dx, 1);
  cublasCsscal(h, n, &two, dx, 1);
  cublasCcopy(h, n, dx, 1, dz, 1);
  cublasCswap(h, n, dy, 1, dz, 1);          // dz = new y, dy = scaled x
  std::complex<float> gy[n], gz[n];
  cudaMemcpy(gy, dy, sizeof gy, cudaMemcpyDeviceToHost);
  cudaMemcpy(gz, dz, sizeof gz, cudaMemcpyDeviceToHost);
  const std::complex<float> a(0.5f, -1.0f), b(0.0f, 1.0f);
  for (int i = 0; i < n; ++i) {
    const std::complex<float> wy = a * hx[i] + hy[i], wx = 2.0f * (b * hx[i]);
    check("caxpy+swap re", gz[i].real(), wy.real()); check("caxpy+swap im", gz[i].imag(), wy.imag());
    check("cscal+csscal+copy+swap re", gy[i].real(), wx.real());
    check("cscal+csscal+copy+swap im", gy[i].imag(), wx.imag());
  }

  // double complex dotc
  std::complex<double> zx[3] = {{1, 2}, {3, -1}, {0, 1}}, zy[3] = {{2, 0}, {1, 1}, {-1, 3}};
  cuDoubleComplex *dzx, *dzy, zr;
  cudaMalloc(&dzx, sizeof zx); cudaMalloc(&dzy, sizeof zy);
  cudaMemcpy(dzx, zx, sizeof zx, cudaMemcpyHostToDevice);
  cudaMemcpy(dzy, zy, sizeof zy, cudaMemcpyHostToDevice);
  cublasZdotc(h, 3, dzx, 1, dzy, 1, &zr);
  std::complex<double> wz = 0;
  for (int i = 0; i < 3; ++i) wz += std::conj(zx[i]) * zy[i];
  check("zdotc re", cuCreal(zr), wz.real(), 1e-12); check("zdotc im", cuCimag(zr), wz.imag(), 1e-12);

  // rotg + rot
  float ra_ = 3, rb_ = 4, c, s;
  cublasSrotg(h, &ra_, &rb_, &c, &s);
  check("srotg r", ra_, 5); check("srotg c", c, 0.6); check("srotg s", s, 0.8);
  float hrx[4] = {1, 2, 3, 4}, hry[4] = {4, 3, 2, 1}, grx[4], gry[4];
  float *drx, *dry;
  cudaMalloc(&drx, sizeof hrx); cudaMalloc(&dry, sizeof hry);
  cudaMemcpy(drx, hrx, sizeof hrx, cudaMemcpyHostToDevice);
  cudaMemcpy(dry, hry, sizeof hry, cudaMemcpyHostToDevice);
  cublasSrot(h, 4, drx, 1, dry, 1, &c, &s);
  cudaMemcpy(grx, drx, sizeof grx, cudaMemcpyDeviceToHost);
  cudaMemcpy(gry, dry, sizeof gry, cudaMemcpyDeviceToHost);
  for (int i = 0; i < 4; ++i) {
    check("srot x", grx[i], c * hrx[i] + s * hry[i]);
    check("srot y", gry[i], c * hry[i] - s * hrx[i]);
  }

  // libcu++ in device code
  int *dk, hk[8];
  cudaMalloc(&dk, sizeof hk);
  stdk<<<1, 8>>>(dk);
  cudaMemcpy(hk, dk, sizeof hk, cudaMemcpyDeviceToHost);
  for (int i = 0; i < 8; ++i) check("cuda::std", hk[i], i + 3 > 5 ? i + 3 : 5);

  cublasDestroy(h);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
