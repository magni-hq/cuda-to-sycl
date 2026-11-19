// plain host C++ that only uses the helper library
#include <mylib/check.h>
#include <mylib/kernels.h>
#include <vector>
int main() {
  pick_device();
  const int n = 1000;
  std::vector<complexf> h(n);
  for (int i = 0; i < n; ++i) h[i] = make_float2((float)i, 1.f);
  complexf *d;
  CHECK_CUDA(cudaMalloc(&d, n * sizeof(complexf)));
  CHECK_CUDA(cudaMemcpy(d, h.data(), n * sizeof(complexf), cudaMemcpyHostToDevice));
  cudaStream_t s;
  CHECK_CUDA(cudaStreamCreate(&s));
  GpuTimer t;
  t.start(s);
  scale_complex(d, n, 2.f, s);
  float ms = t.stop(s);
  CHECK_CUDA(cudaMemcpy(h.data(), d, n * sizeof(complexf), cudaMemcpyDeviceToHost));
  int bad = 0;
  for (int i = 0; i < n; ++i) if (h[i].x != 2.f * i || h[i].y != -2.f) ++bad;
  CHECK_CUDA(cudaStreamDestroy(s));
  CHECK_CUDA(cudaFree(d));
  if (bad || ms < 0.f) { printf("FAIL %d\n", bad); return 1; }
  printf("OK\n");
  return 0;
}
