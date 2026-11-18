// cudaLaunchKernelEx with a kernel template-id of several template arguments
// (the commas inside '<...>' do not split the call's arguments), next to
// arguments that are comparisons, and through a kernel pointer variable.
#include <cuda_runtime.h>
#include <cstdio>

struct Half { static constexpr float f = 0.5f; };

template <int EXPERTS, int VPT, typename SF>
__global__ void gating(const float *in, float *out, int n, bool flip) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = (flip ? -1.f : 1.f) * in[i] * EXPERTS * VPT * SF::f;
}

int main() {
  const int n = 300;
  float h[n], *in, *out;
  for (int i = 0; i < n; ++i) h[i] = (float)(i % 7);
  cudaMalloc(&in, n * sizeof(float));
  cudaMalloc(&out, n * sizeof(float));
  cudaMemcpy(in, h, sizeof(h), cudaMemcpyHostToDevice);
  cudaStream_t stream;
  cudaStreamCreate(&stream);
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3((n + 63) / 64);
  config.blockDim = dim3(64);
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attrs;
  config.numAttrs = 1;
  constexpr int EXPERTS = 4, VPT = 2;
  int a = 1, b = 2;
  int bad = 0;
  cudaError_t e = cudaLaunchKernelEx(&config, gating<EXPERTS, VPT, Half>, in, out, n, a > b);
  if (e != cudaSuccess) bad++;
  cudaStreamSynchronize(stream);
  cudaMemcpy(h, out, sizeof(h), cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; ++i)
    if (h[i] != 4.f * (i % 7)) { if (bad < 5) printf("out[%d]=%f\n", i, h[i]); bad++; }
  // the same through a pointer
  auto kern = gating<EXPERTS, 1, Half>;
  cudaLaunchKernelEx(&config, kern, in, out, n, a < b);
  cudaStreamSynchronize(stream);
  cudaMemcpy(h, out, sizeof(h), cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; ++i)
    if (h[i] != -2.f * (i % 7)) { if (bad < 10) printf("ptr out[%d]=%f\n", i, h[i]); bad++; }
  cudaStreamDestroy(stream);
  cudaFree(in);
  cudaFree(out);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
