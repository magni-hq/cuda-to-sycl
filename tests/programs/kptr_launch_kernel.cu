// Kernel pointers through cudaLaunchKernel: an 'auto' variable holding a
// template kernel instantiation (chosen in a template-dependent dispatcher),
// a by-value __grid_constant__ params struct and a scalar passed through a
// void* argument array, dynamic shared memory, cudaFuncSetAttribute and an
// occupancy query on the same pointer.
#include <cuda_runtime.h>
#include <cstdio>

struct Params {
  const float *in;
  float *out;
  int n;
  float scale;
};

struct Plus { static constexpr int bias = 1; };
struct Minus { static constexpr int bias = -1; };

template <typename T, int B, typename Variant>
__global__ void ReverseKernel(const __grid_constant__ Params params, int shift) {
  extern __shared__ float tile[];
  int base = blockIdx.x * B;
  int i = base + threadIdx.x;
  tile[threadIdx.x] = i < params.n ? params.in[i] : 0.f;
  __syncthreads();
  // reverse within the block through shared memory
  int j = base + (B - 1 - threadIdx.x);
  if (j < params.n) params.out[j] = (T)(tile[threadIdx.x] * params.scale + Variant::bias + shift);
}

template <typename Variant>
struct Traits { static constexpr int block = 64; };

template <typename T, typename Variant>
cudaError_t dispatch(Params params, int shift, cudaStream_t stream) {
  constexpr int B = Traits<Variant>::block;
  auto kernel = ReverseKernel<T, B, Variant>;
  size_t smem_size = B * sizeof(float);
  cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_size);
  if (e != cudaSuccess) return e;
  int nblocks_per_sm = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nblocks_per_sm, kernel, B, smem_size);
  if (nblocks_per_sm < 1) return cudaErrorInvalidConfiguration;
  dim3 nblks((params.n + B - 1) / B), nthrs(B);
  void *args[] = {(void *)&params, (void *)&shift};
  return cudaLaunchKernel((void *)kernel, nblks, nthrs, args, smem_size, stream);
}

int main() {
  const int n = 256;   // a multiple of the block size: each block reverses itself
  float h[n], *in, *out;
  for (int i = 0; i < n; ++i) h[i] = (float)i;
  cudaMalloc(&in, n * sizeof(float));
  cudaMalloc(&out, n * sizeof(float));
  cudaMemcpy(in, h, sizeof(h), cudaMemcpyHostToDevice);
  cudaStream_t stream;
  cudaStreamCreate(&stream);
  int bad = 0;
  for (int v = 0; v < 2; ++v) {
    Params p{in, out, n, 2.0f};
    cudaError_t e = v == 0 ? dispatch<float, Plus>(p, 10, stream) : dispatch<float, Minus>(p, 20, stream);
    if (e != cudaSuccess) { printf("launch error %d\n", (int)e); bad++; continue; }
    cudaStreamSynchronize(stream);
    cudaMemcpy(h, out, sizeof(h), cudaMemcpyDeviceToHost);
    for (int j = 0; j < n; ++j) {
      int i = (j / 64) * 64 + (63 - j % 64);
      float want = 2.0f * i + (v == 0 ? 1 + 10 : -1 + 20);
      if (h[j] != want) { if (bad < 5) printf("v=%d out[%d]=%f want %f\n", v, j, h[j], want); bad++; }
    }
  }
  // a pointer that is not a kernel is rejected
  int dummy;
  void *none[] = {(void *)&dummy};
  if (cudaLaunchKernel((void *)&dummy, dim3(1), dim3(1), none, 0, stream) == cudaSuccess) bad++;
  cudaStreamDestroy(stream);
  cudaFree(in);
  cudaFree(out);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
