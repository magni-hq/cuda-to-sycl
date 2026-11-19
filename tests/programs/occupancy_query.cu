// cudaOccupancyMaxActiveBlocksPerMultiprocessor must account for what the
// compiled kernel uses (static shared memory, registers under
// __launch_bounds__), not only the block size: ggml sizes its stream-K grids
// with it.  On an L4 (sm_89, 100 KB shared memory and 1536 threads per SM):
// big = 2, heavy = 1, light = 12.
#include <cstdio>
#include <cuda_runtime.h>

template <int N>
__global__ void big_smem(float *y) {
    __shared__ float s[N];
    s[threadIdx.x] = threadIdx.x;
    __syncthreads();
    y[blockIdx.x * blockDim.x + threadIdx.x] = s[(threadIdx.x + 1) % blockDim.x];
}

__global__ void __launch_bounds__(1024, 1) heavy(const float *x, float *y, int n) {
    float a[48];
#pragma unroll
    for (int i = 0; i < 48; ++i) a[i] = x[(threadIdx.x * 7 + i * 13) % n];
    float t = 0;
#pragma unroll
    for (int i = 0; i < 48; ++i) t += a[i] * a[(i * 5) % 48];
    y[blockIdx.x * blockDim.x + threadIdx.x] = t;
}

__global__ void light(float *y) { y[blockIdx.x * blockDim.x + threadIdx.x] = 1.0f; }

int main() {
    int big = 0, hv = 0, lt = 0, dyn = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&big, big_smem<10240>, 128, 0);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&hv, heavy, 1024, 0);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&lt, light, 128, 0);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&dyn, light, 128, 40 * 1024);
    // the kernels still launch and compute after being queried
    float *x, *y;
    cudaMalloc(&x, 4096 * sizeof(float));
    cudaMalloc(&y, 4 * 1024 * sizeof(float));
    cudaMemset(x, 0, 4096 * sizeof(float));
    big_smem<10240><<<4, 128>>>(y);
    float h[4 * 128];
    cudaMemcpy(h, y, sizeof(h), cudaMemcpyDeviceToHost);
    int bad = 0;
    for (int i = 0; i < 4 * 128; ++i) bad += h[i] != (float)((i % 128 + 1) % 128);
    heavy<<<4, 1024>>>(x, y, 4096);
    light<<<4, 128>>>(y);
    cudaDeviceSynchronize();
    bad += cudaGetLastError() != cudaSuccess;
    const bool sane = big >= 1 && hv >= 1 && lt >= big && dyn >= 1 && dyn <= lt;
    printf("%s big=%d heavy=%d light=%d light_40k=%d bad=%d\n", sane && !bad ? "OK" : "FAIL", big, hv, lt, dyn, bad);
    cudaFree(x);
    cudaFree(y);
    return sane && !bad ? 0 : 1;
}
