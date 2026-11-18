// __launch_bounds__(maxThreads, minBlocks) on a kernel that would otherwise use
// many registers: the translation must keep the result and, on NVIDIA, cap the
// registers as ptxas does for nvcc (.maxntid 256 / .minnctapersm 4 -> 64).
#include <cstdio>
#include <cuda_runtime.h>

template <int NT, int OCC>
__global__ void __launch_bounds__(NT, OCC) heavy(const float * __restrict__ x, float * __restrict__ y, int n) {
    float a[96];
#pragma unroll
    for (int i = 0; i < 96; ++i) a[i] = x[(threadIdx.x * 97 + i * 31) % n];
    float s[24] = {0};
#pragma unroll
    for (int r = 0; r < 24; ++r) {
#pragma unroll
        for (int i = 0; i < 96; ++i) s[r] += a[i] * a[(i * 5 + r * 3) % 96];
    }
    float tot = 0;
#pragma unroll
    for (int r = 0; r < 24; ++r) tot += s[r];
    y[blockIdx.x * NT + threadIdx.x] = tot;
}

int main() {
    const int n = 4096, blocks = 8;
    float *hx = new float[n], *hy = new float[blocks * 256];
    for (int i = 0; i < n; ++i) hx[i] = (i % 7) * 0.125f;
    float *x, *y;
    cudaMalloc(&x, n * sizeof(float));
    cudaMalloc(&y, blocks * 256 * sizeof(float));
    cudaMemcpy(x, hx, n * sizeof(float), cudaMemcpyHostToDevice);
    heavy<256, 4><<<blocks, 256>>>(x, y, n);
    cudaMemcpy(hy, y, blocks * 256 * sizeof(float), cudaMemcpyDeviceToHost);
    int bad = 0;
    for (int b = 0; b < blocks; ++b) {
        for (int t = 0; t < 256; t += 37) {
            float a[96], tot = 0;
            for (int i = 0; i < 96; ++i) a[i] = hx[(t * 97 + i * 31) % n];
            for (int r = 0; r < 24; ++r) {
                float s = 0;
                for (int i = 0; i < 96; ++i) s += a[i] * a[(i * 5 + r * 3) % 96];
                tot += s;
            }
            const float got = hy[b * 256 + t];
            bad += (got - tot) * (got - tot) > 1e-4f * (1.0f + tot * tot);
        }
    }
    cudaFree(x);
    cudaFree(y);
    printf(bad ? "FAIL %d\n" : "OK\n", bad);
    return bad != 0;
}
