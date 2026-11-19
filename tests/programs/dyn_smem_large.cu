// Dynamic shared memory above the 48 KB default (opted in with
// cudaFuncSetAttribute) next to a static __shared__ array, read back through
// 16-byte vector loads: the window must be large, 16-byte aligned and placed
// after the static allocation.
#include <cstdio>
#include <cuda_runtime.h>

__global__ void k(float4 *out, int n4) {
    extern __shared__ float4 dyn[];
    __shared__ float stat[256];
    stat[threadIdx.x] = 1000.0f + threadIdx.x;
    for (int i = threadIdx.x; i < n4; i += blockDim.x)
        dyn[i] = make_float4(4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3);
    __syncthreads();
    float4 acc = make_float4(0, 0, 0, 0);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        const float4 v = dyn[n4 - 1 - i];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    acc.x += stat[(threadIdx.x + 1) % 256];
    out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}

int main() {
    const int bytes = 64 * 1024, n4 = bytes / 16, nt = 256, nb = 4;
    if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
        printf("FAIL attribute\n");
        return 1;
    }
    float4 *d;
    cudaMalloc(&d, nb * nt * sizeof(float4));
    k<<<nb, nt, bytes>>>(d, n4);
    float4 h[nb * nt];
    cudaMemcpy(h, d, sizeof(h), cudaMemcpyDeviceToHost);
    int bad = cudaGetLastError() != cudaSuccess;
    for (int b = 0; b < nb; ++b)
        for (int t = 0; t < nt; ++t) {
            float e[4] = {0, 0, 0, 0};
            for (int i = t; i < n4; i += nt)
                for (int c = 0; c < 4; ++c) e[c] += 4 * (n4 - 1 - i) + c;
            e[0] += 1000.0f + (t + 1) % 256;
            const float4 g = h[b * nt + t];
            bad += g.x != e[0] || g.y != e[1] || g.z != e[2] || g.w != e[3];
        }
    cudaFree(d);
    printf(bad ? "FAIL %d\n" : "OK\n", bad);
    return bad ? 1 : 0;
}
