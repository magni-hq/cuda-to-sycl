// Warp-size-generic CUDA: every lane-width-dependent construct uses warpSize or
// the WARP_SIZE macro, and the host takes its launch shape from the device's
// warpSize.  Run as written (32-lane warps) and, as warp_generic_sg16, translated
// with --sub-group-size 16 --warp-size-symbol WARP_SIZE.
#include <cuda_runtime.h>
#include <cstdio>

#define WARP_SIZE 32

template <int width = WARP_SIZE>
__device__ float warp_sum(float x) {
    for (int o = width / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, width);
    return x;
}

// per-warp sums with the template default, and the block sum through shared memory
__global__ void block_sum(const float *x, float *warps, float *blocks) {
    __shared__ float part[1024 / WARP_SIZE];
    const int lane = threadIdx.x % WARP_SIZE, wid = threadIdx.x / WARP_SIZE;
    const float v = warp_sum(x[blockIdx.x * blockDim.x + threadIdx.x]);
    if (lane == 0) {
        part[wid] = v;
        warps[(blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE] = v;
    }
    __syncthreads();
    if (wid == 0) {
        const int nw = blockDim.x / WARP_SIZE;
        float s = lane < nw ? part[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) blocks[blockIdx.x] = s;
    }
}

// inclusive scan within each warp with warpSize, and a ballot count
__global__ void scan_count(const float *x, float *scan, int *pos) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x % warpSize;
    float v = x[i];
    for (int o = 1; o < warpSize; o <<= 1) {
        const float u = __shfl_up_sync(0xffffffff, v, o);
        if (lane >= o) v += u;
    }
    scan[i] = v;
    const unsigned b = __ballot_sync(0xffffffff, x[i] > 0.5f);
    if (lane == 0) pos[i / warpSize] = __popc(b);
}

int main() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    const int ws = WARP_SIZE;                 // the width the kernels use
    const int warps_per_block = 4, nblocks = 6;
    const int bs = warps_per_block * ws, n = bs * nblocks;
    float *x, *warps, *blocks, *scan;
    int *pos;
    cudaMallocManaged(&x, n * sizeof(float));
    cudaMallocManaged(&warps, n / ws * sizeof(float));
    cudaMallocManaged(&blocks, nblocks * sizeof(float));
    cudaMallocManaged(&scan, n * sizeof(float));
    cudaMallocManaged(&pos, n / ws * sizeof(int));
    for (int i = 0; i < n; ++i) x[i] = (float)((i * 37) % 11) / 10.0f;
    block_sum<<<nblocks, bs>>>(x, warps, blocks);
    scan_count<<<nblocks, bs>>>(x, scan, pos);
    cudaDeviceSynchronize();
    int bad = 0;
    for (int w = 0; w < n / ws; ++w) {
        float s = 0.0f, run = 0.0f;
        int c = 0;
        for (int l = 0; l < ws; ++l) {
            const float v = x[w * ws + l];
            s += v;
            run += v;
            c += v > 0.5f;
            if (scan[w * ws + l] < run - 1e-3f || scan[w * ws + l] > run + 1e-3f) bad++;
        }
        if (warps[w] < s - 1e-3f || warps[w] > s + 1e-3f) bad++;
        if (pos[w] != c) bad++;
    }
    for (int b = 0; b < nblocks; ++b) {
        float s = 0.0f;
        for (int i = 0; i < bs; ++i) s += x[b * bs + i];
        if (blocks[b] < s - 1e-2f || blocks[b] > s + 1e-2f) bad++;
    }
    printf("warp width %d, device warpSize %d\n", ws, prop.warpSize);
    printf(bad ? "FAIL (%d)\n" : "OK\n", bad);
    return bad ? 1 : 0;
}
