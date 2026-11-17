// Kernels whose pointer parameters are all __restrict__ (the launch lambda gets
// [[intel::kernel_args_restrict]]) next to one that is not, with results
// checked on the host.  On NVPTX the restrict kernel's loads may use the
// read-only path (ld.global.nc); results must not change either way.
#include <cstdio>
#include <cuda_runtime.h>

__global__ void axpy_restrict(const float * __restrict__ x, const float * __restrict__ y,
                              float * __restrict__ out, float a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a * x[i] + y[i];
    }
}

// in-place: out aliases y, so this one must not be marked restrict
__global__ void axpy_inplace(const float *x, float *y, float a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}

int main() {
    const int n = 1000;
    float hx[n], hy[n], ho[n];
    for (int i = 0; i < n; ++i) {
        hx[i] = 0.5f * i;
        hy[i] = 1.0f - i;
    }
    float *x, *y, *o;
    cudaMalloc(&x, n * sizeof(float));
    cudaMalloc(&y, n * sizeof(float));
    cudaMalloc(&o, n * sizeof(float));
    cudaMemcpy(x, hx, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(y, hy, n * sizeof(float), cudaMemcpyHostToDevice);
    axpy_restrict<<<(n + 127) / 128, 128>>>(x, y, o, 2.0f, n);
    axpy_inplace<<<(n + 127) / 128, 128>>>(x, y, 3.0f, n);
    cudaMemcpy(ho, o, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hy, y, n * sizeof(float), cudaMemcpyDeviceToHost);
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        const float e1 = 2.0f * (0.5f * i) + (1.0f - i);
        const float e2 = 3.0f * (0.5f * i) + (1.0f - i);
        bad += ho[i] != e1 || hy[i] != e2;
    }
    cudaFree(x);
    cudaFree(y);
    cudaFree(o);
    printf(bad ? "FAIL %d\n" : "OK\n", bad);
    return bad != 0;
}
