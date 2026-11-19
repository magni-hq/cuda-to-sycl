// fp16 subnormals survive half arithmetic and half->float conversion, as in
// CUDA (nvcc's --ftz=true flushes only float denormals).  Quantized LLM
// weights store fp16 block scales below 2^-14; a flush there zeroes whole
// blocks (Llama-3.1-8B Q4_K_M under clang -fgpu-flush-denormals-to-zero).
#include <cmath>
#include <cstdio>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void k(const __half2 *a, const __half2 *b, float *out) {
    const int i = threadIdx.x;
    const __half2 p = __hmul2(a[i], b[i]);          // subnormal * 2^k stays subnormal
    const float2 f = __half22float2(p);
    out[4 * i + 0] = f.x;
    out[4 * i + 1] = f.y;
    out[4 * i + 2] = __half2float(__low2half(a[i]));  // conversion of a subnormal input
    out[4 * i + 3] = __half2float(__hmul(__high2half(a[i]), __float2half(1.0f)));
}

int main() {
    const int n = 32;
    __half2 ha[n], hb[n];
    float want[4 * n];
    for (int i = 0; i < n; ++i) {
        const float x = std::ldexp(1.0f, -24 + (i % 10));  // 2^-24 .. 2^-15: all fp16 subnormals
        const float y = std::ldexp(1.0f, -20 + (i % 5));
        ha[i] = __floats2half2_rn(x, y);
        hb[i] = __floats2half2_rn(2.0f, 4.0f);
        want[4 * i + 0] = x * 2.0f;
        want[4 * i + 1] = y * 4.0f;
        want[4 * i + 2] = x;
        want[4 * i + 3] = y;
    }
    __half2 *da, *db;
    float *dout;
    cudaMalloc(&da, sizeof(ha));
    cudaMalloc(&db, sizeof(hb));
    cudaMalloc(&dout, sizeof(want));
    cudaMemcpy(da, ha, sizeof(ha), cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb, sizeof(hb), cudaMemcpyHostToDevice);
    k<<<1, n>>>(da, db, dout);
    float got[4 * n];
    cudaMemcpy(got, dout, sizeof(got), cudaMemcpyDeviceToHost);
    int bad = 0;
    for (int i = 0; i < 4 * n; ++i)
        if (got[i] != want[i]) {
            if (bad < 4) printf("index %d: got %g want %g\n", i, got[i], want[i]);
            ++bad;
        }
    cudaFree(da);
    cudaFree(db);
    cudaFree(dout);
    printf(bad ? "FAIL %d\n" : "OK\n", bad);
    return bad ? 1 : 0;
}
