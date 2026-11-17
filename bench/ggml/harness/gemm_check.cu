// cuBLAS GEMM check for cu2sycl/cublas.hpp: the GEMM shapes ggml issues
// (dst = src0^T * src1, column-major), run through cuBLAS natively and through
// the translated program.  Writes every result matrix to out.bin and prints
// time_us=<mean per call> for each case.
//   usage: gemm_check [iters]
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
  printf("cublas error %d at line %d\n", (int)s_, __LINE__); exit(1); } } while (0)

// c16: f16 output with CUBLAS_COMPUTE_16F (what ggml issues for quantized
// weights on fp16-capable GPUs); tn: OP_N x OP_T operands (generic loads)
struct Case { const char *name; int m, n, k, batch; bool f16; bool c16 = false; bool tn = false; };

int main(int argc, char **argv) {
  const int iters = argc > 1 ? atoi(argv[1]) : 20;
  const Case cases[] = {
      {"sgemm_2048", 2048, 512, 2048, 1, false},       // cublasSgemm (f32 weights)
      {"gemmex_f16_4096x512x4096", 4096, 512, 4096, 1, true},  // GemmEx f16 -> f32 (prefill matmul)
      {"gemmex_f16_4096x32x4096", 4096, 32, 4096, 1, true},    // small batch
      {"strided_f16_kq", 512, 128, 128, 32, true},      // GemmStridedBatchedEx (attention-like)
      {"qwen_qkv_f16out_896x512x896", 896, 512, 896, 1, true, true},     // Qwen2.5-0.5B prefill shapes
      {"qwen_ffn_up_f16out_4864x512x896", 4864, 512, 896, 1, true, true},
      {"qwen_ffn_down_f16out_896x512x4864", 896, 512, 4864, 1, true, true},
      {"tails_f16_130x70x40", 130, 70, 40, 1, true},   // partial tiles, k not a multiple of 8
      {"tn_f16_200x96x72", 200, 96, 72, 1, true, false, true},
  };
  cublasHandle_t h;
  CB(cublasCreate(&h));
  cudaStream_t s;
  cudaStreamCreate(&s);
  CB(cublasSetStream(h, s));
  FILE *out = fopen("out.bin", "wb");
  for (const Case &c : cases) {
    const size_t na = (size_t)c.k * c.m * c.batch, nb = (size_t)c.k * c.n * c.batch, nc = (size_t)c.m * c.n * c.batch;
    std::vector<float> A(na), B(nb);
    unsigned seed = 12345;
    for (auto &x : A) { seed = seed * 1664525u + 1013904223u; x = ((seed >> 9) & 0xffff) / 65536.0f - 0.5f; }
    for (auto &x : B) { seed = seed * 1664525u + 1013904223u; x = ((seed >> 9) & 0xffff) / 65536.0f - 0.5f; }
    void *dA, *dB;
    float *dC;
    const size_t es = c.f16 ? sizeof(__half) : sizeof(float);
    cudaMalloc(&dA, na * es);
    cudaMalloc(&dB, nb * es);
    cudaMalloc(&dC, nc * sizeof(float));
    __half *dC16 = (__half *)dC;
    if (c.f16) {
      std::vector<__half> Ah(na), Bh(nb);
      for (size_t i = 0; i < na; ++i) Ah[i] = __float2half(A[i]);
      for (size_t i = 0; i < nb; ++i) Bh[i] = __float2half(B[i]);
      cudaMemcpy(dA, Ah.data(), na * es, cudaMemcpyHostToDevice);
      cudaMemcpy(dB, Bh.data(), nb * es, cudaMemcpyHostToDevice);
    } else {
      cudaMemcpy(dA, A.data(), na * es, cudaMemcpyHostToDevice);
      cudaMemcpy(dB, B.data(), nb * es, cudaMemcpyHostToDevice);
    }
    const float one = 1.f, zero = 0.f;
    const __half one16 = __float2half(1.f), zero16 = __float2half(0.f);
    auto run = [&]() {
      if (c.c16)
        CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, c.m, c.n, c.k, &one16, dA, CUDA_R_16F, c.k, dB, CUDA_R_16F, c.k,
                        &zero16, dC16, CUDA_R_16F, c.m, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      else if (c.tn)  // op(A) = A (m x k, ld m), op(B) = B^T (B is n x k, ld n)
        CB(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_T, c.m, c.n, c.k, &one, dA, CUDA_R_16F, c.m, dB, CUDA_R_16F, c.n,
                        &zero, dC, CUDA_R_32F, c.m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      else if (!c.f16)
        CB(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, c.m, c.n, c.k, &one, (const float *)dA, c.k,
                       (const float *)dB, c.k, &zero, dC, c.m));
      else if (c.batch == 1)
        CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, c.m, c.n, c.k, &one, dA, CUDA_R_16F, c.k, dB, CUDA_R_16F, c.k,
                        &zero, dC, CUDA_R_32F, c.m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      else
        CB(cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, c.m, c.n, c.k, &one, dA, CUDA_R_16F, c.k,
                                      (long long)c.k * c.m, dB, CUDA_R_16F, c.k, (long long)c.k * c.n, &zero, dC,
                                      CUDA_R_32F, c.m, (long long)c.m * c.n, c.batch, CUBLAS_COMPUTE_32F,
                                      CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    };
    run();
    cudaStreamSynchronize(s);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) run();
    cudaStreamSynchronize(s);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    std::vector<float> C(nc);
    if (c.c16) {
      std::vector<__half> C16(nc);
      cudaMemcpy(C16.data(), dC16, nc * sizeof(__half), cudaMemcpyDeviceToHost);
      for (size_t i = 0; i < nc; ++i) C[i] = __half2float(C16[i]);
    } else {
      cudaMemcpy(C.data(), dC, nc * sizeof(float), cudaMemcpyDeviceToHost);
    }
    fwrite(C.data(), sizeof(float), nc, out);
    const double gflop = 2.0 * c.m * c.n * c.k * c.batch / 1e9;
    printf("%s time_us=%.1f tflops=%.2f\n", c.name, us, gflop / us * 1e3);
    cudaFree(dA); cudaFree(dB); cudaFree(dC);
  }
  fclose(out);
  CB(cublasDestroy(h));
  return 0;
}
