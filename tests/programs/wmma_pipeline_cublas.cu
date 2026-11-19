// A WMMA GEMM whose tiles are staged through a two-stage cuda::pipeline
// (block scope, every thread producer and consumer), the same GEMM with
// cooperative_groups::memcpy_async + cg::wait, a thread-scope pipeline, and
// cuBLAS (cublasGemmEx) as the reference — the mix of libraries tensor-core
// code tends to use.  Inputs are multiples of 1/2 in [-1, 1], so every
// product and every partial sum is exact in half/float: results are compared
// for equality.
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
#include <cublas_v2.h>
#include <cuda/pipeline>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdio>
#include <vector>

using namespace nvcuda;
namespace cg = cooperative_groups;

constexpr int M = 128, N = 96, K = 160;
constexpr int BM = 32, BN = 32, BK = 16, STAGES = 2;

// C (M x N, row-major) = A (M x K, row-major) * B (K x N, row-major); a block
// of 4 warps computes a 32 x 32 tile, one 16 x 16 fragment per warp
__global__ void gemm_pipeline(const half *A, const half *B, float *C) {
  __shared__ __align__(32) half As[STAGES][BM * BK];
  __shared__ __align__(32) half Bs[STAGES][BK * BN];
  __shared__ cuda::pipeline_shared_state<cuda::thread_scope_block, STAGES> state;
  cg::thread_block block = cg::this_thread_block();
  cuda::pipeline<cuda::thread_scope_block> pipe = cuda::make_pipeline(block, &state);
  const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
  const int warp = threadIdx.x / 32, wm = warp / 2, wn = warp % 2;

  auto load = [&](int stage, int k0) {
    pipe.producer_acquire();
    for (int r = 0; r < BM; ++r)
      cuda::memcpy_async(block, &As[stage][r * BK], &A[(bm + r) * K + k0], cuda::aligned_size_t<16>(BK * sizeof(half)),
                         pipe);
    for (int r = 0; r < BK; ++r)
      cuda::memcpy_async(block, &Bs[stage][r * BN], &B[(k0 + r) * N + bn], cuda::aligned_size_t<16>(BN * sizeof(half)),
                         pipe);
    pipe.producer_commit();
  };

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.f);
  const int tiles = K / BK;
  load(0, 0);
  for (int kt = 0; kt < tiles; ++kt) {
    if (kt + 1 < tiles) load((kt + 1) % STAGES, (kt + 1) * BK);
    pipe.consumer_wait();   // the oldest committed stage: tile kt
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
    wmma::load_matrix_sync(a, &As[kt % STAGES][wm * 16 * BK], BK);
    wmma::load_matrix_sync(b, &Bs[kt % STAGES][wn * 16], BN);
    wmma::mma_sync(acc, a, b, acc);
    pipe.consumer_release();
  }
  wmma::store_matrix_sync(&C[(bm + wm * 16) * N + bn + wn * 16], acc, N, wmma::mem_row_major);
}

// the same with cooperative_groups::memcpy_async and one stage
__global__ void gemm_cg_async(const half *A, const half *B, float *C) {
  __shared__ __align__(32) half As[BM * BK];
  __shared__ __align__(32) half Bs[BK * BN];
  cg::thread_block block = cg::this_thread_block();
  const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
  const int warp = threadIdx.x / 32, wm = warp / 2, wn = warp % 2;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.f);
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int r = 0; r < BM; ++r) cg::memcpy_async(block, &As[r * BK], &A[(bm + r) * K + k0], BK * sizeof(half));
    for (int r = 0; r < BK; ++r) cg::memcpy_async(block, &Bs[r * BN], (size_t)BN, &B[(k0 + r) * N + bn], (size_t)BN);
    cg::wait(block);
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
    wmma::load_matrix_sync(a, &As[wm * 16 * BK], BK);
    wmma::load_matrix_sync(b, &Bs[wn * 16], BN);
    wmma::mma_sync(acc, a, b, acc);
    block.sync();   // before the next tile overwrites the shared copies
  }
  wmma::store_matrix_sync(&C[(bm + wm * 16) * N + bn + wn * 16], acc, N, wmma::mem_row_major);
}

// thread-scope pipeline: each thread stages its own elements
__global__ void scale_thread_pipeline(const float *in, float *out, int n) {
  __shared__ float buf[256];
  cuda::pipeline<cuda::thread_scope_thread> pipe = cuda::make_pipeline();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  pipe.producer_acquire();
  if (i < n) cuda::memcpy_async(&buf[threadIdx.x], &in[i], sizeof(float), pipe);
  pipe.producer_commit();
  cuda::pipeline_consumer_wait_prior<0>(pipe);
  if (i < n) out[i] = 3.f * buf[threadIdx.x];
  pipe.consumer_release();
}

int main() {
  std::vector<half> hA(M * K), hB(K * N);
  std::vector<float> fA(M * K), fB(K * N), ref(M * N, 0.f);
  for (int i = 0; i < M * K; ++i) { fA[i] = ((i * 7 + 3) % 5 - 2) * 0.5f; hA[i] = __float2half(fA[i]); }
  for (int i = 0; i < K * N; ++i) { fB[i] = ((i * 3 + 1) % 5 - 2) * 0.5f; hB[i] = __float2half(fB[i]); }
  for (int m = 0; m < M; ++m)
    for (int k = 0; k < K; ++k)
      for (int n = 0; n < N; ++n) ref[m * N + n] += fA[m * K + k] * fB[k * N + n];

  half *dA, *dB;
  float *dC1, *dC2, *dC3;
  cudaMalloc(&dA, M * K * sizeof(half));
  cudaMalloc(&dB, K * N * sizeof(half));
  cudaMalloc(&dC1, M * N * sizeof(float));
  cudaMalloc(&dC2, M * N * sizeof(float));
  cudaMalloc(&dC3, M * N * sizeof(float));
  cudaMemcpy(dA, hA.data(), M * K * sizeof(half), cudaMemcpyHostToDevice);
  cudaMemcpy(dB, hB.data(), K * N * sizeof(half), cudaMemcpyHostToDevice);
  const dim3 grid(N / BN, M / BM), block(128);
  gemm_pipeline<<<grid, block>>>(dA, dB, dC1);
  gemm_cg_async<<<grid, block>>>(dA, dB, dC2);

  // cuBLAS (column-major): C^T = B^T A^T
  cublasHandle_t h;
  cublasCreate(&h);
  const float alpha = 1.f, beta = 0.f;
  cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, dB, CUDA_R_16F, N, dA, CUDA_R_16F, K,
                                   &beta, dC3, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
  cudaDeviceSynchronize();
  int fails = 0;
  if (st != CUBLAS_STATUS_SUCCESS) {
    printf("FAIL cublasGemmEx status %d\n", (int)st);
    ++fails;
  }
  std::vector<float> c1(M * N), c2(M * N), c3(M * N);
  cudaMemcpy(c1.data(), dC1, M * N * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(c2.data(), dC2, M * N * sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(c3.data(), dC3, M * N * sizeof(float), cudaMemcpyDeviceToHost);
  const char *names[3] = {"pipeline", "cg::memcpy_async", "cublasGemmEx"};
  const std::vector<float> *cs[3] = {&c1, &c2, &c3};
  for (int v = 0; v < 3; ++v)
    for (int i = 0; i < M * N; ++i)
      if ((*cs[v])[i] != ref[i]) {
        if (fails < 10) printf("FAIL %s at %d: %g, expected %g\n", names[v], i, (*cs[v])[i], ref[i]);
        ++fails;
      }

  const int n = 1000;
  std::vector<float> x(n), y(n);
  for (int i = 0; i < n; ++i) x[i] = (float)i;
  float *dx, *dy;
  cudaMalloc(&dx, n * sizeof(float));
  cudaMalloc(&dy, n * sizeof(float));
  cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice);
  scale_thread_pipeline<<<(n + 255) / 256, 256>>>(dx, dy, n);
  cudaMemcpy(y.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost);
  for (int i = 0; i < n; ++i)
    if (y[i] != 3.f * i) {
      if (fails < 20) printf("FAIL thread pipeline at %d: %g\n", i, y[i]);
      ++fails;
    }
  cublasDestroy(h);
  cudaFree(dA);
  cudaFree(dB);
  cudaFree(dC1);
  cudaFree(dC2);
  cudaFree(dC3);
  cudaFree(dx);
  cudaFree(dy);
  if (fails) return 1;
  printf("OK\n");
  return 0;
}
