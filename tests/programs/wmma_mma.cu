// nvcuda::wmma: m16n16k16 half and bfloat16 (A row-major, B col-major and
// row-major), accumulate over K = 64, element-wise alpha/beta on fragments,
// row- and column-major accumulator loads/stores, and an m32n8k16 shape.
#include <mma.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdio>
#include <vector>
using namespace nvcuda;

static int bad = 0;
static void check(const char *what, double got, double want, double tol = 1e-3) {
  if (!(std::fabs(got - want) <= tol * (1 + std::fabs(want)))) {
    if (bad < 20) printf("%s: %g vs %g\n", what, got, want);
    bad++;
  }
}

// D (16x16, row-major) = alpha * A (16xK row-major) * B (Kx16 col-major) + beta * C (col-major)
template <class T>
__global__ void gemm16(const T *a, const T *b, const float *c, float *d, int K, float alpha, float beta) {
  wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> fa;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::col_major> fb;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc, fc;
  wmma::fill_fragment(acc, 0.0f);
  for (int k = 0; k < K; k += 16) {
    wmma::load_matrix_sync(fa, a + k, K);
    wmma::load_matrix_sync(fb, b + k, K);
    wmma::mma_sync(acc, fa, fb, acc);
  }
  wmma::load_matrix_sync(fc, c, 16, wmma::mem_col_major);
  for (int i = 0; i < fc.num_elements; ++i) fc.x[i] = alpha * acc.x[i] + beta * fc.x[i];
  wmma::store_matrix_sync(d, fc, 16, wmma::mem_row_major);
}

// B row-major, shared-memory staging, column-major store
__global__ void gemm16_rowb(const half *a, const half *b, float *d) {
  __shared__ half sa[256], sb[256];
  for (int i = threadIdx.x; i < 256; i += 32) { sa[i] = a[i]; sb[i] = b[i]; }
  __syncthreads();
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 1.0f);
  wmma::load_matrix_sync(fa, sa, 16);
  wmma::load_matrix_sync(fb, sb, 16);
  wmma::mma_sync(acc, fa, fb, acc);
  wmma::store_matrix_sync(d, acc, 16, wmma::mem_col_major);
}

// m32n8k16: A 32x16 row-major, B 16x8 col-major, D 32x8 row-major
__global__ void gemm32x8(const half *a, const half *b, float *d) {
  wmma::fragment<wmma::matrix_a, 32, 8, 16, half, wmma::row_major> fa;
  wmma::fragment<wmma::matrix_b, 32, 8, 16, half, wmma::col_major> fb;
  wmma::fragment<wmma::accumulator, 32, 8, 16, float> acc;
  wmma::fill_fragment(acc, 0.0f);
  wmma::load_matrix_sync(fa, a, 16);
  wmma::load_matrix_sync(fb, b, 16);
  wmma::mma_sync(acc, fa, fb, acc);
  wmma::store_matrix_sync(d, acc, 8, wmma::mem_row_major);
}

template <class T>
static void run16(const char *name) {
  const int K = 64;
  std::vector<float> fa(16 * K), fb(16 * K), fc(256);
  std::vector<T> ha(16 * K), hb(16 * K);
  for (int i = 0; i < 16 * K; ++i) {
    ha[i] = T((float)((i * 7) % 13 - 6) * 0.25f);
    hb[i] = T((float)((i * 5) % 11 - 5) * 0.5f);
    fa[i] = (float)ha[i];
    fb[i] = (float)hb[i];
  }
  for (int i = 0; i < 256; ++i) fc[i] = (float)(i % 9) - 4.0f;
  T *da, *db;
  float *dc, *dd;
  cudaMalloc(&da, ha.size() * sizeof(T));
  cudaMalloc(&db, hb.size() * sizeof(T));
  cudaMalloc(&dc, 256 * sizeof(float));
  cudaMalloc(&dd, 256 * sizeof(float));
  cudaMemcpy(da, ha.data(), ha.size() * sizeof(T), cudaMemcpyHostToDevice);
  cudaMemcpy(db, hb.data(), hb.size() * sizeof(T), cudaMemcpyHostToDevice);
  cudaMemcpy(dc, fc.data(), 256 * sizeof(float), cudaMemcpyHostToDevice);
  gemm16<T><<<1, 32>>>(da, db, dc, dd, K, 1.5f, -0.5f);
  std::vector<float> got(256);
  cudaMemcpy(got.data(), dd, 256 * sizeof(float), cudaMemcpyDeviceToHost);
  for (int r = 0; r < 16; ++r)
    for (int c = 0; c < 16; ++c) {
      double s = 0;
      for (int k = 0; k < K; ++k) s += (double)fa[r * K + k] * fb[c * K + k];
      check(name, got[r * 16 + c], 1.5 * s - 0.5 * fc[c * 16 + r]);
    }
  cudaFree(da); cudaFree(db); cudaFree(dc); cudaFree(dd);
}

int main() {
  run16<half>("m16n16k16 half");
  run16<__nv_bfloat16>("m16n16k16 bf16");
  {
    std::vector<half> ha(256), hb(256);
    for (int i = 0; i < 256; ++i) { ha[i] = __float2half((float)(i % 7) - 3); hb[i] = __float2half((float)(i % 5) - 2); }
    half *da, *db;
    float *dd;
    cudaMalloc(&da, 512); cudaMalloc(&db, 512); cudaMalloc(&dd, 1024);
    cudaMemcpy(da, ha.data(), 512, cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb.data(), 512, cudaMemcpyHostToDevice);
    gemm16_rowb<<<1, 32>>>(da, db, dd);
    std::vector<float> got(256);
    cudaMemcpy(got.data(), dd, 1024, cudaMemcpyDeviceToHost);
    for (int r = 0; r < 16; ++r)
      for (int c = 0; c < 16; ++c) {
        double s = 1;
        for (int k = 0; k < 16; ++k) s += (double)__half2float(ha[r * 16 + k]) * __half2float(hb[k * 16 + c]);
        check("row-major B, col-major store", got[c * 16 + r], s);
      }
    cudaFree(da); cudaFree(db); cudaFree(dd);
  }
  {
    std::vector<half> ha(32 * 16), hb(16 * 8);
    for (int i = 0; i < 32 * 16; ++i) ha[i] = __float2half((float)((i * 3) % 7) - 3);
    for (int i = 0; i < 16 * 8; ++i) hb[i] = __float2half((float)((i * 5) % 9) - 4);
    half *da, *db;
    float *dd;
    cudaMalloc(&da, ha.size() * 2); cudaMalloc(&db, hb.size() * 2); cudaMalloc(&dd, 32 * 8 * 4);
    cudaMemcpy(da, ha.data(), ha.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice);
    gemm32x8<<<1, 32>>>(da, db, dd);
    std::vector<float> got(32 * 8);
    cudaMemcpy(got.data(), dd, got.size() * 4, cudaMemcpyDeviceToHost);
    for (int r = 0; r < 32; ++r)
      for (int c = 0; c < 8; ++c) {
        double s = 0;
        for (int k = 0; k < 16; ++k) s += (double)__half2float(ha[r * 16 + k]) * __half2float(hb[c * 16 + k]);
        check("m32n8k16", got[r * 8 + c], s);
      }
    cudaFree(da); cudaFree(db); cudaFree(dd);
  }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
