// cusparseAxpby: y = alpha * x + beta * y with a sparse x (float and double).
#include <cusparse.h>
#include <cmath>
#include <cstdio>

template <class T>
static int run(cudaDataType dt) {
  const int n = 20, nnz = 5;
  int hi[nnz] = {0, 3, 7, 12, 19};
  T hx[nnz] = {1, 2, 3, 4, 5}, hy[n];
  for (int i = 0; i < n; ++i) hy[i] = (T)(i + 1);
  int *di;
  T *dx, *dy;
  cudaMalloc(&di, sizeof hi); cudaMalloc(&dx, sizeof hx); cudaMalloc(&dy, sizeof hy);
  cudaMemcpy(di, hi, sizeof hi, cudaMemcpyHostToDevice);
  cudaMemcpy(dx, hx, sizeof hx, cudaMemcpyHostToDevice);
  cudaMemcpy(dy, hy, sizeof hy, cudaMemcpyHostToDevice);
  cusparseHandle_t h;
  cusparseCreate(&h);
  cusparseSpVecDescr_t vx;
  cusparseDnVecDescr_t vy;
  cusparseCreateSpVec(&vx, n, nnz, di, dx, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_BASE_ZERO, dt);
  cusparseCreateDnVec(&vy, n, dy, dt);
  const T alpha = 2, beta = 0.5;
  cusparseAxpby(h, &alpha, vx, &beta, vy);
  T got[n];
  cudaMemcpy(got, dy, sizeof got, cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < n; ++i) {
    T want = beta * hy[i];
    for (int k = 0; k < nnz; ++k) if (hi[k] == i) want += alpha * hx[k];
    if (std::fabs((double)(got[i] - want)) > 1e-6) { printf("y[%d] = %g vs %g\n", i, (double)got[i], (double)want); bad++; }
  }
  cusparseDestroySpVec(vx);
  cusparseDestroyDnVec(vy);
  cusparseDestroy(h);
  return bad;
}

int main() {
  const int bad = run<float>(CUDA_R_32F) + run<double>(CUDA_R_64F);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
