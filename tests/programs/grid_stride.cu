// Grid-stride loops (1-D and 2-D) with a grid much smaller than the data.
#include <cuda_runtime.h>
#include <cstdio>

__global__ void saxpy(int n, float a, const float *x, float *y) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    y[i] = a * x[i] + y[i];
}

__global__ void fill2d(int *m, int w, int h) {
  for (int y = blockIdx.y * blockDim.y + threadIdx.y; y < h; y += blockDim.y * gridDim.y)
    for (int x = blockIdx.x * blockDim.x + threadIdx.x; x < w; x += blockDim.x * gridDim.x)
      m[y * w + x] += y * 1000 + x;
}

int main() {
  const int n = 10007;
  float *x, *y;
  cudaMalloc(&x, n * sizeof(float));
  cudaMalloc(&y, n * sizeof(float));
  float *hx = new float[n], *hy = new float[n];
  for (int i = 0; i < n; ++i) { hx[i] = i; hy[i] = 1; }
  cudaMemcpy(x, hx, n * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(y, hy, n * sizeof(float), cudaMemcpyHostToDevice);
  saxpy<<<3, 128>>>(n, 2.0f, x, y);
  cudaMemcpy(hy, y, n * sizeof(float), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < n; ++i)
    if (hy[i] != 2.0f * i + 1) { if (bad < 5) printf("y[%d]=%f\n", i, hy[i]); bad++; }
  const int w = 77, h = 45;
  int *m;
  cudaMalloc(&m, w * h * sizeof(int));
  cudaMemset(m, 0, w * h * sizeof(int));
  dim3 grid(2, 3), block(8, 4);
  fill2d<<<grid, block>>>(m, w, h);
  int *hm = new int[w * h];
  cudaMemcpy(hm, m, w * h * sizeof(int), cudaMemcpyDeviceToHost);
  for (int yy = 0; yy < h; ++yy)
    for (int xx = 0; xx < w; ++xx)
      if (hm[yy * w + xx] != yy * 1000 + xx) { if (bad < 10) printf("m[%d][%d]=%d\n", yy, xx, hm[yy * w + xx]); bad++; }
  delete[] hx; delete[] hy; delete[] hm;
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
