// transpose: out[x][y] = in[y][x] via a padded shared-memory tile so that both
// global reads and global writes are coalesced and shared accesses avoid bank
// conflicts. Features: __shared__ float tile[TILE][TILE+1],
// dim3(TILE, BLOCK_ROWS) blocks where each thread moves TILE/BLOCK_ROWS elems.
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                      \
  do {                                                                        \
    cudaError_t err_ = (call);                                                \
    if (err_ != cudaSuccess) {                                                \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,        \
              __LINE__, cudaGetErrorString(err_));                            \
      exit(EXIT_FAILURE);                                                     \
    }                                                                         \
  } while (0)

#define TILE 32
#define BLOCK_ROWS 8

static const char* kName = "transpose";

struct Lcg {
  uint32_t s;
  explicit Lcg(uint32_t seed) : s(seed) {}
  float next() {
    s = s * 1664525u + 1013904223u;
    return (s >> 8) * (1.0f / 16777216.0f);
  }
};

// idata is height x width (row-major); odata is width x height.
__global__ void transpose(float* __restrict__ odata, const float* __restrict__ idata,
                          int width, int height) {
  __shared__ float tile[TILE][TILE + 1];

  int x = blockIdx.x * TILE + threadIdx.x;
  int y = blockIdx.y * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += BLOCK_ROWS)
    if (x < width && y + j < height)
      tile[threadIdx.y + j][threadIdx.x] = idata[(size_t)(y + j) * width + x];

  __syncthreads();

  x = blockIdx.y * TILE + threadIdx.x;  // swap block offsets
  y = blockIdx.x * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += BLOCK_ROWS)
    if (x < height && y + j < width)
      odata[(size_t)(y + j) * height + x] = tile[threadIdx.x][threadIdx.y + j];
}

static float median(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (n % 2) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char** argv) {
  int scale = argc > 1 ? atoi(argv[1]) : 1;
  if (scale < 1) scale = 1;
  const int width = 8192;
  const int height = 8192 * scale;
  const size_t n = (size_t)width * height;

  std::vector<float> h_in(n), h_out(n);
  Lcg rng(31337u);
  for (auto& v : h_in) v = rng.next();

  float *d_in, *d_out;
  CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), n * sizeof(float), cudaMemcpyHostToDevice));

  dim3 block(TILE, BLOCK_ROWS);
  dim3 grid((width + TILE - 1) / TILE, (height + TILE - 1) / TILE);

  for (int w = 0; w < 2; ++w) transpose<<<grid, block>>>(d_out, d_in, width, height);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> times;
  for (int it = 0; it < 10; ++it) {
    CUDA_CHECK(cudaEventRecord(start));
    transpose<<<grid, block>>>(d_out, d_in, width, height);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    times.push_back(ms);
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));

  size_t bad = 0;
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x)
      if (h_out[(size_t)x * height + y] != h_in[(size_t)y * width + x]) ++bad;

  printf("TIME_MS %s %.4f\n", kName, median(times));
  if (bad == 0)
    printf("RESULT %s PASS\n", kName);
  else
    printf("RESULT %s FAIL %zu_mismatches\n", kName, bad);

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));
  return bad == 0 ? 0 : 1;
}
