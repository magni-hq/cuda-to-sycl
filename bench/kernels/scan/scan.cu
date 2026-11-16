// scan: device-wide exclusive prefix sum of 32-bit unsigned integers.
// Pass 1 scans 1024-element tiles per block (4 items per thread, warp-shuffle
// based block scan) and writes per-block totals; the totals are scanned
// recursively; a final pass adds the scanned block offsets.
// Features: __shfl_up_sync, a __device__ helper that calls __syncthreads()
// and reads threadIdx, a __device__ function with its own __shared__ array.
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

#define BLOCK 256
#define ITEMS 4
#define TILE_ELEMS (BLOCK * ITEMS)

static const char* kName = "scan";

struct Lcg {
  uint32_t s;
  explicit Lcg(uint32_t seed) : s(seed) {}
  uint32_t nextu() {
    s = s * 1664525u + 1013904223u;
    return s;
  }
};

__device__ __forceinline__ unsigned warp_inclusive_scan(unsigned v) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    unsigned t = __shfl_up_sync(0xffffffff, v, offset);
    if (lane >= offset) v += t;
  }
  return v;
}

// Block-wide exclusive scan of one value per thread. Every thread of the
// block must call it. Returns the exclusive prefix; *total gets the block sum.
__device__ unsigned block_exclusive_scan(unsigned v, unsigned* total) {
  __shared__ unsigned warpSums[32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int numWarps = blockDim.x >> 5;

  unsigned inclusive = warp_inclusive_scan(v);
  if (lane == 31) warpSums[warp] = inclusive;
  __syncthreads();

  if (warp == 0) {
    unsigned s = (lane < numWarps) ? warpSums[lane] : 0u;
    warpSums[lane] = warp_inclusive_scan(s);
  }
  __syncthreads();

  unsigned warpPrefix = (warp > 0) ? warpSums[warp - 1] : 0u;
  *total = warpSums[numWarps - 1];
  __syncthreads();  // warpSums may be reused by a subsequent call
  return warpPrefix + inclusive - v;
}

__global__ void scan_blocks(const unsigned* __restrict__ in, unsigned* __restrict__ out,
                            unsigned* __restrict__ blockSums, size_t n) {
  __shared__ unsigned tile[TILE_ELEMS];
  const size_t base = (size_t)blockIdx.x * TILE_ELEMS;

#pragma unroll
  for (int k = 0; k < ITEMS; ++k) {  // coalesced load
    size_t g = base + k * BLOCK + threadIdx.x;
    tile[k * BLOCK + threadIdx.x] = (g < n) ? in[g] : 0u;
  }
  __syncthreads();

  unsigned local[ITEMS];
  unsigned sum = 0;
#pragma unroll
  for (int k = 0; k < ITEMS; ++k) {
    local[k] = tile[threadIdx.x * ITEMS + k];
    sum += local[k];
  }

  unsigned total;
  unsigned prefix = block_exclusive_scan(sum, &total);

#pragma unroll
  for (int k = 0; k < ITEMS; ++k) {
    tile[threadIdx.x * ITEMS + k] = prefix;
    prefix += local[k];
  }
  __syncthreads();

#pragma unroll
  for (int k = 0; k < ITEMS; ++k) {  // coalesced store
    size_t g = base + k * BLOCK + threadIdx.x;
    if (g < n) out[g] = tile[k * BLOCK + threadIdx.x];
  }
  if (blockSums != nullptr && threadIdx.x == 0) blockSums[blockIdx.x] = total;
}

__global__ void add_block_offsets(unsigned* __restrict__ data, const unsigned* __restrict__ offsets,
                                  size_t n) {
  const size_t base = (size_t)blockIdx.x * TILE_ELEMS;
  const unsigned off = offsets[blockIdx.x];
#pragma unroll
  for (int k = 0; k < ITEMS; ++k) {
    size_t g = base + k * BLOCK + threadIdx.x;
    if (g < n) data[g] += off;
  }
}

// bufs[level] holds {block sums, scanned block sums} for that recursion level.
static void scan_device(const unsigned* in, unsigned* out, size_t n,
                        const std::vector<unsigned*>& bufs, int level) {
  const size_t numBlocks = (n + TILE_ELEMS - 1) / TILE_ELEMS;
  if (numBlocks == 1) {
    scan_blocks<<<1, BLOCK>>>(in, out, nullptr, n);
    return;
  }
  unsigned* sums = bufs[2 * level];
  unsigned* sumsScanned = bufs[2 * level + 1];
  scan_blocks<<<(unsigned)numBlocks, BLOCK>>>(in, out, sums, n);
  scan_device(sums, sumsScanned, numBlocks, bufs, level + 1);
  add_block_offsets<<<(unsigned)numBlocks, BLOCK>>>(out, sumsScanned, n);
}

static float median(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (n % 2) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char** argv) {
  int scale = argc > 1 ? atoi(argv[1]) : 1;
  if (scale < 1) scale = 1;
  const size_t n = (size_t)(1u << 26) * scale;

  std::vector<unsigned> h_in(n), h_out(n);
  Lcg rng(55u);
  for (auto& v : h_in) v = (rng.nextu() >> 16) & 15u;

  unsigned *d_in, *d_out;
  CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(unsigned)));
  CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(unsigned)));
  CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), n * sizeof(unsigned), cudaMemcpyHostToDevice));

  std::vector<unsigned*> bufs;
  for (size_t m = n; m > TILE_ELEMS;) {
    m = (m + TILE_ELEMS - 1) / TILE_ELEMS;
    unsigned *a, *b;
    CUDA_CHECK(cudaMalloc(&a, m * sizeof(unsigned)));
    CUDA_CHECK(cudaMalloc(&b, m * sizeof(unsigned)));
    bufs.push_back(a);
    bufs.push_back(b);
  }

  for (int w = 0; w < 2; ++w) scan_device(d_in, d_out, n, bufs, 0);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> times;
  for (int it = 0; it < 10; ++it) {
    CUDA_CHECK(cudaEventRecord(start));
    scan_device(d_in, d_out, n, bufs, 0);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    times.push_back(ms);
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, n * sizeof(unsigned), cudaMemcpyDeviceToHost));

  size_t bad = 0, firstBad = 0;
  unsigned running = 0;
  for (size_t i = 0; i < n; ++i) {
    if (h_out[i] != running) {
      if (bad == 0) firstBad = i;
      ++bad;
    }
    running += h_in[i];
  }

  printf("TIME_MS %s %.4f\n", kName, median(times));
  if (bad == 0)
    printf("RESULT %s PASS\n", kName);
  else
    printf("RESULT %s FAIL %zu_mismatches_first_at_%zu\n", kName, bad, firstBad);

  for (auto p : bufs) CUDA_CHECK(cudaFree(p));
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_in));
  CUDA_CHECK(cudaFree(d_out));
  return bad == 0 ? 0 : 1;
}
