// atomics_misc: a grab-bag of atomic idioms found in real CUDA code.
//  * stats_kernel: grid-wide float max (atomicCAS loop), int min/max
//    (atomicMin/atomicMax), double sum (atomicAdd on double), predicate count
//    with __ballot_sync + __popc, and a "last block done" detection with
//    atomicSub + atomicExch.
//  * bucket_kernel: per-element atomics into 4096 buckets (int min/max and
//    float max via CAS) -- high atomic throughput with real contention.
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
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

#define NUM_BUCKETS 4096
#define THREADS 256

static const char* kName = "atomics_misc";

struct Stats {
  float fmax;
  int imin;
  int imax;
  double dsum;
  unsigned int count;
  unsigned int blocksLeft;
  int done;
};

struct Lcg {
  uint32_t s;
  explicit Lcg(uint32_t seed) : s(seed) {}
  uint32_t nextu() {
    s = s * 1664525u + 1013904223u;
    return s;
  }
  float next() { return (nextu() >> 8) * (1.0f / 16777216.0f); }
};

__device__ float atomicMaxFloat(float* addr, float val) {
  int* addrAsInt = (int*)addr;
  int old = *addrAsInt, assumed;
  do {
    assumed = old;
    if (__int_as_float(assumed) >= val) break;
    old = atomicCAS(addrAsInt, assumed, __float_as_int(val));
  } while (assumed != old);
  return __int_as_float(old);
}

__device__ __forceinline__ double atomicAddDouble(double* addr, double val) {
#if __CUDA_ARCH__ >= 600
  return atomicAdd(addr, val);
#else
  unsigned long long* a = (unsigned long long*)addr;
  unsigned long long old = *a, assumed;
  do {
    assumed = old;
    old = atomicCAS(a, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
  } while (assumed != old);
  return __longlong_as_double(old);
#endif
}

__global__ void reset_kernel(int* bmin, int* bmax, float* bfmax, Stats* st, unsigned numBlocks) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < NUM_BUCKETS) {
    bmin[i] = INT_MAX;
    bmax[i] = INT_MIN;
    bfmax[i] = -FLT_MAX;
  }
  if (i == 0) {
    st->fmax = -FLT_MAX;
    st->imin = INT_MAX;
    st->imax = INT_MIN;
    st->dsum = 0.0;
    st->count = 0;
    st->blocksLeft = numBlocks;
    st->done = 0;
  }
}

__global__ void stats_kernel(const float* __restrict__ f, const int* __restrict__ iv, size_t n,
                             float thr, Stats* st) {
  float fmx = -FLT_MAX;
  int imn = INT_MAX, imx = INT_MIN;
  double dsum = 0.0;
  unsigned cnt = 0;
  const unsigned lane = threadIdx.x & 31;

  // Block-uniform trip count so every lane reaches __ballot_sync.
  for (size_t base = (size_t)blockIdx.x * blockDim.x; base < n;
       base += (size_t)blockDim.x * gridDim.x) {
    size_t i = base + threadIdx.x;
    bool valid = i < n;
    float fv = valid ? f[i] : -FLT_MAX;
    if (valid) {
      int v = iv[i];
      fmx = fmaxf(fmx, fv);
      imn = min(imn, v);
      imx = max(imx, v);
      dsum += (double)fv;
    }
    unsigned ballot = __ballot_sync(0xffffffff, valid && fv > thr);
    if (lane == 0) cnt += __popc(ballot);
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    fmx = fmaxf(fmx, __shfl_xor_sync(0xffffffff, fmx, off));
    imn = min(imn, __shfl_xor_sync(0xffffffff, imn, off));
    imx = max(imx, __shfl_xor_sync(0xffffffff, imx, off));
    dsum += __shfl_xor_sync(0xffffffff, dsum, off);
  }
  if (lane == 0) {
    atomicMaxFloat(&st->fmax, fmx);
    atomicMin(&st->imin, imn);
    atomicMax(&st->imax, imx);
    atomicAddDouble(&st->dsum, dsum);
    atomicAdd(&st->count, cnt);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    unsigned prev = atomicSub(&st->blocksLeft, 1u);
    if (prev == 1u) atomicExch(&st->done, 1);  // last block to finish
  }
}

__global__ void bucket_kernel(const float* __restrict__ f, const int* __restrict__ iv, size_t n,
                              int* bmin, int* bmax, float* bfmax) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += (size_t)blockDim.x * gridDim.x) {
    int v = iv[i];
    unsigned k = (unsigned)v & (NUM_BUCKETS - 1);
    atomicMin(&bmin[k], v);
    atomicMax(&bmax[k], v);
    atomicMaxFloat(&bfmax[k], f[i]);
  }
}

static float median(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (n % 2) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char** argv) {
  int scale = argc > 1 ? atoi(argv[1]) : 1;
  if (scale < 1) scale = 1;
  const size_t n = (size_t)(1u << 24) * scale;
  const float thr = 0.5f;

  std::vector<float> h_f(n);
  std::vector<int> h_i(n);
  Lcg rng(9001u);
  for (size_t i = 0; i < n; ++i) {
    h_f[i] = rng.next() * 2.0f - 1.0f;
    h_i[i] = (int)(rng.nextu() >> 1) - (1 << 30);
  }

  float *d_f, *d_bfmax;
  int *d_i, *d_bmin, *d_bmax;
  Stats* d_st;
  CUDA_CHECK(cudaMalloc(&d_f, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_i, n * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_bmin, NUM_BUCKETS * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_bmax, NUM_BUCKETS * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_bfmax, NUM_BUCKETS * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_st, sizeof(Stats)));
  CUDA_CHECK(cudaMemcpy(d_f, h_f.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_i, h_i.data(), n * sizeof(int), cudaMemcpyHostToDevice));

  int device = 0, numSMs = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaDeviceGetAttribute(&numSMs, cudaDevAttrMultiProcessorCount, device));
  const unsigned blocks = numSMs * 8;

  auto run = [&]() {
    reset_kernel<<<(NUM_BUCKETS + THREADS - 1) / THREADS, THREADS>>>(d_bmin, d_bmax, d_bfmax,
                                                                     d_st, blocks);
    stats_kernel<<<blocks, THREADS>>>(d_f, d_i, n, thr, d_st);
    bucket_kernel<<<blocks, THREADS>>>(d_f, d_i, n, d_bmin, d_bmax, d_bfmax);
  };

  for (int w = 0; w < 2; ++w) run();
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> times;
  for (int it = 0; it < 10; ++it) {
    CUDA_CHECK(cudaEventRecord(start));
    run();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    times.push_back(ms);
  }
  CUDA_CHECK(cudaGetLastError());

  Stats st;
  std::vector<int> bmin(NUM_BUCKETS), bmax(NUM_BUCKETS);
  std::vector<float> bfmax(NUM_BUCKETS);
  CUDA_CHECK(cudaMemcpy(&st, d_st, sizeof(Stats), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(bmin.data(), d_bmin, NUM_BUCKETS * sizeof(int), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(bmax.data(), d_bmax, NUM_BUCKETS * sizeof(int), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(bfmax.data(), d_bfmax, NUM_BUCKETS * sizeof(float), cudaMemcpyDeviceToHost));

  // CPU reference.
  float rfmax = -FLT_MAX;
  int rimin = INT_MAX, rimax = INT_MIN;
  double rdsum = 0.0, rabs = 0.0;
  unsigned rcount = 0;
  std::vector<int> rbmin(NUM_BUCKETS, INT_MAX), rbmax(NUM_BUCKETS, INT_MIN);
  std::vector<float> rbfmax(NUM_BUCKETS, -FLT_MAX);
  for (size_t i = 0; i < n; ++i) {
    float fv = h_f[i];
    int v = h_i[i];
    rfmax = std::max(rfmax, fv);
    rimin = std::min(rimin, v);
    rimax = std::max(rimax, v);
    rdsum += fv;
    rabs += std::fabs(fv);
    if (fv > thr) ++rcount;
    unsigned k = (unsigned)v & (NUM_BUCKETS - 1);
    rbmin[k] = std::min(rbmin[k], v);
    rbmax[k] = std::max(rbmax[k], v);
    rbfmax[k] = std::max(rbfmax[k], fv);
  }

  char detail[256] = "";
  if (st.fmax != rfmax) snprintf(detail, sizeof(detail), "fmax_%g_vs_%g", st.fmax, rfmax);
  else if (st.imin != rimin || st.imax != rimax) snprintf(detail, sizeof(detail), "int_minmax");
  else if (std::fabs(st.dsum - rdsum) > 1e-9 * rabs) snprintf(detail, sizeof(detail), "dsum_%.10g_vs_%.10g", st.dsum, rdsum);
  else if (st.count != rcount) snprintf(detail, sizeof(detail), "count_%u_vs_%u", st.count, rcount);
  else if (st.blocksLeft != 0 || st.done != 1) snprintf(detail, sizeof(detail), "blocksLeft_%u_done_%d", st.blocksLeft, st.done);
  else
    for (int k = 0; k < NUM_BUCKETS; ++k)
      if (bmin[k] != rbmin[k] || bmax[k] != rbmax[k] || bfmax[k] != rbfmax[k]) {
        snprintf(detail, sizeof(detail), "bucket_%d", k);
        break;
      }
  bool ok = detail[0] == '\0';

  printf("TIME_MS %s %.4f\n", kName, median(times));
  if (ok)
    printf("RESULT %s PASS\n", kName);
  else
    printf("RESULT %s FAIL %s\n", kName, detail);

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_f));
  CUDA_CHECK(cudaFree(d_i));
  CUDA_CHECK(cudaFree(d_bmin));
  CUDA_CHECK(cudaFree(d_bmax));
  CUDA_CHECK(cudaFree(d_bfmax));
  CUDA_CHECK(cudaFree(d_st));
  return ok ? 0 : 1;
}
