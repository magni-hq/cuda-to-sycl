// A grouped top-k MoE router (sigmoid scores plus a correction bias, groups
// ranked by the sum of their two best experts, top-k among the best groups),
// written for this suite.  One warp per token.  Exercises:
//   - cg::reduce on __nv_bfloat16 with cg::greater, and on float
//   - a device class whose constructor reads threadIdx and dynamic shared
//     memory and is built in the kernel (its call site must match its
//     translated signature)
//   - cudaLaunchKernelEx with dynamic shared memory
// The result is checked for validity (not bit-equality, so a one-ulp sigmoid
// difference cannot fail it) and the kernel is timed with events (device)
// and a host clock (stream).
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace cg = cooperative_groups;

constexpr int E = 256;              // experts
constexpr int G = 8;                // groups
constexpr int EPG = E / G;          // experts per group (32)
constexpr int TOPK_GROUP = 4;
constexpr int TOPK = 8;
constexpr int PER_LANE = E / 32;    // 8 experts per lane, contiguous
constexpr int LANES_PER_GROUP = EPG / PER_LANE;   // 4
constexpr int WARPS = 4;

// Per-warp selector: its constructor finds the lane and the warp's slice of
// dynamic shared memory, where the chosen experts are staged.
template <int K, typename T>
class WarpTopK {
 public:
  __device__ WarpTopK(const cg::thread_block_tile<32> &tile, T fill) : tile_(tile), k_(K), fill_(fill) {
    extern __shared__ int smem_ids[];
    lane_ = threadIdx.x % 32;
    ids_ = smem_ids + (threadIdx.x / 32) * K;
  }

  // k rounds of warp argmax over the lane-held bf16 values; ties go to the
  // lowest expert (lowest lane, then lowest slot)
  __device__ void select(T (&v)[PER_LANE]) {
    const T ninf = fill_;
    for (int r = 0; r < k_; ++r) {
      int bi = 0;
      T bv = v[0];
#pragma unroll
      for (int j = 1; j < PER_LANE; ++j)
        if (__hgt(v[j], bv)) { bv = v[j]; bi = j; }
      const T m = cg::reduce(tile_, bv, cg::greater<T>());
      const unsigned hit = tile_.ballot(__heq(bv, m));
      const int win = __ffs(hit) - 1;
      if (lane_ == win) {
        ids_[r] = lane_ * PER_LANE + bi;
        v[bi] = ninf;
      }
      tile_.sync();
    }
  }

  __device__ int id(int r) const { return ids_[r]; }

 private:
  const cg::thread_block_tile<32> &tile_;
  int k_;
  T fill_;
  int lane_;
  int *ids_;
};

__device__ __forceinline__ float sigmoidf(float x) { return 1.f / (1.f + __expf(-x)); }

template <typename T>
__global__ void grouped_topk(const T *__restrict__ logits, const float *__restrict__ bias,
                             float *__restrict__ out_w, int *__restrict__ out_id, int tokens, float scale) {
  cg::thread_block block = cg::this_thread_block();
  cg::thread_block_tile<32> tile = cg::tiled_partition<32>(block);
  const int tok = blockIdx.x * WARPS + threadIdx.x / 32;
  if (tok >= tokens) return;
  const int lane = tile.thread_rank();
  const int e0 = lane * PER_LANE;

  float s[PER_LANE];
  T sb[PER_LANE];
#pragma unroll
  for (int j = 0; j < PER_LANE; ++j) {
    s[j] = sigmoidf(__bfloat162float(logits[(size_t)tok * E + e0 + j]));
    sb[j] = __float2bfloat16(s[j] + bias[e0 + j]);
  }

  // group score: sum of the two best biased scores of the group's 4 lanes
  float a = -INFINITY, b = -INFINITY;
#pragma unroll
  for (int j = 0; j < PER_LANE; ++j) {
    const float x = __bfloat162float(sb[j]);
    if (x > a) { b = a; a = x; } else if (x > b) b = x;
  }
#pragma unroll
  for (int o = 1; o < LANES_PER_GROUP; o <<= 1) {
    const float oa = tile.shfl_xor(a, o), ob = tile.shfl_xor(b, o);
    const float na = fmaxf(a, oa);
    const float nb = fmaxf(fminf(a, oa), fmaxf(b, ob));
    a = na; b = nb;
  }
  const int grp = lane / LANES_PER_GROUP;
  // one representative lane per group holds the group score
  float gs = (lane % LANES_PER_GROUP == 0) ? a + b : -INFINITY;
  unsigned chosen = 0;
  for (int r = 0; r < TOPK_GROUP; ++r) {
    const float m = cg::reduce(tile, gs, cg::greater<float>());
    const int win = __ffs(tile.ballot(gs == m)) - 1;
    chosen |= 1u << (win / LANES_PER_GROUP);
    if (lane == win) gs = -INFINITY;
  }
  if (!(chosen >> grp & 1u)) {
#pragma unroll
    for (int j = 0; j < PER_LANE; ++j) sb[j] = __float2bfloat16(-INFINITY);
  }

  WarpTopK<TOPK, T> sel(tile, __float2bfloat16(-INFINITY));
  sel.select(sb);

  // weights: unbiased scores of the chosen experts, normalized and scaled
  float w = 0.f;
  if (lane < TOPK) {
    const int id = sel.id(lane);
    w = sigmoidf(__bfloat162float(logits[(size_t)tok * E + id]));
  }
  const float sum = cg::reduce(tile, w, cg::plus<float>());
  if (lane < TOPK) {
    out_w[(size_t)tok * TOPK + lane] = w / sum * scale;
    out_id[(size_t)tok * TOPK + lane] = sel.id(lane);
  }
}

static float bf16_round(float x) {   // round to nearest even, as __float2bfloat16
  unsigned u;
  memcpy(&u, &x, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  u &= 0xffff0000u;
  float r;
  memcpy(&r, &u, 4);
  return r;
}

static bool check(int T, const std::vector<__nv_bfloat16> &lg, const std::vector<float> &bias,
                  const std::vector<float> &w, const std::vector<int> &id, float scale) {
  const float tol = 1.f / 64;   // a few bf16 ulps near 1
  for (int t = 0; t < T; ++t) {
    float sc[E], sbv[E];
    for (int e = 0; e < E; ++e) {
      sc[e] = 1.f / (1.f + std::exp(-__bfloat162float(lg[(size_t)t * E + e])));
      sbv[e] = bf16_round(sc[e] + bias[e]);
    }
    float gsc[G];
    for (int g = 0; g < G; ++g) {
      float a = -INFINITY, b = -INFINITY;
      for (int e = g * EPG; e < (g + 1) * EPG; ++e)
        if (sbv[e] > a) { b = a; a = sbv[e]; } else if (sbv[e] > b) b = sbv[e];
      gsc[g] = a + b;
    }
    bool used[E] = {}, ggot[G] = {};
    float sum = 0.f;
    for (int r = 0; r < TOPK; ++r) {
      const int e = id[(size_t)t * TOPK + r];
      if (e < 0 || e >= E || used[e]) { printf("token %d: bad id %d\n", t, e); return false; }
      used[e] = true;
      ggot[e / EPG] = true;
      sum += sc[e];
    }
    int ng = 0;
    for (int g = 0; g < G; ++g) ng += ggot[g];
    if (ng > TOPK_GROUP) { printf("token %d: %d groups used\n", t, ng); return false; }
    // every used group must rank among the best TOPK_GROUP (within tolerance)
    for (int g = 0; g < G; ++g) {
      if (!ggot[g]) continue;
      int better = 0;
      for (int h = 0; h < G; ++h) better += gsc[h] > gsc[g] + tol;
      if (better >= TOPK_GROUP) { printf("token %d: group %d not among the best\n", t, g); return false; }
    }
    // an unchosen expert inside a used group may not beat a chosen one
    float minc = INFINITY;
    for (int e = 0; e < E; ++e) if (used[e]) minc = fminf(minc, sbv[e]);
    for (int e = 0; e < E; ++e)
      if (!used[e] && ggot[e / EPG] && sbv[e] > minc + tol) {
        printf("token %d: expert %d (%g) skipped over %g\n", t, e, sbv[e], minc);
        return false;
      }
    for (int r = 0; r < TOPK; ++r) {
      const int e = id[(size_t)t * TOPK + r];
      const float ref = sc[e] / sum * scale;
      if (std::fabs(w[(size_t)t * TOPK + r] - ref) > 1e-3f * std::fabs(ref) + 1e-5f) {
        printf("token %d: weight %d = %g, expected %g\n", t, r, w[(size_t)t * TOPK + r], ref);
        return false;
      }
    }
  }
  return true;
}

int main() {
  const float scale = 2.5f;
  std::vector<float> bias(E);
  srand(7);
  for (int e = 0; e < E; ++e) bias[e] = (rand() % 2001 - 1000) * 1e-4f;
  bool ok = true;
  for (int T : {64, 4096, 65536}) {
    std::vector<__nv_bfloat16> lg((size_t)T * E);
    for (auto &x : lg) x = __float2bfloat16((rand() % 20001 - 10000) * 4e-4f);
    __nv_bfloat16 *dl;
    float *db, *dw;
    int *di;
    cudaMalloc(&dl, lg.size() * sizeof(__nv_bfloat16));
    cudaMalloc(&db, E * sizeof(float));
    cudaMalloc(&dw, (size_t)T * TOPK * sizeof(float));
    cudaMalloc(&di, (size_t)T * TOPK * sizeof(int));
    cudaMemcpy(dl, lg.data(), lg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpy(db, bias.data(), E * sizeof(float), cudaMemcpyHostToDevice);

    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((T + WARPS - 1) / WARPS);
    cfg.blockDim = dim3(WARPS * 32);
    cfg.dynamicSmemBytes = WARPS * TOPK * sizeof(int);
    cfg.stream = 0;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    auto launch = [&] { cudaLaunchKernelEx(&cfg, grouped_topk<__nv_bfloat16>, (const __nv_bfloat16 *)dl, (const float *)db, dw, di, T, scale); };

    launch();
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { printf("launch failed: %s\n", cudaGetErrorString(err)); return 1; }
    std::vector<float> w((size_t)T * TOPK);
    std::vector<int> id((size_t)T * TOPK);
    cudaMemcpy(w.data(), dw, w.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(id.data(), di, id.size() * sizeof(int), cudaMemcpyDeviceToHost);
    const bool good = check(T, lg, bias, w, id, scale);
    ok = ok && good;

    const int iters = 200;
    for (int i = 0; i < 20; ++i) launch();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float dev_best = 1e30f, str_best = 1e30f;
    for (int rep = 0; rep < 5; ++rep) {
      cudaDeviceSynchronize();
      const auto h0 = std::chrono::steady_clock::now();
      cudaEventRecord(e0);
      for (int i = 0; i < iters; ++i) launch();
      cudaEventRecord(e1);
      cudaEventSynchronize(e1);
      const auto h1 = std::chrono::steady_clock::now();
      float ms = 0.f;
      cudaEventElapsedTime(&ms, e0, e1);
      dev_best = fminf(dev_best, ms * 1000.f / iters);
      str_best = fminf(str_best, std::chrono::duration<float, std::micro>(h1 - h0).count() / iters);
    }
    printf("T=%d check=%s device_us=%.2f stream_us=%.2f\n", T, good ? "ok" : "FAIL", dev_best, str_best);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(dl);
    cudaFree(db);
    cudaFree(dw);
    cudaFree(di);
  }
  printf(ok ? "OK\n" : "FAILED\n");
  return ok ? 0 : 1;
}
