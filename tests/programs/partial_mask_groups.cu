// Warp operations with partial member masks, as used by dynamic-programming
// kernels that split a warp into independent 16-lane groups: each group
// shuffles, reduces and votes with its own mask, and the two groups of a warp
// run different numbers of iterations (so they are not converged).  A
// full-warp shuffle would wait for the other group's lanes.
#include <cstdio>

template <unsigned G>
__device__ unsigned group_mask(unsigned lane) {
  return ((G == 32) ? 0xffffffffu : ((1u << G) - 1u)) << (lane / G * G);
}

template <unsigned G>
__device__ unsigned group_min(unsigned x, unsigned mask) {
  for (unsigned s = G / 2; s > 0; s >>= 1) x = min(x, __shfl_xor_sync(mask, x, s, G));
  return x;
}

__global__ void scan_groups(const unsigned *in, unsigned *out, unsigned *mins, unsigned *votes, int iters_even,
                            int iters_odd) {
  const unsigned lane = threadIdx.x % 32;
  const unsigned group = lane / 16;
  const unsigned mask = group_mask<16>(lane);
  unsigned v = in[threadIdx.x];
  const int iters = group == 0 ? iters_even : iters_odd;   // the groups diverge
  for (int it = 0; it < iters; ++it) {
    const unsigned prev = __shfl_up_sync(mask, v, 1, 16);     // inclusive prefix step within the group
    if (lane % 16 != 0) v += prev;
    __syncwarp(mask);
  }
  out[threadIdx.x] = v;
  mins[threadIdx.x] = group_min<16>(in[threadIdx.x], mask);
  votes[threadIdx.x] = __ballot_sync(mask, (in[threadIdx.x] & 1u) != 0u);
}

int main() {
  const int n = 64;
  unsigned h_in[n];
  for (int i = 0; i < n; ++i) h_in[i] = (unsigned)((i * 7) % 11 + 1);
  unsigned *in, *out, *mins, *votes;
  cudaMalloc(&in, sizeof h_in);
  cudaMalloc(&out, sizeof h_in);
  cudaMalloc(&mins, sizeof h_in);
  cudaMalloc(&votes, sizeof h_in);
  cudaMemcpy(in, h_in, sizeof h_in, cudaMemcpyHostToDevice);
  scan_groups<<<1, n>>>(in, out, mins, votes, 3, 5);
  unsigned h_out[n], h_min[n], h_vote[n];
  cudaMemcpy(h_out, out, sizeof h_out, cudaMemcpyDeviceToHost);
  cudaMemcpy(h_min, mins, sizeof h_min, cudaMemcpyDeviceToHost);
  cudaMemcpy(h_vote, votes, sizeof h_vote, cudaMemcpyDeviceToHost);
  int fails = 0;
  for (int g = 0; g < n / 16; ++g) {
    const int iters = (g % 2 == 0) ? 3 : 5;
    unsigned ref[16], mn = ~0u, vote = 0;
    for (int l = 0; l < 16; ++l) {
      ref[l] = h_in[g * 16 + l];
      mn = ref[l] < mn ? ref[l] : mn;
      if (ref[l] & 1u) vote |= 1u << ((g % 2) * 16 + l);
    }
    for (int it = 0; it < iters; ++it) {
      unsigned nxt[16];
      for (int l = 0; l < 16; ++l) nxt[l] = ref[l] + (l ? ref[l - 1] : 0u);
      for (int l = 0; l < 16; ++l) ref[l] = nxt[l];
    }
    for (int l = 0; l < 16; ++l) {
      const int i = g * 16 + l;
      if (h_out[i] != ref[l] || h_min[i] != mn || h_vote[i] != vote) {
        if (fails < 5) printf("FAIL lane %d: %u/%u %u/%u %x/%x\n", i, h_out[i], ref[l], h_min[i], mn, h_vote[i], vote);
        ++fails;
      }
    }
  }
  cudaFree(in);
  cudaFree(out);
  cudaFree(mins);
  cudaFree(votes);
  if (fails) return 1;
  printf("OK\n");
  return 0;
}
