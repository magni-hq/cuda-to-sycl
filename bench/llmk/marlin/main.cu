// Marlin FP16 x INT4 GEMM (IST-DASLab/marlin, marlin/marlin_cuda_kernel.cu).
// The upstream host entry `marlin_cuda` takes raw pointers only, so it is
// called unchanged: it picks thread_k/thread_n (auto, -1), the SM count
// (sms = -1 -> cudaDevAttrMultiProcessorCount), the batch-64 parallel split
// (max_par = 16, the default of marlin.mul() in marlin/__init__.py:23) and
// launches Marlin<256, m_blocks, n_blocks, k_blocks, 4 stages, group_blocks>
// with 96 KiB of dynamic shared memory (marlin_cuda_kernel.cu:731-819).
//
// Weights are packed on the CPU exactly as marlin.Layer.pack()
// (marlin/__init__.py:102-140, permutations from _get_perms(), :40-66):
// q in [0, 15] with the symmetric zero point 8, w = (q - 8) * s, groupsize 128
// (scales [K/128, N]) or per output channel (groupsize -1, scales [1, N]).
// Workspace: N / 128 * 16 ints, zero (Layer.workspace, __init__.py:95); the
// kernel resets every lock it uses, so it stays valid across launches.
// Reference: double-precision GEMM with the dequantized weights.
#include "common/llmk.cuh"
#include "marlin/marlin/marlin_cuda_kernel.cu"

// ---- marlin/__init__.py:40-66 _get_perms()
static void get_perms(std::vector<int> &perm, std::vector<int> &scale_perm, std::vector<int> &scale_perm_single) {
  std::vector<int> p;
  for (int i = 0; i < 32; ++i) {
    std::vector<int> perm1;
    int col = i / 4;
    for (int block = 0; block < 2; ++block) {
      int rows[4] = {2 * (i % 4), 2 * (i % 4) + 1, 2 * (i % 4 + 4), 2 * (i % 4 + 4) + 1};
      for (int row : rows) perm1.push_back(16 * row + col + 8 * block);
    }
    for (int j = 0; j < 4; ++j)
      for (int v : perm1) p.push_back(v + 256 * j);
  }
  const int interleave[8] = {0, 2, 4, 6, 1, 3, 5, 7};
  perm.resize(p.size());
  for (size_t r = 0; r < p.size() / 8; ++r)
    for (int c = 0; c < 8; ++c) perm[r * 8 + c] = p[r * 8 + interleave[c]];
  scale_perm.clear();
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 8; ++j) scale_perm.push_back(i + 8 * j);
  scale_perm_single.clear();
  const int js[8] = {0, 1, 8, 9, 16, 17, 24, 25};
  for (int i = 0; i < 4; ++i)
    for (int j : js) scale_perm_single.push_back(2 * i + j);
}

// ---- Layer.pack() (__init__.py:109-140) for an already quantized q[k][n] in
// [0, 15] and scales s[g][n]:  w (k, n) -> tiles (k/16, n/16, 16, 16) ->
// (k/16, n*16) -> _perm on each 1024-chunk -> 8 nibbles per int32 (nibble i of
// word j = element 8j+i).  Scales: _scale_perm (grouped) / _scale_perm_single.
static void marlin_pack(const std::vector<uint8_t> &q, const std::vector<float> &s, int K, int N, int groups,
                        std::vector<uint32_t> &B, std::vector<half> &s_packed) {
  std::vector<int> perm, sp, sps;
  get_perms(perm, sp, sps);
  const int row_len = N * 16;  // elements of one (k/16) row of the tiled matrix
  B.assign((size_t)(K / 16) * row_len / 8, 0u);
  for (int kt = 0; kt < K / 16; ++kt) {
    uint32_t *brow = &B[(size_t)kt * row_len / 8];
    for (int pos = 0; pos < row_len; ++pos) {
      int rp = (pos / 1024) * 1024 + perm[pos % 1024];  // res[:, _perm] gather
      int nt = rp / 256, r = (rp % 256) / 16, c = rp % 16;
      uint32_t v = q[(size_t)(kt * 16 + r) * N + nt * 16 + c];
      brow[pos / 8] |= v << (4 * (pos % 8));
    }
  }
  const std::vector<int> &p = groups > 1 ? sp : sps;
  const int w = (int)p.size();
  s_packed.resize((size_t)groups * N);
  for (size_t b = 0; b < s_packed.size() / w; ++b)
    for (int j = 0; j < w; ++j) s_packed[b * w + j] = __float2half(s[b * w + p[j]]);
}

// rows of out = A * W, W[k][n] = (q - 8) * s[k / gs][n], in double
static std::vector<float> ref_rows(const std::vector<float> &A, const std::vector<uint8_t> &q,
                                   const std::vector<float> &s, int K, int N, int gs, const std::vector<int> &rows) {
  std::vector<double> acc((size_t)rows.size() * N, 0.0), w(N);
  for (int k = 0; k < K; ++k) {
    const float *sg = &s[(size_t)(k / gs) * N];
    const uint8_t *qk = &q[(size_t)k * N];
    for (int n = 0; n < N; ++n) w[n] = ((int)qk[n] - 8) * (double)sg[n];
    for (size_t r = 0; r < rows.size(); ++r) {
      double a = A[(size_t)rows[r] * K + k];
      double *o = &acc[r * N];
      for (int n = 0; n < N; ++n) o[n] += a * w[n];
    }
  }
  return std::vector<float>(acc.begin(), acc.end());
}

static std::vector<int> check_rows(int M) {
  std::vector<int> r;
  if (M <= 16) {
    for (int i = 0; i < M; ++i) r.push_back(i);
  } else {  // deterministic subset spanning every batch-64 sub-problem boundary
    const int pick[8] = {0, 1, 63, 64, M / 2 - 1, M / 2 + 17, M - 2, M - 1};
    for (int v : pick) r.push_back(v);
  }
  return r;
}

static void run(int M, int K, int N, int groupsize) {
  const int groups = groupsize == -1 ? 1 : K / groupsize;
  const int gs = groupsize == -1 ? K : groupsize;
  auto A = llmk::round_half(llmk::rand_vec((size_t)M * K, 100 + M + K / 7 + N / 3));
  std::vector<uint8_t> q((size_t)K * N);
  llmk::Rng rq(7 + K + N);
  for (auto &v : q) v = rq.next() % 16;
  auto s = llmk::round_half(llmk::rand_vec((size_t)groups * N, 9 + K + N + groups, 0.001f, 0.004f));
  std::vector<uint32_t> B;
  std::vector<half> sp;
  marlin_pack(q, s, K, N, groups, B, sp);

  half *dA = llmk::to_device(llmk::to_half(A));
  uint32_t *dB = llmk::to_device(B);
  half *ds = llmk::to_device(sp);
  half *dC = llmk::dev_alloc<half>((size_t)M * N);
  int *dwork = llmk::dev_alloc<int>((size_t)N / 128 * 16);  // Layer.workspace (zeros)
  int rc = 0;
  auto launch = [&] {
    // marlin.mul(A, B, C, s, workspace, thread_k=-1, thread_n=-1, sms=-1, max_par=16) ->
    // marlin_cuda.cpp:58 groupsize = (s.size(0) == 1) ? -1 : prob_k / s.size(0)
    rc |= marlin_cuda(dA, dB, dC, ds, M, N, K, dwork, groupsize, 0, 0, -1, -1, -1, 16);
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  if (rc) std::printf("marlin_cuda returned %d\n", rc);
  auto got_all = llmk::from_half(llmk::to_host(dC, (size_t)M * N));
  auto rows = check_rows(M);
  std::vector<float> got;
  for (int r : rows) got.insert(got.end(), got_all.begin() + (size_t)r * N, got_all.begin() + (size_t)(r + 1) * N);
  auto ref = ref_rows(A, q, s, K, N, gs, rows);
  auto c = llmk::compare(got, ref, 2e-2, 1e-2);
  if (rc) c.worst = 1e30;
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "marlin_%s_m%d_k%d_n%d", groupsize == -1 ? "pc" : "g128", M, K, N);
  llmk::report(label, us, c);
  cudaFree(dA);
  cudaFree(dB);
  cudaFree(ds);
  cudaFree(dC);
  cudaFree(dwork);
}

int main() {
  // Llama-3-8B linear layers (K, N): qkv/o-like 4096x4096, gate/up 4096x14336, down 14336x4096
  run(1, 4096, 4096, 128);
  run(1, 4096, 14336, 128);
  run(16, 4096, 14336, 128);
  run(16, 14336, 4096, 128);
  run(16, 4096, 4096, -1);  // per-output-channel scales
  run(512, 4096, 14336, 128);
  run(1024, 4096, 4096, 128);
  run(1024, 14336, 4096, 128);
  return llmk::finish();
}
