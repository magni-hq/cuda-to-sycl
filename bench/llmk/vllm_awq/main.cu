// vLLM AWQ kernels (csrc/quantization/awq/gemm_kernels.cu): the tensor-core
// GEMM gemm_forward_4bit_cuda_m16nXk32 (inline-PTX ldmatrix / mma.sync /
// lop3 / f16x2 dequant) used for small batches, and dequantize_weights used
// for large batches (vLLM's AWQ linear method dequantizes and calls
// torch.matmul when tokens >= 256, else awq_gemm with split_k_iters =
// pack_factor = 8; vllm/model_executor/layers/quantization/awq.py, not part of
// the sparse clone).  Launch configuration mirrors the stripped host
// wrappers awq_gemm() (gemm_kernels.cu:472-536) and awq_dequantize() with
// thx = thy = 0 (gemm_kernels.cu:414-464).
//
// Packing (AWQ "GEMM" format, AutoAWQ order_map [0,2,4,6,1,3,5,7]; matches
// dequantize_s4_to_fp16x2, dequantize.cuh:41-94, which emits nibbles
// 0,4,1,5,2,6,3,7 as columns 0..7):
//   qweight [IC, OC/8] int32, column 8j+c in nibble NIB[c] of word j
//   qzeros  [IC/G, OC/8] int32, same nibble order
//   scales  [IC/G, OC] fp16;  w = (q - z) * s
// The kernel writes split_k_iters partial products [split_k, M, OC] (fp16);
// the wrapper's torch sum over dim 0 (fp32 accumulate, fp16 result) is done on
// the host for the check and is not part of the timed kernel.
#include <cassert>

#include "common/llmk.cuh"
#include "quantization/awq/gemm_kernels.cu"

// column c (0..7) of a pack of 8 lives in nibble NIB[c]
static const int NIB[8] = {0, 4, 1, 5, 2, 6, 3, 7};

static std::vector<int> pack_awq(const std::vector<uint8_t> &v, int rows, int cols) {
  std::vector<int> p((size_t)rows * cols / 8, 0);
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c)
      p[(size_t)r * cols / 8 + c / 8] |= (int)((uint32_t)v[(size_t)r * cols + c] << (4 * NIB[c % 8]));
  return p;
}

struct AwqWeight {
  int IC, OC, G;
  std::vector<uint8_t> q, z;   // q [IC, OC], z [IC/G, OC], values 0..15
  std::vector<float> s;        // [IC/G, OC], fp16-exact
  int *dq = nullptr, *dz = nullptr;
  half *ds = nullptr;
  AwqWeight(int ic, int oc, int g) : IC(ic), OC(oc), G(g) {
    q.resize((size_t)IC * OC);
    z.resize((size_t)IC / G * OC);
    llmk::Rng r(31 + IC + 3 * OC);
    for (auto &x : q) x = r.next() % 16;
    for (auto &x : z) x = r.next() % 16;
    s = llmk::round_half(llmk::rand_vec((size_t)IC / G * OC, 41 + IC + OC, 0.001f, 0.003f));
    dq = llmk::to_device(pack_awq(q, IC, OC));
    dz = llmk::to_device(pack_awq(z, IC / G, OC));
    ds = llmk::to_device(llmk::to_half(s));
  }
  ~AwqWeight() {
    cudaFree(dq);
    cudaFree(dz);
    cudaFree(ds);
  }
  double w(int k, int n) const {
    size_t g = (size_t)(k / G) * OC + n;
    return ((int)q[(size_t)k * OC + n] - (int)z[g]) * (double)s[g];
  }
};

static std::vector<float> ref_gemm(const std::vector<float> &A, int M, const AwqWeight &W) {
  std::vector<double> acc((size_t)M * W.OC, 0.0), wr(W.OC);
  for (int k = 0; k < W.IC; ++k) {
    for (int n = 0; n < W.OC; ++n) wr[n] = W.w(k, n);
    for (int m = 0; m < M; ++m) {
      double a = A[(size_t)m * W.IC + k];
      double *o = &acc[(size_t)m * W.OC];
      for (int n = 0; n < W.OC; ++n) o[n] += a * wr[n];
    }
  }
  return std::vector<float>(acc.begin(), acc.end());
}

static void run_gemm(int M, int IC, int OC) {
  const int G = 128, split_k_iters = 8;  // awq.py: ops.awq_gemm(x, qweight, scales, qzeros, pack_factor=8)
  AwqWeight W(IC, OC, G);
  auto A = llmk::round_half(llmk::rand_vec((size_t)M * IC, 51 + M + IC + OC));
  half *dA = llmk::to_device(llmk::to_half(A));
  half *dOut = llmk::dev_alloc<half>((size_t)split_k_iters * M * OC);
  auto launch = [&] {
    // awq_gemm(): OC % 128 == 0 -> cta N = 128, j_factors1 = OC / 128,
    // grid = ceil(M / 16) * j_factors1 * split_k_iters, block (32, 2)
    if (OC % 128 == 0) {
      int j_factors1 = OC / 128 / 1;
      dim3 num_blocks((M + 16 - 1) / 16 * j_factors1 * split_k_iters);
      dim3 threads_per_block(32, 2);
      vllm::awq::gemm_forward_4bit_cuda_m16nXk32<128><<<num_blocks, threads_per_block, 0, 0>>>(
          G, split_k_iters, dA, W.dq, W.ds, W.dz, M, IC, OC, dOut);
    } else {
      int j_factors1 = OC / 64 / 1;
      dim3 num_blocks(1 * (M + 16 - 1) / 16 * j_factors1 * split_k_iters);
      dim3 threads_per_block(32, 2);
      vllm::awq::gemm_forward_4bit_cuda_m16nXk32<64><<<num_blocks, threads_per_block, 0, 0>>>(
          G, split_k_iters, dA, W.dq, W.ds, W.dz, M, IC, OC, dOut);
    }
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto part = llmk::from_half(llmk::to_host(dOut, (size_t)split_k_iters * M * OC));
  std::vector<float> got((size_t)M * OC);
  for (size_t i = 0; i < got.size(); ++i) {  // torch::stable::sum(_out_feats, dim 0): fp32 accumulate -> fp16
    float acc = 0.f;
    for (int z = 0; z < split_k_iters; ++z) acc += part[(size_t)z * M * OC + i];
    got[i] = __half2float(__float2half(acc));
  }
  auto ref = ref_gemm(A, M, W);
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "awq_gemm_m%d_k%d_n%d", M, IC, OC);
  llmk::report(label, us, llmk::compare(got, ref, 2e-2, 1e-2));
  cudaFree(dA);
  cudaFree(dOut);
}

static void merge(llmk::Cmp &a, const llmk::Cmp &b, size_t off) {
  a.max_abs = std::max(a.max_abs, b.max_abs);
  a.nan = a.nan || b.nan;
  a.n += b.n;
  if (b.worst > a.worst) {
    a.worst = b.worst;
    a.bad_at = b.bad_at + off;
  }
}

static void run_dequant(int IC, int OC) {
  const int G = 128;
  AwqWeight W(IC, OC, G);
  half *dOut = llmk::dev_alloc<half>((size_t)IC * OC);
  const int in_c = IC, qout_c = OC / 8;
  auto launch = [&] {
    // awq_dequantize(_kernel, _scaling_factors, _zeros, split_k_iters, thx = 0, thy = 0):
    // x_thread = y_thread = 8, x_blocks = qout_c / 8, y_blocks = in_c / 8
    int x_thread = 8, y_thread = 8;
    int x_blocks = (int)(qout_c / 8), y_blocks = (int)(in_c / 8);
    dim3 num_blocks(x_blocks, y_blocks);
    dim3 threads_per_block(x_thread, y_thread);
    vllm::awq::dequantize_weights<<<num_blocks, threads_per_block, 0, 0>>>(W.dq, W.ds, W.dz, dOut, G);
  };
  launch();
  LLMK_CHECK(cudaDeviceSynchronize());
  auto h = llmk::to_host(dOut, (size_t)IC * OC);
  llmk::Cmp c;
  const int chunk = 256;  // rows per comparison chunk
  for (int r0 = 0; r0 < IC; r0 += chunk) {
    std::vector<float> got((size_t)chunk * OC), ref((size_t)chunk * OC);
    for (int r = 0; r < chunk; ++r)
      for (int n = 0; n < OC; ++n) {
        got[(size_t)r * OC + n] = __half2float(h[(size_t)(r0 + r) * OC + n]);
        ref[(size_t)r * OC + n] = (float)W.w(r0 + r, n);
      }
    merge(c, llmk::compare(got, ref, 1e-5, 1e-3), (size_t)r0 * OC);
  }
  double us = llmk::time_us(launch);
  char label[96];
  std::snprintf(label, sizeof label, "awq_dequantize_k%d_n%d", IC, OC);
  llmk::report(label, us, c);
  cudaFree(dOut);
}

int main() {
  // decode: awq_gemm (vLLM uses it below 256 tokens)
  for (int m : {1, 16}) {
    run_gemm(m, 4096, 4096);
    run_gemm(m, 4096, 14336);
    run_gemm(m, 14336, 4096);
  }
  // prefill: awq_dequantize (then torch.matmul, not benchmarked)
  run_dequant(4096, 4096);
  run_dequant(4096, 14336);
  return llmk::finish();
}
