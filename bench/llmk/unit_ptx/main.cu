// From-scratch semantic tests of inline PTX as used by LLM kernels (tensor-core
// mma.sync, ldmatrix, cp.async, cvta, <cuda_pipeline.h>), checked against CPU
// references, plus a tensor-core throughput probe.  Not taken from any project.
#include <cuda_pipeline.h>

#include "common/llmk.cuh"

// ---- fragment layouts of mma.m16n8k16 (PTX ISA, "Matrix Fragments for mma.m16n8k16")
// lane = 4*g + t: A regs {a0: (g, 2t..2t+1), a1: (g+8, 2t..), a2: (g, 2t+8..), a3: (g+8, 2t+8..)}
// B regs {b0: (k=2t..2t+1, n=g), b1: (k=2t+8.., n=g)}; C {c0,c1: (g, 2t..), c2,c3: (g+8, 2t..)}

__device__ __forceinline__ unsigned pack_h2(half lo, half hi) {
  return (unsigned)__half_as_ushort(lo) | ((unsigned)__half_as_ushort(hi) << 16);
}
__device__ __forceinline__ unsigned pack_b2(__nv_bfloat16 lo, __nv_bfloat16 hi) {
  return (unsigned)__bfloat16_as_ushort(lo) | ((unsigned)__bfloat16_as_ushort(hi) << 16);
}

// A: 16x16 row-major, B: 16x8 stored as B[k][n], C: 16x8 row-major (fp32)
__global__ void mma_f16(const half *A, const half *B, float *C) {
  int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
  unsigned a[4], b[2];
  a[0] = pack_h2(A[g * 16 + 2 * t], A[g * 16 + 2 * t + 1]);
  a[1] = pack_h2(A[(g + 8) * 16 + 2 * t], A[(g + 8) * 16 + 2 * t + 1]);
  a[2] = pack_h2(A[g * 16 + 2 * t + 8], A[g * 16 + 2 * t + 9]);
  a[3] = pack_h2(A[(g + 8) * 16 + 2 * t + 8], A[(g + 8) * 16 + 2 * t + 9]);
  b[0] = pack_h2(B[(2 * t) * 8 + g], B[(2 * t + 1) * 8 + g]);
  b[1] = pack_h2(B[(2 * t + 8) * 8 + g], B[(2 * t + 9) * 8 + g]);
  float c[4] = {1.f, 1.f, 1.f, 1.f};  // C starts at 1: tests the accumulate input
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%10,%11,%12,%13};\n"
      : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]),
        "f"(c[3]));
  C[g * 8 + 2 * t] = c[0];
  C[g * 8 + 2 * t + 1] = c[1];
  C[(g + 8) * 8 + 2 * t] = c[2];
  C[(g + 8) * 8 + 2 * t + 1] = c[3];
}

__global__ void mma_bf16(const __nv_bfloat16 *A, const __nv_bfloat16 *B, float *C) {
  int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
  unsigned a0 = pack_b2(A[g * 16 + 2 * t], A[g * 16 + 2 * t + 1]);
  unsigned a1 = pack_b2(A[(g + 8) * 16 + 2 * t], A[(g + 8) * 16 + 2 * t + 1]);
  unsigned a2 = pack_b2(A[g * 16 + 2 * t + 8], A[g * 16 + 2 * t + 9]);
  unsigned a3 = pack_b2(A[(g + 8) * 16 + 2 * t + 8], A[(g + 8) * 16 + 2 * t + 9]);
  unsigned b0 = pack_b2(B[(2 * t) * 8 + g], B[(2 * t + 1) * 8 + g]);
  unsigned b1 = pack_b2(B[(2 * t + 8) * 8 + g], B[(2 * t + 9) * 8 + g]);
  float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  C[g * 8 + 2 * t] = c0;
  C[g * 8 + 2 * t + 1] = c1;
  C[(g + 8) * 8 + 2 * t] = c2;
  C[(g + 8) * 8 + 2 * t + 1] = c3;
}

// int8: m16n8k32, A 16x32 row-major s8, B 32x8 (B[k][n]) s8, C s32.
// A regs: a0 (g, 4t..4t+3), a1 (g+8, 4t..), a2 (g, 4t+16..), a3 (g+8, 4t+16..)
// B regs: b0 (k=4t..4t+3, n=g), b1 (k=4t+16.., n=g)
__global__ void mma_s8(const signed char *A, const signed char *B, int *C) {
  int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
  auto pk = [](const signed char *p, int stride) {
    return (unsigned)(unsigned char)p[0] | ((unsigned)(unsigned char)p[stride] << 8) |
           ((unsigned)(unsigned char)p[2 * stride] << 16) | ((unsigned)(unsigned char)p[3 * stride] << 24);
  };
  unsigned a0 = pk(A + g * 32 + 4 * t, 1), a1 = pk(A + (g + 8) * 32 + 4 * t, 1);
  unsigned a2 = pk(A + g * 32 + 4 * t + 16, 1), a3 = pk(A + (g + 8) * 32 + 4 * t + 16, 1);
  unsigned b0 = pk(B + (4 * t) * 8 + g, 8), b1 = pk(B + (4 * t + 16) * 8 + g, 8);
  int c[4] = {0, 0, 0, 0};
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  C[g * 8 + 2 * t] = c[0];
  C[g * 8 + 2 * t + 1] = c[1];
  C[(g + 8) * 8 + 2 * t] = c[2];
  C[(g + 8) * 8 + 2 * t + 1] = c[3];
}

// ldmatrix x4 (+ .trans): 4 matrices of 8x8 u16 in shared memory, loaded with
// cp.async (16-byte rows).  Each lane writes its 4 result registers.
template <bool Trans>
__global__ void ldmatrix_x4(const unsigned short *src, unsigned *out) {
  __shared__ __align__(16) unsigned short sm[4 * 64];
  int lane = threadIdx.x;
  // 32 rows of 16 bytes: one cp.async per lane
  unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(sm + lane * 8));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src + lane * 8));
  asm volatile("cp.async.commit_group;\n" ::);
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();
  // lane i addresses row (i % 8) of matrix (i / 8)
  unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(sm + (lane / 8) * 64 + (lane % 8) * 8));
  unsigned r0, r1, r2, r3;
  if (Trans)
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
  else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
  out[lane * 4 + 0] = r0;
  out[lane * 4 + 1] = r1;
  out[lane * 4 + 2] = r2;
  out[lane * 4 + 3] = r3;
}

// cp.async with a partial source size (zero fill) through <cuda_pipeline.h>
__global__ void pipeline_zfill(const int4 *src, int4 *dst, int n_valid_bytes) {
  __shared__ int4 sm[64];
  int i = threadIdx.x;
  __pipeline_memcpy_async(&sm[i], &src[i], sizeof(int4), i % 2 ? sizeof(int4) - n_valid_bytes : 0);
  __pipeline_commit();
  __pipeline_wait_prior(0);
  __syncthreads();
  dst[i] = sm[63 - i];
}

// %laneid, prmt, lop3, shfl through asm
__global__ void misc_asm(unsigned *out) {
  unsigned lane, r, l3, sh;
  asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));
  asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(r) : "r"(0x03020100u + lane), "r"(0x07060504u));
  asm("lop3.b32 %0, %1, %2, %3, 0xE8;" : "=r"(l3) : "r"(lane), "r"(0x0Fu), "r"(0xF0u));  // majority
  asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=r"(sh) : "r"(lane * 3), "r"(1));
  out[threadIdx.x * 4 + 0] = lane;
  out[threadIdx.x * 4 + 1] = r;
  out[threadIdx.x * 4 + 2] = l3;
  out[threadIdx.x * 4 + 3] = sh;
}

// throughput probe: independent mma chains per warp, no memory traffic
__global__ void mma_throughput(float *out, int iters) {
  unsigned a0 = 0x3c003c00u + threadIdx.x, a1 = a0 ^ 1, a2 = a0 ^ 2, a3 = a0 ^ 3, b0 = a0 ^ 4, b1 = a0 ^ 5;
  float acc[4][4] = {};
  for (int i = 0; i < iters; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
          "{%0,%1,%2,%3};\n"
          : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  }
  float s = 0;
  for (int j = 0; j < 4; ++j) s += acc[j][0] + acc[j][1] + acc[j][2] + acc[j][3];
  out[blockIdx.x * blockDim.x + threadIdx.x] = s;
}

static llmk::Cmp cmp_bits(const std::vector<unsigned> &got, const std::vector<unsigned> &ref) {
  std::vector<float> g(got.size()), r(ref.size());
  for (size_t i = 0; i < got.size(); ++i) {
    g[i] = got[i] == ref[i] ? 0.f : 1.f;
    r[i] = 0.f;
  }
  return llmk::compare(g, r, 0.5, 0);
}

int main() {
  using namespace llmk;
  // ---- mma f16
  {
    auto A = round_half(rand_vec(256, 1)), B = round_half(rand_vec(128, 2));
    std::vector<float> ref(128);
    for (int m = 0; m < 16; ++m)
      for (int n = 0; n < 8; ++n) {
        double s = 1.0;
        for (int k = 0; k < 16; ++k) s += (double)A[m * 16 + k] * B[k * 8 + n];
        ref[m * 8 + n] = (float)s;
      }
    half *dA = to_device(to_half(A)), *dB = to_device(to_half(B));
    float *dC = dev_alloc<float>(128);
    mma_f16<<<1, 32>>>(dA, dB, dC);
    LLMK_CHECK(cudaDeviceSynchronize());
    report("mma_m16n8k16_f16", 0, compare(to_host(dC, 128), ref, 1e-4, 1e-4));
  }
  // ---- mma bf16
  {
    auto A = rand_vec(256, 3), B = rand_vec(128, 4);
    for (auto &x : A) x = __bfloat162float(__float2bfloat16(x));
    for (auto &x : B) x = __bfloat162float(__float2bfloat16(x));
    std::vector<float> ref(128);
    for (int m = 0; m < 16; ++m)
      for (int n = 0; n < 8; ++n) {
        double s = 0;
        for (int k = 0; k < 16; ++k) s += (double)A[m * 16 + k] * B[k * 8 + n];
        ref[m * 8 + n] = (float)s;
      }
    auto *dA = to_device(to_bf16(A));
    auto *dB = to_device(to_bf16(B));
    float *dC = dev_alloc<float>(128);
    mma_bf16<<<1, 32>>>(dA, dB, dC);
    LLMK_CHECK(cudaDeviceSynchronize());
    report("mma_m16n8k16_bf16", 0, compare(to_host(dC, 128), ref, 1e-4, 1e-4));
  }
  // ---- mma s8
  {
    Rng r(5);
    std::vector<signed char> A(512), B(256);
    for (auto &x : A) x = (signed char)(int)(r.next() % 255 - 127);
    for (auto &x : B) x = (signed char)(int)(r.next() % 255 - 127);
    std::vector<float> ref(128);
    for (int m = 0; m < 16; ++m)
      for (int n = 0; n < 8; ++n) {
        int s = 0;
        for (int k = 0; k < 32; ++k) s += A[m * 32 + k] * B[k * 8 + n];
        ref[m * 8 + n] = (float)s;
      }
    auto *dA = to_device(A);
    auto *dB = to_device(B);
    int *dC = dev_alloc<int>(128);
    mma_s8<<<1, 32>>>(dA, dB, dC);
    LLMK_CHECK(cudaDeviceSynchronize());
    auto c = to_host(dC, 128);
    std::vector<float> got(c.begin(), c.end());
    report("mma_m16n8k32_s8", 0, compare(got, ref, 0.5, 0));
  }
  // ---- ldmatrix x4 / x4.trans
  for (int tr = 0; tr < 2; ++tr) {
    std::vector<unsigned short> src(256);
    for (int i = 0; i < 256; ++i) src[i] = (unsigned short)(i * 7 + 3);
    auto *dS = to_device(src);
    unsigned *dO = dev_alloc<unsigned>(128);
    if (tr)
      ldmatrix_x4<true><<<1, 32>>>(dS, dO);
    else
      ldmatrix_x4<false><<<1, 32>>>(dS, dO);
    LLMK_CHECK(cudaDeviceSynchronize());
    std::vector<unsigned> ref(128);
    for (int lane = 0; lane < 32; ++lane)
      for (int j = 0; j < 4; ++j) {
        int row = lane / 4, col = (lane % 4) * 2;
        auto at = [&](int r_, int c_) { return (unsigned)src[j * 64 + r_ * 8 + c_]; };
        unsigned lo = tr ? at(col, row) : at(row, col), hi = tr ? at(col + 1, row) : at(row, col + 1);
        ref[lane * 4 + j] = lo | (hi << 16);
      }
    report(tr ? "ldmatrix_x4_trans" : "ldmatrix_x4", 0, cmp_bits(to_host(dO, 128), ref));
  }
  // ---- cuda_pipeline zero fill
  {
    std::vector<int4> src(64);
    for (int i = 0; i < 64; ++i) src[i] = make_int4(i + 1, -(i + 1), 3 * i + 7, 1000 + i);
    auto *dS = to_device(src);
    int4 *dD = dev_alloc<int4>(64);
    const int valid = 8;
    pipeline_zfill<<<1, 64>>>(dS, dD, valid);
    LLMK_CHECK(cudaDeviceSynchronize());
    auto d = to_host(dD, 64);
    std::vector<unsigned> got, ref;
    for (int i = 0; i < 64; ++i) {
      int j = 63 - i;
      int4 e = src[j];
      if (j % 2) e.z = e.w = 0;  // 8 valid bytes: .x, .y kept
      got.insert(got.end(), {(unsigned)d[i].x, (unsigned)d[i].y, (unsigned)d[i].z, (unsigned)d[i].w});
      ref.insert(ref.end(), {(unsigned)e.x, (unsigned)e.y, (unsigned)e.z, (unsigned)e.w});
    }
    report("pipeline_memcpy_async_zfill", 0, cmp_bits(got, ref));
  }
  // ---- misc asm
  {
    unsigned *dO = dev_alloc<unsigned>(128);
    misc_asm<<<1, 32>>>(dO);
    LLMK_CHECK(cudaDeviceSynchronize());
    std::vector<unsigned> ref(128);
    for (unsigned l = 0; l < 32; ++l) {
      unsigned a = 0x03020100u + l, b = 0x07060504u;
      unsigned bytes[8];
      for (int k = 0; k < 4; ++k) {
        bytes[k] = (a >> (8 * k)) & 0xFF;
        bytes[4 + k] = (b >> (8 * k)) & 0xFF;
      }
      unsigned sel[4] = {0, 4, 1, 5};  // 0x5140 -> bytes 0,4,1,5
      unsigned pr = 0;
      for (int k = 0; k < 4; ++k) pr |= bytes[sel[k]] << (8 * k);
      unsigned x = l, y = 0x0F, z = 0xF0;
      ref[l * 4 + 0] = l;
      ref[l * 4 + 1] = pr;
      ref[l * 4 + 2] = (x & y) | (x & z) | (y & z);
      ref[l * 4 + 3] = (l ^ 1) * 3;
    }
    report("prmt_lop3_shfl_laneid", 0, cmp_bits(to_host(dO, 128), ref));
  }
  // ---- throughput probe (58 SMs on L4: 8 blocks per SM of 4 warps)
  {
    const int blocks = 58 * 8, threads = 128, iters = 2048;
    float *dO = dev_alloc<float>(blocks * threads);
    double us = time_us([&] { mma_throughput<<<blocks, threads>>>(dO, iters); });
    double tflops = 2.0 * 16 * 8 * 16 * 4 * iters * (blocks * threads / 32) / (us * 1e-6) / 1e12;
    std::printf("mma throughput %.1f TFLOP/s\n", tflops);
    report("mma_throughput", us, Cmp{});
  }
  return finish();
}
