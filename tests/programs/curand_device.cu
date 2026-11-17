// cuRAND device API: Philox4x32-10 against the Random123 known-answer
// vectors, curand_init(seed, subsequence, offset) consistency for Philox and
// XORWOW (offset k == k draws, skipahead == offset, subsequence == counter
// high word), first draws for large subsequences/offsets as produced by CUDA
// 12.9 cuRAND, and the uniform/normal transforms.
#include <cstdio>
#include <cstring>
#include <cmath>
#include <cuda_runtime.h>
#include <curand_kernel.h>

#define N 44
struct cfg { unsigned long long seed, seq; };
struct res {
  unsigned ph[N], xw[N];          // sequential draws from offset 0
  unsigned ph_off[8], xw_off[8];  // first draw after curand_init(.., offset k)
  unsigned ph_skip[8], xw_skip[8];  // first draw after skipahead(k) from offset 0
  uint4 ph_c4[8];                  // curand4 after offset k
  uint4 ph_direct;                 // Philox4x32_10(ctr = {0, 0, seq}, key = seed)
  unsigned ph_seq1, ph_seqskip;    // init(seq + 1, off 5) vs init(seq, 5) + skipahead_sequence(1)
  unsigned xw_seq1, xw_seqskip;
  float uni[4], uni4[4];
  unsigned uni_src[4];
  float nrm[4], nrm2[4], nrm4[4], nrm4ref[4];
  double ud, pud;
};
__constant__ unsigned long long offs[8] = {1, 2, 3, 4, 5, 15, 16, 37};

__global__ void kat(uint4 *out) {
  if (threadIdx.x == 0) {
    out[0] = curand_Philox4x32_10(make_uint4(0, 0, 0, 0), make_uint2(0, 0));
    out[1] = curand_Philox4x32_10(make_uint4(~0u, ~0u, ~0u, ~0u), make_uint2(~0u, ~0u));
    out[2] = curand_Philox4x32_10(make_uint4(0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u),
                                  make_uint2(0xa4093822u, 0x299f31d0u));
  }
}

__global__ void gen(const cfg *cs, res *rs) {
  const cfg c = cs[threadIdx.x];
  res *r = rs + threadIdx.x;
  curandStatePhilox4_32_10_t p;
  curandState x;
  curand_init(c.seed, c.seq, 0, &p);
  curand_init(c.seed, c.seq, 0, &x);
  for (int i = 0; i < N; ++i) { r->ph[i] = curand(&p); r->xw[i] = curand(&x); }
  for (int k = 0; k < 8; ++k) {
    curand_init(c.seed, c.seq, offs[k], &p);
    curand_init(c.seed, c.seq, offs[k], &x);
    r->ph_off[k] = curand(&p);
    r->xw_off[k] = curand(&x);
    curand_init(c.seed, c.seq, offs[k], &p);
    r->ph_c4[k] = curand4(&p);
    curand_init(c.seed, c.seq, 0, &p);
    curand_init(c.seed, c.seq, 0, &x);
    skipahead(offs[k], &p);
    skipahead(offs[k], &x);
    r->ph_skip[k] = curand(&p);
    r->xw_skip[k] = curand(&x);
  }
  r->ph_direct = curand_Philox4x32_10(make_uint4(0, 0, (unsigned)c.seq, (unsigned)(c.seq >> 32)),
                                      make_uint2((unsigned)c.seed, (unsigned)(c.seed >> 32)));
  curand_init(c.seed, c.seq + 1, 5, &p); r->ph_seq1 = curand(&p);
  curand_init(c.seed, c.seq, 5, &p); skipahead_sequence(1, &p); r->ph_seqskip = curand(&p);
  curand_init(c.seed, c.seq + 1, 5, &x); r->xw_seq1 = curand(&x);
  curand_init(c.seed, c.seq, 5, &x); skipahead_sequence(1, &x); r->xw_seqskip = curand(&x);

  // uniform: the same draws as curand()
  curand_init(c.seed, c.seq, 3, &p);
  for (int i = 0; i < 4; ++i) r->uni[i] = curand_uniform(&p);
  float4 u4 = curand_uniform4(&p);
  r->uni4[0] = u4.x; r->uni4[1] = u4.y; r->uni4[2] = u4.z; r->uni4[3] = u4.w;
  curand_init(c.seed, c.seq, 3, &p);
  for (int i = 0; i < 4; ++i) r->uni_src[i] = curand(&p);
  // normal: curand_normal caches the second Box-Muller value
  curandStatePhilox4_32_10_t q;
  curand_init(c.seed, c.seq, 7, &p);
  q = p;
  for (int i = 0; i < 4; ++i) r->nrm[i] = curand_normal(&p);
  float2 a = curand_normal2(&q), b = curand_normal2(&q);
  r->nrm2[0] = a.x; r->nrm2[1] = a.y; r->nrm2[2] = b.x; r->nrm2[3] = b.y;
  float4 n4 = curand_normal4(&p);
  r->nrm4[0] = n4.x; r->nrm4[1] = n4.y; r->nrm4[2] = n4.z; r->nrm4[3] = n4.w;
  a = curand_normal2(&q); b = curand_normal2(&q);
  r->nrm4ref[0] = a.x; r->nrm4ref[1] = a.y; r->nrm4ref[2] = b.x; r->nrm4ref[3] = b.y;
  curand_init(c.seed, c.seq, 0, &x);
  r->ud = curand_uniform_double(&x);
  curand_init(c.seed, c.seq, 0, &p);
  r->pud = curand_uniform_double(&p);
}

// first draws after a large curand_init, observed from CUDA 12.9 cuRAND
struct known { unsigned long long seed, seq, off; unsigned ph0, ph1, xw0, xw1; };
static const known K[] = {
  {0, 0, 0, 0x6627e8d5u, 0xe169c58du, 0xbd7f03b6u, 0x703e556du},
  {1234, 1, 0, 0xd115a128u, 0x52fc7c75u, 0xd1f7605au, 0xed29ae49u},
  {0x123456789abcdefull, 3, 1000003, 0x4149ce77u, 0x3be92733u, 0x53a9d809u, 0xe2371dc9u},
  {42, 0xffffffffffffffffull, 0xfedcba9876543210ull, 0xa4089b3du, 0xcdb34e24u, 0x17ca2e0au, 0xc7373419u},
  {7, 12345678901ull, 5, 0xf0e758e8u, 0xb45c028bu, 0x9c623ab8u, 0xc43744c8u},
};
__global__ void big(const known *k, unsigned *o) {
  const known c = k[threadIdx.x];
  curandStatePhilox4_32_10_t p;
  curandStateXORWOW_t x;
  curand_init(c.seed, c.seq, c.off, &p);
  curand_init(c.seed, c.seq, c.off, &x);
  o[4 * threadIdx.x + 0] = curand(&p);
  o[4 * threadIdx.x + 1] = curand(&p);
  o[4 * threadIdx.x + 2] = curand(&x);
  o[4 * threadIdx.x + 3] = curand(&x);
}

static int bad = 0;
static void check(bool ok, const char *what, int t, int i) {
  if (!ok && bad++ < 20) printf("mismatch: %s cfg=%d i=%d\n", what, t, i);
}
static bool near(float a, float b) { return std::fabs(a - b) <= 4e-6f * (1.0f + std::fabs(b)); }

int main() {
  // Random123 kat_vectors: philox4x32 10 rounds
  const unsigned want_kat[3][4] = {{0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u},
                                   {0x408f276du, 0x41c83b0eu, 0xa20bc7c6u, 0x6d5451fdu},
                                   {0xd16cfe09u, 0x94fdccebu, 0x5001e420u, 0x24126ea1u}};
  uint4 *d_kat, h_kat[3];
  cudaMalloc(&d_kat, sizeof(h_kat));
  kat<<<1, 1>>>(d_kat);
  cudaMemcpy(h_kat, d_kat, sizeof(h_kat), cudaMemcpyDeviceToHost);
  for (int i = 0; i < 3; ++i) {
    const unsigned g[4] = {h_kat[i].x, h_kat[i].y, h_kat[i].z, h_kat[i].w};
    for (int j = 0; j < 4; ++j) check(g[j] == want_kat[i][j], "philox kat", i, j);
  }

  const int T = 6;
  const cfg cs[T] = {{0, 0}, {1234, 0}, {1234, 1}, {0xdeadbeefcafef00dull, 77},
                     {5, 0xfffffffffffffffeull}, {99, 0x100000000ull}};
  cfg *d_cs; res *d_rs;
  static res rs[T];
  cudaMalloc(&d_cs, sizeof(cs)); cudaMalloc(&d_rs, sizeof(rs));
  cudaMemcpy(d_cs, cs, sizeof(cs), cudaMemcpyHostToDevice);
  gen<<<1, T>>>(d_cs, d_rs);
  cudaMemcpy(rs, d_rs, sizeof(rs), cudaMemcpyDeviceToHost);
  const unsigned long long ho[8] = {1, 2, 3, 4, 5, 15, 16, 37};
  for (int t = 0; t < T; ++t) {
    const res &r = rs[t];
    // independent XORWOW reference for the first draws (no skip-ahead)
    {
      unsigned s0 = (unsigned)cs[t].seed ^ 0xaad26b49u, s1 = (unsigned)(cs[t].seed >> 32) ^ 0xf7dcefddu;
      unsigned t0 = 1099087573u * s0, t1 = 2591861531u * s1;
      unsigned d = 6615241u + t1 + t0;
      unsigned v[5] = {123456789u + t0, 362436069u ^ t0, 521288629u + t1, 88675123u ^ t1, 5783321u + t0};
      if (cs[t].seq == 0)
        for (int i = 0; i < N; ++i) {
          unsigned u = v[0] ^ (v[0] >> 2);
          v[0] = v[1]; v[1] = v[2]; v[2] = v[3]; v[3] = v[4];
          v[4] = (v[4] ^ (v[4] << 4)) ^ (u ^ (u << 1));
          d += 362437u;
          check(r.xw[i] == v[4] + d, "xorwow reference", t, i);
        }
    }
    const unsigned dir[4] = {r.ph_direct.x, r.ph_direct.y, r.ph_direct.z, r.ph_direct.w};
    for (int i = 0; i < 4; ++i) check(r.ph[i] == dir[i], "philox subsequence counter", t, i);
    for (int k = 0; k < 8; ++k) {
      const int o = (int)ho[k];
      check(r.ph_off[k] == r.ph[o], "philox offset", t, k);
      check(r.xw_off[k] == r.xw[o], "xorwow offset", t, k);
      check(r.ph_skip[k] == r.ph[o], "philox skipahead", t, k);
      check(r.xw_skip[k] == r.xw[o], "xorwow skipahead", t, k);
      const unsigned c4[4] = {r.ph_c4[k].x, r.ph_c4[k].y, r.ph_c4[k].z, r.ph_c4[k].w};
      for (int j = 0; j < 4; ++j) check(c4[j] == r.ph[o + j], "philox curand4 at offset", t, k);
    }
    check(r.ph_seq1 == r.ph_seqskip, "philox skipahead_sequence", t, 0);
    check(r.xw_seq1 == r.xw_seqskip, "xorwow skipahead_sequence", t, 0);
    for (int i = 0; i < 4; ++i) {
      const float w = r.uni_src[i] * 2.3283064e-10f + 2.3283064e-10f / 2.0f;
      check(std::memcmp(&r.uni[i], &w, 4) == 0, "curand_uniform", t, i);
      check(r.uni[i] > 0.0f && r.uni[i] <= 1.0f, "curand_uniform range", t, i);
      const float w4 = r.ph[7 + i] * 2.3283064e-10f + 2.3283064e-10f / 2.0f;
      check(std::memcmp(&r.uni4[i], &w4, 4) == 0, "curand_uniform4", t, i);
      check(r.nrm[i] == r.nrm2[i], "curand_normal cache == curand_normal2", t, i);
      check(r.nrm4[i] == r.nrm4ref[i], "curand_normal4 == 2x curand_normal2", t, i);
    }
    // Box-Muller from the raw draws: offset 7 -> draws 7, 8 then 9, 10
    for (int i = 0; i < 2; ++i) {
      const unsigned ux = r.ph[7 + 2 * i], uy = r.ph[8 + 2 * i];
      const double u = ux * 2.3283064365386963e-10 + 2.3283064365386963e-10 / 2;
      const double v = std::fma((double)(float)uy, (double)(2.3283064e-10f * 6.2831855f),
                                (double)(2.3283064e-10f * 6.2831855f) / 2);
      const double s = std::sqrt(-2.0 * std::log(u));
      check(near(r.nrm2[2 * i], (float)(s * std::sin((float)v))), "box-muller x", t, i);
      check(near(r.nrm2[2 * i + 1], (float)(s * std::cos((float)v))), "box-muller y", t, i);
    }
    // double uniforms: XORWOW combines two draws (53 bits), Philox scales one
    const double ud = (double)((unsigned long long)r.xw[0] ^ ((unsigned long long)r.xw[1] << 21)) *
                          1.1102230246251565e-16 + 1.1102230246251565e-16 / 2.0;
    check(r.ud == ud, "curand_uniform_double xorwow", t, 0);
    check(r.pud == r.ph[0] * 2.3283064365386963e-10 + 2.3283064365386963e-10, "curand_uniform_double philox", t, 0);
  }

  const int nk = sizeof(K) / sizeof(K[0]);
  known *d_k; unsigned *d_o, h_o[4 * nk];
  cudaMalloc(&d_k, sizeof(K)); cudaMalloc(&d_o, sizeof(h_o));
  cudaMemcpy(d_k, K, sizeof(K), cudaMemcpyHostToDevice);
  big<<<1, nk>>>(d_k, d_o);
  cudaMemcpy(h_o, d_o, sizeof(h_o), cudaMemcpyDeviceToHost);
  for (int i = 0; i < nk; ++i) {
    check(h_o[4 * i + 0] == K[i].ph0 && h_o[4 * i + 1] == K[i].ph1, "philox known answer", i, 0);
    check(h_o[4 * i + 2] == K[i].xw0 && h_o[4 * i + 3] == K[i].xw1, "xorwow known answer", i, 0);
  }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
