// cuRAND device API against known answers from NVIDIA's cuRAND 10.3.10
// (CUDA 12.9): XORWOW, Philox4_32_10 and MRG32k3a curand_init with large
// subsequences / offsets, curand, skipahead, skipahead_sequence, curand4 and
// the uniform / normal / log-normal (float and double) conversions, Box-Muller
// caching, curand_poisson (Knuth and normal-approximation ranges).  Integer
// and uniform outputs are compared bit for bit, transcendental ones to a
// tolerance (bit-identical on NVIDIA GPUs; the count is printed); plus a
// statistical check of curand_poisson in the rejection range.
#include <curand_kernel.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>

static const unsigned int k_special_xorwow[48] = {
  0xec5d2ecfu, 0xf9e63841u, 0x2daa5f22u, 0xe6859a8bu, 0xee8aef1du, 0x96c3161bu,
  0x3b56970fu, 0xa3957facu, 0xf80df3fdu, 0x7ea780ceu, 0xac62ae4cu, 0x9011e4e4u,
  0x1ec508e5u, 0xf9faf9bdu, 0x22c5d96eu, 0x96c6d7edu, 0xfa51c092u, 0x793604f4u,
  0x452c862eu, 0xb803ef0du, 0x4f250f0fu, 0xd327ef70u, 0x6b47412fu, 0x347a5a13u,
  0x7485b394u, 0xdb6a6a85u, 0x95195c6bu, 0x338f343fu, 0xc9682545u, 0x4cff66d5u,
  0x5de5c108u, 0x93ad0e4au, 0x6f969f99u, 0x807e6773u, 0xb688b6a8u, 0xbf83b9e9u,
  0xd43a9238u, 0xb45b11b1u, 0xf25ae6e1u, 0x5a42e087u, 0xe4cdc3b7u, 0xb4651b91u,
  0xefb71f8fu, 0xdd4e8a3du, 0x4e7013bbu, 0xa28f4246u, 0xcda8d375u, 0xc977e647u,
};
static const unsigned int k_skip_xorwow[4] = {
  0xb15b4dd0u, 0x58929bb6u, 0xa62aa506u, 0x02dab96au,
};
static const unsigned int k_float_xorwow[20] = {
  0x3f608395u, 0xbf2ebf39u, 0xbf1f6fe0u, 0x3ea55b52u, 0x3f76bd3du,
  0x41d5cb9au, 0x3df2b7cdu, 0x3f64bbb0u, 0x3e040f8eu, 0x40a00000u,
  0x3f281a41u, 0x3f3b10cau, 0xc03094d5u, 0x3f71c0fdu, 0xbfaf39bau,
  0x3f87632fu, 0x3fc64d50u, 0xbfd8ee3bu, 0x3d283915u, 0x40000000u,
};
static const unsigned long long k_double_xorwow[14] = {
  0x3fe3ef8c280b8794ull, 0x3fb5f7ce0b6b805dull, 0x3fe7da06f13d8e1eull, 0xbfe3cdf12297d70full,
  0x3ffac00f1117abcfull, 0x3fc41d3fc2fa9159ull, 0x3ff4dbf0889b0303ull, 0x3fa93486c7d9a338ull,
  0x3fe2457ebc1cca30ull, 0xbff072c6bb229bdcull, 0xbff5d89ac0e9a71bull, 0x3ff480b1292924e4ull,
  0x401214e5e2a7c264ull, 0x3fc5ee86bf581d39ull,
};
static const unsigned int k_special_philox[48] = {
  0x1e86e04cu, 0x06599a29u, 0x90b5d30cu, 0x877b990au, 0x0dec00d4u, 0x05069790u,
  0xe2888da7u, 0xc32ec758u, 0xf0a90abcu, 0x115896b8u, 0xbedefe84u, 0xb86f45c6u,
  0x547ade6au, 0xeaf7db94u, 0xf6be726bu, 0xc5b0f4e9u, 0x69c085b5u, 0x38779624u,
  0x2e6d1c77u, 0x6a5720a8u, 0x9af7f781u, 0x407752c7u, 0x027c0c50u, 0xc2833cf6u,
  0xcbca470eu, 0x9eeede35u, 0x1cbe137cu, 0xfa277093u, 0x147edd50u, 0x3fc9c8d8u,
  0xfc06fa38u, 0xcc170b27u, 0x360f33adu, 0x973dacdcu, 0x226b8113u, 0xb6eb71deu,
  0xf3498799u, 0xcb23a2ccu, 0x0b627184u, 0x5292a092u, 0xaf8a3c6du, 0xc3634e67u,
  0x4f97b8e3u, 0xbdac87eeu, 0xb9b63fc9u, 0x57481982u, 0x710545aau, 0xd2c39d7cu,
};
static const unsigned int k_skip_philox[4] = {
  0x3b68b038u, 0x840ee7a0u, 0x21485f84u, 0xe9aebbe1u,
};
static const unsigned int k_float_philox[20] = {
  0x3eed87e1u, 0x3ea41897u, 0x3f803303u, 0x3e89ef2bu, 0x3f0bebe7u,
  0x400162aau, 0x3e8bddcau, 0x3fd98decu, 0x3f53ce74u, 0x40400000u,
  0x3f6b0826u, 0xbd2d6a4fu, 0xbf18f5c9u, 0xbee38ec3u, 0xbf22d27cu,
  0x3dc033e2u, 0x409c491du, 0x40140637u, 0x3f4fb10eu, 0x3f800000u,
};
static const unsigned long long k_double_philox[14] = {
  0x3f93247b48000000ull, 0xbfc2aa7592ffd974ull, 0xbfebc0dc2a90e55aull, 0xbf719cb13a167734ull,
  0x3ff722232ff5b2dcull, 0x401443245d7292cbull, 0x3febd67df1040556ull, 0x3fe1f3e035000000ull,
  0x3fe16bccda8ef607ull, 0x3fc42be51d7454c9ull, 0xbfabe689a6e43b33ull, 0xbfd3cd76082a9dcaull,
  0x4011300619e3d4aaull, 0x402240d13ac612a5ull,
};
static const unsigned int k_special_mrg[48] = {
  0x1794ce5du, 0x982749a1u, 0xd9b5c5e4u, 0x7bfd3ab2u, 0xc3434ad7u, 0x65684cfau,
  0x719df6bcu, 0x4b74c0fbu, 0x80d28544u, 0x2a48d681u, 0x05b98625u, 0x7dfa71a4u,
  0x593e7801u, 0x3b9bb5dau, 0x20ead9b5u, 0x519fa916u, 0x48446048u, 0xb6688ba8u,
  0x9127fc39u, 0x47c197ebu, 0x9f8ff2bcu, 0x5e190622u, 0x71c91182u, 0x390df7e4u,
  0x5fa111cdu, 0x864a3897u, 0xfa61def9u, 0x6661c54au, 0xcd100fe0u, 0x52d6b4c6u,
  0x85e4dd5bu, 0x733c8bf4u, 0xe4583971u, 0x2e85eabeu, 0x4c086f4du, 0xea19a372u,
  0x2ed3c7cfu, 0xaa734cbbu, 0x3759ff58u, 0xc2640e90u, 0x5160dbe5u, 0x4a437785u,
  0x78f283bbu, 0x05c62b1du, 0x92158ed3u, 0x867d6e35u, 0x960d21d7u, 0x250d7199u,
};
static const unsigned int k_skip_mrg[4] = {
  0xe076a07bu, 0x615e951cu, 0xbbd8fefdu, 0xbcfc0f2fu,
};
static const unsigned int k_float_mrg[20] = {
  0x3f71b144u, 0xbf55c2d3u, 0xbf57e79bu, 0xbeb5dd7bu, 0x3f38b19bu,
  0x40feba87u, 0x40c3d2e8u, 0xbf23447au, 0x3f79832du, 0x40e00000u,
  0x3eaf30beu, 0x3d53d7f1u, 0x3ee90987u, 0xbf9ef18eu, 0x3f8bda32u,
  0x3ed3280fu, 0x40e6d589u, 0x400b2ecfu, 0x3f506e8cu, 0x40800000u,
};
static const unsigned long long k_double_mrg[14] = {
  0x3fca6fe1b3155744ull, 0x3fdc89b828d8b1ddull, 0xbfd2f52223b709f5ull, 0xbfef05521eb99088ull,
  0x3fd9159e86c6f9b1ull, 0x4032d21caf33e5f9ull, 0x3fee8a059093910full, 0x3fef7a105052a752ull,
  0xbff701b16d117025ull, 0xbff3845d598c6a3full, 0x3fe203cac754548bull, 0x3ff26210ed1e043bull,
  0x3ff233447a0fbc0full, 0x3fd3a89e677fb4b4ull,
};
static const unsigned int k_ph4[28] = {
  0x3f34e69bu, 0x3f4e226du, 0x3ec6b313u, 0x3f757b33u, 0x3f39f071u, 0xbf81d14cu, 0x3dba51b6u,
  0x3e26ffdfu, 0xbef4747bu, 0xa7b3ec8bu, 0xc4818b6eu, 0x3f38e7aau, 0x3e86f235u, 0xbf28df67u,
  0x3f205b64u, 0x3ee58a8au, 0x3bb1b787u, 0x3f78f567u, 0x3f076f24u, 0x3f11f871u, 0xbe810faau,
  0x3f89f5cau, 0x3f6972c4u, 0x50058ef8u, 0x6516531au, 0x3ec75f65u, 0x3f4cc9d9u, 0xbe332e77u,
};
static const unsigned int k_poisson_xorwow[64] = {
  0x000013abu, 0x000013d9u, 0x0000142bu, 0x0000135cu, 0x0000137au, 0x0000129fu, 0x000013adu, 0x00001378u,
  0x00001376u, 0x000013c5u, 0x0000134au, 0x000012f8u, 0x00001328u, 0x00001360u, 0x000013a1u, 0x0000137au,
  0x000013dcu, 0x00001314u, 0x000013ddu, 0x00001339u, 0x000013d7u, 0x000013aeu, 0x00001371u, 0x00001339u,
  0x000013b8u, 0x0000130au, 0x00001285u, 0x00001363u, 0x00001345u, 0x000013fcu, 0x00001337u, 0x00001369u,
  0x00000008u, 0x00000007u, 0x0000000bu, 0x00000006u, 0x00000009u, 0x00000006u, 0x00000007u, 0x00000006u,
  0x0000000cu, 0x00000011u, 0x0000000fu, 0x0000000cu, 0x0000000bu, 0x0000000bu, 0x00000009u, 0x00000008u,
  0x0000000au, 0x00000008u, 0x0000000bu, 0x00000006u, 0x00000009u, 0x00000007u, 0x0000000bu, 0x0000000cu,
  0x00000005u, 0x0000000au, 0x00000008u, 0x0000000au, 0x00000008u, 0x00000007u, 0x00000007u, 0x0000000bu,
};
static const unsigned int k_poisson_philox[64] = {
  0x0000139au, 0x0000137eu, 0x000013a5u, 0x00001353u, 0x000013a5u, 0x000013b1u, 0x0000133eu, 0x000013b8u,
  0x00001399u, 0x000013c8u, 0x000013d9u, 0x000012feu, 0x00001378u, 0x0000145du, 0x000013b2u, 0x0000143eu,
  0x00001319u, 0x000013a6u, 0x00001360u, 0x00001344u, 0x000013e4u, 0x00001357u, 0x00001378u, 0x00001342u,
  0x00001366u, 0x00001409u, 0x00001361u, 0x00001316u, 0x0000136du, 0x0000132bu, 0x000013c6u, 0x0000138cu,
  0x00000009u, 0x0000000eu, 0x0000000au, 0x0000000cu, 0x0000000bu, 0x0000000au, 0x00000012u, 0x00000009u,
  0x00000006u, 0x00000010u, 0x0000000fu, 0x0000000eu, 0x00000005u, 0x00000008u, 0x00000006u, 0x00000006u,
  0x0000000au, 0x00000008u, 0x00000008u, 0x0000000du, 0x0000000au, 0x0000000du, 0x00000005u, 0x0000000eu,
  0x0000000au, 0x00000010u, 0x0000000bu, 0x0000000cu, 0x0000000au, 0x0000000bu, 0x00000006u, 0x00000009u,
};
static const unsigned int k_poisson_mrg[64] = {
  0x0000130cu, 0x000013ceu, 0x0000137fu, 0x0000137fu, 0x00001422u, 0x0000139bu, 0x000013b6u, 0x0000137cu,
  0x0000134au, 0x000013f7u, 0x00001361u, 0x00001345u, 0x00001382u, 0x000013b5u, 0x0000138du, 0x000013dau,
  0x0000134fu, 0x000013beu, 0x0000133eu, 0x0000133fu, 0x00001375u, 0x00001359u, 0x00001374u, 0x00001359u,
  0x000013b9u, 0x00001358u, 0x000013b9u, 0x0000131du, 0x000012f6u, 0x00001335u, 0x000013c1u, 0x00001395u,
  0x0000000bu, 0x0000000au, 0x0000000cu, 0x00000009u, 0x00000009u, 0x0000000au, 0x00000012u, 0x0000000du,
  0x00000009u, 0x00000009u, 0x0000000eu, 0x0000000du, 0x00000009u, 0x0000000au, 0x0000000fu, 0x00000008u,
  0x0000000du, 0x00000007u, 0x0000000cu, 0x00000007u, 0x00000007u, 0x0000000au, 0x0000000eu, 0x0000000eu,
  0x0000000cu, 0x0000000fu, 0x0000000au, 0x00000009u, 0x00000008u, 0x0000000du, 0x0000000bu, 0x00000009u,
};

static int bad = 0, approx = 0, approx_exact = 0;
// Integer and uniform outputs must be bit-identical.  Outputs that go through
// log / sin / cos / exp (mask 'a') are bit-identical to cuRAND on NVIDIA GPUs
// (sin.approx / cos.approx and libdevice, like nvcc) but not on other SYCL
// devices, so they are checked to a tolerance and the bit-exact ones counted.
static bool near(double got, double want, double tol) {
  return std::fabs(got - want) <= tol * (std::fabs(want) > 1 ? std::fabs(want) : 1);
}
static void cmp32(const char *what, const unsigned *got, const unsigned *want, int n, const char *mask = 0) {
  for (int i = 0; i < n; ++i) {
    bool a = mask && mask[i] == 'a';
    if (a) { approx++; approx_exact += got[i] == want[i]; }
    float gf, wf;
    memcpy(&gf, &got[i], 4); memcpy(&wf, &want[i], 4);
    if (a ? !near(gf, wf, 2e-5) : got[i] != want[i]) {
      if (bad < 20) printf("%s[%d]: %08x vs %08x\n", what, i, got[i], want[i]);
      bad++;
    }
  }
}
static void cmp64(const char *what, const unsigned long long *got, const unsigned long long *want, int n,
                  const char *mask = 0) {
  for (int i = 0; i < n; ++i) {
    bool a = mask && mask[i] == 'a';
    if (a) { approx++; approx_exact += got[i] == want[i]; }
    double gd, wd;
    memcpy(&gd, &got[i], 8); memcpy(&wd, &want[i], 8);
    if (a ? !near(gd, wd, 1e-12) : got[i] != want[i]) {
      if (bad < 20) printf("%s[%d]: %016llx vs %016llx\n", what, i, got[i], want[i]);
      bad++;
    }
  }
}

template <class St>
__global__ void k_special(unsigned *out) {
  int c = threadIdx.x;
  unsigned long long seeds[6] = {1234, 0, 0xDEADBEEFCAFEull, 1234, 77, 1234};
  unsigned long long subs[6] = {5, 3, (1ull << 40) + 7, 0, 0xFFFFFFFFFFull, 1};
  unsigned long long offs[6] = {1000003, 0, (1ull << 35) + 11, 3, 5, 0xFFFFFFFFFFFull};
  if (c >= 6) return;
  St st;
  curand_init(seeds[c], subs[c], offs[c], &st);
  for (int p = 0; p < 8; ++p) out[c * 8 + p] = curand(&st);
}

template <class St>
__global__ void k_skip(unsigned *out) {
  St st;
  curand_init(42, 1, 2, &st);
  out[0] = curand(&st);
  skipahead(12345ull, &st);
  out[1] = curand(&st);
  skipahead_sequence(3ull, &st);
  out[2] = curand(&st);
  out[3] = curand(&st);
}

template <class St>
__global__ void k_float(float *f, double *d) {
  int s = threadIdx.x;
  St st;
  curand_init(2024, s, 7, &st);
  float *fo = f + s * 16;
  double *dd = d + s * 8;
  fo[0] = curand_uniform(&st);
  fo[1] = curand_normal(&st);
  fo[2] = curand_normal(&st);
  float2 n2 = curand_normal2(&st);
  fo[3] = n2.x; fo[4] = n2.y;
  fo[5] = curand_log_normal(&st, 0.5f, 2.0f);
  fo[6] = curand_log_normal(&st, 0.5f, 2.0f);
  fo[7] = curand_normal(&st);
  dd[0] = curand_uniform_double(&st);
  dd[1] = curand_normal_double(&st);
  dd[2] = curand_normal_double(&st);
  double2 nd2 = curand_normal2_double(&st);
  dd[3] = nd2.x; dd[4] = nd2.y;
  dd[5] = curand_log_normal_double(&st, 0.25, 1.5);
  dd[6] = curand_log_normal_double(&st, 0.25, 1.5);
  fo[8] = curand_uniform(&st);
  fo[9] = (float)curand_poisson(&st, 3.5);
}

__global__ void k_philox4(float *f) {
  int s = threadIdx.x;
  curandStatePhilox4_32_10_t st;
  curand_init(99, s, s, &st);
  float *fo = f + s * 16;
  fo[0] = curand_uniform(&st);
  float4 u = curand_uniform4(&st);
  fo[1] = u.x; fo[2] = u.y; fo[3] = u.z; fo[4] = u.w;
  float4 n = curand_normal4(&st);
  fo[5] = n.x; fo[6] = n.y; fo[7] = n.z; fo[8] = n.w;
  uint4 r = curand4(&st);
  fo[9] = __uint_as_float(r.x); fo[10] = __uint_as_float(r.w);
  double2 u2 = curand_uniform2_double(&st);
  fo[11] = (float)u2.x; fo[12] = (float)u2.y;
  fo[13] = curand_normal(&st);
}

template <class St>
__global__ void k_poisson_known(unsigned *o, double lam) {
  int t = threadIdx.x;
  St st;
  curand_init(11, t, 0, &st);
  for (int i = 0; i < 4; ++i) o[t * 4 + i] = curand_poisson(&st, lam);
}

// mean of curand_poisson(lambda) over 256 x 64 draws
template <class St>
__global__ void k_poisson(double lambda, unsigned long long *sum) {
  int s = blockIdx.x * blockDim.x + threadIdx.x;
  St st;
  curand_init(5, s, 0, &st);
  unsigned long long a = 0;
  for (int i = 0; i < 64; ++i) a += curand_poisson(&st, lambda);
  sum[s] = a;
}

template <class St>
static void run(const char *tag, const unsigned *special, const unsigned *skip, const unsigned *kf,
                const unsigned long long *kd, const unsigned *kp) {
  unsigned *du, hu[48];
  float *df, hf[64 * 16];
  double *dd, hd[64 * 8];
  unsigned long long *ds, hs[256];
  cudaMalloc(&du, sizeof hu); cudaMalloc(&df, sizeof hf); cudaMalloc(&dd, sizeof hd); cudaMalloc(&ds, sizeof hs);
  char what[64];
  k_special<St><<<1, 32>>>(du);
  cudaMemcpy(hu, du, sizeof hu, cudaMemcpyDeviceToHost);
  snprintf(what, sizeof what, "%s special", tag); cmp32(what, hu, special, 48);
  k_skip<St><<<1, 1>>>(du);
  cudaMemcpy(hu, du, 16, cudaMemcpyDeviceToHost);
  snprintf(what, sizeof what, "%s skip", tag); cmp32(what, hu, skip, 4);
  cudaMemset(df, 0, sizeof hf); cudaMemset(dd, 0, sizeof hd);
  k_float<St><<<1, 64>>>(df, dd);
  cudaMemcpy(hf, df, sizeof hf, cudaMemcpyDeviceToHost);
  cudaMemcpy(hd, dd, sizeof hd, cudaMemcpyDeviceToHost);
  const int th[2] = {0, 37};
  for (int i = 0; i < 2; ++i) {
    unsigned gf[10];
    unsigned long long gd[7];
    memcpy(gf, hf + th[i] * 16, sizeof gf);
    memcpy(gd, hd + th[i] * 8, sizeof gd);
    snprintf(what, sizeof what, "%s float t%d", tag, th[i]); cmp32(what, gf, kf + i * 10, 10, "xaaaaaaaxx");
    snprintf(what, sizeof what, "%s double t%d", tag, th[i]); cmp64(what, gd, kd + i * 7, 7, "xaaaaaa");
  }
  k_poisson_known<St><<<1, 8>>>(du, 5000.0);
  cudaMemcpy(hu, du, 32 * 4, cudaMemcpyDeviceToHost);
  snprintf(what, sizeof what, "%s poisson(5000)", tag); cmp32(what, hu, kp, 32);
  k_poisson_known<St><<<1, 8>>>(du, 10.0);
  cudaMemcpy(hu, du, 32 * 4, cudaMemcpyDeviceToHost);
  snprintf(what, sizeof what, "%s poisson(10)", tag); cmp32(what, hu, kp + 32, 32);
  const double lams[2] = {100.0, 5000.0};
  for (double lam : lams) {
    k_poisson<St><<<4, 64>>>(lam, ds);
    cudaMemcpy(hs, ds, sizeof hs, cudaMemcpyDeviceToHost);
    double m = 0;
    for (int i = 0; i < 256; ++i) m += (double)hs[i];
    m /= 256.0 * 64.0;
    // standard error of the mean: sqrt(lambda / 16384)
    if (!(m > lam - 6 * __builtin_sqrt(lam / 16384.0) && m < lam + 6 * __builtin_sqrt(lam / 16384.0))) {
      printf("%s poisson(%g) mean %g\n", tag, lam, m);
      bad++;
    }
  }
  cudaFree(du); cudaFree(df); cudaFree(dd); cudaFree(ds);
}

int main() {
  run<curandStateXORWOW_t>("xorwow", k_special_xorwow, k_skip_xorwow, k_float_xorwow, k_double_xorwow, k_poisson_xorwow);
  run<curandStatePhilox4_32_10_t>("philox", k_special_philox, k_skip_philox, k_float_philox, k_double_philox, k_poisson_philox);
  run<curandStateMRG32k3a_t>("mrg", k_special_mrg, k_skip_mrg, k_float_mrg, k_double_mrg, k_poisson_mrg);
  float *df, hf[64 * 16];
  cudaMalloc(&df, sizeof hf);
  cudaMemset(df, 0, sizeof hf);
  k_philox4<<<1, 64>>>(df);
  cudaMemcpy(hf, df, sizeof hf, cudaMemcpyDeviceToHost);
  const int th[2] = {0, 37};
  for (int i = 0; i < 2; ++i) {
    unsigned g[14];
    memcpy(g, hf + th[i] * 16, sizeof g);
    cmp32("philox4", g, k_ph4 + i * 14, 14, "xxxxxaaaaxxxxa");
  }
  cudaFree(df);
  printf("transcendental outputs bit-identical to cuRAND: %d/%d\n", approx_exact, approx);
  printf("%s (%d mismatches)\n", bad ? "FAIL" : "OK", bad);
  return bad ? 1 : 0;
}
