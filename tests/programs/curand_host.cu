// cuRAND host API against known answers from NVIDIA's cuRAND 10.3.10
// (CUDA 12.9): XORWOW, PHILOX4_32_10 and MRG32K3A device generators
// (curandGenerate, Uniform, UniformDouble, Normal, NormalDouble, LogNormal,
// LogNormalDouble; offsets, consecutive calls, LEGACY ordering for MRG32K3A),
// host generators, streams and status codes, at sample positions that cover
// the generators' state interleaving.  Integer and uniform outputs are
// compared bit for bit, normals to a tolerance (bit-identical on NVIDIA GPUs;
// the count is printed).
#include <curand.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static const unsigned int h_u32_xorwow[16] = {
  0x253d5e15u, 0xd1f7605au, 0x8ce6f6f8u, 0x4b79ff67u, 0xde75663fu, 0xe5dcbadau,
  0x6f558604u, 0xed29ae49u, 0xd739dd29u, 0x245d7680u, 0xc1f43c73u, 0xc5ab68dfu,
  0xa4d12b83u, 0x406c7b5au, 0xf894275au, 0x886b85f1u,
};
static const unsigned int h_u32b_xorwow[9] = {
  0xad509232u, 0x940987c5u, 0x67dd4b9fu, 0x98077018u, 0x0ededc00u, 0xffe812b4u,
  0xf5f38601u, 0xd4908f79u, 0x02c801e9u,
};
static const unsigned int h_off_xorwow[9] = {
  0x8fd7f983u, 0x7b31e9d4u, 0xdeed4125u, 0x693ba729u, 0x3bfb5e75u, 0x9656fedau,
  0x7c0b2706u, 0xf2ed724eu, 0xb17ffb12u,
};
static const unsigned int h_uniform_xorwow[9] = {
  0x3e14f578u, 0x3f51f760u, 0x3f0ce6f7u, 0x3e96f3ffu, 0x3f5e7566u, 0x3f65dcbbu,
  0x3edeab0cu, 0x3f6d29aeu, 0x3f5739ddu,
};
static const unsigned int h_normal_xorwow[9] = {
  0x3f47ede3u, 0xbfe69a1bu, 0xbe8fcb67u, 0x3f104495u, 0x3ed3fce9u, 0x3fa6127au,
  0x3ff83209u, 0x3ee8f35cu, 0x3fa4caedu,
};
static const unsigned int h_lognormal_xorwow[9] = {
  0x40fb8f79u, 0x3d37f0adu, 0x3f70aeceu, 0x40a2d992u, 0x407185a7u, 0x41b0ad23u,
  0x429f5d97u, 0x408310d7u, 0x41ad2de3u,
};
static const unsigned long long h_udouble_xorwow[9] = {
  0x3fdbd561cb7abc2bull, 0x3feda53518d7605aull, 0x3fe9faa2cee6f6f8ull, 0x3fd3bf5f4073fecfull,
  0x3fe00a345c956640ull, 0x3fef9f6378fcbadaull, 0x3fdd216d58cdb5e5ull, 0x3fe133f7dd830edaull,
  0x3fcb1e6c26d9a8baull,
};
static const unsigned long long h_ndouble_xorwow[9] = {
  0x3fd6f597c59bea14ull, 0xbff3d55ef2db6411ull, 0xbfb76c3e15c318a5ull, 0xbfd853de628f3853ull,
  0xbf9efc029c343a6dull, 0x3fca69caf3e14f03ull, 0x3ff71a02d20cd77eull, 0x3ff00ab2fe44765full,
  0x3fcc03f56293a895ull,
};
static const unsigned long long h_lndouble_xorwow[9] = {
  0x40019808a9fbf4f7ull, 0x3fc999ec132597e7ull, 0x3ff1e8e5ce0407d4ull, 0x3fe73b8d3debb74aull,
  0x3ff3a1fedede8fceull, 0x3ffbff63271b099aull, 0x4026659b72de41fcull, 0x40171bd8d717dbaaull,
  0x3ffc873b96b4fe2full,
};
static const unsigned int h_hostgen_xorwow[9] = {
  0x253d5e15u, 0xd1f7605au, 0x8ce6f6f8u, 0x4b79ff67u, 0xde75663fu, 0xe5dcbadau,
  0x6f558604u, 0xed29ae49u, 0xd739dd29u,
};
static const unsigned int h_u32_philox[16] = {
  0x2090b348u, 0xda7cf0abu, 0x4401906fu, 0xcbca470eu, 0x52fc7c75u, 0x3aad5500u,
  0x7a6635c0u, 0x3734acf6u, 0x71c59ae0u, 0xdf22962du, 0xbd10239au, 0xc0712926u,
  0x8e29d01au, 0x9eeede35u, 0x147edd50u, 0x5dc7646eu,
};
static const unsigned int h_u32b_philox[9] = {
  0x14a762d7u, 0xeb02ba3au, 0x0bb4bef5u, 0xf998a4bdu, 0xa49bdb3eu, 0x9eb47358u,
  0x98d83791u, 0x50e89811u, 0x544eed74u,
};
static const unsigned int h_off_philox[9] = {
  0x529a69d1u, 0x629b4dbau, 0x1eeced59u, 0x5a2c11deu, 0x6316ca7au, 0x4ad9cdd4u,
  0xdf57926au, 0x0abf0cc4u, 0x1e102a11u,
};
static const unsigned int h_uniform_philox[9] = {
  0x3e0242cdu, 0x3f5a7cf1u, 0x3e880321u, 0x3f4bca47u, 0x3ea5f8f9u, 0x3e6ab554u,
  0x3ef4cc6cu, 0x3e5cd2b4u, 0x3ee38b36u,
};
static const unsigned int h_normal_philox[9] = {
  0xbfcee929u, 0x3f9d54f1u, 0xbfc7bfccu, 0x3eede2b7u, 0xbe9260feu, 0x3d97f65eu,
  0x3f97e36bu, 0x3e85360eu, 0xbfb42b85u,
};
static const unsigned int h_lognormal_philox[9] = {
  0x3d852beau, 0x419a1f7cu, 0x3d94f06au, 0x40859decu, 0x3f6e43eeu, 0x3ff4cc25u,
  0x418d8e65u, 0x40318c34u, 0x3dca3dd7u,
};
static const unsigned long long h_udouble_philox[9] = {
  0x3feb4f9e35f0b348ull, 0x3fe97948a5c19070ull, 0x3fbcbe178b76f1acull, 0x3fb47eda813b849cull,
  0x3fae2a7fc933f178ull, 0x3fe9e18af1fe18d8ull, 0x3fcb9a579298d702ull, 0x3feadefbec2feb3cull,
  0x3fecf77fceea1888ull,
};
static const unsigned long long h_ndouble_philox[9] = {
  0xbfe143cd7d47b538ull, 0x3fc48fa22ccec994ull, 0x3ff02192defaa9c0ull, 0x3ffd50e49657caf7ull,
  0x3ff6639d59125b33ull, 0x3fba14afbac4707aull, 0xbff7b08d1e7b44c9ull, 0x3fedf36f5f4c3c83ull,
  0x3ff8bccbafed164full,
};
static const unsigned long long h_lndouble_philox[9] = {
  0x3fe24aaaff6e6e02ull, 0x3ffa245272390b2dull, 0x40174d9c945b769dull, 0x40340d8af9038987ull,
  0x4024f3236af0fe3aull, 0x3ff7efc0bfcbe26cull, 0x3fc1d596ab193b61ull, 0x4014e90bdf61f30aull,
  0x402a1bf1ea40b070ull,
};
static const unsigned int h_hostgen_philox[9] = {
  0x2090b348u, 0xda7cf0abu, 0x4401906fu, 0xcbca470eu, 0x52fc7c75u, 0x3aad5500u,
  0x7a6635c0u, 0x3734acf6u, 0x71c59ae0u,
};
static const unsigned int h_u32_mrg[16] = {
  0xc96891f0u, 0x26f0d612u, 0xef269080u, 0xfc8fa50eu, 0x4df33f46u, 0xa85b4ff8u,
  0x9dda211du, 0x44f3c35fu, 0xce213c30u, 0xb444facfu, 0x375a254du, 0x9650c684u,
  0xb1106c59u, 0x565bc969u, 0x647c101du, 0x94478981u,
};
static const unsigned int h_u32b_mrg[9] = {
  0x3fbda754u, 0xff948a44u, 0x484a024cu, 0x25629ddcu, 0x1a6fc3a4u, 0x2277e413u,
  0xe8c7a854u, 0xd9ba86eau, 0x2c4e7253u,
};
static const unsigned int h_off_mrg[9] = {
  0x5f0b5eeau, 0x311e3eeeu, 0x10502d01u, 0x7d845b37u, 0x0028b02du, 0x5d41d4abu,
  0x46556cafu, 0x25a2e351u, 0x4352ae6bu,
};
static const unsigned int h_uniform_mrg[9] = {
  0x3f496892u, 0x3e1bc358u, 0x3f6f2691u, 0x3f7c8fa5u, 0x3e9be67fu, 0x3f285b50u,
  0x3f1dda21u, 0x3e89e787u, 0x3f4e213cu,
};
static const unsigned int h_normal_mrg[9] = {
  0xbeb8a795u, 0xbf175e37u, 0xbfdbf8ffu, 0xbf66d00cu, 0x3e090120u, 0x3fa68291u,
  0x3d39394cu, 0x3ee5c249u, 0x3d57b567u,
};
static const unsigned int h_lognormal_mrg[9] = {
  0x3f4d2d2cu, 0x3f015cadu, 0x3d592c41u, 0x3e8b164eu, 0x4009e451u, 0x41b1e3a0u,
  0x3fe70330u, 0x4081711cu, 0x3fea7a11u,
};
static const unsigned long long h_udouble_mrg[9] = {
  0x3fe92d123e0dcbe5ull, 0x3fc3786b09654f63ull, 0x3fede4d21007cf80ull, 0x3fef91f4a1c628b9ull,
  0x3fd37ccfd1a8e5abull, 0x3fe50b69ff0e518aull, 0x3fe3bb4423bbe2a2ull, 0x3fd13cf0d7d2c0a1ull,
  0x3fe9c42786092445ull,
};
static const unsigned long long h_ndouble_mrg[9] = {
  0xbfd714f307ceeb23ull, 0xbfe2ebc6fa79b86cull, 0xbffb7f1fab5cbf8dull, 0xbfecda02b85eee3bull,
  0x3fc120245eebc93aull, 0x3ff4d05230d6c15eull, 0x3fa7272b5e038c5full, 0x3fdcb84952dda7d6ull,
  0x3faaf6b470a321b3ull,
};
static const unsigned long long h_lndouble_mrg[9] = {
  0x3fe7ebc49df8871eull, 0x3fe0ece52dba759full, 0x3fb8f6643262145aull, 0x3fd540955e6ed011ull,
  0x3ff91c3dc56d534aull, 0x402212c4e0b2672dull, 0x3ff5fc7e885eb3f0ull, 0x400423186f467567ull,
  0x3ff63baefa5662b3ull,
};
static const unsigned int h_hostgen_mrg[9] = {
  0xc96891f0u, 0x26f0d612u, 0xef269080u, 0xfc8fa50eu, 0x4df33f46u, 0xa85b4ff8u,
  0x9dda211du, 0x44f3c35fu, 0xce213c30u,
};
static const unsigned int h_u32_mrg_legacy[16] = {
  0xc96891f0u, 0x26f0d612u, 0xef269080u, 0xfc8fa50eu, 0x4df33f46u, 0xa85b4ff8u,
  0x9650c684u, 0xac5068d7u, 0xebc62b9bu, 0x69c12dffu, 0xac2b1a4eu, 0x7b5ff62du,
  0x39b9cab5u, 0x1b9e6b69u, 0x1f4ece68u, 0xd3d4158du,
};

static const size_t IDX[] = {0, 1, 2, 3, 5, 4095, 4096, 4097, 65535, 65536, 81919, 81920, 262143, 262144, 262147, 1048575};
static const int NI = 9, NU = 16;
static int bad = 0;
static int approx = 0, approx_exact = 0;
// tol = 0: bit for bit; otherwise relative tolerance (outputs through log /
// sin / cos / exp, bit-identical on NVIDIA GPUs only; the exact ones are counted)
template <class T, class B>
static void check(const char *what, const std::vector<T> &v, const B *want, int n, double tol = 0) {
  for (int i = 0; i < n; ++i) {
    B got;
    memcpy(&got, &v[IDX[i]], sizeof got);
    T wv;
    memcpy(&wv, &want[i], sizeof wv);
    double g = (double)v[IDX[i]], wd = (double)wv;
    if (tol) { approx++; approx_exact += got == want[i]; }
    if (tol ? !(std::fabs(g - wd) <= tol * (std::fabs(wd) > 1 ? std::fabs(wd) : 1)) : got != want[i]) {
      if (bad < 20) printf("%s[%zu]: %llx vs %llx\n", what, IDX[i], (unsigned long long)got, (unsigned long long)want[i]);
      bad++;
    }
  }
}
#define CK(x)                                                     \
  do {                                                            \
    curandStatus_t s_ = (x);                                      \
    if (s_ != CURAND_STATUS_SUCCESS) {                            \
      printf("%s:%d: status %d\n", __FILE__, __LINE__, (int)s_); \
      bad++;                                                      \
    }                                                             \
  } while (0)

template <class T>
static std::vector<T> dev_gen(curandRngType_t type, size_t n, int kind, unsigned long long offset = 0,
                              curandOrdering_t ord = CURAND_ORDERING_PSEUDO_DEFAULT, size_t skip_first = 0) {
  curandGenerator_t g;
  T *d;
  cudaMalloc(&d, sizeof(T) * (n > skip_first ? n : skip_first));
  CK(curandCreateGenerator(&g, type));
  CK(curandSetGeneratorOrdering(g, ord));
  CK(curandSetPseudoRandomGeneratorSeed(g, 1234));
  if (offset) CK(curandSetGeneratorOffset(g, offset));
  if (skip_first) CK(curandGenerate(g, (unsigned *)d, skip_first));
  switch (kind) {
    case 0: CK(curandGenerate(g, (unsigned *)d, n)); break;
    case 1: CK(curandGenerateUniform(g, (float *)d, n)); break;
    case 2: CK(curandGenerateNormal(g, (float *)d, n, 0.f, 1.f)); break;
    case 3: CK(curandGenerateLogNormal(g, (float *)d, n, 0.5f, 2.f)); break;
    case 4: CK(curandGenerateUniformDouble(g, (double *)d, n)); break;
    case 5: CK(curandGenerateNormalDouble(g, (double *)d, n, 0., 1.)); break;
    case 6: CK(curandGenerateLogNormalDouble(g, (double *)d, n, 0.25, 1.5)); break;
  }
  std::vector<T> h(n);
  cudaMemcpy(h.data(), d, sizeof(T) * n, cudaMemcpyDeviceToHost);
  CK(curandDestroyGenerator(g));
  cudaFree(d);
  return h;
}

struct Tabs {
  const unsigned *u32, *u32b, *off, *uniform, *normal, *lognormal, *hostgen;
  const unsigned long long *udouble, *ndouble, *lndouble;
};

static void run(const char *tag, curandRngType_t type, const Tabs &k) {
  char w[64];
  const size_t N = 1 << 20, NF = 1 << 16;
#define CHECK(name, vec, tab, n, ...) (snprintf(w, sizeof w, "%s %s", tag, name), check(w, vec, tab, n, ##__VA_ARGS__))
  CHECK("u32", dev_gen<unsigned>(type, N, 0), k.u32, NU);
  CHECK("u32 second call", dev_gen<unsigned>(type, NF, 0, 0, CURAND_ORDERING_PSEUDO_DEFAULT, N), k.u32b, NI);
  CHECK("u32 offset", dev_gen<unsigned>(type, NF, 0, 1000), k.off, NI);
  CHECK("u32 best", dev_gen<unsigned>(type, NF, 0, 0, CURAND_ORDERING_PSEUDO_BEST), k.u32, NI);
  CHECK("uniform", dev_gen<float>(type, NF, 1), k.uniform, NI);
  CHECK("normal", dev_gen<float>(type, NF, 2), k.normal, NI, 2e-5);
  CHECK("lognormal", dev_gen<float>(type, NF, 3), k.lognormal, NI, 2e-5);
  CHECK("udouble", dev_gen<double>(type, NF, 4), k.udouble, NI);
  CHECK("ndouble", dev_gen<double>(type, NF, 5), k.ndouble, NI, 1e-12);
  CHECK("lndouble", dev_gen<double>(type, NF, 6), k.lndouble, NI, 1e-12);

  // host generator: same integer stream; normals within float rounding of the device's
  curandGenerator_t g;
  std::vector<unsigned> hu(NF);
  CK(curandCreateGeneratorHost(&g, type));
  CK(curandSetPseudoRandomGeneratorSeed(g, 1234));
  CK(curandGenerate(g, hu.data(), NF));
  CK(curandDestroyGenerator(g));
  CHECK("host generator u32", hu, k.hostgen, NI);
  std::vector<float> hn(NF), dn = dev_gen<float>(type, NF, 2);
  CK(curandCreateGeneratorHost(&g, type));
  CK(curandSetPseudoRandomGeneratorSeed(g, 1234));
  CK(curandGenerateNormal(g, hn.data(), NF, 0.f, 1.f));
  CK(curandDestroyGenerator(g));
  for (size_t i = 0; i < NF; ++i)
    if (!(std::fabs(hn[i] - dn[i]) <= 1e-4f * (1.f + std::fabs(dn[i])))) {
      if (bad < 20) printf("%s host normal[%zu]: %g vs %g\n", tag, i, hn[i], dn[i]);
      bad++;
      break;
    }
}

int main() {
  int ver = 0;
  CK(curandGetVersion(&ver));
  if (ver < 10000) { printf("version %d\n", ver); bad++; }
  run("xorwow", CURAND_RNG_PSEUDO_XORWOW, {h_u32_xorwow, h_u32b_xorwow, h_off_xorwow, h_uniform_xorwow,
      h_normal_xorwow, h_lognormal_xorwow, h_hostgen_xorwow, h_udouble_xorwow, h_ndouble_xorwow, h_lndouble_xorwow});
  run("philox", CURAND_RNG_PSEUDO_PHILOX4_32_10, {h_u32_philox, h_u32b_philox, h_off_philox, h_uniform_philox,
      h_normal_philox, h_lognormal_philox, h_hostgen_philox, h_udouble_philox, h_ndouble_philox, h_lndouble_philox});
  run("mrg", CURAND_RNG_PSEUDO_MRG32K3A, {h_u32_mrg, h_u32b_mrg, h_off_mrg, h_uniform_mrg,
      h_normal_mrg, h_lognormal_mrg, h_hostgen_mrg, h_udouble_mrg, h_ndouble_mrg, h_lndouble_mrg});
  check("mrg u32 legacy", dev_gen<unsigned>(CURAND_RNG_PSEUDO_MRG32K3A, 1 << 20, 0, 0, CURAND_ORDERING_PSEUDO_LEGACY),
        h_u32_mrg_legacy, NU);

  // CURAND_RNG_PSEUDO_DEFAULT is XORWOW
  check("default type", dev_gen<unsigned>(CURAND_RNG_PSEUDO_DEFAULT, 1 << 16, 0), h_u32_xorwow, NI);

  // generation on a user stream, host vs device MRG32K3A uniforms (BEST ordering)
  {
    cudaStream_t st;
    cudaStreamCreate(&st);
    const size_t n = 100000;
    curandGenerator_t g, gh;
    float *d;
    cudaMalloc(&d, n * sizeof(float));
    std::vector<float> hd(n), hh(n);
    CK(curandCreateGenerator(&g, CURAND_RNG_PSEUDO_MRG32K3A));
    CK(curandSetStream(g, st));
    CK(curandSetGeneratorOrdering(g, CURAND_ORDERING_PSEUDO_BEST));
    CK(curandSetPseudoRandomGeneratorSeed(g, 77));
    CK(curandGenerateUniform(g, d, n));
    cudaMemcpyAsync(hd.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    CK(curandCreateGeneratorHost(&gh, CURAND_RNG_PSEUDO_MRG32K3A));
    CK(curandSetGeneratorOrdering(gh, CURAND_ORDERING_PSEUDO_BEST));
    CK(curandSetPseudoRandomGeneratorSeed(gh, 77));
    CK(curandGenerateUniform(gh, hh.data(), n));
    double mean = 0;
    for (size_t i = 0; i < n; ++i) {
      mean += hd[i];
      if (hd[i] != hh[i] || !(hd[i] > 0.f && hd[i] <= 1.f)) {
        if (bad < 20) printf("mrg host/device uniform[%zu]: %g vs %g\n", i, hh[i], hd[i]);
        bad++;
        break;
      }
    }
    mean /= n;
    if (std::fabs(mean - 0.5) > 0.005) { printf("mrg uniform mean %g\n", mean); bad++; }
    CK(curandDestroyGenerator(g));
    CK(curandDestroyGenerator(gh));
    cudaFree(d);
    cudaStreamDestroy(st);
  }

  // status codes
  {
    curandGenerator_t g;
    float *d;
    cudaMalloc(&d, 16 * sizeof(float));
    CK(curandCreateGenerator(&g, CURAND_RNG_PSEUDO_PHILOX4_32_10));
    if (curandSetGeneratorOrdering(g, CURAND_ORDERING_PSEUDO_SEEDED) != CURAND_STATUS_OUT_OF_RANGE) {
      printf("philox seeded\n");
      bad++;
    }
    CK(curandGenerateSeeds(g));
    CK(curandDestroyGenerator(g));
    cudaFree(d);
  }
  printf("transcendental outputs bit-identical to cuRAND: %d/%d\n", approx_exact, approx);
  printf("%s (%d mismatches)\n", bad ? "FAIL" : "OK", bad);
  return bad ? 1 : 0;
}
