// cublasLtMatmul against a host reference: f32 with every supported epilogue
// (DEFAULT, RELU, BIAS, RELU_BIAS, GELU, GELU_BIAS), transposes, D separate
// from C with its own leading dimension, f16 in / f16 out with D == C,
// bf16 in / f32 out with device pointer mode, strided batches, attribute
// round trips, and no heuristic for an fp8 problem.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublasLt.h>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

static int failures = 0;
#define CHECK(c) do { if (!(c)) { printf("check failed line %d: %s\n", __LINE__, #c); ++failures; } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
  printf("line %d: status %d\n", __LINE__, (int)s_); ++failures; } } while (0)

static unsigned seed = 777u;
static float frand() { seed = seed * 1664525u + 1013904223u; return ((seed >> 9) & 0xffff) / 32768.0f - 1.0f; }

template <class T> static T cvt(float v);
template <> float cvt<float>(float v) { return v; }
template <> __half cvt<__half>(float v) { return __float2half(v); }
template <> __nv_bfloat16 cvt<__nv_bfloat16>(float v) { return __float2bfloat16(v); }
static float tof(float v) { return v; }
static float tof(__half v) { return __half2float(v); }
static float tof(__nv_bfloat16 v) { return __bfloat162float(v); }

template <class T>
static T *to_dev(const std::vector<T> &h) {
  T *d = nullptr;
  cudaMalloc(&d, h.size() * sizeof(T) + 16);
  cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
  return d;
}
template <class T>
static std::vector<T> from_dev(const T *d, size_t n) {
  std::vector<T> h(n);
  cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
  return h;
}

static double epi(int e, double v, double bias) {
  if (e & 4) v += bias;
  if (e & 2) v = v > 0 ? v : 0;
  if (e & 32) v = 0.5 * v * (1.0 + std::tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)));
  return v;
}

static cudaDataType_t dt(float) { return CUDA_R_32F; }
static cudaDataType_t dt(__half) { return CUDA_R_16F; }
static cudaDataType_t dt(__nv_bfloat16) { return CUDA_R_16BF; }

// one problem: TA inputs, TC output, batch entries strided
template <class TA, class TC>
static void run(cublasLtHandle_t lt, cudaStream_t s, int m, int n, int k, bool ta, bool tb, int epilogue,
                bool same_cd, bool device_scalars, int batch, double tol, const char *what) {
  const int ra = ta ? k : m, ca = ta ? m : k, rb = tb ? n : k, cb = tb ? k : n;
  const int lda = ra + (sizeof(TA) == 4 ? 1 : 0), ldb = rb, ldc = m + (same_cd ? 0 : 1), ldd = same_cd ? ldc : m + 3;
  const long long sa = (long long)lda * ca, sb = (long long)ldb * cb, sc = (long long)ldc * n, sd = (long long)ldd * n;
  std::vector<TA> A(sa * batch), B(sb * batch);
  std::vector<TC> C(sc * batch), bias(m);
  for (auto &v : A) v = cvt<TA>(frand());
  for (auto &v : B) v = cvt<TA>(frand());
  for (auto &v : C) v = cvt<TC>(frand());
  for (auto &v : bias) v = cvt<TC>(frand());
  const float alpha = 0.75f, beta = same_cd ? 0.f : 0.5f;
  TA *dA = to_dev(A), *dB = to_dev(B);
  TC *dC = to_dev(C), *dbias = to_dev(bias);
  TC *dD = dC;
  if (!same_cd) cudaMalloc(&dD, sizeof(TC) * sd * batch);
  float *dsc = nullptr;
  cudaMalloc(&dsc, 2 * sizeof(float));
  const float sc2[2] = {alpha, beta};
  cudaMemcpy(dsc, sc2, sizeof sc2, cudaMemcpyHostToDevice);

  cublasLtMatmulDesc_t op;
  CB(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  const cublasOperation_t opa = ta ? CUBLAS_OP_T : CUBLAS_OP_N, opb = tb ? CUBLAS_OP_T : CUBLAS_OP_N;
  CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opa, sizeof(opa)));
  CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opb, sizeof(opb)));
  const cublasLtEpilogue_t ep = (cublasLtEpilogue_t)epilogue;
  CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep)));
  if (epilogue & 4) CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &dbias, sizeof(dbias)));
  if (device_scalars) {
    const cublasLtPointerMode_t pm = CUBLASLT_POINTER_MODE_DEVICE;
    CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm)));
  }
  cublasLtEpilogue_t back = CUBLASLT_EPILOGUE_DEFAULT;
  size_t written = 0;
  CB(cublasLtMatmulDescGetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &back, sizeof(back), &written));
  CHECK(back == ep && written == sizeof(back));
  cublasLtMatrixLayout_t La, Lb, Lc, Ld;
  CB(cublasLtMatrixLayoutCreate(&La, dt(TA()), ra, ca, lda));
  CB(cublasLtMatrixLayoutCreate(&Lb, dt(TA()), rb, cb, ldb));
  CB(cublasLtMatrixLayoutCreate(&Lc, dt(TC()), m, n, ldc));
  CB(cublasLtMatrixLayoutCreate(&Ld, dt(TC()), m, n, ldd));
  if (batch > 1) {
    const int32_t bc = batch;
    const int64_t st[4] = {sa, sb, sc, sd};
    cublasLtMatrixLayout_t L[4] = {La, Lb, Lc, Ld};
    for (int i = 0; i < 4; ++i) {
      CB(cublasLtMatrixLayoutSetAttribute(L[i], CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)));
      CB(cublasLtMatrixLayoutSetAttribute(L[i], CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &st[i], sizeof(st[i])));
    }
  }
  cublasLtMatmulPreference_t pref;
  CB(cublasLtMatmulPreferenceCreate(&pref));
  const size_t ws = 0;
  CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
  cublasLtMatmulHeuristicResult_t heur;
  int returned = 0;
  CB(cublasLtMatmulAlgoGetHeuristic(lt, op, La, Lb, Lc, Ld, pref, 1, &heur, &returned));
  CHECK(returned == 1);
  if (returned == 1) {
    CB(cublasLtMatmul(lt, op, device_scalars ? (const void *)dsc : &alpha, dA, La, dB, Lb,
                      device_scalars ? (const void *)(dsc + 1) : &beta, dC, Lc, dD, Ld, &heur.algo, nullptr, 0, s));
    cudaStreamSynchronize(s);
    auto D = from_dev(dD, same_cd ? sc * batch : sd * batch);
    int bad = 0;
    for (int b = 0; b < batch; ++b)
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) {
          double acc = 0, scale = 0;
          for (int l = 0; l < k; ++l) {
            const double a = tof(ta ? A[b * sa + l + (size_t)i * lda] : A[b * sa + i + (size_t)l * lda]);
            const double bb = tof(tb ? B[b * sb + j + (size_t)l * ldb] : B[b * sb + l + (size_t)j * ldb]);
            acc += a * bb;
            scale += std::fabs(a * bb);
          }
          double v = alpha * acc;
          if (beta != 0) v += beta * tof(C[b * sc + i + (size_t)j * ldc]);
          const double want = epi(epilogue, v, tof(bias[i]));
          const double got = tof(D[b * (same_cd ? sc : sd) + i + (size_t)j * ldd]);
          if (!(std::fabs(got - want) <= tol * (1.0 + scale))) {
            if (bad++ < 5) printf("%s: (%d,%d,%d) got %f want %f\n", what, b, i, j, got, want);
          }
        }
    if (bad) ++failures;
  }
  cublasLtMatmulPreferenceDestroy(pref);
  cublasLtMatrixLayoutDestroy(La); cublasLtMatrixLayoutDestroy(Lb);
  cublasLtMatrixLayoutDestroy(Lc); cublasLtMatrixLayoutDestroy(Ld);
  cublasLtMatmulDescDestroy(op);
  cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dbias); cudaFree(dsc);
  if (!same_cd) cudaFree(dD);
}

int main() {
  cublasLtHandle_t lt;
  CB(cublasLtCreate(&lt));
  cudaStream_t s;
  cudaStreamCreate(&s);
  const int epis[6] = {CUBLASLT_EPILOGUE_DEFAULT, CUBLASLT_EPILOGUE_RELU, CUBLASLT_EPILOGUE_BIAS,
                       CUBLASLT_EPILOGUE_RELU_BIAS, CUBLASLT_EPILOGUE_GELU, CUBLASLT_EPILOGUE_GELU_BIAS};
  for (int e : epis) {
    run<float, float>(lt, s, 37, 29, 50, true, false, e, false, false, 1, 1e-4, "f32 TN");
    run<float, float>(lt, s, 70, 66, 19, false, true, e, false, false, 1, 1e-4, "f32 NT");
  }
  run<__half, __half>(lt, s, 64, 32, 48, false, false, CUBLASLT_EPILOGUE_GELU_BIAS, true, false, 1, 1e-2, "f16 gelu_bias");
  run<__half, __half>(lt, s, 128, 72, 64, true, false, CUBLASLT_EPILOGUE_RELU_BIAS, true, false, 1, 1e-2, "f16 relu_bias");
  run<__nv_bfloat16, float>(lt, s, 40, 24, 32, false, true, CUBLASLT_EPILOGUE_RELU_BIAS, false, true, 1, 1e-4,
                            "bf16 relu_bias device scalars");
  run<float, float>(lt, s, 33, 17, 21, false, false, CUBLASLT_EPILOGUE_DEFAULT, false, false, 3, 1e-4, "f32 batched");
  run<float, float>(lt, s, 64, 64, 64, true, true, CUBLASLT_EPILOGUE_RELU, false, false, 2, 1e-4, "f32 batched relu");

  // fp8 problem: no heuristic, so callers fall back
  {
    cublasLtMatmulDesc_t op;
    CB(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasLtMatrixLayout_t l8, lo;
    CB(cublasLtMatrixLayoutCreate(&l8, CUDA_R_8F_E4M3, 16, 16, 16));
    CB(cublasLtMatrixLayoutCreate(&lo, CUDA_R_16BF, 16, 16, 16));
    const cublasOperation_t t = CUBLAS_OP_T;
    CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof(t)));
    cublasLtMatmulPreference_t pref;
    CB(cublasLtMatmulPreferenceCreate(&pref));
    cublasLtMatmulHeuristicResult_t heur;
    int returned = -1;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, op, l8, l8, l8, l8, pref, 1, &heur, &returned);
    CHECK(st != CUBLAS_STATUS_SUCCESS || returned == 0);
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(l8);
    cublasLtMatrixLayoutDestroy(lo);
    cublasLtMatmulDescDestroy(op);
  }
  cudaStreamDestroy(s);
  cublasLtDestroy(lt);
  if (failures) { printf("FAIL (%d)\n", failures); return 1; }
  printf("OK\n");
  return 0;
}
