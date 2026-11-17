// Directed-rounding arithmetic and conversion intrinsics, checked bit for bit
// against the host FPU running in the same rounding mode.
#include <cuda_runtime.h>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstring>

#define N 512
#pragma STDC FENV_ACCESS ON

__global__ void ops(const float *a, const float *b, const double *d, const long long *l, float *of, int *oi,
                    double *od) {
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  if (i >= N) return;
  float x = a[i], y = b[i];
  float *f = of + 12 * i;
  f[0] = __fadd_rd(x, y); f[1] = __fadd_ru(x, y); f[2] = __fadd_rz(x, y); f[3] = __fadd_rn(x, y);
  f[4] = __fmul_rd(x, y); f[5] = __fmul_ru(x, y); f[6] = __fdiv_rz(x, y); f[7] = __fdiv_ru(x, y);
  f[8] = __double2float_rd(d[i]); f[9] = __double2float_ru(d[i]); f[10] = __ll2float_rd(l[i]);
  f[11] = __fsqrt_rd(fabsf(x));
  int *n = oi + 4 * i;
  n[0] = __float2int_rd(x * 1000.f); n[1] = __float2int_ru(x * 1000.f); n[2] = __float2int_rz(x * 1000.f);
  n[3] = __float2int_rn(x * 1000.f);
  double *e = od + 2 * i;
  e[0] = __dadd_rd(d[i], (double)y); e[1] = __dmul_ru(d[i], (double)x);
}

static unsigned rng = 12345u;
static unsigned next() { rng = rng * 1664525u + 1013904223u; return rng; }

int main() {
  float a[N], b[N], rf[12 * N];
  double d[N], rd[2 * N];
  long long l[N];
  int ri[4 * N];
  for (int i = 0; i < N; ++i) {
    a[i] = (float)((int)(next() % 200000) - 100000) / 777.0f;
    b[i] = (float)((int)(next() % 200000) - 100000) / 313.0f + 0.5f;
    d[i] = (double)a[i] / 3.0 + 1e-9 * (double)(next() % 1000);
    l[i] = ((long long)next() << 31) ^ next();
  }
  float *da, *db, *df; double *dd, *ddo; long long *dl; int *di;
  cudaMalloc(&da, sizeof a); cudaMalloc(&db, sizeof b); cudaMalloc(&dd, sizeof d); cudaMalloc(&dl, sizeof l);
  cudaMalloc(&df, sizeof rf); cudaMalloc(&di, sizeof ri); cudaMalloc(&ddo, sizeof rd);
  cudaMemcpy(da, a, sizeof a, cudaMemcpyHostToDevice); cudaMemcpy(db, b, sizeof b, cudaMemcpyHostToDevice);
  cudaMemcpy(dd, d, sizeof d, cudaMemcpyHostToDevice); cudaMemcpy(dl, l, sizeof l, cudaMemcpyHostToDevice);
  ops<<<(N + 127) / 128, 128>>>(da, db, dd, dl, df, di, ddo);
  cudaMemcpy(rf, df, sizeof rf, cudaMemcpyDeviceToHost);
  cudaMemcpy(ri, di, sizeof ri, cudaMemcpyDeviceToHost);
  cudaMemcpy(rd, ddo, sizeof rd, cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < N; ++i) {
    volatile float x = a[i], y = b[i];
    volatile double dv = d[i];
    volatile long long lv = l[i];
    float want[12];
    std::fesetround(FE_DOWNWARD); want[0] = x + y; want[4] = x * y; want[8] = (float)dv; want[10] = (float)lv;
    want[11] = std::sqrt(std::fabs((float)x));
    volatile double ed0 = dv + (double)y;
    std::fesetround(FE_UPWARD); want[1] = x + y; want[5] = x * y; want[7] = x / y; want[9] = (float)dv;
    volatile double ed1 = dv * (double)x;
    std::fesetround(FE_TOWARDZERO); want[2] = x + y; want[6] = x / y;
    std::fesetround(FE_TONEAREST); want[3] = x + y;
    for (int k = 0; k < 12; ++k)
      if (std::memcmp(&want[k], &rf[12 * i + k], 4)) {
        if (bad < 8) printf("[%d] op %d: %a vs %a\n", i, k, rf[12 * i + k], want[k]);
        bad++;
      }
    float s = x * 1000.f;
    int wi[4] = {(int)std::floor(s), (int)std::ceil(s), (int)std::trunc(s), (int)std::nearbyint(s)};
    for (int k = 0; k < 4; ++k)
      if (wi[k] != ri[4 * i + k]) { if (bad < 8) printf("[%d] cvt %d: %d vs %d\n", i, k, ri[4 * i + k], wi[k]); bad++; }
    if (rd[2 * i] != ed0 || rd[2 * i + 1] != ed1) { if (bad < 8) printf("[%d] double ops\n", i); bad++; }
  }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
