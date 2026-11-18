// CUDA 12 DPX intrinsics against host references: __vimax3/__vimin3 (s32, u32,
// s16x2, u16x2, relu), __vimax/__vimin_*_relu, __viaddmax/__viaddmin (with the
// 16-bit lane add wrapping), __vibmax/__vibmin with their predicates.
#include <cstdio>
#include <cstdlib>

#define N 64

__global__ void dpx(const int *a, const int *b, const int *c, unsigned *o, bool *p) {
  const int i = threadIdx.x;
  const int x = a[i], y = b[i], z = c[i];
  const unsigned ux = (unsigned)x, uy = (unsigned)y, uz = (unsigned)z;
  unsigned *r = o + i * 32;
  r[0] = (unsigned)__vimax3_s32(x, y, z);
  r[1] = __vimax3_u32(ux, uy, uz);
  r[2] = (unsigned)__vimin3_s32(x, y, z);
  r[3] = __vimin3_u32(ux, uy, uz);
  r[4] = (unsigned)__vimax3_s32_relu(x, y, z);
  r[5] = (unsigned)__vimin3_s32_relu(x, y, z);
  r[6] = (unsigned)__vimax_s32_relu(x, y);
  r[7] = (unsigned)__vimin_s32_relu(x, y);
  r[8] = (unsigned)__viaddmax_s32(x, y, z);
  r[9] = __viaddmax_u32(ux, uy, uz);
  r[10] = (unsigned)__viaddmin_s32(x, y, z);
  r[11] = __viaddmin_u32(ux, uy, uz);
  r[12] = (unsigned)__viaddmax_s32_relu(x, y, z);
  r[13] = (unsigned)__viaddmin_s32_relu(x, y, z);
  r[14] = __vimax3_s16x2(ux, uy, uz);
  r[15] = __vimax3_u16x2(ux, uy, uz);
  r[16] = __vimin3_s16x2(ux, uy, uz);
  r[17] = __vimin3_u16x2(ux, uy, uz);
  r[18] = __vimax3_s16x2_relu(ux, uy, uz);
  r[19] = __vimin3_s16x2_relu(ux, uy, uz);
  r[20] = __viaddmax_s16x2(ux, uy, uz);
  r[21] = __viaddmax_u16x2(ux, uy, uz);
  r[22] = __viaddmin_s16x2(ux, uy, uz);
  r[23] = __viaddmin_u16x2(ux, uy, uz);
  r[24] = __viaddmax_s16x2_relu(ux, uy, uz);
  r[25] = __viaddmin_s16x2_relu(ux, uy, uz);
  r[26] = __vimax_s16x2_relu(ux, uy);
  r[27] = __vimin_s16x2_relu(ux, uy);
  bool *q = p + i * 12;
  r[28] = (unsigned)__vibmax_s32(x, y, &q[0]);
  r[29] = __vibmin_u32(ux, uy, &q[1]);
  r[30] = __vibmax_s16x2(ux, uy, &q[2], &q[3]);
  r[31] = __vibmin_u16x2(ux, uy, &q[4], &q[5]);
}

static int lane(unsigned v, int i, bool s) { unsigned w = (v >> (16 * i)) & 0xffff; return s ? (int)(short)w : (int)w; }
static int wrap(int v, bool s) { return s ? (int)(short)(v & 0xffff) : (v & 0xffff); }
static int mx(int a, int b) { return a > b ? a : b; }
static int mn(int a, int b) { return a < b ? a : b; }
template <class F> static unsigned pack(unsigned a, unsigned b, unsigned c, bool s, F f) {
  unsigned r = 0;
  for (int i = 0; i < 2; ++i) r |= ((unsigned)f(lane(a, i, s), lane(b, i, s), lane(c, i, s)) & 0xffff) << (16 * i);
  return r;
}

int main() {
  int ha[N], hb[N], hc[N];
  srand(7);
  for (int i = 0; i < N; ++i) {
    ha[i] = rand() * (i % 2 ? 1 : -1) ^ (rand() << 16);
    hb[i] = rand() ^ (rand() << 17);
    hc[i] = (i % 5 == 0) ? ha[i] : (rand() * (i % 3 ? -1 : 1));
  }
  int *da, *db, *dc;
  unsigned *dout;
  bool *dp;
  cudaMalloc(&da, sizeof ha); cudaMalloc(&db, sizeof hb); cudaMalloc(&dc, sizeof hc);
  cudaMalloc(&dout, N * 32 * sizeof(unsigned)); cudaMalloc(&dp, N * 12);
  cudaMemcpy(da, ha, sizeof ha, cudaMemcpyHostToDevice);
  cudaMemcpy(db, hb, sizeof hb, cudaMemcpyHostToDevice);
  cudaMemcpy(dc, hc, sizeof hc, cudaMemcpyHostToDevice);
  dpx<<<1, N>>>(da, db, dc, dout, dp);
  static unsigned r[N * 32];
  static bool q[N * 12];
  cudaMemcpy(r, dout, sizeof r, cudaMemcpyDeviceToHost);
  cudaMemcpy(q, dp, sizeof q, cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < N; ++i) {
    const int x = ha[i], y = hb[i], z = hc[i];
    const unsigned ux = x, uy = y, uz = z;
    unsigned w[32];
    w[0] = mx(mx(x, y), z);
    w[1] = ux > uy ? (ux > uz ? ux : uz) : (uy > uz ? uy : uz);
    w[2] = mn(mn(x, y), z);
    w[3] = ux < uy ? (ux < uz ? ux : uz) : (uy < uz ? uy : uz);
    w[4] = mx(mx(mx(x, y), z), 0);
    w[5] = mx(mn(mn(x, y), z), 0);
    w[6] = mx(mx(x, y), 0);
    w[7] = mx(mn(x, y), 0);
    const int s = (int)(ux + uy);
    w[8] = mx(s, z);
    w[9] = (ux + uy) > uz ? ux + uy : uz;
    w[10] = mn(s, z);
    w[11] = (ux + uy) < uz ? ux + uy : uz;
    w[12] = mx(mx(s, z), 0);
    w[13] = mx(mn(s, z), 0);
    w[14] = pack(ux, uy, uz, true, [](int a, int b, int c) { return mx(mx(a, b), c); });
    w[15] = pack(ux, uy, uz, false, [](int a, int b, int c) { return mx(mx(a, b), c); });
    w[16] = pack(ux, uy, uz, true, [](int a, int b, int c) { return mn(mn(a, b), c); });
    w[17] = pack(ux, uy, uz, false, [](int a, int b, int c) { return mn(mn(a, b), c); });
    w[18] = pack(ux, uy, uz, true, [](int a, int b, int c) { return mx(mx(mx(a, b), c), 0); });
    w[19] = pack(ux, uy, uz, true, [](int a, int b, int c) { return mx(mn(mn(a, b), c), 0); });
    w[20] = pack(ux, uy, uz, true, [](int a, int b, int c) { return mx(wrap(a + b, true), c); });
    w[21] = pack(ux, uy, uz, false, [](int a, int b, int c) { return mx(wrap(a + b, false), c); });
    w[22] = pack(ux, uy, uz, true, [](int a, int b, int c) { return mn(wrap(a + b, true), c); });
    w[23] = pack(ux, uy, uz, false, [](int a, int b, int c) { return mn(wrap(a + b, false), c); });
    w[24] = pack(ux, uy, uz, true, [](int a, int b, int c) { return mx(mx(wrap(a + b, true), c), 0); });
    w[25] = pack(ux, uy, uz, true, [](int a, int b, int c) { return mx(mn(wrap(a + b, true), c), 0); });
    w[26] = pack(ux, uy, uy, true, [](int a, int b, int) { return mx(mx(a, b), 0); });
    w[27] = pack(ux, uy, uy, true, [](int a, int b, int) { return mx(mn(a, b), 0); });
    w[28] = mx(x, y);
    w[29] = ux <= uy ? ux : uy;
    w[30] = pack(ux, uy, uy, true, [](int a, int b, int) { return mx(a, b); });
    w[31] = pack(ux, uy, uy, false, [](int a, int b, int) { return mn(a, b); });
    for (int k = 0; k < 32; ++k)
      if (r[i * 32 + k] != w[k]) {
        if (bad < 10) printf("lane %d op %d: %08x vs %08x\n", i, k, r[i * 32 + k], w[k]);
        bad++;
      }
    const bool wq[6] = {x >= y, ux <= uy, lane(ux, 1, true) >= lane(uy, 1, true), lane(ux, 0, true) >= lane(uy, 0, true),
                        lane(ux, 1, false) <= lane(uy, 1, false), lane(ux, 0, false) <= lane(uy, 0, false)};
    for (int k = 0; k < 6; ++k)
      if (q[i * 12 + k] != wq[k]) {
        if (bad < 10) printf("lane %d pred %d: %d vs %d\n", i, k, q[i * 12 + k], wq[k]);
        bad++;
      }
  }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
