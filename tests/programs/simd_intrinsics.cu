// SIMD-in-a-word intrinsics (__v*2 / __v*4), __dp4a, __dp2a_*, __byte_perm,
// __nanosleep and __trap: device results against a plain host reference and a
// few hand-computed CUDA values.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

#define NOPS 48
#define NIN 64

__global__ void k(const unsigned *a, const unsigned *b, unsigned *o, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned x = a[i], y = b[i];
  unsigned *r = o + i * NOPS;
  r[0] = __vadd4(x, y);      r[1] = __vsub4(x, y);      r[2] = __vaddss4(x, y);
  r[3] = __vaddus4(x, y);    r[4] = __vsubss4(x, y);    r[5] = __vsubus4(x, y);
  r[6] = __vabsdiffs4(x, y); r[7] = __vabsdiffu4(x, y); r[8] = __vavgu4(x, y);
  r[9] = __vavgs4(x, y);     r[10] = __vhaddu4(x, y);   r[11] = __vmaxs4(x, y);
  r[12] = __vmaxu4(x, y);    r[13] = __vmins4(x, y);    r[14] = __vminu4(x, y);
  r[15] = __vcmpeq4(x, y);   r[16] = __vcmpne4(x, y);   r[17] = __vcmpges4(x, y);
  r[18] = __vcmpgeu4(x, y);  r[19] = __vcmpgts4(x, y);  r[20] = __vcmpgtu4(x, y);
  r[21] = __vcmples4(x, y);  r[22] = __vcmpleu4(x, y);  r[23] = __vcmplts4(x, y);
  r[24] = __vcmpltu4(x, y);  r[25] = __vseteq4(x, y);   r[26] = __vsetne4(x, y);
  r[27] = __vsetgts4(x, y);  r[28] = __vsetltu4(x, y);  r[29] = __vabs4(x);
  r[30] = __vabsss4(x);      r[31] = __vneg4(x);        r[32] = __vnegss4(x);
  r[33] = __vsads4(x, y);    r[34] = __vsadu4(x, y);
  r[35] = __vadd2(x, y);     r[36] = __vsub2(x, y);     r[37] = __vaddss2(x, y);
  r[38] = __vsubus2(x, y);   r[39] = __vcmpne2(x, y);   r[40] = __vavgs2(x, y);
  r[41] = (unsigned)__dp4a((int)x, (int)y, 7);
  r[42] = __dp4a(x, y, 7u);
  r[43] = (unsigned)__dp2a_lo((int)x, (int)y, -3);
  r[44] = __dp2a_hi(x, y, 5u);
  r[45] = __vnegss2(x);      r[46] = __vabsss2(x);      r[47] = __vsubss2(x, y);
  __nanosleep(10);
  if (n == 12345) __trap();   // never taken; must compile
}

// ---- host reference -------------------------------------------------------
static int lane(unsigned v, int i, int B, bool s) {
  unsigned m = (B == 8) ? 0xffu : 0xffffu;
  unsigned u = (v >> (i * B)) & m;
  if (!s) return (int)u;
  return B == 8 ? (int)(int8_t)u : (int)(int16_t)u;
}
static int sat(int v, int B, bool s) {
  int lo = s ? -(1 << (B - 1)) : 0, hi = s ? (1 << (B - 1)) - 1 : (1 << B) - 1;
  return v < lo ? lo : v > hi ? hi : v;
}
static int fdiv2(int v) { return v >= 0 ? v / 2 : -((-v + 1) / 2); }   // floor(v / 2)
static unsigned ref_op(int op, unsigned x, unsigned y, int B) {
  unsigned r = 0, m = (B == 8) ? 0xffu : 0xffffu;
  for (int i = 0; i < 32 / B; ++i) {
    bool s;
    switch (op) {
      case 2: case 4: case 6: case 9: case 11: case 13: case 17: case 19: case 21: case 23: case 27:
      case 29: case 30: case 31: case 32: s = true; break;
      default: s = false;
    }
    int a = lane(x, i, B, s), b = lane(y, i, B, s), v = 0;
    switch (op) {
      case 0: v = a + b; break;
      case 1: v = a - b; break;
      case 2: case 3: v = sat(a + b, B, s); break;
      case 4: case 5: v = sat(a - b, B, s); break;
      case 6: case 7: v = a > b ? a - b : b - a; break;
      case 8: v = (a + b + 1) / 2; break;
      case 9: v = (a + b) < 0 ? fdiv2(a + b) : (a + b + 1) / 2; break;
      case 10: v = (a + b) / 2; break;
      case 11: case 12: v = a > b ? a : b; break;
      case 13: case 14: v = a < b ? a : b; break;
      case 15: v = a == b ? (int)m : 0; break;
      case 16: v = a != b ? (int)m : 0; break;
      case 17: case 18: v = a >= b ? (int)m : 0; break;
      case 19: case 20: v = a > b ? (int)m : 0; break;
      case 21: case 22: v = a <= b ? (int)m : 0; break;
      case 23: case 24: v = a < b ? (int)m : 0; break;
      case 25: v = a == b; break;
      case 26: v = a != b; break;
      case 27: v = a > b; break;
      case 28: v = a < b; break;
      case 29: v = a < 0 ? -a : a; break;
      case 30: v = sat(a < 0 ? -a : a, B, true); break;
      case 31: v = -a; break;
      case 32: v = sat(-a, B, true); break;
    }
    r |= ((unsigned)v & m) << (i * B);
  }
  return r;
}
static unsigned ref(int op, unsigned x, unsigned y) {
  if (op <= 32) return ref_op(op, x, y, 8);
  if (op == 33 || op == 34) {
    unsigned s = 0;
    for (int i = 0; i < 4; ++i) {
      int a = lane(x, i, 8, op == 33), b = lane(y, i, 8, op == 33);
      s += (unsigned)(a > b ? a - b : b - a);
    }
    return s;
  }
  static const int map2[] = {0, 1, 2, 5, 16, 9};   // 2-lane ops 35..40
  if (op <= 40) return ref_op(map2[op - 35], x, y, 16);
  if (op == 41 || op == 42) {
    long long c = 7;
    for (int i = 0; i < 4; ++i) c += (long long)lane(x, i, 8, op == 41) * lane(y, i, 8, op == 41);
    return (unsigned)c;
  }
  if (op >= 45) {
    static const int map3[] = {32, 30, 4};          // 2-lane ops 45..47
    return ref_op(map3[op - 45], x, y, 16);
  }
  long long c = op == 43 ? -3 : 5;
  for (int i = 0; i < 2; ++i)
    c += (long long)lane(x, i, 16, op == 43) * lane(y, i + (op == 44 ? 2 : 0), 8, op == 43);
  return (unsigned)c;
}

__global__ void bp(unsigned *o) {
  o[0] = __byte_perm(0x33221100u, 0x77665544u, 0x5410u);
  o[1] = __byte_perm(0x33221100u, 0x77665544u, 0x0123u);
  o[2] = __byte_perm(0x33221100u, 0x77665544u, 0xF7E6u);   // only 3 selector bits count
  o[3] = __vsub4(0x01020304u, 0x02020202u);
  o[4] = __vcmpne4(0x11223344u, 0x11003344u);
  o[5] = __vabsss4(0x80u);
  o[6] = __vavgs4(0xFFFEu, 0x0101u);   // bytes: (-2+1)=-1 -> floor -> 0xff, (-1+1)=0 -> 0
  o[7] = (unsigned)__dp4a(0x01FF0203, 0x02020202, 10);
  o[8] = __dp4a(0x01FF0203u, 0x02020202u, 10u);
}

int main() {
  unsigned ha[NIN], hb[NIN];
  const unsigned edge[] = {0u, 0xffffffffu, 0x80808080u, 0x7f7f7f7fu, 0x01ff80feu, 0x80007fffu, 0x00ff00ffu, 0xfe017f80u, 0x80008000u};
  unsigned s = 12345u;
  for (int i = 0; i < NIN; ++i) {
    s = s * 1664525u + 1013904223u;
    ha[i] = i < 9 ? edge[i] : s;
    s = s * 1664525u + 1013904223u;
    hb[i] = i < 8 ? edge[(i * 3 + 1) % 8] : (i % 5 == 0 ? ha[i] : s);
  }
  unsigned *a, *b, *o, *o2;
  cudaMalloc(&a, sizeof(ha));
  cudaMalloc(&b, sizeof(hb));
  cudaMalloc(&o, NIN * NOPS * sizeof(unsigned));
  cudaMalloc(&o2, 9 * sizeof(unsigned));
  cudaMemcpy(a, ha, sizeof(ha), cudaMemcpyHostToDevice);
  cudaMemcpy(b, hb, sizeof(hb), cudaMemcpyHostToDevice);
  k<<<2, 32>>>(a, b, o, NIN);
  bp<<<1, 1>>>(o2);
  static unsigned ho[NIN * NOPS];
  unsigned h2[9];
  cudaMemcpy(ho, o, sizeof(ho), cudaMemcpyDeviceToHost);
  cudaMemcpy(h2, o2, sizeof(h2), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < NIN; ++i)
    for (int op = 0; op < NOPS; ++op) {
      unsigned e = ref(op, ha[i], hb[i]), g = ho[i * NOPS + op];
      if (e != g && bad++ < 20) printf("op %d in %d: %08x %08x -> %08x, expected %08x\n", op, i, ha[i], hb[i], g, e);
    }
  const unsigned want[9] = {0x55441100u, 0x00112233u, 0x77776666u, 0xff000102u, 0x00ff0000u, 0x7fu, 0xffu, 20u, 532u};
  for (int i = 0; i < 9; ++i)
    if (h2[i] != want[i]) { printf("fixed %d: %08x, expected %08x\n", i, h2[i], want[i]); bad++; }
  printf(bad ? "FAIL\n" : "OK\n");
  return bad ? 1 : 0;
}
