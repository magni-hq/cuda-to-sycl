// the same macro names as b.cu, with other bodies: each file must expand its own
#include "common.h"
template <int K> __global__ void ka(float *d, int n) { int i = threadIdx.x; if (i < n) d[i] += K; }
#define SELECT(k) case k: return &ka<k>;
#define LAUNCH(k, d, n) ka<k><<<1, 32>>>(d, n)
kfn pick_a(int m) { switch (m) { SELECT(1) SELECT(2) default: return nullptr; } }
void run_a(float *d, int n) { LAUNCH(3, d, n); }
