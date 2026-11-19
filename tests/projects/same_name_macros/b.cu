#include "common.h"
template <int K> __global__ void kb(float *d, int n) { int i = threadIdx.x; if (i < n) d[i] *= K; }
#define SELECT(k) case k: return &kb<k>;
#define LAUNCH(k, d, n) kb<k><<<1, 32>>>(d, n)
kfn pick_b(int m) { switch (m) { SELECT(1) SELECT(2) default: return nullptr; } }
void run_b(float *d, int n) { LAUNCH(3, d, n); }
