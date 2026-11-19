// whole-program compilation (no -rdc): device code is compiled per TU, so a
// header may define a non-static __device__ variable that every includer has
// its own copy of; inline device functions (also out of their class) and
// static __device__ functions of the same name in two files
#pragma once
#include <cuda_runtime.h>

__device__ int plain_count;

inline __device__ int bias(int x) { return x + 1; }

struct Box {
  int v;
  __device__ int get() const;
};
inline __device__ int Box::get() const { return v * 2; }

int run_a(int *out, int n);
int run_b(int *out, int n);
