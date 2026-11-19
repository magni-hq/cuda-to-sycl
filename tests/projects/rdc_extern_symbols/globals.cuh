// declarations of device symbols defined in globals.cu (separate compilation)
#pragma once
#include <cuda_runtime.h>

struct Params { int n; float bias; };

extern __device__ int d_counter;
extern __constant__ float c_coef[4];
extern __device__ float d_buf[16];
extern __constant__ Params c_params;

void set_coef(const float *h);          // globals.cu: cudaMemcpyToSymbol from the defining TU
float read_buf(int i);                  // globals.cu: cudaMemcpyFromSymbol from the defining TU
