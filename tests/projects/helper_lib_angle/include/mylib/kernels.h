#pragma once
#include <cuda_runtime.h>
typedef float2 complexf;
struct Grid { dim3 blocks, threads; };
Grid grid_for(int n);
void scale_complex(complexf *d, int n, float s, cudaStream_t stream);
