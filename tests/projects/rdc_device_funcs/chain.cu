#include "mathlib.cuh"

__device__ float twice_scale(float x) { return scale(scale(x)); }
