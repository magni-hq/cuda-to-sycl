// found through -Iinclude, included with quotes from src/
#pragma once
#include <params.cuh>

struct V2 { float x, y; };
inline __device__ V2 scale(V2 v, float s) { return {v.x * s, v.y * s}; }

__global__ void kscale(V2 *v, int n);
int hits_in_kern();
