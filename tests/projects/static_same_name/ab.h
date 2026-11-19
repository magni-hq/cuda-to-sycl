#pragma once
#include <cuda_runtime.h>

void run_a(float *out, int n);
void run_b(float *out, int n);
int count_a();
int count_b();
__global__ void kern_a(float *out, int n);     // launched from main.cu, reads a.cu's file-local symbols
__global__ void kern_b(float *out, int n);
