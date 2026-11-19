#pragma once
#include <cuda_runtime.h>
struct GpuTimer {
  cudaEvent_t start_, stop_;
  GpuTimer() { cudaEventCreate(&start_); cudaEventCreate(&stop_); }
  ~GpuTimer() { cudaEventDestroy(start_); cudaEventDestroy(stop_); }
  void start(cudaStream_t s = 0) { cudaEventRecord(start_, s); }
  float stop(cudaStream_t s = 0) {
    cudaEventRecord(stop_, s);
    cudaEventSynchronize(stop_);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, start_, stop_);
    return ms;
  }
};
