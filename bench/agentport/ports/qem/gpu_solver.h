#ifndef GPU_SOLVER_H
#define GPU_SOLVER_H

#include <sycl/sycl.hpp>

// Global queue used for host (pinned) allocations and the non-stream solver.
sycl::queue &getQueue();

void QuarticMinimumGPU(int N, float *A, float *B, float *C, float *D, float *E,
                       float *min);

void QuarticMinimumGPUStreams(int N, float *A, float *B, float *C, float *D,
                              float *E, float *min);

#endif
