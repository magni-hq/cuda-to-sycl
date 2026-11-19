// launchers defined in kernel.cu, called from plain host C++ (main.cpp)
#ifndef GPU_H
#define GPU_H

#ifdef __cplusplus
extern "C" {
#endif
void launch_saxpy(float a, const float *x, float *y, int n);
int gpu_sum(const int *h, int n);
int c_square(int v);                       /* util.c */
#ifdef __cplusplus
}
#endif

void launch_scale(float *d, float s, int n);   // C++ linkage
float host_mean(const float *h, int n);        // helper.cpp

#endif
