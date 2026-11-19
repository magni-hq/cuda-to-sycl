// plain host C++: no CUDA at all
#include "gpu.h"

float host_mean(const float *h, int n) {
  double s = 0;
  for (int i = 0; i < n; ++i) s += h[i];
  return (float)(s / n);
}
