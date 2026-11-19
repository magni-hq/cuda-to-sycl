/* Plain C: 'class' and 'new' are ordinary identifiers here, so this file only
   compiles as C. */
#include "checksum.h"

unsigned checksum(const float* v, int n) {
  unsigned class = 0, new = 1;
  for (int i = 0; i < n; ++i) class += (unsigned)v[i] * new;
  return class;
}
