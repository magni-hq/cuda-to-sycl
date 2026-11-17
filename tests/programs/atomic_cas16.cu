// 16-bit atomicCAS: each of 64 threads increments one of two adjacent
// unsigned short counters (same 32-bit word) with a CAS loop, so the emulation
// must leave the neighbouring half-word intact.
#include <cstdio>

__global__ void bump(unsigned short *c, int rounds) {
  unsigned short *mine = c + (threadIdx.x & 1);
  for (int r = 0; r < rounds; ++r) {
    unsigned short old = *mine, assumed;
    do {
      assumed = old;
      old = atomicCAS(mine, assumed, (unsigned short)(assumed + 1));
    } while (old != assumed);
  }
}

__global__ void cas_fail(unsigned short *c, unsigned short *out) {
  // compare fails: returns the current value, memory unchanged
  out[0] = atomicCAS(c + 2, (unsigned short)1, (unsigned short)7);
  out[1] = atomicCAS(c + 3, (unsigned short)0xBEEF, (unsigned short)0x1234);
}

int main() {
  unsigned short h[4] = {0, 0, 0xABCD, 0xBEEF}, o[2];
  unsigned short *d, *dout;
  cudaMalloc(&d, sizeof h);
  cudaMalloc(&dout, sizeof o);
  cudaMemcpy(d, h, sizeof h, cudaMemcpyHostToDevice);
  bump<<<1, 64>>>(d, 10);
  cas_fail<<<1, 1>>>(d, dout);
  cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
  cudaMemcpy(o, dout, sizeof o, cudaMemcpyDeviceToHost);
  bool ok = h[0] == 320 && h[1] == 320 && h[2] == 0xABCD && h[3] == 0x1234 && o[0] == 0xABCD && o[1] == 0xBEEF;
  printf("%u %u %#x %#x %#x %#x\n%s\n", h[0], h[1], h[2], h[3], o[0], o[1], ok ? "OK" : "FAIL");
  return ok ? 0 : 1;
}
