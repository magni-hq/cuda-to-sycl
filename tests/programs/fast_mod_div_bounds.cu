// cuda::fast_mod_div<uint32_t> at the edges of its multiply-high scheme:
// every divisor class (1, powers of two and their neighbours, 2^31 +- 1,
// 2^32 - 1) against dividends at 0, d - 1, d, d + 1, multiples near 2^32 and
// 2^32 - 1, where the quotient's intermediate sum would overflow 32 bits.
#include <cuda/cmath>
#include <cstdint>
#include <cstdio>

__global__ void divide(const uint32_t *n, uint32_t *qr, cuda::fast_mod_div<uint32_t> d, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    qr[2 * i] = n[i] / d;
    qr[2 * i + 1] = n[i] % d;
  }
}

int main() {
  uint32_t divisors[64];
  int nd = 0;
  divisors[nd++] = 1;
  for (int s = 1; s < 32; s += 3) {
    divisors[nd++] = (1u << s) - 1;
    divisors[nd++] = 1u << s;
    divisors[nd++] = (1u << s) + 1;
  }
  divisors[nd++] = 0x7fffffffu;
  divisors[nd++] = 0x80000000u;
  divisors[nd++] = 0x80000001u;
  divisors[nd++] = 0xfffffffeu;
  divisors[nd++] = 0xffffffffu;
  divisors[nd++] = 641u;
  const int count = 24;
  uint32_t hn[count], hqr[2 * count];
  uint32_t *n, *qr;
  cudaMalloc(&n, sizeof(hn));
  cudaMalloc(&qr, sizeof(hqr));
  int bad = 0;
  for (int k = 0; k < nd; ++k) {
    const uint32_t d = divisors[k];
    const uint64_t top = 0xffffffffull / d * d;  // largest multiple of d below 2^32
    const uint64_t cand[count] = {0, 1, d - 1ull, d, d + 1ull, 2ull * d - 1, 2ull * d, top, top - 1, top - d,
                                  0xffffffffull, 0xfffffffeull, 0x80000000ull, 0x7fffffffull, 0xdeadbeefull,
                                  0x12345678ull, top + d - 1, 3ull * d + 2, 0xffff0000ull, 0x0000ffffull,
                                  0xfffffff0ull, 0x9e3779b9ull, 1000000007ull, 4294967291ull};
    for (int i = 0; i < count; ++i) hn[i] = (uint32_t)(cand[i] > 0xffffffffull ? 0xffffffffull : cand[i]);
    cudaMemcpy(n, hn, sizeof(hn), cudaMemcpyHostToDevice);
    divide<<<1, 32>>>(n, qr, cuda::fast_mod_div<uint32_t>(d), count);
    cudaMemcpy(hqr, qr, sizeof(hqr), cudaMemcpyDeviceToHost);
    for (int i = 0; i < count; ++i)
      if (hqr[2 * i] != hn[i] / d || hqr[2 * i + 1] != hn[i] % d) {
        if (bad < 8) printf("d=%u n=%u: q=%u r=%u\n", d, hn[i], hqr[2 * i], hqr[2 * i + 1]);
        ++bad;
      }
  }
  cudaFree(n);
  cudaFree(qr);
  printf(bad ? "FAIL\n" : "OK\n");
  return bad != 0;
}
