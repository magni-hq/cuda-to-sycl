// cub::BlockAdjacentDifference (SubtractLeft / SubtractRight, in place and with
// a predecessor), cub::DeviceRunLengthEncode (Encode, NonTrivialRuns) and
// cub::CachingDeviceAllocator with CubDebugExit.
#include <cub/cub.cuh>
#include <cstdio>
#include <vector>

#define BT 128
#define IPT 4
struct Diff {
  __host__ __device__ int operator()(int a, int b) const { return a - b; }
};

__global__ void adj(const int *in, int *left, int *right, int *leftp) {
  using BAD = cub::BlockAdjacentDifference<int, BT>;
  __shared__ typename BAD::TempStorage ts;
  int v[IPT], o[IPT];
  for (int i = 0; i < IPT; ++i) v[i] = in[threadIdx.x * IPT + i];
  BAD(ts).SubtractLeft(v, o, Diff());
  for (int i = 0; i < IPT; ++i) left[threadIdx.x * IPT + i] = o[i];
  __syncthreads();   // the temp storage is reused (as CUB requires)
  BAD(ts).SubtractRight(v, o, Diff());
  for (int i = 0; i < IPT; ++i) right[threadIdx.x * IPT + i] = o[i];
  __syncthreads();
  BAD(ts).SubtractLeft(v, v, Diff(), 1000);   // in place, with a predecessor
  for (int i = 0; i < IPT; ++i) leftp[threadIdx.x * IPT + i] = v[i];
}

cub::CachingDeviceAllocator g_allocator(true);

int main() {
  const int n = BT * IPT;
  std::vector<int> h(n);
  for (int i = 0; i < n; ++i) h[i] = (i * i) % 97;
  int *d, *dl, *dr, *dp;
  CubDebugExit(g_allocator.DeviceAllocate((void **)&d, n * sizeof(int)));
  CubDebugExit(g_allocator.DeviceAllocate((void **)&dl, n * sizeof(int)));
  CubDebugExit(g_allocator.DeviceAllocate((void **)&dr, n * sizeof(int)));
  CubDebugExit(g_allocator.DeviceAllocate((void **)&dp, n * sizeof(int)));
  cudaMemcpy(d, h.data(), n * sizeof(int), cudaMemcpyHostToDevice);
  adj<<<1, BT>>>(d, dl, dr, dp);
  std::vector<int> l(n), r(n), lp(n);
  cudaMemcpy(l.data(), dl, n * sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(r.data(), dr, n * sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(lp.data(), dp, n * sizeof(int), cudaMemcpyDeviceToHost);
  int bad = 0;
  for (int i = 0; i < n; ++i) {
    bad += l[i] != (i ? h[i] - h[i - 1] : h[0]);
    bad += r[i] != (i + 1 < n ? h[i] - h[i + 1] : h[i]);
    bad += lp[i] != (i ? h[i] - h[i - 1] : h[0] - 1000);
  }
  // run-length encoding
  const int m = 1000;
  std::vector<int> x(m);
  for (int i = 0; i < m; ++i) x[i] = (i / 7) % 5 + (i % 13 == 0 ? 100 : 0);
  int *dx, *du, *dlen, *dn, *doff, *dlen2, *dn2;
  CubDebugExit(g_allocator.DeviceAllocate((void **)&dx, m * sizeof(int)));
  CubDebugExit(g_allocator.DeviceAllocate((void **)&du, m * sizeof(int)));
  CubDebugExit(g_allocator.DeviceAllocate((void **)&dlen, m * sizeof(int)));
  CubDebugExit(g_allocator.DeviceAllocate((void **)&dn, sizeof(int)));
  CubDebugExit(g_allocator.DeviceAllocate((void **)&doff, m * sizeof(int)));
  CubDebugExit(g_allocator.DeviceAllocate((void **)&dlen2, m * sizeof(int)));
  CubDebugExit(g_allocator.DeviceAllocate((void **)&dn2, sizeof(int)));
  cudaMemcpy(dx, x.data(), m * sizeof(int), cudaMemcpyHostToDevice);
  void *t = nullptr;
  size_t tb = 0;
  cub::DeviceRunLengthEncode::Encode(t, tb, dx, du, dlen, dn, m);
  CubDebugExit(g_allocator.DeviceAllocate(&t, tb));
  cub::DeviceRunLengthEncode::Encode(t, tb, dx, du, dlen, dn, m);
  CubDebugExit(g_allocator.DeviceFree(t));
  t = nullptr;
  tb = 0;
  cub::DeviceRunLengthEncode::NonTrivialRuns(t, tb, dx, doff, dlen2, dn2, m);
  CubDebugExit(g_allocator.DeviceAllocate(&t, tb));
  cub::DeviceRunLengthEncode::NonTrivialRuns(t, tb, dx, doff, dlen2, dn2, m);
  int nr, nr2;
  cudaMemcpy(&nr, dn, sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(&nr2, dn2, sizeof(int), cudaMemcpyDeviceToHost);
  std::vector<int> u(nr), len(nr), off(nr2), len2(nr2);
  cudaMemcpy(u.data(), du, nr * sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(len.data(), dlen, nr * sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(off.data(), doff, nr2 * sizeof(int), cudaMemcpyDeviceToHost);
  cudaMemcpy(len2.data(), dlen2, nr2 * sizeof(int), cudaMemcpyDeviceToHost);
  std::vector<int> ru, rl, ro, rl2;
  for (int i = 0; i < m;) {
    int j = i;
    while (j < m && x[j] == x[i]) ++j;
    ru.push_back(x[i]); rl.push_back(j - i);
    if (j - i > 1) { ro.push_back(i); rl2.push_back(j - i); }
    i = j;
  }
  bad += nr != (int)ru.size() || nr2 != (int)ro.size();
  for (int k = 0; k < nr && k < (int)ru.size(); ++k) bad += u[k] != ru[k] || len[k] != rl[k];
  for (int k = 0; k < nr2 && k < (int)ro.size(); ++k) bad += off[k] != ro[k] || len2[k] != rl2[k];
  printf(bad ? "FAIL (%d)\n" : "OK\n", bad);
  return bad ? 1 : 0;
}
