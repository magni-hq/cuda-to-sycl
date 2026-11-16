// nbody: all-pairs gravitational N-body, one integration step per launch.
// Positions are float4 (xyz + mass in w). Each block stages tiles of bodies
// in dynamically-sized shared memory (extern __shared__ float4 sh[], size
// passed as the 3rd launch parameter). Features: float4/make_float4, rsqrtf,
// #pragma unroll, dynamic shared memory.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                      \
  do {                                                                        \
    cudaError_t err_ = (call);                                                \
    if (err_ != cudaSuccess) {                                                \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__,        \
              __LINE__, cudaGetErrorString(err_));                            \
      exit(EXIT_FAILURE);                                                     \
    }                                                                         \
  } while (0)

#define SOFTENING2 0.01f

static const char* kName = "nbody";

struct Lcg {
  uint32_t s;
  explicit Lcg(uint32_t seed) : s(seed) {}
  float next() {
    s = s * 1664525u + 1013904223u;
    return (s >> 8) * (1.0f / 16777216.0f);
  }
};

__device__ __forceinline__ float3 bodyBodyInteraction(float4 bi, float4 bj, float3 ai) {
  float3 r;
  r.x = bj.x - bi.x;
  r.y = bj.y - bi.y;
  r.z = bj.z - bi.z;
  float distSqr = r.x * r.x + r.y * r.y + r.z * r.z + SOFTENING2;
  float invDist = rsqrtf(distSqr);
  float invDist3 = invDist * invDist * invDist;
  float s = bj.w * invDist3;
  ai.x += r.x * s;
  ai.y += r.y * s;
  ai.z += r.z * s;
  return ai;
}

__global__ void integrateBodies(const float4* __restrict__ posIn, const float4* __restrict__ velIn,
                                float4* __restrict__ posOut, float4* __restrict__ velOut, int n,
                                float dt) {
  extern __shared__ float4 sh[];
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float4 myPos = (i < n) ? posIn[i] : make_float4(0.f, 0.f, 0.f, 0.f);
  float3 acc = make_float3(0.f, 0.f, 0.f);

  for (int tile = 0; tile < n; tile += blockDim.x) {
    int j = tile + threadIdx.x;
    // Zero-mass padding bodies contribute nothing.
    sh[threadIdx.x] = (j < n) ? posIn[j] : make_float4(0.f, 0.f, 0.f, 0.f);
    __syncthreads();
#pragma unroll 8
    for (int k = 0; k < (int)blockDim.x; ++k) acc = bodyBodyInteraction(myPos, sh[k], acc);
    __syncthreads();
  }

  if (i < n) {
    float4 v = velIn[i];
    v.x += acc.x * dt;
    v.y += acc.y * dt;
    v.z += acc.z * dt;
    velOut[i] = v;
    posOut[i] = make_float4(myPos.x + v.x * dt, myPos.y + v.y * dt, myPos.z + v.z * dt, myPos.w);
  }
}

static float median(std::vector<float> v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (n % 2) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char** argv) {
  int scale = argc > 1 ? atoi(argv[1]) : 1;
  if (scale < 1) scale = 1;
  const int n = 16384 * scale;
  const float dt = 0.001f;

  std::vector<float4> h_pos(n), h_vel(n), h_posOut(n), h_velOut(n);
  Lcg rng(1234u);
  for (int i = 0; i < n; ++i) {
    float x = rng.next() * 2.f - 1.f, y = rng.next() * 2.f - 1.f, z = rng.next() * 2.f - 1.f;
    h_pos[i] = make_float4(x, y, z, 0.5f + rng.next());
    float vx = 0.1f * (rng.next() - 0.5f);
    float vy = 0.1f * (rng.next() - 0.5f);
    float vz = 0.1f * (rng.next() - 0.5f);
    h_vel[i] = make_float4(vx, vy, vz, 0.f);
  }

  float4 *d_pos, *d_vel, *d_posOut, *d_velOut;
  size_t bytes = (size_t)n * sizeof(float4);
  CUDA_CHECK(cudaMalloc(&d_pos, bytes));
  CUDA_CHECK(cudaMalloc(&d_vel, bytes));
  CUDA_CHECK(cudaMalloc(&d_posOut, bytes));
  CUDA_CHECK(cudaMalloc(&d_velOut, bytes));
  CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_vel, h_vel.data(), bytes, cudaMemcpyHostToDevice));

  const int threads = 256;
  const int blocks = (n + threads - 1) / threads;
  const size_t shmem = threads * sizeof(float4);

  for (int w = 0; w < 2; ++w)
    integrateBodies<<<blocks, threads, shmem>>>(d_pos, d_vel, d_posOut, d_velOut, n, dt);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<float> times;
  for (int it = 0; it < 10; ++it) {
    CUDA_CHECK(cudaEventRecord(start));
    integrateBodies<<<blocks, threads, shmem>>>(d_pos, d_vel, d_posOut, d_velOut, n, dt);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    times.push_back(ms);
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(h_posOut.data(), d_posOut, bytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_velOut.data(), d_velOut, bytes, cudaMemcpyDeviceToHost));

  // Verify a sample of bodies against a double-precision reference.
  int bad = 0;
  double maxRel = 0.0;
  const int samples = std::min(n, 512);
  for (int s = 0; s < samples; ++s) {
    int i = (int)(((long long)s * 2654435761LL) % n);
    double ax = 0, ay = 0, az = 0;
    for (int j = 0; j < n; ++j) {
      double rx = (double)h_pos[j].x - h_pos[i].x, ry = (double)h_pos[j].y - h_pos[i].y,
             rz = (double)h_pos[j].z - h_pos[i].z;
      double d2 = rx * rx + ry * ry + rz * rz + SOFTENING2;
      double inv3 = 1.0 / (d2 * std::sqrt(d2));
      ax += rx * h_pos[j].w * inv3;
      ay += ry * h_pos[j].w * inv3;
      az += rz * h_pos[j].w * inv3;
    }
    double vref[3] = {h_vel[i].x + ax * dt, h_vel[i].y + ay * dt, h_vel[i].z + az * dt};
    double pref[3] = {h_pos[i].x + vref[0] * dt, h_pos[i].y + vref[1] * dt, h_pos[i].z + vref[2] * dt};
    double vgot[3] = {h_velOut[i].x, h_velOut[i].y, h_velOut[i].z};
    double pgot[3] = {h_posOut[i].x, h_posOut[i].y, h_posOut[i].z};
    double amag = std::sqrt(ax * ax + ay * ay + az * az) * dt;
    for (int d = 0; d < 3; ++d) {
      double ev = std::fabs(vgot[d] - vref[d]) / (amag + 1e-3);
      double ep = std::fabs(pgot[d] - pref[d]);
      maxRel = std::max(maxRel, ev);
      if (ev > 1e-3 || ep > 1e-5) ++bad;
    }
  }

  printf("TIME_MS %s %.4f\n", kName, median(times));
  if (bad == 0)
    printf("RESULT %s PASS\n", kName);
  else
    printf("RESULT %s FAIL %d_components_wrong_maxrel_%g\n", kName, bad, maxRel);

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(d_pos));
  CUDA_CHECK(cudaFree(d_vel));
  CUDA_CHECK(cudaFree(d_posOut));
  CUDA_CHECK(cudaFree(d_velOut));
  return bad == 0 ? 0 : 1;
}
