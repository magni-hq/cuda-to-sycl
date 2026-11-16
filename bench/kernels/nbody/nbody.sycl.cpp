// nbody: hand-written SYCL 2020 reference port.
// sycl::float4 positions (xyz + mass), tiles of bodies staged in a
// local_accessor sized at submit time (the SYCL analogue of dynamic shared
// memory), sycl::rsqrt for the inverse distance.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static const char* kName = "nbody";
constexpr float SOFTENING2 = 0.01f;

struct Lcg {
  uint32_t s;
  explicit Lcg(uint32_t seed) : s(seed) {}
  float next() {
    s = s * 1664525u + 1013904223u;
    return (s >> 8) * (1.0f / 16777216.0f);
  }
};

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static inline sycl::float3 body_body(const sycl::float4& bi, const sycl::float4& bj,
                                     sycl::float3 ai) {
  const float rx = bj.x() - bi.x(), ry = bj.y() - bi.y(), rz = bj.z() - bi.z();
  const float d2 = rx * rx + ry * ry + rz * rz + SOFTENING2;
  const float inv = sycl::rsqrt(d2);
  const float s = bj.w() * inv * inv * inv;
  ai.x() += rx * s;
  ai.y() += ry * s;
  ai.z() += rz * s;
  return ai;
}

static void integrate(sycl::queue& q, const sycl::float4* posIn, const sycl::float4* velIn,
                      sycl::float4* posOut, sycl::float4* velOut, int n, float dt,
                      size_t wg) {
  const size_t global = ((size_t)n + wg - 1) / wg * wg;
  q.submit([&](sycl::handler& h) {
    sycl::local_accessor<sycl::float4, 1> sh{sycl::range<1>{wg}, h};
    h.parallel_for(sycl::nd_range<1>{global, wg}, [=](sycl::nd_item<1> it) {
      const int i = (int)it.get_global_id(0);
      const int lid = (int)it.get_local_id(0);
      const int bs = (int)it.get_local_range(0);
      const sycl::float4 myPos = (i < n) ? posIn[i] : sycl::float4{0.f, 0.f, 0.f, 0.f};
      sycl::float3 acc{0.f, 0.f, 0.f};

      for (int tile = 0; tile < n; tile += bs) {
        const int j = tile + lid;
        sh[lid] = (j < n) ? posIn[j] : sycl::float4{0.f, 0.f, 0.f, 0.f};
        sycl::group_barrier(it.get_group());
#pragma unroll 8
        for (int k = 0; k < bs; ++k) acc = body_body(myPos, sh[k], acc);
        sycl::group_barrier(it.get_group());
      }

      if (i < n) {
        sycl::float4 v = velIn[i];
        v.x() += acc.x() * dt;
        v.y() += acc.y() * dt;
        v.z() += acc.z() * dt;
        velOut[i] = v;
        posOut[i] = sycl::float4{myPos.x() + v.x() * dt, myPos.y() + v.y() * dt,
                                 myPos.z() + v.z() * dt, myPos.w()};
      }
    });
  });
}

int main(int argc, char** argv) {
  int scale = argc > 1 ? atoi(argv[1]) : 1;
  if (scale < 1) scale = 1;
  const int n = 16384 * scale;
  const float dt = 0.001f;
  constexpr size_t wg = 256;

  sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
  printf("# device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

  std::vector<sycl::float4> h_pos(n), h_vel(n), h_posOut(n), h_velOut(n);
  Lcg rng(1234u);
  for (int i = 0; i < n; ++i) {
    float x = rng.next() * 2.f - 1.f, y = rng.next() * 2.f - 1.f, z = rng.next() * 2.f - 1.f;
    h_pos[i] = sycl::float4{x, y, z, 0.5f + rng.next()};
    float vx = 0.1f * (rng.next() - 0.5f);
    float vy = 0.1f * (rng.next() - 0.5f);
    float vz = 0.1f * (rng.next() - 0.5f);
    h_vel[i] = sycl::float4{vx, vy, vz, 0.f};
  }

  sycl::float4* d_pos = sycl::malloc_device<sycl::float4>(n, q);
  sycl::float4* d_vel = sycl::malloc_device<sycl::float4>(n, q);
  sycl::float4* d_posOut = sycl::malloc_device<sycl::float4>(n, q);
  sycl::float4* d_velOut = sycl::malloc_device<sycl::float4>(n, q);
  q.memcpy(d_pos, h_pos.data(), n * sizeof(sycl::float4));
  q.memcpy(d_vel, h_vel.data(), n * sizeof(sycl::float4));
  q.wait();

  for (int w = 0; w < 2; ++w) integrate(q, d_pos, d_vel, d_posOut, d_velOut, n, dt, wg);
  q.wait();

  std::vector<double> times;
  for (int it = 0; it < 10; ++it) {
    auto t0 = std::chrono::steady_clock::now();
    integrate(q, d_pos, d_vel, d_posOut, d_velOut, n, dt, wg);
    q.wait();
    auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  q.memcpy(h_posOut.data(), d_posOut, n * sizeof(sycl::float4));
  q.memcpy(h_velOut.data(), d_velOut, n * sizeof(sycl::float4));
  q.wait();

  int bad = 0;
  double maxRel = 0.0;
  const int samples = std::min(n, 512);
  for (int s = 0; s < samples; ++s) {
    int i = (int)(((long long)s * 2654435761LL) % n);
    const sycl::float4 pi = h_pos[i];
    double ax = 0, ay = 0, az = 0;
    for (int j = 0; j < n; ++j) {
      const sycl::float4 pj = h_pos[j];
      double rx = (double)pj.x() - pi.x(), ry = (double)pj.y() - pi.y(),
             rz = (double)pj.z() - pi.z();
      double d2 = rx * rx + ry * ry + rz * rz + SOFTENING2;
      double inv3 = 1.0 / (d2 * std::sqrt(d2));
      ax += rx * pj.w() * inv3;
      ay += ry * pj.w() * inv3;
      az += rz * pj.w() * inv3;
    }
    const sycl::float4 vi = h_vel[i];
    double vref[3] = {vi.x() + ax * dt, vi.y() + ay * dt, vi.z() + az * dt};
    double pref[3] = {pi.x() + vref[0] * dt, pi.y() + vref[1] * dt, pi.z() + vref[2] * dt};
    double vgot[3] = {h_velOut[i].x(), h_velOut[i].y(), h_velOut[i].z()};
    double pgot[3] = {h_posOut[i].x(), h_posOut[i].y(), h_posOut[i].z()};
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

  sycl::free(d_pos, q);
  sycl::free(d_vel, q);
  sycl::free(d_posOut, q);
  sycl::free(d_velOut, q);
  return bad == 0 ? 0 : 1;
}
