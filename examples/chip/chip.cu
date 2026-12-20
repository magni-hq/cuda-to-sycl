// The 3D world of the cu2sycl launch film, one CUDA thread per pixel. cu2sycl translates this file and the film uses the SYCL build.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct Par { float3 eye, u, v, w; float fov, time, count; int shot, square, width, height, aa, ours, intel; };
struct Mat { float3 color; float glow, gloss; };

__host__ __device__ float3 f3(float x, float y, float z) { return make_float3(x, y, z); }
__host__ __device__ float3 operator+(float3 a, float3 b) { return f3(a.x + b.x, a.y + b.y, a.z + b.z); }
__host__ __device__ float3 operator-(float3 a, float3 b) { return f3(a.x - b.x, a.y - b.y, a.z - b.z); }
__host__ __device__ float3 operator*(float3 a, float s) { return f3(a.x * s, a.y * s, a.z * s); }
__host__ __device__ float3 operator*(float3 a, float3 b) { return f3(a.x * b.x, a.y * b.y, a.z * b.z); }
__host__ __device__ float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__host__ __device__ float3 cross(float3 a, float3 b) { return f3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
__host__ __device__ float3 unit(float3 a) { return a * (1.0f / sqrtf(dot(a, a))); }
__host__ __device__ float clampf(float x, float a, float b) { return fminf(fmaxf(x, a), b); }
__host__ __device__ float smooth(float x) { x = clampf(x, 0.0f, 1.0f); return x * x * (3.0f - 2.0f * x); }
__device__ float hash(float n) { float s = sinf(n * 12.9898f) * 43758.5453f; return s - floorf(s); }

__device__ float box(float3 p, float3 b, float r) {
  float qx = fabsf(p.x) - b.x + r, qy = fabsf(p.y) - b.y + r, qz = fabsf(p.z) - b.z + r;
  float ox = fmaxf(qx, 0.0f), oy = fmaxf(qy, 0.0f), oz = fmaxf(qz, 0.0f);
  return sqrtf(ox * ox + oy * oy + oz * oz) + fminf(fmaxf(qx, fmaxf(qy, qz)), 0.0f) - r;
}

__device__ const float3 coral() { return f3(0.95f, 0.075f, 0.026f); }
__device__ const float3 silver() { return f3(0.42f, 0.50f, 0.60f); }

__device__ void take(float d, float3 color, float glow, float gloss, float *best, Mat *m) {
  if (d < *best) { *best = d; m->color = color; m->glow = glow; m->gloss = gloss; }
}

// a chip: substrate, die, and contact pads along its edges
__device__ void chip(float3 p, float half, float3 die, float glow, float *best, Mat *m) {
  if (box(p, f3(half + 0.3f, half + 0.3f, 0.3f), 0.0f) > *best) return;
  take(box(p, f3(half, half, 0.05f), 0.04f), f3(0.030f, 0.040f, 0.052f), 0.0f, 0.35f, best, m);
  take(box(p - f3(0, 0, 0.07f), f3(half * 0.52f, half * 0.52f, 0.05f), 0.025f), die, glow, 0.6f, best, m);
  float ax = fabsf(p.x), ay = fabsf(p.y), hi = fmaxf(ax, ay), lo = fminf(ax, ay), pitch = half / 7.0f;
  float k = clampf(floorf(lo / pitch), 0.0f, 4.0f);
  take(box(f3(hi - half * 0.86f, lo - (k + 0.5f) * pitch, p.z - 0.055f), f3(half * 0.07f, pitch * 0.28f, 0.014f), 0.008f),
       f3(0.50f, 0.31f, 0.13f), 0.0f, 0.8f, best, m);
}

// a city of blocks on the chip; a wave crosses it and turns each one from silver to coral
__device__ void city(float3 p, float time, float *best, Mat *m) {
  const float cell = 0.2f, half = 1.4f;
  const int n = 14;
  float out = box(p - f3(0, 0, 0.56f), f3(half, half, 0.60f), 0.0f);
  if (out > 0.10f) { if (out < *best) *best = out; return; }
  float gx = clampf(floorf((p.x + half) / cell), 0.0f, n - 1.0f), gy = clampf(floorf((p.y + half) / cell), 0.0f, n - 1.0f);
  for (int oy = -1; oy <= 1; oy++)
    for (int ox = -1; ox <= 1; ox++) {
      float ix = gx + ox, iy = gy + oy;
      if (ix < 0 || iy < 0 || ix >= n || iy >= n) continue;
      float wx = (ix + 0.5f) * cell - half, wy = (iy + 0.5f) * cell - half, id = iy * n + ix, r = hash(id * 1.37f + 2.0f);
      float ahead = (-0.50f + 0.66f * time) - (wx * 0.80f - wy * 0.45f), on = smooth(ahead / 0.30f), pass = expf(-ahead * ahead * 9.0f);
      float mid = 1.0f - 0.55f * sqrtf(wx * wx + wy * wy) / half;
      float h = 0.04f + 0.44f * r * r * mid + 0.018f * sinf(time * 1.6f + id) + 0.10f * pass;
      float3 q = p - f3(wx, wy, h);
      take(box(q, f3(0.083f, 0.083f, h), 0.016f), silver() * (1.0f - on) + coral() * on, 0.04f + 0.10f * on + 0.75f * pass, 0.5f, best, m);
    }
  *best = fminf(*best, 0.17f);
}

// 300 programs as blocks: the first `right` of them rise and light as the count passes
__device__ void board(float3 p, const Par &c, int cols, int right, float3 lit, float *best, Mat *m) {
  const float cell = 0.2f;
  int rows = 300 / cols;
  float hx = cols * cell * 0.5f, hy = rows * cell * 0.5f;
  take(box(p - f3(0, 0, -0.04f), f3(hx + 0.07f, hy + 0.07f, 0.04f), 0.03f), f3(0.020f, 0.027f, 0.036f), 0.0f, 0.3f, best, m);
  float out = box(p - f3(0, 0, 0.16f), f3(hx, hy, 0.22f), 0.0f);
  if (out > 0.08f) { if (out < *best) *best = out; return; }
  float gx = clampf(floorf((p.x + hx) / cell), 0.0f, cols - 1.0f), gy = clampf(floorf((hy - p.y) / cell), 0.0f, rows - 1.0f);
  for (int oy = -1; oy <= 1; oy++)
    for (int ox = -1; ox <= 1; ox++) {
      float ix = gx + ox, iy = gy + oy;
      if (ix < 0 || iy < 0 || ix >= cols || iy >= rows) continue;
      int id = (int)(iy * cols + ix);
      float on = id < right ? smooth((c.count - id) / 9.0f) : 0.0f;
      float pop = on * (1.0f - on) * 0.5f, h = 0.025f + 0.095f * on + pop * 0.25f;
      float3 q = p - f3((ix + 0.5f) * cell - hx, hy - (iy + 0.5f) * cell, h);
      float3 col = f3(0.035f, 0.047f, 0.062f) * (1.0f - on) + lit * on;
      take(box(q, f3(0.082f, 0.082f, h), 0.018f), col, on * 0.10f + pop * 1.2f, 0.45f, best, m);
    }
}

__device__ float map(float3 p, const Par &c, Mat *m) {
  float best = p.z + (c.shot == 2 ? 0.08f : 1.45f);
  m->color = f3(0.0040f, 0.0056f, 0.0080f); m->glow = 0.0f; m->gloss = 0.55f;
  if (c.shot == 0) {
    chip(p - f3(0, 0, -1.34f), 2.0f, f3(0.030f, 0.040f, 0.052f), 0.0f, &best, m);
    city(p - f3(0, 0, -1.22f), c.time, &best, m);
  } else if (c.shot == 1) {
    // code blocks stream from a silver chip to a coral one, through the gate that turns them
    chip(p - f3(-3.9f, 0, -1.34f), 1.35f, silver(), 0.10f, &best, m);
    chip(p - f3(3.9f, 0, -1.34f), 1.35f, coral(), 0.60f, &best, m);
    float3 g = p - f3(0, 0, -0.1f);
    float outer = box(g, f3(0.09f, 1.28f, 1.18f), 0.05f), inner = box(g, f3(0.5f, 1.12f, 1.02f), 0.10f);
    take(fmaxf(outer, -inner), coral(), 1.5f, 0.2f, &best, m);
    const float sp = 0.62f, lane = 0.44f;
    float bound = box(p - f3(0, 0, -0.1f), f3(3.6f, 1.05f, 0.95f), 0.0f);
    if (bound > 0.12f) { if (bound < best) best = bound; }
    else {
      float ly = clampf(floorf(p.y / lane + 0.5f), -2.0f, 2.0f), lz = clampf(floorf((p.z + 0.1f) / lane + 0.5f), -2.0f, 2.0f);
      float seed = ly * 7.0f + lz * 31.0f + 3.0f, sx = p.x - c.time * (0.85f + 0.5f * hash(seed)) - hash(seed + 5.0f) * sp;
      float ix = floorf(sx / sp + 0.5f), wx = p.x - (sx - ix * sp), len = 0.13f + 0.12f * hash(seed + ix * 1.7f);
      float edge = 3.45f - fabsf(wx), s = smooth(edge / 0.5f), on = smooth(wx / 0.16f + 0.5f);
      float alive = hash(seed * 3.1f + ix) > 0.30f ? 1.0f : 0.0f;
      if (s * alive > 0.02f) {
        float flash = expf(-wx * wx * 40.0f);
        take(box(f3(sx - ix * sp, p.y - ly * lane, p.z + 0.1f - lz * lane), f3(len, 0.10f, 0.10f) * s, 0.03f * s), silver() * (1.0f - on) + coral() * on,
             0.05f + 0.22f * on + flash * 1.6f, 0.45f, &best, m);
      }
      best = fminf(best, 0.16f);
    }
  } else {
    if (c.square) {
      board(p - f3(0, 1.52f, 0), c, 30, c.ours, coral(), &best, m);
      board(p - f3(0, -1.78f, 0), c, 30, c.intel, silver(), &best, m);
    } else {
      board(p - f3(-2.32f, 0, 0), c, 20, c.ours, coral(), &best, m);
      board(p - f3(2.32f, 0, 0), c, 20, c.intel, silver(), &best, m);
    }
  }
  return best;
}

__device__ float shadow(float3 p, float3 l, const Par &c) {
  float t = 0.03f, s = 1.0f;
  Mat m;
  for (int i = 0; i < 44 && t < 6.0f; i++) {
    float d = map(p + l * t, c, &m);
    if (d < 0.0008f) return 0.0f;
    s = fminf(s, 11.0f * d / t);
    t += clampf(d, 0.015f, 0.35f);
  }
  return smooth(s);
}

__device__ float3 sky(float3 d) { return f3(0.0030f, 0.0043f, 0.0065f) * (1.0f + 1.5f * fmaxf(d.z, 0.0f)); }

__device__ float3 shade(float3 ro, float3 rd, const Par &c) {
  float3 sum = f3(0, 0, 0), thr = f3(1, 1, 1);
  for (int bounce = 0; bounce < 2; bounce++) {
    float t = 0.0f, halo = 0.0f;
    Mat m;
    bool hit = false;
    for (int i = 0; i < 230 && t < 26.0f; i++) {
      float d = map(ro + rd * t, c, &m);
      halo += m.glow * 0.010f * expf(-d * 9.0f) * fminf(fabsf(d) + 0.02f, 0.2f) * 4.0f;
      if (d < 0.00045f * t + 0.0001f) { hit = true; break; }
      t += d * 0.92f;
    }
    sum = sum + thr * coral() * fminf(halo, 0.35f);
    if (!hit) { sum = sum + thr * sky(rd); break; }
    float3 p = ro + rd * t;
    Mat q;
    float e = 0.0009f * fmaxf(t * 0.5f, 1.0f);
    float3 n = unit(f3(map(p + f3(e, 0, 0), c, &q) - map(p - f3(e, 0, 0), c, &q), map(p + f3(0, e, 0), c, &q) - map(p - f3(0, e, 0), c, &q),
                       map(p + f3(0, 0, e), c, &q) - map(p - f3(0, 0, e), c, &q)));
    float ao = 1.0f;
    for (int i = 1; i <= 4; i++) ao -= (0.07f * i - map(p + n * (0.07f * i), c, &q)) * 0.75f / i;
    ao = clampf(ao, 0.12f, 1.0f);
    float3 key = unit(f3(-0.55f, -0.50f, 0.95f)), rim = unit(f3(0.8f, 0.75f, 0.35f));
    float kd = fmaxf(dot(n, key), 0.0f), rd2 = fmaxf(dot(n, rim), 0.0f);
    if (kd > 0.0f) kd *= shadow(p + n * 0.004f, key, c);
    float3 h = unit(key - rd), hr = unit(rim - rd);
    float spec = powf(fmaxf(dot(n, h), 0.0f), 70.0f) * kd + 0.12f * powf(fmaxf(dot(n, hr), 0.0f), 40.0f) * rd2;
    if (m.color.x < 0.0045f) spec = 0.0f;   // the floor mirrors the scene but not the lamps
    float3 light = f3(1.0f, 0.95f, 0.90f) * (1.25f * kd) + f3(0.35f, 0.50f, 0.85f) * (0.45f * rd2 * ao) + f3(0.30f, 0.38f, 0.50f) * ((0.22f + 0.20f * n.z) * ao);
    float fog = expf(-0.0035f * t * t);
    float3 col = m.color * light + f3(1, 1, 1) * (spec * m.gloss * 0.9f) + m.color * (m.glow * 0.9f);
    sum = sum + thr * (col * fog + sky(rd) * (1.0f - fog));
    float fres = m.gloss * (0.06f + 0.60f * powf(1.0f - clampf(-dot(n, rd), 0.0f, 1.0f), 4.0f));
    thr = thr * (fres * fog);
    if (fres * fog < 0.015f) break;
    rd = rd - n * (2.0f * dot(rd, n));
    ro = p + n * 0.006f;
  }
  return sum;
}

__device__ unsigned char tone(float x) {
  x = x * 1.15f;
  x = clampf(x * (2.51f * x + 0.03f) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f, 1.0f);
  return (unsigned char)(255.0f * powf(x, 1.0f / 2.2f) + 0.5f);
}

__global__ void render(uchar4 *out, Par c) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= c.width || y >= c.height) return;
  float3 sum = f3(0, 0, 0);
  for (int j = 0; j < c.aa; j++)
    for (int i = 0; i < c.aa; i++) {
      float px = x + (i + 0.5f) / c.aa, py = y + (j + 0.5f) / c.aa, low = (float)(c.width < c.height ? c.width : c.height);
      float sx = (2.0f * px - c.width) / low, sy = (c.height - 2.0f * py) / low;
      sum = sum + shade(c.eye, unit(c.u * sx + c.v * sy + c.w * c.fov), c);
    }
  sum = sum * (1.0f / (c.aa * c.aa));
  out[y * c.width + x] = make_uchar4(tone(sum.x), tone(sum.y), tone(sum.z), 255);
}

int main(int argc, char **argv) {
  // world SHOT SQUARE WIDTH HEIGHT AA FIRST LAST OURS INTEL OUT, at 30 frames a second
  Par c;
  c.shot = atoi(argv[1]); c.square = atoi(argv[2]); c.width = atoi(argv[3]); c.height = atoi(argv[4]); c.aa = atoi(argv[5]);
  int first = atoi(argv[6]), last = atoi(argv[7]);
  c.ours = atoi(argv[8]); c.intel = atoi(argv[9]);
  std::vector<uchar4> host(c.width * c.height);
  uchar4 *img;
  cudaMalloc(&img, host.size() * sizeof(uchar4));
  FILE *f = fopen(argv[10], "wb");
  for (int i = first; i < last; i++) {
    float t = i / 30.0f;
    float3 eye, at;
    c.time = t;
    c.count = 310.0f * clampf((t - 0.6f) / 3.6f, 0.0f, 1.0f);
    if (c.shot == 0) {
      float a = -1.05f + 0.13f * t, r = (c.square ? 6.6f : 5.9f) - 0.12f * t;
      eye = f3(r * cosf(a), r * sinf(a), 2.35f); at = f3(0, 0, c.square ? -1.42f : -1.62f); c.fov = c.square ? 2.15f : 3.35f;
    } else if (c.shot == 1) {
      float a = -1.95f + 0.16f * t, r = c.square ? 8.6f : 7.2f;
      eye = f3(r * cosf(a), r * sinf(a), 2.6f); at = f3(0, 0, -0.42f); c.fov = c.square ? 1.72f : 2.55f;
    } else {
      float s = 0.10f * sinf(0.35f * t - 0.6f);
      eye = c.square ? f3(s * 2.0f, -5.6f, 9.6f) : f3(s * 3.0f, -5.8f, 6.6f); at = c.square ? f3(0, -0.55f, 0) : f3(0, 0.16f, 0); c.fov = c.square ? 2.82f : 3.0f;
    }
    c.eye = eye; c.w = unit(at - eye); c.u = unit(cross(c.w, f3(0, 0, 1))); c.v = cross(c.u, c.w);
    render<<<dim3((c.width + 15) / 16, (c.height + 15) / 16), dim3(16, 16)>>>(img, c);
    cudaMemcpy(host.data(), img, host.size() * sizeof(uchar4), cudaMemcpyDeviceToHost);
    fwrite(host.data(), sizeof(uchar4), host.size(), f);
  }
  fclose(f);
  cudaFree(img);
  printf("%d frames, %s\n", last - first, cudaGetErrorString(cudaGetLastError()));
  return 0;
}
