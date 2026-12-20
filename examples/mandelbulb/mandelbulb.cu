// Renders a turning Mandelbulb, one pixel per CUDA thread.
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>

struct Cam { float3 eye, u, v, w; float power; int width, height; };

__device__ float3 add(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ float3 mul(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
__device__ float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ float3 unit(float3 a) { return mul(a, 1.0f / sqrtf(dot(a, a))); }

__device__ float bulb(float3 p, float power, float *trap) {
  float3 z = p;
  float dr = 1.0f, r = 0.0f;
  *trap = 1e9f;
  for (int i = 0; i < 9; i++) {
    r = sqrtf(dot(z, z));
    if (r > 2.0f) break;
    float theta = acosf(z.z / r) * power, phi = atan2f(z.y, z.x) * power;
    float zr = powf(r, power);
    dr = powf(r, power - 1.0f) * power * dr + 1.0f;
    z = add(mul(make_float3(sinf(theta) * cosf(phi), sinf(theta) * sinf(phi), cosf(theta)), zr), p);
    *trap = fminf(*trap, dot(z, z));
  }
  return 0.5f * logf(r) * r / dr;
}

__global__ void render(uchar4 *out, Cam c) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= c.width || y >= c.height) return;
  float sx = (2.0f * x - c.width) / c.height, sy = (c.height - 2.0f * y) / c.height;
  float3 dir = unit(add(add(mul(c.u, sx), mul(c.v, sy)), mul(c.w, 1.85f)));
  float t = 0.0f, trap = 0.0f;
  int step = 0;
  bool hit = false;
  for (; step < 160 && t < 6.0f; step++) {
    float d = bulb(add(c.eye, mul(dir, t)), c.power, &trap);
    if (d < 0.0006f * t) { hit = true; break; }
    t += d * 0.8f;
  }
  float3 col = mul(make_float3(0.0016f, 0.0026f, 0.0045f), 1.0f - 0.35f * fabsf(sy));
  if (hit) {
    float3 p = add(c.eye, mul(dir, t));
    float e = 0.001f, q;
    float3 n = unit(make_float3(
        bulb(add(p, make_float3(e, 0, 0)), c.power, &q) - bulb(add(p, make_float3(-e, 0, 0)), c.power, &q),
        bulb(add(p, make_float3(0, e, 0)), c.power, &q) - bulb(add(p, make_float3(0, -e, 0)), c.power, &q),
        bulb(add(p, make_float3(0, 0, e)), c.power, &q) - bulb(add(p, make_float3(0, 0, -e)), c.power, &q)));
    float sun = fmaxf(dot(n, unit(make_float3(0.6f, 0.5f, 0.7f))), 0.0f);
    float sky = 0.5f + 0.5f * n.z, ao = 1.0f - step / 160.0f, k = fminf(sqrtf(trap), 1.0f);
    float3 base = add(mul(make_float3(1.0f, 0.42f, 0.30f), k), mul(make_float3(0.20f, 0.30f, 0.50f), 1.0f - k));
    float light = (0.95f * sun + 0.35f * sky) * ao * ao;
    col = make_float3(base.x * light, base.y * light, base.z * light);
  }
  out[y * c.width + x] = make_uchar4(
      (unsigned char)(255.0f * sqrtf(fminf(col.x, 1.0f))), (unsigned char)(255.0f * sqrtf(fminf(col.y, 1.0f))),
      (unsigned char)(255.0f * sqrtf(fminf(col.z, 1.0f))), 255);
}

int main(int argc, char **argv) {
  const int width = 1280, height = 720, frames = 240;
  std::vector<uchar4> host(width * height);
  uchar4 *img;
  cudaMalloc(&img, host.size() * sizeof(uchar4));
  FILE *f = fopen(argv[1], "wb");
  for (int i = 0; i < frames; i++) {
    float a = 0.4f + 6.2831853f * i / frames * 0.5f, h = 0.9f * sinf(0.5f * a + 0.6f);
    float3 eye = make_float3(2.5f * cosf(a), 2.5f * sinf(a), h);
    float l = sqrtf(eye.x * eye.x + eye.y * eye.y + eye.z * eye.z);
    float3 w = make_float3(-eye.x / l, -eye.y / l, -eye.z / l);
    float m = sqrtf(w.x * w.x + w.y * w.y);
    float3 u = make_float3(w.y / m, -w.x / m, 0.0f);
    float3 v = make_float3(u.y * w.z - u.z * w.y, u.z * w.x - u.x * w.z, u.x * w.y - u.y * w.x);
    Cam c = {eye, u, v, w, 8.0f, width, height};
    render<<<dim3((width + 15) / 16, (height + 15) / 16), dim3(16, 16)>>>(img, c);
    cudaMemcpy(host.data(), img, host.size() * sizeof(uchar4), cudaMemcpyDeviceToHost);
    fwrite(host.data(), sizeof(uchar4), host.size(), f);
  }
  fclose(f);
  cudaFree(img);
  printf("%d frames\n", frames);
  return 0;
}
