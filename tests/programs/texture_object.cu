// Texture objects: a float4 cudaArray read with tex2D (point, clamp,
// unnormalized: Altis devicememory), a float array with linear filtering,
// normalized coordinates and wrap, tex1Dfetch from linear memory, a uchar4
// array read as normalized float, and pitched 2-D memory with border mode.
#include <cmath>
#include <cstdio>
#include <cstring>

__global__ void point2d(cudaTextureObject_t t, float4 *o, int w, int h) {
  int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
  if (x < w + 2 && y < h + 2) o[y * (w + 2) + x] = tex2D<float4>(t, float(x) - 1.f, float(y) - 1.f);
}
__global__ void linear2d(cudaTextureObject_t t, float *o, int n) {
  int i = threadIdx.x;
  if (i < n) o[i] = tex2D<float>(t, (i * 0.37f) / 8.f - 0.3f, (i * 0.11f) / 4.f + 0.05f);
}
__global__ void fetch1d(cudaTextureObject_t t, int *o, int n) {
  int i = threadIdx.x;
  if (i < n) o[i] = tex1Dfetch<int>(t, i * 3);
}
__global__ void norm2d(cudaTextureObject_t t, float4 *o) {
  int i = threadIdx.x;
  o[i] = tex2D<float4>(t, i % 4 + 0.5f, i / 4 + 0.5f);
}
__global__ void border2d(cudaTextureObject_t t, float *o, int n) {
  int i = threadIdx.x;
  if (i < n) o[i] = tex2D<float>(t, float(i) - 2.f, 1.5f);
}

static float lerp(float a, float b, float w) { return a + (b - a) * w; }
static float q8(float f) { return std::round(f * 256.f) / 256.f; }

int main() {
  int bad = 0;
  // 1. point sampling of a float4 array, clamp, unnormalized coordinates
  {
    const int w = 16, h = 8;
    float4 hsrc[w * h];
    for (int i = 0; i < w * h; ++i) hsrc[i] = make_float4(i, -i, 0.5f * i, 1.f);
    cudaChannelFormatDesc d = cudaCreateChannelDesc<float4>();
    cudaArray *a;
    cudaMallocArray(&a, &d, w, h);
    cudaMemcpy2DToArray(a, 0, 0, hsrc, w * sizeof(float4), w * sizeof(float4), h, cudaMemcpyHostToDevice);
    cudaResourceDesc rd;
    memset(&rd, 0, sizeof rd);
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = a;
    cudaTextureDesc td;
    memset(&td, 0, sizeof td);
    td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModePoint;
    td.readMode = cudaReadModeElementType;
    cudaTextureObject_t t = 0;
    cudaCreateTextureObject(&t, &rd, &td, NULL);
    float4 *dout, hout[(w + 2) * (h + 2)];
    cudaMalloc(&dout, sizeof hout);
    point2d<<<dim3(1, h + 2), 32>>>(t, dout, w, h);
    cudaMemcpy(hout, dout, sizeof hout, cudaMemcpyDeviceToHost);
    for (int y = 0; y < h + 2 && bad < 5; ++y)
      for (int x = 0; x < w + 2 && bad < 5; ++x) {
        int cx = x - 1 < 0 ? 0 : x - 1 >= w ? w - 1 : x - 1, cy = y - 1 < 0 ? 0 : y - 1 >= h ? h - 1 : y - 1;
        float4 e = hsrc[cy * w + cx], g = hout[y * (w + 2) + x];
        if (g.x != e.x || g.y != e.y || g.z != e.z || g.w != e.w) { printf("point (%d,%d): %g, want %g\n", x, y, g.x, e.x); ++bad; }
      }
    cudaDestroyTextureObject(t);
    cudaFreeArray(a);
    cudaFree(dout);
  }
  // 2. linear filtering, normalized coordinates, wrap
  {
    const int w = 8, h = 4, n = 64;
    float hsrc[w * h];
    for (int i = 0; i < w * h; ++i) hsrc[i] = (float)((i * 7) % 11);
    cudaChannelFormatDesc d = cudaCreateChannelDesc<float>();
    cudaArray *a;
    cudaMallocArray(&a, &d, w, h);
    cudaMemcpyToArray(a, 0, 0, hsrc, sizeof hsrc, cudaMemcpyHostToDevice);
    cudaResourceDesc rd;
    memset(&rd, 0, sizeof rd);
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = a;
    cudaTextureDesc td;
    memset(&td, 0, sizeof td);
    td.addressMode[0] = td.addressMode[1] = cudaAddressModeWrap;
    td.filterMode = cudaFilterModeLinear;
    td.readMode = cudaReadModeElementType;
    td.normalizedCoords = 1;
    cudaTextureObject_t t;
    cudaCreateTextureObject(&t, &rd, &td, NULL);
    float *dout, hout[n];
    cudaMalloc(&dout, sizeof hout);
    linear2d<<<1, n>>>(t, dout, n);
    cudaMemcpy(hout, dout, sizeof hout, cudaMemcpyDeviceToHost);
    for (int i = 0; i < n && bad < 10; ++i) {
      float u = ((i * 0.37f) / 8.f - 0.3f) * w - 0.5f, v = ((i * 0.11f) / 4.f + 0.05f) * h - 0.5f;
      int i0 = (int)std::floor(u), j0 = (int)std::floor(v);
      float al = q8(u - i0), be = q8(v - j0);
      auto at = [&](int x, int y) { x = ((x % w) + w) % w; y = ((y % h) + h) % h; return hsrc[y * w + x]; };
      float e = lerp(lerp(at(i0, j0), at(i0 + 1, j0), al), lerp(at(i0, j0 + 1), at(i0 + 1, j0 + 1), al), be);
      // the hardware computes coordinates and weights in fixed point (8
      // fraction bits): allow two such steps of the texels' spread
      float lo = std::fmin(std::fmin(at(i0, j0), at(i0 + 1, j0)), std::fmin(at(i0, j0 + 1), at(i0 + 1, j0 + 1)));
      float hi = std::fmax(std::fmax(at(i0, j0), at(i0 + 1, j0)), std::fmax(at(i0, j0 + 1), at(i0 + 1, j0 + 1)));
      if (std::fabs(hout[i] - e) > (hi - lo) * (2.f / 256.f) + 1e-4f) { printf("linear %d: %g, want %g\n", i, hout[i], e); ++bad; }
    }
    cudaDestroyTextureObject(t);
    cudaFreeArray(a);
    cudaFree(dout);
  }
  // 3. tex1Dfetch from linear memory
  {
    const int m = 300, n = 100;
    int hsrc[m];
    for (int i = 0; i < m; ++i) hsrc[i] = i * i - 50;
    int *dsrc;
    cudaMalloc(&dsrc, sizeof hsrc);
    cudaMemcpy(dsrc, hsrc, sizeof hsrc, cudaMemcpyHostToDevice);
    cudaResourceDesc rd;
    memset(&rd, 0, sizeof rd);
    rd.resType = cudaResourceTypeLinear;
    rd.res.linear.devPtr = dsrc;
    rd.res.linear.desc = cudaCreateChannelDesc<int>();
    rd.res.linear.sizeInBytes = sizeof hsrc;
    cudaTextureDesc td;
    memset(&td, 0, sizeof td);
    td.readMode = cudaReadModeElementType;
    cudaTextureObject_t t;
    cudaCreateTextureObject(&t, &rd, &td, NULL);
    int *dout, hout[n];
    cudaMalloc(&dout, sizeof hout);
    fetch1d<<<1, n>>>(t, dout, n);
    cudaMemcpy(hout, dout, sizeof hout, cudaMemcpyDeviceToHost);
    for (int i = 0; i < n && bad < 15; ++i)
      if (hout[i] != hsrc[i * 3]) { printf("fetch %d: %d, want %d\n", i, hout[i], hsrc[i * 3]); ++bad; }
    cudaDestroyTextureObject(t);
    cudaFree(dsrc);
    cudaFree(dout);
  }
  // 4. uchar4 read as normalized float
  {
    uchar4 hsrc[16];
    for (int i = 0; i < 16; ++i) hsrc[i] = make_uchar4(i * 16, 255 - i, 0, 255);
    cudaChannelFormatDesc d = cudaCreateChannelDesc<uchar4>();
    cudaArray *a;
    cudaMallocArray(&a, &d, 4, 4);
    cudaMemcpy2DToArray(a, 0, 0, hsrc, 4 * sizeof(uchar4), 4 * sizeof(uchar4), 4, cudaMemcpyHostToDevice);
    cudaResourceDesc rd;
    memset(&rd, 0, sizeof rd);
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = a;
    cudaTextureDesc td;
    memset(&td, 0, sizeof td);
    td.filterMode = cudaFilterModePoint;
    td.readMode = cudaReadModeNormalizedFloat;
    cudaTextureObject_t t;
    cudaCreateTextureObject(&t, &rd, &td, NULL);
    float4 *dout, hout[16];
    cudaMalloc(&dout, sizeof hout);
    norm2d<<<1, 16>>>(t, dout);
    cudaMemcpy(hout, dout, sizeof hout, cudaMemcpyDeviceToHost);
    for (int i = 0; i < 16 && bad < 20; ++i) {
      float ex = hsrc[i].x / 255.f, ey = hsrc[i].y / 255.f;
      if (std::fabs(hout[i].x - ex) > 1e-6f || std::fabs(hout[i].y - ey) > 1e-6f || hout[i].w != 1.f) {
        printf("norm %d: %g %g, want %g %g\n", i, hout[i].x, hout[i].y, ex, ey);
        ++bad;
      }
    }
    cudaDestroyTextureObject(t);
    cudaFreeArray(a);
    cudaFree(dout);
  }
  // 5. pitched 2-D memory, border mode
  {
    const int w = 10, h = 3, n = 14;
    float *dsrc;
    size_t pitch;
    cudaMallocPitch((void **)&dsrc, &pitch, w * sizeof(float), h);
    float hsrc[w * h];
    for (int i = 0; i < w * h; ++i) hsrc[i] = 1.f + i;
    cudaMemcpy2D(dsrc, pitch, hsrc, w * sizeof(float), w * sizeof(float), h, cudaMemcpyHostToDevice);
    cudaResourceDesc rd;
    memset(&rd, 0, sizeof rd);
    rd.resType = cudaResourceTypePitch2D;
    rd.res.pitch2D.devPtr = dsrc;
    rd.res.pitch2D.desc = cudaCreateChannelDesc<float>();
    rd.res.pitch2D.width = w;
    rd.res.pitch2D.height = h;
    rd.res.pitch2D.pitchInBytes = pitch;
    cudaTextureDesc td;
    memset(&td, 0, sizeof td);
    td.addressMode[0] = td.addressMode[1] = cudaAddressModeBorder;
    td.filterMode = cudaFilterModePoint;
    cudaTextureObject_t t;
    cudaCreateTextureObject(&t, &rd, &td, NULL);
    float *dout, hout[n];
    cudaMalloc(&dout, sizeof hout);
    border2d<<<1, n>>>(t, dout, n);
    cudaMemcpy(hout, dout, sizeof hout, cudaMemcpyDeviceToHost);
    for (int i = 0; i < n && bad < 25; ++i) {
      int x = i - 2;
      float e = x < 0 || x >= w ? 0.f : hsrc[1 * w + x];
      if (hout[i] != e) { printf("border %d: %g, want %g\n", i, hout[i], e); ++bad; }
    }
    cudaDestroyTextureObject(t);
    cudaFree(dsrc);
    cudaFree(dout);
  }
  printf(bad ? "FAILED\n" : "OK\n");
  return bad != 0;
}
