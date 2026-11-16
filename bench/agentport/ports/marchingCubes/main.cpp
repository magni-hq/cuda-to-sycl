//
// An implementation of Parallel Marching Blocks algorithm (SYCL 2020 port)
//

#include <cstdio>
#include <cstdlib>
#include <random>
#include <chrono>
#include <sycl/sycl.hpp>

// equivalent of CUDA's uchar4 used by tables.h
struct uchar4 { unsigned char x, y, z, w; };

#include "tables.h"

// problem size
constexpr unsigned int N(1024);
constexpr unsigned int Nd2(N / 2);
constexpr unsigned int voxelXLv1(16);
constexpr unsigned int voxelYLv1(16);
constexpr unsigned int voxelZLv1(64);
constexpr unsigned int gridXLv1((N - 1) / (voxelXLv1 - 1));
constexpr unsigned int gridYLv1((N - 1) / (voxelYLv1 - 1));
constexpr unsigned int gridZLv1((N - 1) / (voxelZLv1 - 1));
constexpr unsigned int countingThreadNumLv1(128);
constexpr unsigned int blockNum(gridXLv1* gridYLv1* gridZLv1);
constexpr unsigned int countingBlockNumLv1(blockNum / countingThreadNumLv1);

constexpr unsigned int voxelXLv2(4);
constexpr unsigned int voxelYLv2(4);
constexpr unsigned int voxelZLv2(8);
constexpr unsigned int blockXLv2(5);
constexpr unsigned int blockYLv2(5);
constexpr unsigned int blockZLv2(9);
constexpr unsigned int voxelNumLv2(blockXLv2* blockYLv2* blockZLv2);

constexpr unsigned int countingThreadNumLv2(1024);
constexpr unsigned int gridXLv2(gridXLv1* blockXLv2);
constexpr unsigned int gridYLv2(gridYLv1* blockYLv2);
//constexpr unsigned int gridZLv2(gridZLv1* blockZLv2);

template <typename T>
inline T atomicAddDev(T* addr, T val)
{
  sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                   sycl::access::address_space::global_space> ref(*addr);
  return ref.fetch_add(val);
}

inline float f(unsigned int x, unsigned int y, unsigned int z)
{
  constexpr float d(2.0f / N);
  float xf((int(x - Nd2)) * d);//[-1, 1)
  float yf((int(z - Nd2)) * d);
  float zf((int(z - Nd2)) * d);
  return 1.f - 16.f * xf * yf * zf - 4.f * (xf * xf + yf * yf + zf * zf);
}

inline float zeroPoint(unsigned int x, float v0, float v1, float isoValue)
{
  return ((x * (v1 - isoValue) + (x + 1) * (isoValue - v0)) / (v1 - v0) - Nd2) * (2.0f / N);
}

inline float transformToCoord(unsigned int x)
{
  return (int(x) - int(Nd2)) * (2.0f / N);
}

static void computeMinMaxLv1(sycl::nd_item<3> it, float* __restrict__ minMax, float* sminMax)
{
  auto sg = it.get_sub_group();
  constexpr unsigned int threadNum(voxelXLv1 * voxelYLv1);
  constexpr unsigned int warpNum(threadNum / 32);
  unsigned int bx = it.get_group(2), by = it.get_group(1), bz = it.get_group(0);
  unsigned int tx = it.get_local_id(2), ty = it.get_local_id(1);
  unsigned int x(bx * (voxelXLv1 - 1) + tx);
  unsigned int y(by * (voxelYLv1 - 1) + ty);
  unsigned int z(bz * (voxelZLv1 - 1));
  unsigned int tid(tx + voxelXLv1 * ty);
  unsigned int laneid = tid % 32;
  unsigned int blockid(bx + gridXLv1 * (by + gridYLv1 * bz));
  unsigned int warpid(tid >> 5);
  float v(f(x, y, z));
  float minV(v), maxV(v);
  for (int c0(1); c0 < voxelZLv1; ++c0)
  {
    v = f(x, y, z + c0);
    if (v < minV)minV = v;
    if (v > maxV)maxV = v;
  }
#pragma unroll
  for (int c0(16); c0 > 0; c0 /= 2)
  {
    float t0, t1;
    t0 = sycl::shift_group_left(sg, minV, c0);
    t1 = sycl::shift_group_left(sg, maxV, c0);
    if (t0 < minV)minV = t0;
    if (t1 > maxV)maxV = t1;
  }
  if (laneid == 0)
  {
    sminMax[warpid] = minV;
    sminMax[warpid + warpNum] = maxV;
  }
  sycl::group_barrier(it.get_group());
  if (warpid == 0)
  {
    minV = sminMax[laneid];
    maxV = sminMax[laneid + warpNum];
#pragma unroll
    for (int c0(warpNum / 2); c0 > 0; c0 /= 2)
    {
      float t0, t1;
      t0 = sycl::shift_group_left(sg, minV, c0);
      t1 = sycl::shift_group_left(sg, maxV, c0);
      if (t0 < minV)minV = t0;
      if (t1 > maxV)maxV = t1;
    }
    if (laneid == 0)
    {
      minMax[blockid * 2] = minV;
      minMax[blockid * 2 + 1] = maxV;
    }
  }
}

static void compactLv1(
  sycl::nd_item<1> it,
  float isoValue,
  const float*__restrict__ minMax,
  unsigned int*__restrict__ blockIndices,
  unsigned int*__restrict__ countedBlockNum,
  unsigned int* sums)
{
  auto sg = it.get_sub_group();
  constexpr unsigned int warpNum(countingThreadNumLv1 / 32);
  unsigned int tid(it.get_local_id(0));
  unsigned int laneid = tid % 32;
  unsigned int bIdx(it.get_group(0) * countingThreadNumLv1 + tid);
  unsigned int warpid(tid >> 5);
  unsigned int test;
  if (minMax[2 * bIdx] <= isoValue && minMax[2 * bIdx + 1] >= isoValue)test = 1;
  else test = 0;
  unsigned int testSum(test);
#pragma unroll
  for (int c0(1); c0 < 32; c0 *= 2)
  {
    unsigned int tp(sycl::shift_group_right(sg, testSum, c0));
    if (laneid >= (unsigned)c0)testSum += tp;
  }
  if (laneid == 31)sums[warpid] = testSum;
  sycl::group_barrier(it.get_group());
  if (warpid == 0)
  {
    unsigned int warpSum = sums[laneid];
#pragma unroll
    for (int c0(1); c0 < (int)warpNum; c0 *= 2)
    {
      unsigned int tp(sycl::shift_group_right(sg, warpSum, c0));
      if (laneid >= (unsigned)c0) warpSum += tp;
    }
    sums[laneid] = warpSum;
  }
  sycl::group_barrier(it.get_group());
  if (warpid != 0)testSum += sums[warpid - 1];
  if (tid == countingThreadNumLv1 - 1 && testSum != 0)
    sums[31] = atomicAddDev(countedBlockNum, testSum);
  sycl::group_barrier(it.get_group());
  if (test)blockIndices[testSum + sums[31] - 1] = bIdx;
}

static void computeMinMaxLv2(
  sycl::nd_item<3> it,
  const unsigned int*__restrict__ blockIndicesLv1,
  float*__restrict__ minMax)
{
  auto sg = it.get_sub_group();
  unsigned int tid(it.get_local_id(2));
  unsigned int voxelOffset(it.get_local_id(1));
  unsigned int bx(it.get_group(2));
  unsigned int blockIndex(blockIndicesLv1[bx]);
  unsigned int tp(blockIndex);
  unsigned int x((blockIndex % gridXLv1) * (voxelXLv1 - 1) + (voxelOffset % 5) * (voxelXLv2 - 1) + (tid & 3));
  tp /= gridXLv1;
  unsigned int y((tp % gridYLv1) * (voxelYLv1 - 1) + (voxelOffset / 5) * (voxelYLv2 - 1) + (tid >> 2));
  tp /= gridYLv1;
  unsigned int z(tp * (voxelZLv1 - 1));
  float v(f(x, y, z));
  float minV(v), maxV(v);
  unsigned int idx(2 * (voxelOffset + voxelNumLv2 * bx));
  for (int c0(0); c0 < (int)blockZLv2; ++c0)
  {
    for (int c1(1); c1 < (int)voxelZLv2; ++c1)
    {
      v = f(x, y, z + c1);
      if (v < minV)minV = v;
      if (v > maxV)maxV = v;
    }
    z += voxelZLv2 - 1;
#pragma unroll
    for (int c1(8); c1 > 0; c1 /= 2)
    {
      float t0, t1;
      t0 = sycl::shift_group_left(sg, minV, c1);
      t1 = sycl::shift_group_left(sg, maxV, c1);
      if (t0 < minV)minV = t0;
      if (t1 > maxV)maxV = t1;
    }
    if (tid == 0)
    {
      minMax[idx] = minV;
      minMax[idx + 1] = maxV;
      constexpr unsigned int offsetSize(2 * blockXLv2 * blockYLv2);
      idx += offsetSize;
    }
    minV = v;
    maxV = v;
  }
}

static void compactLv2(
  sycl::nd_item<1> it,
  float isoValue,
  const float*__restrict__ minMax,
  const unsigned int*__restrict__ blockIndicesLv1,
  unsigned int*__restrict__ blockIndicesLv2,
  unsigned int counterBlockNumLv1,
  unsigned int*__restrict__ countedBlockNumLv2,
  unsigned int* sums)
{
  auto sg = it.get_sub_group();
  constexpr unsigned int warpNum(countingThreadNumLv2 / 32);
  unsigned int tid(it.get_local_id(0));
  unsigned int bx(it.get_group(0));
  unsigned int laneid = tid % 32;
  unsigned int warpid(tid >> 5);
  unsigned int id0(tid + bx * countingThreadNumLv2);
  unsigned int id1(id0 / voxelNumLv2);
  unsigned int test;
  if (id1 < counterBlockNumLv1)
  {
    if (minMax[2 * id0] <= isoValue && minMax[2 * id0 + 1] >= isoValue)
      test = 1;
    else
      test = 0;
  }
  else test = 0;
  unsigned int testSum(test);
#pragma unroll
  for (int c0(1); c0 < 32; c0 *= 2)
  {
    unsigned int tp(sycl::shift_group_right(sg, testSum, c0));
    if (laneid >= (unsigned)c0)testSum += tp;
  }
  if (laneid == 31)sums[warpid] = testSum;
  sycl::group_barrier(it.get_group());
  if (warpid == 0)
  {
    unsigned warpSum = sums[laneid];
#pragma unroll
    for (int c0(1); c0 < (int)warpNum; c0 *= 2)
    {
      unsigned int tp(sycl::shift_group_right(sg, warpSum, c0));
      if (laneid >= (unsigned)c0)warpSum += tp;
    }
    sums[laneid] = warpSum;
  }
  sycl::group_barrier(it.get_group());
  if (warpid != 0)testSum += sums[warpid - 1];
  if (tid == countingThreadNumLv2 - 1)
    sums[31] = atomicAddDev(countedBlockNumLv2, testSum);
  sycl::group_barrier(it.get_group());

  if (test)
  {
    unsigned int bIdx1(blockIndicesLv1[id1]);
    unsigned int bIdx2;
    unsigned int x1, y1, z1;
    unsigned int x2, y2, z2;
    unsigned int tp1(bIdx1);
    unsigned int tp2((tid + bx * countingThreadNumLv2) % voxelNumLv2);
    x1 = tp1 % gridXLv1;
    x2 = tp2 % blockXLv2;
    tp1 /= gridXLv1;
    tp2 /= blockXLv2;
    y1 = tp1 % gridYLv1;
    y2 = tp2 % blockYLv2;
    z1 = tp1 / gridYLv1;
    z2 = tp2 / blockYLv2;
    bIdx2 = x2 + blockXLv2 * (x1 + gridXLv1 * (y2 + blockYLv2 * (y1 + gridYLv1 * (z1 * blockZLv2 + z2))));
    blockIndicesLv2[testSum + sums[31] - 1] = bIdx2;
  }
}

// shared-memory layouts for generatingTriangles
typedef unsigned short VertexIndicesT[voxelZLv2][voxelYLv2][voxelXLv2];
typedef float ValueT[voxelZLv2 + 1][voxelYLv2 + 1][voxelXLv2 + 1];

static void generatingTriangles(
  sycl::nd_item<3> it,
  float isoValue,
  const unsigned int*__restrict__ blockIndicesLv2,
  const unsigned short *__restrict__ distinctEdgesTable,
  const int *__restrict__ triTable,
  const uchar4 *__restrict__ edgeIDTable,
  unsigned int*__restrict__ countedVerticesNum,
  unsigned int*__restrict__ countedTrianglesNum,
  unsigned long long*__restrict__ triangles,
  float*__restrict__ coordX,
  float*__restrict__ coordY,
  float*__restrict__ coordZ,
  float*__restrict__ coordZP,
  VertexIndicesT& vertexIndices,
  ValueT& value,
  unsigned int* sumsVertices,
  unsigned int* sumsTriangles)
{
  auto sg = it.get_sub_group();
  const unsigned int tx = it.get_local_id(2);
  const unsigned int ty = it.get_local_id(1);
  const unsigned int tz = it.get_local_id(0);

  unsigned int blockId(blockIndicesLv2[it.get_group(2)]);
  unsigned int tp(blockId);
  unsigned int x((tp % gridXLv2) * (voxelXLv2 - 1) + tx);
  tp /= gridXLv2;
  unsigned int y((tp % gridYLv2) * (voxelYLv2 - 1) + ty);
  unsigned int z((tp / gridYLv2) * (voxelZLv2 - 1) + tz);
  unsigned int eds(7);
  float v(value[tz][ty][tx] = f(x, y, z));
  if (tx == voxelXLv2 - 1)
  {
    eds &= 6;
    value[tz][ty][voxelXLv2] = f(x + 1, y, z);
    if (ty == voxelYLv2 - 1)
      value[tz][voxelYLv2][voxelXLv2] = f(x + 1, y + 1, z);
  }
  if (ty == voxelYLv2 - 1)
  {
    eds &= 5;
    value[tz][voxelYLv2][tx] = f(x, y + 1, z);
    if (tz == voxelZLv2 - 1)
      value[voxelZLv2][voxelYLv2][tx] = f(x, y + 1, z + 1);
  }
  if (tz == voxelZLv2 - 1)
  {
    eds &= 3;
    value[voxelZLv2][ty][tx] = f(x, y, z + 1);
    if (tx == voxelXLv2 - 1)
      value[voxelZLv2][ty][voxelXLv2] = f(x + 1, y, z + 1);
  }
  eds <<= 13;
  sycl::group_barrier(it.get_group());
  unsigned int cubeCase(0);
  if (value[tz][ty][tx] < isoValue) cubeCase |= 1;
  if (value[tz][ty][tx + 1] < isoValue) cubeCase |= 2;
  if (value[tz][ty + 1][tx + 1] < isoValue) cubeCase |= 4;
  if (value[tz][ty + 1][tx] < isoValue) cubeCase |= 8;
  if (value[tz + 1][ty][tx] < isoValue) cubeCase |= 16;
  if (value[tz + 1][ty][tx + 1] < isoValue) cubeCase |= 32;
  if (value[tz + 1][ty + 1][tx + 1] < isoValue) cubeCase |= 64;
  if (value[tz + 1][ty + 1][tx] < isoValue) cubeCase |= 128;

  unsigned int distinctEdges(eds ? distinctEdgesTable[cubeCase] : 0);
  unsigned int numTriangles(eds != 0xe000 ? 0 : distinctEdges & 7);
  unsigned int numVertices(sycl::popcount(distinctEdges &= eds));
  unsigned int laneid = (tx + voxelXLv2 * (ty + voxelYLv2 * tz)) % 32;
  unsigned warpid((tx + voxelXLv2 * (ty + voxelYLv2 * tz)) >> 5);
  constexpr unsigned int threadNum(voxelXLv2 * voxelYLv2 * voxelZLv2);
  constexpr unsigned int warpNum(threadNum / 32);
  unsigned int sumVertices(numVertices);
  unsigned int sumTriangles(numTriangles);

#pragma unroll
  for (int c0(1); c0 < 32; c0 *= 2)
  {
    unsigned int tp0(sycl::shift_group_right(sg, sumVertices, c0));
    unsigned int tp1(sycl::shift_group_right(sg, sumTriangles, c0));
    if (laneid >= (unsigned)c0)
    {
      sumVertices += tp0;
      sumTriangles += tp1;
    }
  }
  if (laneid == 31)
  {
    sumsVertices[warpid] = sumVertices;
    sumsTriangles[warpid] = sumTriangles;
  }
  sycl::group_barrier(it.get_group());
  if (warpid == 0)
  {
    unsigned warpSumVertices = sumsVertices[laneid];
    unsigned warpSumTriangles = sumsTriangles[laneid];
#pragma unroll
    for (int c0(1); c0 < (int)warpNum; c0 *= 2)
    {
      unsigned int tp0(sycl::shift_group_right(sg, warpSumVertices, c0));
      unsigned int tp1(sycl::shift_group_right(sg, warpSumTriangles, c0));
      if (laneid >= (unsigned)c0)
      {
        warpSumVertices += tp0;
        warpSumTriangles += tp1;
      }
    }
    sumsVertices[laneid] = warpSumVertices;
    sumsTriangles[laneid] = warpSumTriangles;
  }
  sycl::group_barrier(it.get_group());
  if (warpid != 0)
  {
    sumVertices += sumsVertices[warpid - 1];
    sumTriangles += sumsTriangles[warpid - 1];
  }
  if (eds == 0)
  {
    sumsVertices[31] = atomicAddDev(countedVerticesNum, sumVertices);
    sumsTriangles[31] = atomicAddDev(countedTrianglesNum, sumTriangles);
  }
  sycl::group_barrier(it.get_group());

  unsigned int interOffsetVertices(sumVertices - numVertices);
  sumVertices = interOffsetVertices + sumsVertices[31];//exclusive offset
  sumTriangles = sumTriangles + sumsTriangles[31] - numTriangles;//exclusive offset
  vertexIndices[tz][ty][tx] = interOffsetVertices | distinctEdges;
  sycl::group_barrier(it.get_group());

  for (unsigned int c0(0); c0 < numTriangles; ++c0)
  {
#pragma unroll
    for (unsigned int c1(0); c1 < 3; ++c1)
    {
      int edgeID(triTable[16 * cubeCase + 3 * c0 + c1]);
      uchar4 edgePos(edgeIDTable[edgeID]);
      unsigned short vertexIndex(vertexIndices[tz + edgePos.z][ty + edgePos.y][tx + edgePos.x]);
      unsigned int tp(sycl::popcount((unsigned int)(vertexIndex >> (16 - edgePos.w))) + (vertexIndex & 0x1fff));
      atomicAddDev(triangles, (unsigned long long)(sumsVertices[31] + tp));
    }
  }

  // sumVertices may be too large for a GPU memory
  float zp = 0.f, cx = 0.f, cy = 0.f, cz = 0.f;

  if (distinctEdges & (1 << 15))
  {
    zp = zeroPoint(x, v, value[tz][ty][tx + 1], isoValue);
    cy = transformToCoord(y);
    cz = transformToCoord(z);
  }
  if (distinctEdges & (1 << 14))
  {
    cx = transformToCoord(x);
    zp += zeroPoint(y, v, value[tz][ty + 1][tx], isoValue);
    cz += transformToCoord(z);
  }
  if (distinctEdges & (1 << 13))
  {
    cx += transformToCoord(x);
    cy += transformToCoord(y);
    zp += zeroPoint(z, v, value[tz + 1][ty][tx], isoValue);
  }
  atomicAddDev(coordX, cx);
  atomicAddDev(coordY, cy);
  atomicAddDev(coordZ, cz);
  atomicAddDev(coordZP, zp);
}

int main(int argc, char* argv[])
{
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  unsigned int repeat = atoi(argv[1]);

  std::uniform_real_distribution<float>rd(0, 1);
  std::mt19937 mt(123);

  sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order()};

  float* minMaxLv1Device;
  float* minMaxLv2Device;
  unsigned int* blockIndicesLv1Device;
  unsigned int* blockIndicesLv2Device;
  unsigned int* countedBlockNumLv1Device;
  unsigned int* countedBlockNumLv2Device;
  unsigned short* distinctEdgesTableDevice;
  int* triTableDevice;
  uchar4* edgeIDTableDevice;
  unsigned int* countedVerticesNumDevice;
  unsigned int* countedTrianglesNumDevice;
  unsigned long long* trianglesDevice;
  float *coordXDevice;
  float *coordYDevice;
  float *coordZDevice;
  float *coordZPDevice;

  minMaxLv1Device = sycl::malloc_device<float>(blockNum * 2, q);
  blockIndicesLv1Device = sycl::malloc_device<unsigned int>(blockNum, q);
  countedBlockNumLv1Device = sycl::malloc_device<unsigned int>(1, q);
  countedBlockNumLv2Device = sycl::malloc_device<unsigned int>(1, q);
  distinctEdgesTableDevice = (unsigned short*)sycl::malloc_device(sizeof(distinctEdgesTable), q);
  triTableDevice = (int*)sycl::malloc_device(sizeof(triTable), q);
  edgeIDTableDevice = (uchar4*)sycl::malloc_device(sizeof(edgeIDTable), q);
  countedVerticesNumDevice = sycl::malloc_device<unsigned int>(1, q);
  countedTrianglesNumDevice = sycl::malloc_device<unsigned int>(1, q);
  q.memcpy(distinctEdgesTableDevice, distinctEdgesTable, sizeof(distinctEdgesTable));
  q.memcpy(triTableDevice, triTable, sizeof(triTable));
  q.memcpy(edgeIDTableDevice, edgeIDTable, sizeof(edgeIDTable));
  q.wait();

  // simulate rendering without memory allocation for vertices and triangles
  trianglesDevice = sycl::malloc_device<unsigned long long>(1, q);
  coordXDevice = sycl::malloc_device<float>(1, q);
  coordYDevice = sycl::malloc_device<float>(1, q);
  coordZDevice = sycl::malloc_device<float>(1, q);
  coordZPDevice = sycl::malloc_device<float>(1, q);

  // CUDA dim3(x, y, z) -> SYCL range(z, y, x)
  const sycl::range<3> BlockSizeLv1{ 1, voxelYLv1, voxelXLv1 };
  const sycl::range<3> GridSizeLv1{ gridZLv1, gridYLv1, gridXLv1 };

  const sycl::range<3> BlockSizeLv2{ 1, blockXLv2 * blockYLv2, voxelXLv2 * voxelYLv2 };
  const sycl::range<3> BlockSizeGenerating{ voxelZLv2, voxelYLv2, voxelXLv2 };

  float isoValue(-0.9f);

  unsigned int countedBlockNumLv1;
  unsigned int countedBlockNumLv2;
  unsigned int countedVerticesNum;
  unsigned int countedTrianglesNum;

  float time(0.f);

  for (unsigned int c0(0); c0 < repeat; ++c0)
  {
    q.wait();
    q.memset(countedBlockNumLv1Device, 0, sizeof(unsigned int));
    q.memset(countedBlockNumLv2Device, 0, sizeof(unsigned int));
    q.memset(countedVerticesNumDevice, 0, sizeof(unsigned int));
    q.memset(countedTrianglesNumDevice,0, sizeof(unsigned int));
    q.memset(trianglesDevice, 0, sizeof(unsigned long long));
    q.memset(coordXDevice, 0, sizeof(float));
    q.memset(coordYDevice, 0, sizeof(float));
    q.memset(coordZDevice, 0, sizeof(float));
    q.memset(coordZPDevice, 0, sizeof(float));

    q.submit([&](sycl::handler& h) {
      sycl::local_accessor<float, 1> sminMax(sycl::range<1>(64), h);
      float* minMax = minMaxLv1Device;
      h.parallel_for(sycl::nd_range<3>(GridSizeLv1 * BlockSizeLv1, BlockSizeLv1),
        [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
          computeMinMaxLv1(it, minMax,
            sminMax.get_multi_ptr<sycl::access::decorated::no>().get());
        });
    });

    q.submit([&](sycl::handler& h) {
      sycl::local_accessor<unsigned int, 1> sums(sycl::range<1>(32), h);
      const float* minMax = minMaxLv1Device;
      unsigned int* blockIndices = blockIndicesLv1Device;
      unsigned int* counted = countedBlockNumLv1Device;
      h.parallel_for(sycl::nd_range<1>(sycl::range<1>(countingBlockNumLv1 * countingThreadNumLv1),
                                       sycl::range<1>(countingThreadNumLv1)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
          compactLv1(it, isoValue, minMax, blockIndices, counted,
            sums.get_multi_ptr<sycl::access::decorated::no>().get());
        });
    });

    q.memcpy(&countedBlockNumLv1, countedBlockNumLv1Device, sizeof(unsigned int)).wait();
    minMaxLv2Device = sycl::malloc_device<float>(countedBlockNumLv1 * voxelNumLv2 * 2, q);

    {
      const unsigned int* bil1 = blockIndicesLv1Device;
      float* minMax = minMaxLv2Device;
      sycl::range<3> grid{ 1, 1, countedBlockNumLv1 };
      q.parallel_for(sycl::nd_range<3>(grid * BlockSizeLv2, BlockSizeLv2),
        [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
          computeMinMaxLv2(it, bil1, minMax);
        });
    }

    blockIndicesLv2Device = sycl::malloc_device<unsigned int>(countedBlockNumLv1 * voxelNumLv2, q);
    unsigned int countingBlockNumLv2((countedBlockNumLv1 * voxelNumLv2 + countingThreadNumLv2 - 1) / countingThreadNumLv2);

    q.submit([&](sycl::handler& h) {
      sycl::local_accessor<unsigned int, 1> sums(sycl::range<1>(32), h);
      const float* minMax = minMaxLv2Device;
      const unsigned int* bil1 = blockIndicesLv1Device;
      unsigned int* bil2 = blockIndicesLv2Device;
      unsigned int cbn1 = countedBlockNumLv1;
      unsigned int* counted = countedBlockNumLv2Device;
      h.parallel_for(sycl::nd_range<1>(sycl::range<1>(countingBlockNumLv2 * countingThreadNumLv2),
                                       sycl::range<1>(countingThreadNumLv2)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
          compactLv2(it, isoValue, minMax, bil1, bil2, cbn1, counted,
            sums.get_multi_ptr<sycl::access::decorated::no>().get());
        });
    });

    q.memcpy(&countedBlockNumLv2, countedBlockNumLv2Device, sizeof(unsigned int)).wait();

    auto start = std::chrono::steady_clock::now();

    q.submit([&](sycl::handler& h) {
      sycl::local_accessor<unsigned short, 1> vertexIndices(sycl::range<1>(voxelZLv2 * voxelYLv2 * voxelXLv2), h);
      sycl::local_accessor<float, 1> value(sycl::range<1>((voxelZLv2 + 1) * (voxelYLv2 + 1) * (voxelXLv2 + 1)), h);
      sycl::local_accessor<unsigned int, 1> sumsVertices(sycl::range<1>(32), h);
      sycl::local_accessor<unsigned int, 1> sumsTriangles(sycl::range<1>(32), h);
      const unsigned int* bil2 = blockIndicesLv2Device;
      const unsigned short* det = distinctEdgesTableDevice;
      const int* tt = triTableDevice;
      const uchar4* eit = edgeIDTableDevice;
      unsigned int* cvn = countedVerticesNumDevice;
      unsigned int* ctn = countedTrianglesNumDevice;
      unsigned long long* tri = trianglesDevice;
      float* cX = coordXDevice;
      float* cY = coordYDevice;
      float* cZ = coordZDevice;
      float* cZP = coordZPDevice;
      // block count goes in dim 2 (CUDA x) since it exceeds the y/z grid limits
      sycl::range<3> grid{ 1, 1, countedBlockNumLv2 };
      h.parallel_for(sycl::nd_range<3>(grid * BlockSizeGenerating, BlockSizeGenerating),
        [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
          generatingTriangles(it, isoValue, bil2, det, tt, eit, cvn, ctn, tri,
            cX, cY, cZ, cZP,
            *reinterpret_cast<VertexIndicesT*>(vertexIndices.get_multi_ptr<sycl::access::decorated::no>().get()),
            *reinterpret_cast<ValueT*>(value.get_multi_ptr<sycl::access::decorated::no>().get()),
            sumsVertices.get_multi_ptr<sycl::access::decorated::no>().get(),
            sumsTriangles.get_multi_ptr<sycl::access::decorated::no>().get());
        });
    });

    q.wait();
    auto end = std::chrono::steady_clock::now();
    auto ktime = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    time += ktime;

    q.memcpy(&countedVerticesNum, countedVerticesNumDevice, sizeof(unsigned int));
    q.memcpy(&countedTrianglesNum, countedTrianglesNumDevice, sizeof(unsigned int));
    q.wait();

    sycl::free(minMaxLv2Device, q);
    sycl::free(blockIndicesLv2Device, q);
  }

  printf("Block Lv1: %u\nBlock Lv2: %u\n", countedBlockNumLv1, countedBlockNumLv2);
  printf("Vertices Size: %u\n", countedBlockNumLv2 * 304);
  printf("Triangles Size: %u\n", countedBlockNumLv2 * 315 * 3);
  printf("Vertices: %u\nTriangles: %u\n", countedVerticesNum, countedTrianglesNum);
  printf("Average kernel execution time (generatingTriangles): %f (s)\n", (time * 1e-9f) / repeat);

  // specific to the problem size
  bool ok = (countedBlockNumLv1 == 8296 && countedBlockNumLv2 == 240380 &&
             countedVerticesNum == 4856560 && countedTrianglesNum == 6101640);
  printf("%s\n", ok ? "PASS" : "FAIL");

  sycl::free(minMaxLv1Device, q);
  sycl::free(blockIndicesLv1Device, q);
  sycl::free(countedBlockNumLv1Device, q);
  sycl::free(countedBlockNumLv2Device, q);
  sycl::free(distinctEdgesTableDevice, q);
  sycl::free(triTableDevice, q);
  sycl::free(edgeIDTableDevice, q);
  sycl::free(countedVerticesNumDevice, q);
  sycl::free(countedTrianglesNumDevice, q);
  sycl::free(trianglesDevice, q);
  sycl::free(coordXDevice, q);
  sycl::free(coordYDevice, q);
  sycl::free(coordZDevice, q);
  sycl::free(coordZPDevice, q);
  return 0;
}
