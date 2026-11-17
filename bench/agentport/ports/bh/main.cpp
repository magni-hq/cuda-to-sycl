/*
   ECL-BH v4.5: Simulation of the gravitational forces in a star cluster using
   the Barnes-Hut n-body algorithm.

   Copyright (c) 2010-2020 Texas State University. All rights reserved.

   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions are met:

 * Redistributions of source code must retain the above copyright
 notice, this list of conditions and the following disclaimer.
 * Redistributions in binary form must reproduce the above copyright
 notice, this list of conditions and the following disclaimer in the
 documentation and/or other materials provided with the distribution.
 * Neither the name of Texas State University nor the names of its
 contributors may be used to endorse or promote products derived from
 this software without specific prior written permission.

 THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 DISCLAIMED. IN NO EVENT SHALL TEXAS STATE UNIVERSITY BE LIABLE FOR ANY
 DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

Authors: Martin Burtscher and Sahar Azimi

URL: The latest version of this code is available at
https://userweb.cs.txstate.edu/~burtscher/research/ECL-BH/.

Publication: This work is described in detail in the following paper.
Martin Burtscher and Keshav Pingali. An Efficient CUDA Implementation of the
Tree-based Barnes Hut n-Body Algorithm. Chapter 6 in GPU Computing Gems
Emerald Edition, pp. 75-92. January 2011.
 */

// SYCL 2020 port of the CUDA version.

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <chrono>
#include <sycl/sycl.hpp>

// threads per block
#define THREADS1 256  // must be a power of 2
#define THREADS2 256
#define THREADS3 256
#define THREADS4 256
#define THREADS5 256
#define THREADS6 256

// block count = factor * #SMs
#define FACTOR1 2
#define FACTOR2 2
#define FACTOR3 1  // must all be resident at the same time
#define FACTOR4 1  // must all be resident at the same time
#define FACTOR5 2
#define FACTOR6 2

#define WARPSIZE 32
#define MAXDEPTH 32

// Plain structs with the same layout/alignment as CUDA's vector types
// (plain structs so that member access through volatile pointers works).
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) float2 { float x, y; };
struct float3 { float x, y, z; };

template <typename T>
using lacc = sycl::local_accessor<T, 1>;

template <typename T, sycl::memory_order MO = sycl::memory_order::relaxed>
using dev_atomic = sycl::atomic_ref<T, MO, sycl::memory_scope::device,
                                    sycl::access::address_space::global_space>;

//
// compute center and radius
//
static inline void BoundingBoxKernel(
    sycl::nd_item<1> item,
    const int nnodesd,
    const int nbodiesd,
    int* const __restrict__ startd,
    int* const __restrict__ childd,
    float4* const __restrict__ posMassd,
    float3* const __restrict__ maxd,
    float3* const __restrict__ mind,
    float* const __restrict__ radiusd,
    int* const __restrict__ bottomd,
    int* const __restrict__ stepd,
    unsigned int* const __restrict__ blkcntd,
    const lacc<float>& sminx, const lacc<float>& smaxx,
    const lacc<float>& sminy, const lacc<float>& smaxy,
    const lacc<float>& sminz, const lacc<float>& smaxz)
{
  int i, j, k;
  float val;
  float3 min, max;
  const int gridDim = (int)item.get_group_range(0);
  const int blockIdx = (int)item.get_group(0);

  // initialize with valid data (in case #bodies < #threads)
  const float4 p0 = posMassd[0];
  min.x = max.x = p0.x;
  min.y = max.y = p0.y;
  min.z = max.z = p0.z;

  // scan all bodies
  i = (int)item.get_local_id(0);
  int inc = THREADS1 * gridDim;
  for (j = i + blockIdx * THREADS1; j < nbodiesd; j += inc) {
    const float4 p = posMassd[j];
    val = p.x;
    min.x = sycl::fmin(min.x, val);
    max.x = sycl::fmax(max.x, val);
    val = p.y;
    min.y = sycl::fmin(min.y, val);
    max.y = sycl::fmax(max.y, val);
    val = p.z;
    min.z = sycl::fmin(min.z, val);
    max.z = sycl::fmax(max.z, val);
  }

  // reduction in shared memory
  sminx[i] = min.x;
  smaxx[i] = max.x;
  sminy[i] = min.y;
  smaxy[i] = max.y;
  sminz[i] = min.z;
  smaxz[i] = max.z;

  for (j = THREADS1 / 2; j > 0; j /= 2) {
    sycl::group_barrier(item.get_group());
    if (i < j) {
      k = i + j;
      sminx[i] = min.x = sycl::fmin(min.x, sminx[k]);
      smaxx[i] = max.x = sycl::fmax(max.x, smaxx[k]);
      sminy[i] = min.y = sycl::fmin(min.y, sminy[k]);
      smaxy[i] = max.y = sycl::fmax(max.y, smaxy[k]);
      sminz[i] = min.z = sycl::fmin(min.z, sminz[k]);
      smaxz[i] = max.z = sycl::fmax(max.z, smaxz[k]);
    }
  }

  // write block result to global memory
  if (i == 0) {
    k = blockIdx;
    mind[k] = min;
    maxd[k] = max;
    sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::device);

    inc = gridDim - 1;
    // atomicInc(blkcntd, inc)
    dev_atomic<unsigned int, sycl::memory_order::acq_rel> cnt(*blkcntd);
    unsigned int old = cnt.load(sycl::memory_order::relaxed);
    while (!cnt.compare_exchange_weak(old, (old >= (unsigned int)inc) ? 0u : old + 1u,
                                      sycl::memory_order::acq_rel,
                                      sycl::memory_order::relaxed)) {
    }
    if ((unsigned int)inc == old) {
      // I'm the last block, so combine all block results
      for (j = 0; j <= inc; j++) {
        float3 minp = mind[j];
        float3 maxp = maxd[j];
        min.x = sycl::fmin(min.x, minp.x);
        max.x = sycl::fmax(max.x, maxp.x);
        min.y = sycl::fmin(min.y, minp.y);
        max.y = sycl::fmax(max.y, maxp.y);
        min.z = sycl::fmin(min.z, minp.z);
        max.z = sycl::fmax(max.z, maxp.z);
      }

      // compute radius
      val = sycl::fmax(max.x - min.x, max.y - min.y);
      *radiusd = sycl::fmax(val, max.z - min.z) * 0.5f;

      // create root node
      k = nnodesd;
      *bottomd = k;

      startd[k] = 0;
      float4 p;
      p.x = (min.x + max.x) * 0.5f;
      p.y = (min.y + max.y) * 0.5f;
      p.z = (min.z + max.z) * 0.5f;
      p.w = -1.0f;
      posMassd[k] = p;
      k *= 8;
      for (i = 0; i < 8; i++) childd[k + i] = -1;
      (*stepd)++;
    }
  }
}


//
// build tree
//
static inline void ClearKernel1(sycl::nd_item<1> item, const int nnodesd, const int nbodiesd,
                                int* const __restrict__ childd)
{
  int top = 8 * nnodesd;
  int bottom = 8 * nbodiesd;
  int inc = (int)item.get_global_range(0);
  int k = (bottom & (-WARPSIZE)) + (int)item.get_global_id(0);  // align to warp size
  if (k < bottom) k += inc;

  // iterate over all cells assigned to thread
  while (k < top) {
    childd[k] = -1;
    k += inc;
  }
}


static inline void TreeBuildingKernel(
    sycl::nd_item<1> item,
    const int nnodesd,
    const int nbodiesd,
    volatile int* const __restrict__ childd,
    const float4* const __restrict__ posMassd,
    const float* const __restrict__ radiusd,
    int* const __restrict__ bottomd)
{
  int i, j, depth, skip, inc;
  float x, y, z, r;
  float dx, dy, dz;
  int ch, n, cell, locked, patch;
  float radius;

  // cache root data
  radius = *radiusd * 0.5f;
  const float4 root = posMassd[nnodesd];

  skip = 1;
  inc = (int)item.get_global_range(0);
  i = (int)item.get_global_id(0);

  // iterate over all bodies assigned to thread
  while (i < nbodiesd) {
    const float4 p = posMassd[i];
    if (skip != 0) {
      // new body, so start traversing at root
      skip = 0;
      n = nnodesd;
      depth = 1;
      r = radius;
      dx = dy = dz = -r;
      j = 0;
      // determine which child to follow
      if (root.x < p.x) {j = 1; dx = r;}
      if (root.y < p.y) {j |= 2; dy = r;}
      if (root.z < p.z) {j |= 4; dz = r;}
      x = root.x + dx;
      y = root.y + dy;
      z = root.z + dz;
    }

    // follow path to leaf cell
    ch = childd[n*8+j];
    while (ch >= nbodiesd) {
      n = ch;
      depth++;
      r *= 0.5f;
      dx = dy = dz = -r;
      j = 0;
      // determine which child to follow
      if (x < p.x) {j = 1; dx = r;}
      if (y < p.y) {j |= 2; dy = r;}
      if (z < p.z) {j |= 4; dz = r;}
      x += dx;
      y += dy;
      z += dz;
      ch = childd[n*8+j];
    }

    if (ch != -2) {  // skip if child pointer is locked and try again later
      locked = n*8+j;
      dev_atomic<int> lk(*const_cast<int*>(&childd[locked]));
      if (ch == -1) {
        int expected = ch;
        lk.compare_exchange_strong(expected, i);
        if (ch == expected) {  // if null, just insert the new body
          i += inc;  // move on to next body
          skip = 1;
        }
      } else {  // there already is a body at this position
        int expected = ch;
        lk.compare_exchange_strong(expected, -2);
        if (ch == expected) {  // try to lock
          patch = -1;
          const float4 chp = posMassd[ch];
          // create new cell(s) and insert the old and new bodies
          do {
            depth++;
            cell = dev_atomic<int>(*bottomd).fetch_sub(1) - 1;

            if (patch != -1) {
              childd[n*8+j] = cell;
            }
            patch = sycl::max(patch, cell);

            j = 0;
            if (x < chp.x) j = 1;
            if (y < chp.y) j |= 2;
            if (z < chp.z) j |= 4;
            childd[cell*8+j] = ch;

            n = cell;
            r *= 0.5f;
            dx = dy = dz = -r;
            j = 0;
            if (x < p.x) {j = 1; dx = r;}
            if (y < p.y) {j |= 2; dy = r;}
            if (z < p.z) {j |= 4; dz = r;}
            x += dx;
            y += dy;
            z += dz;

            ch = childd[n*8+j];
            // repeat until the two bodies are different children
          } while (ch >= 0);
          childd[n*8+j] = i;

          i += inc;  // move on to next body
          skip = 2;
        }
      }
    }
    sycl::group_barrier(item.get_group());  // optional barrier for performance

    if (skip == 2) {
      childd[locked] = patch;
    }
  }
}


static inline void ClearKernel2(
    sycl::nd_item<1> item,
    const int nnodesd,
    int* const __restrict__ startd,
    float4* const __restrict__ posMassd,
    int* const __restrict__ bottomd)
{
  int k, inc, bottom;

  bottom = *bottomd;
  inc = (int)item.get_global_range(0);
  k = (bottom & (-WARPSIZE)) + (int)item.get_global_id(0);  // align to warp size
  if (k < bottom) k += inc;

  // iterate over all cells assigned to thread
  while (k < nnodesd) {
    posMassd[k].w = -1.0f;
    startd[k] = -1;
    k += inc;
  }
}


//
// compute center of mass
//
static inline void SummarizationKernel(
    sycl::nd_item<1> item,
    const int nnodesd,
    const int nbodiesd,
    volatile int* const __restrict__ countd,
    const int* const __restrict__ childd,
    volatile float4* const __restrict__ posMassd, // will cause hanging for 2048 bodies without volatile
    int* const __restrict__ bottomd,
    const lacc<int>& child,
    const lacc<float>& mass)
{
  int i, j, ch, cnt;
  float cm, px, py, pz, m;
  const int tid = (int)item.get_local_id(0);
  int bottom = *bottomd;
  int inc = (int)item.get_global_range(0);
  int k = (bottom & (-WARPSIZE)) + (int)item.get_global_id(0);  // align to warp size
  if (k < bottom) k += inc;

  int restart = k;
  for (j = 0; j < 3; j++) {  // wait-free pre-passes
    // iterate over all cells assigned to thread
    while (k <= nnodesd) {
      if (posMassd[k].w < 0.0f) {
        for (i = 0; i < 8; i++) {
          ch = childd[k*8+i];
          child[i*THREADS3+tid] = ch;  // cache children
          if ((ch >= nbodiesd) && ((mass[i*THREADS3+tid] = posMassd[ch].w) < 0.0f)) {
            break;
          }
        }
        if (i == 8) {
          // all children are ready
          cm = 0.0f;
          px = 0.0f;
          py = 0.0f;
          pz = 0.0f;
          cnt = 0;
          for (i = 0; i < 8; i++) {
            ch = child[i*THREADS3+tid];
            if (ch >= 0) {
              const float chx = posMassd[ch].x;
              const float chy = posMassd[ch].y;
              const float chz = posMassd[ch].z;
              const float chw = posMassd[ch].w;
              if (ch >= nbodiesd) {  // count bodies (needed later)
                m = mass[i*THREADS3+tid];
                cnt += countd[ch];
              } else {
                m = chw;
                cnt++;
              }
              // add child's contribution
              cm += m;
              px += chx * m;
              py += chy * m;
              pz += chz * m;
            }
          }
          countd[k] = cnt;
          m = 1.0f / cm;
          posMassd[k].x = px * m;
          posMassd[k].y = py * m;
          posMassd[k].z = pz * m;
          posMassd[k].w = cm;
        }
      }
      k += inc;  // move on to next cell
    }
    k = restart;
  }

  j = 0;
  // iterate over all cells assigned to thread
  while (k <= nnodesd) {
    if (posMassd[k].w >= 0.0f) {
      k += inc;
    } else {
      if (j == 0) {
        j = 8;
        for (i = 0; i < 8; i++) {
          ch = childd[k*8+i];
          child[i*THREADS3+tid] = ch;  // cache children
          if ((ch < nbodiesd) || ((mass[i*THREADS3+tid] = posMassd[ch].w) >= 0.0f)) {
            j--;
          }
        }
      } else {
        j = 8;
        for (i = 0; i < 8; i++) {
          ch = child[i*THREADS3+tid];
          if ((ch < nbodiesd) || (mass[i*THREADS3+tid] >= 0.0f) || ((mass[i*THREADS3+tid] = posMassd[ch].w) >= 0.0f)) {
            j--;
          }
        }
      }

      if (j == 0) {
        // all children are ready
        cm = 0.0f;
        px = 0.0f;
        py = 0.0f;
        pz = 0.0f;
        cnt = 0;
        for (i = 0; i < 8; i++) {
          ch = child[i*THREADS3+tid];
          if (ch >= 0) {
            // four reads due to missing copy constructor for "volatile float4"
            const float chx = posMassd[ch].x;
            const float chy = posMassd[ch].y;
            const float chz = posMassd[ch].z;
            const float chw = posMassd[ch].w;
            if (ch >= nbodiesd) {  // count bodies (needed later)
              m = mass[i*THREADS3+tid];
              cnt += countd[ch];
            } else {
              m = chw;
              cnt++;
            }
            // add child's contribution
            cm += m;
            px += chx * m;
            py += chy * m;
            pz += chz * m;
          }
        }
        countd[k] = cnt;
        m = 1.0f / cm;
        // four writes due to missing copy constructor for "volatile float4"
        posMassd[k].x = px * m;
        posMassd[k].y = py * m;
        posMassd[k].z = pz * m;
        posMassd[k].w = cm;
        k += inc;
      }
    }
  }
}


//
// sort bodies
//
static inline void SortKernel(
    sycl::nd_item<1> item,
    const int nnodesd,
    const int nbodiesd,
    int* const __restrict__ sortd,
    const int* const __restrict__ countd,
    volatile int* const __restrict__ startd,
    int* const __restrict__ childd,
    int* const __restrict__ bottomd)
{
  int i, j;
  int bottom = *bottomd;
  int dec = (int)item.get_global_range(0);
  int k = nnodesd + 1 - dec + (int)item.get_global_id(0);

  // iterate over all cells assigned to thread
  while (k >= bottom) {
    int start = startd[k];
    if (start >= 0) {
      j = 0;
      for (i = 0; i < 8; i++) {
        int ch = childd[k*8+i];
        if (ch >= 0) {
          if (i != j) {
            // move children to front (needed later for speed)
            childd[k*8+i] = -1;
            childd[k*8+j] = ch;
          }
          j++;
          if (ch >= nbodiesd) {
            // child is a cell
            startd[ch] = start;  // set start ID of child
            start += countd[ch];  // add #bodies in subtree
          } else {
            // child is a body
            sortd[start] = ch;  // record body in 'sorted' array
            start++;
          }
        }
      }
      k -= dec;  // move on to next cell
    }
    sycl::group_barrier(item.get_group());  // optional barrier for performance
  }
}


//
// compute force
//
static inline void ForceCalculationKernel(
    sycl::nd_item<1> item,
    const int nnodesd,
    const int nbodiesd,
    const float dthfd,
    const float itolsqd,
    const float epssqd,
    const int* const __restrict__ sortd,
    const int* const __restrict__ childd,
    const float4* const __restrict__ posMassd,
    float2* const __restrict__ veld,
    float4* const __restrict__ accVeld,
    const float* const __restrict__ radiusd,
    const int* const __restrict__ stepd,
    const lacc<int>& pos,
    const lacc<int>& node,
    const lacc<float>& dq)
{
  int i, j, k, n, depth, base, sbase, diff, pd, nd;
  float ax, ay, az, dx, dy, dz, tmp;
  const int tid = (int)item.get_local_id(0);
  const sycl::sub_group sg = item.get_sub_group();

  if (0 == tid) {
    tmp = *radiusd * 2;
    // precompute values that depend only on tree level
    dq[0] = tmp * tmp * itolsqd;
    for (i = 1; i < MAXDEPTH; i++) {
      dq[i] = dq[i - 1] * 0.25f;
      dq[i - 1] += epssqd;
    }
    dq[i - 1] += epssqd;
  }
  sycl::group_barrier(item.get_group());

  // figure out first thread in each warp (lane 0)
  base = tid / WARPSIZE;
  sbase = base * WARPSIZE;
  j = base * MAXDEPTH;

  diff = tid - sbase;
  // make multiple copies to avoid index calculations later
  if ((base > 0) && (diff < MAXDEPTH)) {
    dq[diff+j] = dq[diff];
  }
  sycl::group_barrier(item.get_group());

  const int gstride = (int)item.get_global_range(0);
  // iterate over all bodies assigned to thread
  for (k = (int)item.get_global_id(0); k < nbodiesd; k += gstride) {
    i = sortd[k];  // get permuted/sorted index
    // cache position info
    const float4 pi = posMassd[i];

    ax = 0.0f;
    ay = 0.0f;
    az = 0.0f;

    // initialize iteration stack, i.e., push root node onto stack
    depth = j;
    if (sbase == tid) {
      pos[j] = 0;
      node[j] = nnodesd * 8;
    }
    sycl::group_barrier(sg);

    do {
      // stack is not empty
      pd = pos[depth];
      nd = node[depth];
      sycl::group_barrier(sg);
      while (pd < 8) {
        // node on top of stack has more children to process
        n = childd[nd + pd];  // load child pointer
        pd++;

        if (n >= 0) {
          const float4 pn = posMassd[n];
          dx = pn.x - pi.x;
          dy = pn.y - pi.y;
          dz = pn.z - pi.z;
          tmp = dx*dx + (dy*dy + (dz*dz + epssqd));  // compute distance squared (plus softening)
          if ((n < nbodiesd) || sycl::all_of_group(sg, tmp >= dq[depth])) {
          // check if all threads agree that cell is far enough away (or is a body)
            tmp = sycl::rsqrt(tmp);  // compute distance
            tmp = pn.w * tmp * tmp * tmp;
            ax += dx * tmp;
            ay += dy * tmp;
            az += dz * tmp;
          } else {
            // push cell onto stack
            if (sbase == tid) {
              pos[depth] = pd;
              node[depth] = nd;
            }
            depth++;
            pd = 0;
            nd = n * 8;
          }
        } else {
          pd = 8;  // early out because all remaining children are also zero
        }
      }
      depth--;  // done with this level
      sycl::group_barrier(sg);
    } while (depth >= j);

    float4 acc = accVeld[i];
    if (*stepd > 0) {
      // update velocity
      float2 v = veld[i];
      v.x += (ax - acc.x) * dthfd;
      v.y += (ay - acc.y) * dthfd;
      acc.w += (az - acc.z) * dthfd;
      veld[i] = v;
    }

    // save computed acceleration
    acc.x = ax;
    acc.y = ay;
    acc.z = az;
    accVeld[i] = acc;
  }
}


//
// advance bodies
//
static inline void IntegrationKernel(
     sycl::nd_item<1> item,
     const int nbodiesd,
     const float dtimed,
     const float dthfd,
     float4* const __restrict__ posMass,
     float2* const __restrict__ veld,
     float4* const __restrict__ accVeld)
{
  int i, inc;
  float dvelx, dvely, dvelz;
  float velhx, velhy, velhz;

  // iterate over all bodies assigned to thread
  inc = (int)item.get_global_range(0);
  for (i = (int)item.get_global_id(0); i < nbodiesd; i += inc) {
    // integrate
    float4 acc = accVeld[i];
    dvelx = acc.x * dthfd;
    dvely = acc.y * dthfd;
    dvelz = acc.z * dthfd;

    float2 v = veld[i];
    velhx = v.x + dvelx;
    velhy = v.y + dvely;
    velhz = acc.w + dvelz;

    float4 p = posMass[i];
    p.x += velhx * dtimed;
    p.y += velhy * dtimed;
    p.z += velhz * dtimed;
    posMass[i] = p;

    v.x = velhx + dvelx;
    v.y = velhy + dvely;
    acc.w = velhz + dvelz;
    veld[i] = v;
    accVeld[i] = acc;
  }
}


// random number generator (https://github.com/staceyson/splash2/blob/master/codes/apps/barnes/util.C)

static int randx = 7;
static double drnd()
{
  const int lastrand = randx;
  randx = (1103515245L * randx + 12345) & 0x7FFFFFFF;
  return (double)lastrand / 2147483648.0;
}


int main(int argc, char* argv[])
{
  // perform some checks

  printf("ECL-BH v4.5\n");
  printf("Copyright (c) 2010-2020 Texas State University\n");

  if (argc != 3) {
    fprintf(stderr, "\n");
    fprintf(stderr, "arguments: number_of_bodies number_of_timesteps\n");
    exit(-1);
  }

  const int nbodies = atoi(argv[1]);
  if (nbodies < 1) {
    fprintf(stderr, "nbodies is too small: %d\n", nbodies);
    exit(-1);
  }

  if (nbodies > (1 << 30)) {
    fprintf(stderr, "nbodies is too large: %d\n", nbodies);
    exit(-1);
  }

  int timesteps = atoi(argv[2]);
  if (timesteps < 0) {
    fprintf(stderr, "the number of steps should be positive: %d\n", timesteps);
    exit(-1);
  }

  int i;
  int nnodes, step;
  float dtime, dthf, epssq, itolsq;

  float4 *accVel;
  float2 *vel;
  int *d_sort, *d_child, *d_count, *d_start;
  int *d_step, *d_bottom;
  unsigned int *d_blkcnt;
  float *d_radius;
  float4 *d_accVel;
  float2 *d_vel;
  float3 *d_max, *d_min;
  float4 *d_posMass;
  float4 *posMass;
  double rsc, vsc, r, v, x, y, z, sq, scale;

  // the number of thread blocks may be adjusted for higher performance
  const int blocks = 24;

  nnodes = nbodies * 2;
  if (nnodes < 1024*blocks) nnodes = 1024*blocks;
  while ((nnodes & (WARPSIZE-1)) != 0) nnodes++;
  nnodes--;

  dtime = 0.025f;
  dthf = dtime * 0.5f;
  epssq = 0.05 * 0.05;
  itolsq = 1.0f / (0.5 * 0.5);

  printf("configuration: %d bodies, %d time steps\n", nbodies, timesteps);

  // allocate host memory

  accVel = (float4*)malloc(sizeof(float4) * nbodies);
  if (accVel == NULL) fprintf(stderr, "cannot allocate accVel\n");

  vel = (float2*)malloc(sizeof(float2) * nbodies);
  if (vel == NULL) fprintf(stderr, "cannot allocate vel\n");

  posMass = (float4*)malloc(sizeof(float4) * nbodies);
  if (posMass == NULL) fprintf(stderr, "cannot allocate posMass\n");

  // initialize host memory (https://github.com/staceyson/splash2/blob/master/codes/apps/barnes/code.C)

  rsc = (3 * 3.1415926535897932384626433832795) / 16;
  vsc = sqrt(1.0 / rsc);
  for (i = 0; i < nbodies; i++) {
    float4 p;
    p.w = 1.f / nbodies;
    r = 1.0 / sqrt(pow(drnd()*0.999, -2.0/3.0) - 1.0);
    do {
      x = drnd()*2.0 - 1.0;
      y = drnd()*2.0 - 1.0;
      z = drnd()*2.0 - 1.0;
      sq = x*x + y*y + z*z;
    } while (sq > 1.0);
    scale = rsc * r / sqrt(sq);
    p.x = x * scale;
    p.y = y * scale;
    p.z = z * scale;
    posMass[i] = p;

    do {
      x = drnd();
      y = drnd() * 0.1;
    } while (y > x*x * pow(1 - x*x, 3.5));
    v = x * sqrt(2.0 / sqrt(1 + r*r));
    do {
      x = drnd()*2.0 - 1.0;
      y = drnd()*2.0 - 1.0;
      z = drnd()*2.0 - 1.0;
      sq = x*x + y*y + z*z;
    } while (sq > 1.0);
    scale = vsc * v / sqrt(sq);
    float2 v;
    v.x = x * scale;
    v.y = y * scale;
    accVel[i].w = z * scale;
    vel[i] = v;
  }

  sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order()};

  // allocate device memory

  if (nullptr == (d_child = sycl::malloc_device<int>((size_t)(nnodes+1) * 8, q)))
    fprintf(stderr, "could not allocate d_child\n");

  if (nullptr == (d_vel = sycl::malloc_device<float2>(nnodes+1, q)))
    fprintf(stderr, "could not allocate d_vel\n");

  if (nullptr == (d_accVel = sycl::malloc_device<float4>(nnodes+1, q)))
    fprintf(stderr, "could not allocate d_accVel\n");

  if (nullptr == (d_count = sycl::malloc_device<int>(nnodes+1, q)))
    fprintf(stderr, "could not allocate d_count\n");

  if (nullptr == (d_start = sycl::malloc_device<int>(nnodes+1, q)))
    fprintf(stderr, "could not allocate d_start\n");

  if (nullptr == (d_sort = sycl::malloc_device<int>(nnodes+1, q)))
    fprintf(stderr, "could not allocate d_sort\n");

  if (nullptr == (d_posMass = sycl::malloc_device<float4>(nnodes+1, q)))
    fprintf(stderr, "could not allocate d_posMass\n");

  if (nullptr == (d_max = sycl::malloc_device<float3>(blocks * FACTOR1, q)))
    fprintf(stderr, "could not allocate d_max\n");

  if (nullptr == (d_min = sycl::malloc_device<float3>(blocks * FACTOR1, q)))
    fprintf(stderr, "could not allocate d_min\n");

  if (nullptr == (d_step = sycl::malloc_device<int>(1, q)))
    fprintf(stderr, "could not allocate d_step\n");

  if (nullptr == (d_bottom = sycl::malloc_device<int>(1, q)))
    fprintf(stderr, "could not allocate d_bottom\n");

  if (nullptr == (d_blkcnt = sycl::malloc_device<unsigned int>(1, q)))
    fprintf(stderr, "could not allocate d_blkcnt\n");

  if (nullptr == (d_radius = sycl::malloc_device<float>(1, q)))
    fprintf(stderr, "could not allocate d_radius\n");


  q.memcpy(d_accVel, accVel, sizeof(float4) * nbodies);
  q.memcpy(d_vel, vel, sizeof(float2) * nbodies);
  q.memcpy(d_posMass, posMass, sizeof(float4) * nbodies);

  q.wait();

  auto starttime = std::chrono::steady_clock::now();

  const sycl::range<1> lws1(THREADS1), gws1(blocks * FACTOR1 * THREADS1);
  const sycl::range<1> lwsC(256), gwsC(blocks * 256);
  const sycl::range<1> lws2(THREADS2), gws2(blocks * FACTOR2 * THREADS2);
  const sycl::range<1> lws3(THREADS3), gws3(blocks * FACTOR3 * THREADS3);
  const sycl::range<1> lws4(THREADS4), gws4(blocks * FACTOR4 * THREADS4);
  const sycl::range<1> lws5(THREADS5), gws5(blocks * FACTOR5 * THREADS5);
  const sycl::range<1> lws6(THREADS6), gws6(blocks * FACTOR6 * THREADS6);

  // run timesteps (launch kernels on a device)
  q.single_task([=]() {
    *d_step = -1;
    *d_blkcnt = 0;
  });

  for (step = 0; step < timesteps; step++) {
    q.submit([&](sycl::handler &cgh) {
      lacc<float> sminx(sycl::range<1>(THREADS1), cgh);
      lacc<float> smaxx(sycl::range<1>(THREADS1), cgh);
      lacc<float> sminy(sycl::range<1>(THREADS1), cgh);
      lacc<float> smaxy(sycl::range<1>(THREADS1), cgh);
      lacc<float> sminz(sycl::range<1>(THREADS1), cgh);
      lacc<float> smaxz(sycl::range<1>(THREADS1), cgh);
      cgh.parallel_for(sycl::nd_range<1>(gws1, lws1), [=](sycl::nd_item<1> item) {
        BoundingBoxKernel(item, nnodes, nbodies, d_start, d_child, d_posMass, d_max, d_min,
                          d_radius, d_bottom, d_step, d_blkcnt,
                          sminx, smaxx, sminy, smaxy, sminz, smaxz);
      });
    });

    q.parallel_for(sycl::nd_range<1>(gwsC, lwsC), [=](sycl::nd_item<1> item) {
      ClearKernel1(item, nnodes, nbodies, d_child);
    });

    q.parallel_for(sycl::nd_range<1>(gws2, lws2), [=](sycl::nd_item<1> item) {
      TreeBuildingKernel(item, nnodes, nbodies, d_child, d_posMass, d_radius, d_bottom);
    });

    q.parallel_for(sycl::nd_range<1>(gwsC, lwsC), [=](sycl::nd_item<1> item) {
      ClearKernel2(item, nnodes, d_start, d_posMass, d_bottom);
    });

    q.submit([&](sycl::handler &cgh) {
      lacc<int> child(sycl::range<1>(THREADS3 * 8), cgh);
      lacc<float> mass(sycl::range<1>(THREADS3 * 8), cgh);
      cgh.parallel_for(sycl::nd_range<1>(gws3, lws3), [=](sycl::nd_item<1> item) {
        SummarizationKernel(item, nnodes, nbodies, d_count, d_child, d_posMass, d_bottom,
                            child, mass);
      });
    });

    q.parallel_for(sycl::nd_range<1>(gws4, lws4), [=](sycl::nd_item<1> item) {
      SortKernel(item, nnodes, nbodies, d_sort, d_count, d_start, d_child, d_bottom);
    });

    q.submit([&](sycl::handler &cgh) {
      lacc<int> pos(sycl::range<1>(THREADS5), cgh);
      lacc<int> node(sycl::range<1>(THREADS5), cgh);
      lacc<float> dq(sycl::range<1>(THREADS5), cgh);
      cgh.parallel_for(sycl::nd_range<1>(gws5, lws5),
                       [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(WARPSIZE)]] {
        ForceCalculationKernel(item, nnodes, nbodies, dthf, itolsq, epssq, d_sort, d_child,
                               d_posMass, d_vel, d_accVel, d_radius, d_step,
                               pos, node, dq);
      });
    });

    q.parallel_for(sycl::nd_range<1>(gws6, lws6), [=](sycl::nd_item<1> item) {
      IntegrationKernel(item, nbodies, dtime, dthf, d_posMass, d_vel, d_accVel);
    });
  }
  q.wait();

  auto endtime = std::chrono::steady_clock::now();
  auto runtime = std::chrono::duration_cast<std::chrono::nanoseconds>(endtime - starttime).count();
  printf("Total kernel execution time: %.4lf s\n", runtime * 1e-9);

  // transfer final results back to a host
  q.memcpy(accVel, d_accVel, sizeof(float4) * nbodies);
  q.memcpy(vel, d_vel, sizeof(float2) * nbodies);
  q.memcpy(posMass, d_posMass, sizeof(float4) * nbodies);
  q.wait();

#ifdef DEBUG
  // print output for verification
  for (i = 0; i < nbodies; i++) {
    printf("%d: %.2e %.2e %.2e\n", i, posMass[i].x, posMass[i].y, posMass[i].z);
    printf("%d: %.2e %.2e %.2e %.2e\n", i, accVel[i].x, accVel[i].y, accVel[i].z, accVel[i].w);
    printf("%d: %.2e %.2e\n", i, vel[i].x, vel[i].y);
  }
#endif

  free(vel);
  free(accVel);
  free(posMass);

  sycl::free(d_child, q);
  sycl::free(d_vel, q);
  sycl::free(d_accVel, q);
  sycl::free(d_count, q);
  sycl::free(d_start, q);
  sycl::free(d_sort, q);
  sycl::free(d_posMass, q);
  sycl::free(d_max, q);
  sycl::free(d_min, q);
  sycl::free(d_step, q);
  sycl::free(d_blkcnt, q);
  sycl::free(d_bottom, q);
  sycl::free(d_radius, q);

  return 0;
}
