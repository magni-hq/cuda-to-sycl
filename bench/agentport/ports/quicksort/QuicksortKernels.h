/*
   Copyright (c) 2014-2019, Intel Corporation
   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:
 * Redistributions of source code must retain the above copyright
 notice, this list of conditions and the following disclaimer.
 * Redistributions in binary form must reproduce the above
 copyright notice, this list of conditions and the following
 disclaimer in the documentation and/or other materials provided
 with the distribution.
 * Neither the name of Intel Corporation nor the names of its
 contributors may be used to endorse or promote products
 derived from this software without specific prior written
 permission.
 THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
 COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
 INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
 BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
 ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 POSSIBILITY OF SUCH DAMAGE.
 */

#include "Quicksort.h"

#define SYNC() sycl::group_barrier(item.get_group())

template <class T>
inline void plus_prescan( T *a,  T *b) {
  T av = *a;
  T bv = *b;
  *a = bv;
  *b = bv + av;
}

/// bitonic_sort: sort 2*LOCAL_THREADCOUNT elements
template <class T>
inline void bitonic_sort(const sycl::nd_item<1> &item, T* sh_data, const uint localid)
{
  for (uint ulevel = 1; ulevel < LQSORT_LOCAL_WORKGROUP_SIZE; ulevel <<= 1) {
    for (uint j = ulevel; j > 0; j >>= 1) {
      uint pos = 2*localid - (localid & (j - 1));

      uint direction = localid & ulevel;
      uint av = sh_data[pos], bv = sh_data[pos + j];
      const bool sortThem = av > bv;
      const uint greater = select(bv, av, sortThem);
      const uint lesser  = select(av, bv, sortThem);

      sh_data[pos]     = select(lesser, greater, direction);
      sh_data[pos + j] = select(greater, lesser, direction);
      SYNC();
    }
  }

  for (uint j = LQSORT_LOCAL_WORKGROUP_SIZE; j > 0; j >>= 1) {
    uint pos = 2*localid - (localid & (j - 1));

    uint av = sh_data[pos], bv = sh_data[pos + j];
    const bool sortThem = av > bv;
    sh_data[pos]      = select(av, bv, sortThem);
    sh_data[pos + j]  = select(bv, av, sortThem);

    SYNC();
  }
}

template <typename T>
inline void sort_threshold(const sycl::nd_item<1> &item,
    T* data_in,
    T* data_out,
    uint start,
    uint end,
    T* temp,
    uint localid)
{
  uint tsum = end - start;
  if (tsum == SORT_THRESHOLD) {
    bitonic_sort(item, data_in+start, localid);
    for (uint i = localid; i < SORT_THRESHOLD; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      data_out[start + i] = data_in[start + i];
    }
  } else if (tsum > 1) {
    for (uint i = localid; i < SORT_THRESHOLD; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      if (i < tsum) {
        temp[i] = data_in[start + i];
      } else {
        temp[i] = UINT_MAX;
      }
    }
    SYNC();
    bitonic_sort(item, temp, localid);

    for (uint i = localid; i < tsum; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      data_out[start + i] = temp[i];
    }
  } else if (tsum == 1 && localid == 0) {
    data_out[start] = data_in[start];
  }
}

//----------------------------------------------------------------------------
// Kernel implements gqsort_kernel
//
// lt, gt: work-group local arrays of GQSORT_LOCAL_WORKGROUP_SIZE+1 entries
// shv:    work-group local scalars {ltsum, gtsum, lbeg, gbeg}
//----------------------------------------------------------------------------

template <class T>
inline void gqsort_kernel(const sycl::nd_item<1> &item,
    T* d, T* dn, block_record<T>* blocks, parent_record* parents, work_record<T>* result,
    uint* lt, uint* gt, uint* shv)
{
  const uint blockid    = item.get_group(0);
  const uint localid    = item.get_local_id(0);
  uint &ltsum = shv[0], &gtsum = shv[1], &lbeg = shv[2], &gbeg = shv[3];
  uint i, lfrom, gfrom, lpivot, gpivot, tmp, ltp = 0, gtp = 0;

  // Get the sequence block assigned to this work group
  block_record<T> block = blocks[blockid];
  uint start = block.start, end = block.end, direction = block.direction;
  T pivot = block.pivot;

  parent_record* pparent = parents + block.parent;
  uint* psstart, *psend, *poldstart, *poldend, *pblockcount;
  T *s, *sn;

  if (direction == 1) {
    s = d;
    sn = dn;
  } else {
    s = dn;
    sn = d;
  }

  // Set thread local counters to zero
  lt[localid] = gt[localid] = 0;
  SYNC();

  for(i = start + localid; i < end; i += GQSORT_LOCAL_WORKGROUP_SIZE) {
    tmp = s[i];
    if (tmp < pivot)
      ltp++;
    if (tmp > pivot)
      gtp++;
  }
  lt[localid] = ltp;
  gt[localid] = gtp;
  SYNC();

  // calculate cumulative sums
  uint n;
  for(i = 1; i < GQSORT_LOCAL_WORKGROUP_SIZE; i <<= 1) {
    n = 2*i - 1;
    if ((localid & n) == n) {
      lt[localid] += lt[localid-i];
      gt[localid] += gt[localid-i];
    }
    SYNC();
  }

  if ((localid & n) == n) {
    lt[GQSORT_LOCAL_WORKGROUP_SIZE] = ltsum = lt[localid];
    gt[GQSORT_LOCAL_WORKGROUP_SIZE] = gtsum = gt[localid];
    lt[localid] = 0;
    gt[localid] = 0;
  }

  for(i = GQSORT_LOCAL_WORKGROUP_SIZE/2; i >= 1; i >>= 1) {
    n = 2*i - 1;
    if ((localid & n) == n) {
      plus_prescan(&lt[localid - i], &lt[localid]);
      plus_prescan(&gt[localid - i], &gt[localid]);
    }
    SYNC();
  }

  // Allocate memory in the sequence this block is a part of
  if (localid == 0) {
    psstart = &pparent->sstart;
    psend = &pparent->send;
    poldstart = &pparent->oldstart;
    poldend = &pparent->oldend;
    pblockcount = &pparent->blockcount;
    sycl::atomic_ref<uint, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space> a_sstart(*psstart);
    sycl::atomic_ref<uint, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space> a_send(*psend);
    lbeg = a_sstart.fetch_add(ltsum);
    gbeg = a_send.fetch_sub(gtsum) - gtsum;
  }
  SYNC();

  // Allocate locations for work items
  lfrom = lbeg + lt[localid];
  gfrom = gbeg + gt[localid];

  // go thru data again writing elements to their correct position
  for(i = start + localid; i < end; i += GQSORT_LOCAL_WORKGROUP_SIZE) {
    tmp = s[i];
    if (tmp < pivot)
      sn[lfrom++] = tmp;

    if (tmp > pivot)
      sn[gfrom++] = tmp;
  }
  SYNC();

  if (localid == 0) {
    sycl::atomic_ref<uint, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                     sycl::access::address_space::global_space> a_bc(*pblockcount);
    if (a_bc.fetch_sub(1u) == 0) {
      uint sstart = *psstart;
      uint send = *psend;
      uint oldstart = *poldstart;
      uint oldend = *poldend;

      // Store the pivot value between the new sequences
      for(i = sstart; i < send; i ++) {
        d[i] = pivot;
      }

      lpivot = sn[oldstart];
      gpivot = sn[oldend-1];
      if (oldstart < sstart) {
        lpivot = median(lpivot,sn[(oldstart+sstart) >> 1], sn[sstart-1]);
      }
      if (send < oldend) {
        gpivot = median(sn[send],sn[(oldend+send) >> 1], gpivot);
      }

      work_record<T>* result1 = result + 2*blockid;
      work_record<T>* result2 = result1 + 1;

      // change the direction of the sort.
      direction ^= 1;

      work_record<T> r1 = {oldstart, sstart, lpivot, direction};
      *result1 = r1;

      work_record<T> r2 = {send, oldend, gpivot, direction};
      *result2 = r2;
    }
  }
}

// record to push start of the sequence, end of the sequence and direction of sorting on internal stack
typedef struct workstack_record {
  uint start;
  uint end;
  uint direction;
} workstack_record;

#define PUSH(START, END)       if (localid == 0) { \
  ++workstack_pointer; \
  workstack_record wr = { (START), (END), direction ^ 1 }; \
  workstack[workstack_pointer] = wr; \
} \
SYNC();

//---------------------------------------------------------------------------------------
// Kernel implements the last stage of GPU-Quicksort, when all the subsequences are small
// enough to be processed in local memory.
//
// Local memory (passed in):
//   workstack[QUICKSORT_BLOCK_SIZE/SORT_THRESHOLD], wsp (1 int),
//   mys[QUICKSORT_BLOCK_SIZE], mysn[QUICKSORT_BLOCK_SIZE], temp[SORT_THRESHOLD],
//   sums {ltsum, gtsum}, lt/gt[LQSORT_LOCAL_WORKGROUP_SIZE+1]
//---------------------------------------------------------------------------------------

template <class T>
inline void lqsort_kernel(const sycl::nd_item<1> &item, T* d, T* dn, work_record<T>* seqs,
    workstack_record* workstack, int* wsp, T* mys, T* mysn, T* temp,
    uint* sums, uint* lt, uint* gt)
{
  const uint blockid    = item.get_group(0);
  const uint localid    = item.get_local_id(0);

  int &workstack_pointer = *wsp;
  uint &ltsum = sums[0], &gtsum = sums[1];
  T *s, *sn;
  uint i, tmp, ltp, gtp;

  work_record<T> block = seqs[blockid];
  const uint d_offset = block.start;
  uint start = 0;
  uint end   = block.end - d_offset;

  uint direction = 1; // which direction to sort
  if (localid == 0) {
    workstack_pointer = 0; // beginning of the stack
    workstack_record wr = { start, end, direction };
    workstack[0] = wr;
  }
  if (block.direction == 1) {
    for (i = localid; i < end; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      mys[i] = d[i+d_offset];
    }
  } else {
    for (i = localid; i < end; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      mys[i] = dn[i+d_offset];
    }
  }
  SYNC();

  while (workstack_pointer >= 0) {
    // pop up the stack
    workstack_record wr = workstack[workstack_pointer];
    start = wr.start;
    end = wr.end;
    direction = wr.direction;
    SYNC();
    if (localid == 0) {
      --workstack_pointer;

      ltsum = gtsum = 0;
    }
    if (direction == 1) {
      s = mys;
      sn = mysn;
    } else {
      s = mysn;
      sn = mys;
    }
    lt[localid] = gt[localid] = 0;
    ltp = gtp = 0;
    SYNC();

    // Pick a pivot
    uint pivot = s[start];
    if (start < end) {
      pivot = median(pivot, s[(start+end) >> 1], s[end-1]);
    }
    for(i = start + localid; i < end; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      tmp = s[i];
      if (tmp < pivot)
        ltp++;
      if (tmp > pivot)
        gtp++;
    }
    lt[localid] = ltp;
    gt[localid] = gtp;
    SYNC();

    // calculate cumulative sums
    uint n;
    for(i = 1; i < LQSORT_LOCAL_WORKGROUP_SIZE; i <<= 1) {
      n = 2*i - 1;
      if ((localid & n) == n) {
        lt[localid] += lt[localid-i];
        gt[localid] += gt[localid-i];
      }
      SYNC();
    }

    if ((localid & n) == n) {
      lt[LQSORT_LOCAL_WORKGROUP_SIZE] = ltsum = lt[localid];
      gt[LQSORT_LOCAL_WORKGROUP_SIZE] = gtsum = gt[localid];
      lt[localid] = 0;
      gt[localid] = 0;
    }

    for(i = LQSORT_LOCAL_WORKGROUP_SIZE/2; i >= 1; i >>= 1) {
      n = 2*i - 1;
      if ((localid & n) == n) {
        plus_prescan(&lt[localid - i], &lt[localid]);
        plus_prescan(&gt[localid - i], &gt[localid]);
      }
      SYNC();
    }

    // Allocate locations for work items
    uint lfrom = start + lt[localid];
    uint gfrom = end - gt[localid+1];

    for (i = start + localid; i < end; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      tmp = s[i];
      if (tmp < pivot)
        sn[lfrom++] = tmp;

      if (tmp > pivot)
        sn[gfrom++] = tmp;
    }
    SYNC();

    // Store the pivot value between the new sequences
    for (i = start + ltsum + localid;i < end - gtsum; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
      d[i+d_offset] = pivot;
    }
    SYNC();

    if (ltsum <= SORT_THRESHOLD) {
      sort_threshold(item, sn, d+d_offset, start, start + ltsum, temp, localid);
    } else {
      PUSH(start, start + ltsum);
    }

    if (gtsum <= SORT_THRESHOLD) {
      sort_threshold(item, sn, d+d_offset, end - gtsum, end, temp, localid);
    } else {
      PUSH(end - gtsum, end);
    }
  }
}
