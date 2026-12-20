/* Copyright (c) 2019, NVIDIA CORPORATION. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *  * Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *  * Neither the name of NVIDIA CORPORATION nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

//
// This sample demonstrates the use of queues for concurrent execution. It also
// illustrates how to introduce dependencies between queues with events.
//
#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#include <vector>
#include <sycl/sycl.hpp>

// This is a kernel that does no real work but runs at least for a specified
// number
static inline void clock_block(long *d_o, long clock_count) {
  long clock_offset = 0;
  for (int i = 0; i < clock_count; i++)
    clock_offset += i % 3;
  d_o[0] = clock_offset;
}

class ClockBlockKernel;
class SumKernel;

int main(int argc, char **argv) {
  if (argc != 2) {
    printf("Usage: %s <number of concurrent kernels>\n", argv[0]);
    return 1;
  }

  int nkernels = atoi(argv[1]);         // number of concurrent kernels (at least 1)
  int nstreams = nkernels + 1;          // use one more stream than concurrent kernel
  int nbytes = nkernels * sizeof(long); // number of data bytes
  float kernel_time = 20;               // time the kernel should run

  printf("[%s] - Starting...\n", argv[0]);

  sycl::queue q0{sycl::default_selector_v, sycl::property::queue::in_order()};
  sycl::context ctx = q0.get_context();
  sycl::device dev = q0.get_device();

  // allocate host memory
  long *a = (long *)sycl::malloc_host(nbytes, ctx);

  // allocate device memory
  long *d_a = (long *)sycl::malloc_device(nbytes, dev, ctx);

  // allocate and initialize an array of stream handles (in-order queues)
  std::vector<sycl::queue> streams;
  streams.reserve(nstreams);
  streams.push_back(q0);
  for (int i = 1; i < nstreams; i++) {
    streams.emplace_back(ctx, dev, sycl::property::queue::in_order());
  }

  std::vector<sycl::event> kernelEvent(nkernels);

  // time execution with nkernels streams
  // max_clock_frequency is in MHz; cudaDevAttrClockRate is in kHz
  int clockRate = (int)dev.get_info<sycl::info::device::max_clock_frequency>() * 1000;
  long time_clocks = (long)(kernel_time * clockRate);
  printf("time clocks = %ld\n", time_clocks);

  auto start = std::chrono::steady_clock::now();

  // queue nkernels in separate streams and record when they are done
  for (int i = 0; i < nkernels; ++i) {
    long *d_o = &d_a[i];
    kernelEvent[i] = streams[i].submit([&](sycl::handler &h) {
      h.parallel_for<ClockBlockKernel>(
          sycl::nd_range<1>(sycl::range<1>(1), sycl::range<1>(1)),
          [=](sycl::nd_item<1>) { clock_block(d_o, time_clocks); });
    });
  }

  // queue a sum kernel and a copy back to host in the last stream.
  // the commands in this stream get dispatched as soon as all the kernel events
  // have been recorded
  sycl::queue &last = streams[nstreams - 1];
  last.submit([&](sycl::handler &h) {
    h.depends_on(kernelEvent);
    sycl::local_accessor<long, 1> s_clocks(sycl::range<1>(32), h);
    int N = nkernels;
    long *d_clocks = d_a;
    h.parallel_for<SumKernel>(
        sycl::nd_range<1>(sycl::range<1>(32), sycl::range<1>(32)),
        [=](sycl::nd_item<1> item) {
          int tid = item.get_local_id(0);
          int bdim = item.get_local_range(0);
          long my_sum = 0;

          for (int i = tid; i < N; i += bdim) {
            my_sum += d_clocks[i];
          }

          s_clocks[tid] = my_sum;
          sycl::group_barrier(item.get_group());

          for (int i = 16; i > 0; i /= 2) {
            if (tid < i) {
              s_clocks[tid] += s_clocks[tid + i];
            }
            sycl::group_barrier(item.get_group());
          }

          d_clocks[0] = s_clocks[0];
        });
  });
  last.memcpy(a, d_a, sizeof(long));

  // at this point the CPU has dispatched all work for the GPU and can continue
  // processing other tasks in parallel

  // wait until the GPU is done
  for (auto &s : streams) s.wait();

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Measured time for sample = %.3fs\n", time * 1e-9);

  // check the result
  long sum = 0;
  for (int i = 0; i < time_clocks; i++) sum += i % 3;
  printf("%s\n", a[0] == nkernels * sum ? "PASS" : "FAIL");

  // release resources
  streams.clear();
  kernelEvent.clear();

  sycl::free(a, ctx);
  sycl::free(d_a, ctx);

  return 0;
}
