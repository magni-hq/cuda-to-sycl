// Copyright (c) 2021, NVIDIA CORPORATION.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <limits>
#include <utility>
#include <sycl/sycl.hpp>

// A multiple of thread block size
#define N 2048

#define IDX(i, j) ((i) + (j) * N)

void initialize_data (float* f) {
  // Set up simple sinusoidal boundary conditions
  for (int j = 0; j < N; ++j) {
    for (int i = 0; i < N; ++i) {

      if (i == 0 || i == N-1) {
        f[IDX(i,j)] = sinf(j * 2 * M_PI / (N - 1));
      }
      else if (j == 0 || j == N-1) {
        f[IDX(i,j)] = sinf(i * 2 * M_PI / (N - 1));
      }
      else {
        f[IDX(i,j)] = 0.0f;
      }

    }
  }
}

// x (threadIdx.x) maps to nd_item dimension 1 (fastest varying),
// y (threadIdx.y) maps to nd_item dimension 0.
static inline void jacobi_step (sycl::nd_item<2> item,
                                float*__restrict__ f,
                                const float*__restrict__ f_old,
                                float*__restrict__ error,
                                float (*f_old_tile)[18],
                                float *reduction_array) {
  const int tx = item.get_local_id(1);
  const int ty = item.get_local_id(0);
  const int i = item.get_global_id(1);
  const int j = item.get_global_id(0);
  sycl::sub_group sg = item.get_sub_group();

  // First read in the "interior" data, one value per thread
  f_old_tile[ty+1][tx+1] = f_old[IDX(i,j)];

  // Halo data (corners not filled, not used by this stencil)
  if (tx == 0 && i >= 1) {
    f_old_tile[ty+1][tx+0] = f_old[IDX(i-1,j)];
  }
  if (tx == 15 && i <= N-2) {
    f_old_tile[ty+1][tx+2] = f_old[IDX(i+1,j)];
  }
  if (ty == 0 && j >= 1) {
    f_old_tile[ty+0][tx+1] = f_old[IDX(i,j-1)];
  }
  if (ty == 15 && j <= N-2) {
    f_old_tile[ty+2][tx+1] = f_old[IDX(i,j+1)];
  }

  sycl::group_barrier(item.get_group());

  float err = 0.0f;

  if (j >= 1 && j <= N-2) {
    if (i >= 1 && i <= N-2) {
      f[IDX(i,j)] = 0.25f * (f_old_tile[ty+1][tx+2] +
                             f_old_tile[ty+1][tx+0] +
                             f_old_tile[ty+2][tx+1] +
                             f_old_tile[ty+0][tx+1]);
      float df = f[IDX(i,j)] - f_old_tile[ty+1][tx+1];
      err = df * df;
    }
  }

  // Sum over the 16 work-items of each row within the (32-wide) sub-group
  for (int offset = 8; offset > 0; offset /= 2) {
    err += sycl::shift_group_left(sg, err, offset);
  }

  if (tx == 0) {
    reduction_array[ty] = err;
  }

  sycl::group_barrier(item.get_group());

  // The first sub-group (rows ty = 0 and 1) reduces the partial sums.
  // All of its work-items take part in the shuffles (uniform control flow);
  // only the result of row 0 is used, as in the CUDA code.
  if (ty < 2) {
    err = reduction_array[tx];
    for (int offset = 8; offset > 0; offset /= 2) {
      err += sycl::shift_group_left(sg, err, offset);
    }
    if (ty == 0 && tx == 0) {
      sycl::atomic_ref<float, sycl::memory_order::relaxed,
                       sycl::memory_scope::device,
                       sycl::access::address_space::global_space> ref(*error);
      ref.fetch_add(err);
    }
  }
}

int main () {
  // Begin wall timing
  auto start_time = std::chrono::steady_clock::now();

  sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order()};

  float* d_f;
  float* d_f_old;
  float* d_error;

  // Reserve space for the scalar field and the "old" copy of the data
  float* f = (float*) aligned_alloc(64, N * N * sizeof(float));
  float* f_old = (float*) aligned_alloc(64, N * N * sizeof(float));

  initialize_data(f);
  initialize_data(f_old);

  d_f = sycl::malloc_device<float>(N * N, q);
  q.memcpy(d_f, f, N * N * sizeof(float));

  d_f_old = sycl::malloc_device<float>(N * N, q);
  q.memcpy(d_f_old, f_old, N * N * sizeof(float));

  d_error = sycl::malloc_device<float>(1, q);

  // Initialize error to a large number
  float error = std::numeric_limits<float>::max();
  const float tolerance = 1.e-5f;

  const int max_iters = 10000;
  int num_iters = 0;

  sycl::range<2> gws (N, N);
  sycl::range<2> lws (16, 16);

  q.wait();
  auto start = std::chrono::steady_clock::now();

  while (error > tolerance && num_iters < max_iters) {
    // Initialize error to zero (we'll add to it the following step)
    q.memset(d_error, 0, 4);

    // Perform a Jacobi relaxation step
    float* kf = d_f;
    const float* kf_old = d_f_old;
    float* kerr = d_error;
    q.submit([&](sycl::handler &cgh) {
      sycl::local_accessor<float, 2> tile (sycl::range<2>(18, 18), cgh);
      sycl::local_accessor<float, 1> red (sycl::range<1>(16), cgh);
      cgh.parallel_for(sycl::nd_range<2>(gws, lws),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(32)]] {
          jacobi_step(item, kf, kf_old, kerr,
                      reinterpret_cast<float (*)[18]>(
                        tile.get_multi_ptr<sycl::access::decorated::no>().get()),
                      red.get_multi_ptr<sycl::access::decorated::no>().get());
      });
    });

    // Swap the old data and the new data
    std::swap(d_f, d_f_old);

    q.memcpy(&error, d_error, sizeof(float)).wait();

    // Normalize the L2-norm of the error by the number of data points
    // and then take the square root
    error = sqrtf(error / (N * N));

    // Periodically print out the current error
    if (num_iters % 1000 == 0) {
      std::cout << "Error after iteration " << num_iters << " = " << error << std::endl;
    }

    ++num_iters;
  }

  q.wait();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "Average execution time per iteration: " << (time * 1e-9f) / num_iters << " (s)\n";

  if (error <= tolerance && num_iters < max_iters) {
    std::cout << "PASS" << std::endl;
  }
  else {
    std::cout << "FAIL" << std::endl;
    return -1;
  }

  sycl::free(d_f, q);
  sycl::free(d_f_old, q);
  sycl::free(d_error, q);
  free(f);
  free(f_old);

  // End wall timing
  auto end_time = std::chrono::steady_clock::now();
  auto total_time = std::chrono::duration_cast<std::chrono::nanoseconds>(end_time - start_time).count();
  double duration = total_time * 1e-9;
  std::cout << "Total elapsed time: " << std::setprecision(4) << duration << " seconds" << std::endl;

  return 0;
}
