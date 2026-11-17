#include <algorithm>
#include <vector>
#include <stdio.h>
#include <sycl/sycl.hpp>

#include "gpu_solver.h"

sycl::queue &getQueue() {
  static sycl::queue q{sycl::default_selector_v,
                       sycl::property::queue::in_order()};
  return q;
}

static inline void QRdel(int i, int n, const float *A, const float *B,
                         const float *C, const float *D, float *__restrict__ b,
                         float *__restrict__ c, float *__restrict__ d,
                         float *__restrict__ Q, float *__restrict__ R,
                         float *__restrict__ Qint, float *__restrict__ Rint,
                         float *__restrict__ del) {
  if (i < n) {

    b[i] = 0.75f * (B[i] / A[i]);
    c[i] = 0.50f * (C[i] / A[i]);
    d[i] = 0.25f * (D[i] / A[i]);

    Q[i] = (c[i] / 3.f) - ((b[i] * b[i]) / 9.f);
    R[i] = (b[i] * c[i]) / 6.f - (b[i] * b[i] * b[i]) / 27.f - 0.5f * d[i];

    // round Q and R to get around problems caused by floating point precision
    Q[i] = sycl::round(Q[i] * 1E5f) / 1E5f;
    R[i] = sycl::round(R[i] * 1E5f) / 1E5f;

    Qint[i] = (Q[i] * Q[i] * Q[i]);
    Rint[i] = (R[i] * R[i]);

    del[i] = Rint[i] + Qint[i];
  }
}

static inline void QuarticSolver(int i, int n, const float *A, const float *B,
                                 const float *C, const float *D, const float *b,
                                 const float *Q, const float *R,
                                 const float *del, float *__restrict__ theta,
                                 float *__restrict__ sqrtQ,
                                 float *__restrict__ x1, float *__restrict__ x2,
                                 float *__restrict__ x3,
                                 float *__restrict__ temp,
                                 float *__restrict__ min) {
  // solver for finding minimum (xmin) for f(x) = Ax^4 + Bx^3 + Cx^2 + Dx + E
  if (i < n) {
    if (del[i] <= 1E-5f) { // all 3 roots real

      theta[i] = sycl::acos((R[i] / sycl::sqrt(-(Q[i] * Q[i] * Q[i]))));
      sqrtQ[i] = 2.f * sycl::sqrt(-Q[i]);

      x1[i] = ((sqrtQ[i] * sycl::cos((theta[i]) / 3.f)) - (b[i] / 3.f));
      x2[i] = ((sqrtQ[i] * sycl::cos((theta[i] + 2.f * 3.1415927f) / 3.f)) -
               (b[i] / 3.f));
      x3[i] = ((sqrtQ[i] * sycl::cos((theta[i] + 4.f * 3.1415927f) / 3.f)) -
               (b[i] / 3.f));

      // unrolled bubble sort
      if (x1[i] < x2[i]) {
        temp[i] = x1[i];
        x1[i] = x2[i];
        x2[i] = temp[i];
      }
      if (x2[i] < x3[i]) {
        temp[i] = x2[i];
        x2[i] = x3[i];
        x3[i] = temp[i];
      }
      if (x1[i] < x2[i]) {
        temp[i] = x1[i];
        x1[i] = x2[i];
        x2[i] = temp[i];
      }

      min[i] =
          A[i] *
                          ((x1[i] * x1[i] * x1[i] * x1[i]) -
                           (x3[i] * x3[i] * x3[i] * x3[i])) /
                          4.f +
                      B[i] *
                          ((x1[i] * x1[i] * x1[i]) - (x3[i] * x3[i] * x3[i])) /
                          3.f +
                      C[i] * ((x1[i] * x1[i]) - (x3[i] * x3[i])) / 2.f +
                      D[i] * (x1[i] - x3[i]) <=
                  0.f
              ? x1[i]
              : x3[i];

    } else { // only 1 real root
      x1[i] = sycl::cbrt((R[i] + sycl::sqrt(del[i]))) +
              sycl::cbrt((R[i] - sycl::sqrt(del[i]))) -
              (b[i] / 3.f); // real root

      // complex conjugate roots not relevant for minimisation
      x2[i] = 0;
      x3[i] = 0;

      min[i] = x1[i];
    }
  }
}

// Launch QRdel followed by QuarticSolver on an in-order queue ("stream").
static void launch(sycl::queue &q, int n, const int block_dim, const float *A,
                   const float *B, const float *C, const float *D, float *bi,
                   float *ci, float *di, float *Q, float *R, float *Qint,
                   float *Rint, float *del, float *theta, float *sqrtQ,
                   float *x1, float *x2, float *x3, float *temp, float *min) {
  const size_t global = (size_t)((n + block_dim - 1) / block_dim) * block_dim;
  sycl::nd_range<1> range{sycl::range<1>(global), sycl::range<1>(block_dim)};

  q.parallel_for(range, [=](sycl::nd_item<1> item) {
    int i = (int)item.get_global_id(0);
    QRdel(i, n, A, B, C, D, bi, ci, di, Q, R, Qint, Rint, del);
  });

  q.parallel_for(range, [=](sycl::nd_item<1> item) {
    int i = (int)item.get_global_id(0);
    QuarticSolver(i, n, A, B, C, D, bi, Q, R, del, theta, sqrtQ, x1, x2, x3,
                  temp, min);
  });
}

void QuarticMinimumGPU(int N, float *A, float *B, float *C, float *D, float *E,
                       float *min) {
  sycl::queue &q = getQueue();

  float *d_A, *d_B, *d_C, *d_D, *d_E, *d_bi, *d_ci, *d_di, *d_theta, *d_sqrtQ,
      *d_Q, *d_R, *d_Qint, *d_Rint, *d_del, *d_x1, *d_x2, *d_x3, *d_min,
      *d_temp;

  // kernel dims
  const int block_dim = 64;

  // device malloc
  d_A = sycl::malloc_device<float>(N, q);
  d_B = sycl::malloc_device<float>(N, q);
  d_C = sycl::malloc_device<float>(N, q);
  d_D = sycl::malloc_device<float>(N, q);
  d_E = sycl::malloc_device<float>(N, q);

  d_bi = sycl::malloc_device<float>(N, q);
  d_ci = sycl::malloc_device<float>(N, q);
  d_di = sycl::malloc_device<float>(N, q);
  d_theta = sycl::malloc_device<float>(N, q);
  d_sqrtQ = sycl::malloc_device<float>(N, q);

  d_Q = sycl::malloc_device<float>(N, q);
  d_R = sycl::malloc_device<float>(N, q);
  d_Qint = sycl::malloc_device<float>(N, q);
  d_Rint = sycl::malloc_device<float>(N, q);
  d_del = sycl::malloc_device<float>(N, q);

  d_x1 = sycl::malloc_device<float>(N, q);
  d_x2 = sycl::malloc_device<float>(N, q);
  d_x3 = sycl::malloc_device<float>(N, q);

  d_min = sycl::malloc_device<float>(N, q);

  d_temp = sycl::malloc_device<float>(N, q);

  q.memcpy(d_A, A, N * sizeof(float));
  q.memcpy(d_B, B, N * sizeof(float));
  q.memcpy(d_C, C, N * sizeof(float));
  q.memcpy(d_D, D, N * sizeof(float));

  launch(q, N, block_dim, d_A, d_B, d_C, d_D, d_bi, d_ci, d_di, d_Q, d_R,
         d_Qint, d_Rint, d_del, d_theta, d_sqrtQ, d_x1, d_x2, d_x3, d_temp,
         d_min);

  q.memcpy(min, d_min, N * sizeof(float)).wait();

  sycl::free(d_A, q);
  sycl::free(d_B, q);
  sycl::free(d_C, q);
  sycl::free(d_D, q);
  sycl::free(d_E, q);

  sycl::free(d_bi, q);
  sycl::free(d_ci, q);
  sycl::free(d_di, q);
  sycl::free(d_theta, q);
  sycl::free(d_sqrtQ, q);

  sycl::free(d_Q, q);
  sycl::free(d_R, q);
  sycl::free(d_Qint, q);
  sycl::free(d_Rint, q);
  sycl::free(d_del, q);

  sycl::free(d_x1, q);
  sycl::free(d_x2, q);
  sycl::free(d_x3, q);

  sycl::free(d_min, q);
  sycl::free(d_temp, q);
}

void QuarticMinimumGPUStreams(int N, float *A, float *B, float *C, float *D,
                              float *E, float *min) {
  sycl::queue &q = getQueue();

  float *d_A, *d_B, *d_C, *d_D, *d_E, *d_bi, *d_ci, *d_di, *d_theta, *d_sqrtQ,
      *d_Q, *d_R, *d_Qint, *d_Rint, *d_del, *d_x1, *d_x2, *d_x3, *d_min,
      *d_temp;

  // kernel dims
  const int block_dim = 64;

  // initialize streams (in-order queues sharing the context and device)
  const int nStreams = 4;
  const int streamSize = N / nStreams;
  const int streamBytes = streamSize * sizeof(float);

  std::vector<sycl::queue> stream;
  stream.reserve(nStreams + 1);
  for (int i = 0; i <= nStreams; ++i) {
    stream.emplace_back(q.get_context(), q.get_device(),
                        sycl::property::queue::in_order());
  }

  int offset = 0;

  // device malloc
  d_A = sycl::malloc_device<float>(N, q);
  d_B = sycl::malloc_device<float>(N, q);
  d_C = sycl::malloc_device<float>(N, q);
  d_D = sycl::malloc_device<float>(N, q);
  d_E = sycl::malloc_device<float>(N, q);

  d_bi = sycl::malloc_device<float>(N, q);
  d_ci = sycl::malloc_device<float>(N, q);
  d_di = sycl::malloc_device<float>(N, q);
  d_theta = sycl::malloc_device<float>(N, q);
  d_sqrtQ = sycl::malloc_device<float>(N, q);

  d_Q = sycl::malloc_device<float>(N, q);
  d_R = sycl::malloc_device<float>(N, q);
  d_Qint = sycl::malloc_device<float>(N, q);
  d_Rint = sycl::malloc_device<float>(N, q);
  d_del = sycl::malloc_device<float>(N, q);

  d_x1 = sycl::malloc_device<float>(N, q);
  d_x2 = sycl::malloc_device<float>(N, q);
  d_x3 = sycl::malloc_device<float>(N, q);

  d_min = sycl::malloc_device<float>(N, q);

  d_temp = sycl::malloc_device<float>(N, q);

  for (int i = 0; i < nStreams; ++i) {
    offset = i * streamSize;
    sycl::queue &s = stream[i];
    s.memcpy(&d_A[offset], &A[offset], streamBytes);
    s.memcpy(&d_B[offset], &B[offset], streamBytes);
    s.memcpy(&d_C[offset], &C[offset], streamBytes);
    s.memcpy(&d_D[offset], &D[offset], streamBytes);

    launch(s, streamSize, block_dim, &d_A[offset], &d_B[offset], &d_C[offset],
           &d_D[offset], &d_bi[offset], &d_ci[offset], &d_di[offset],
           &d_Q[offset], &d_R[offset], &d_Qint[offset], &d_Rint[offset],
           &d_del[offset], &d_theta[offset], &d_sqrtQ[offset], &d_x1[offset],
           &d_x2[offset], &d_x3[offset], &d_temp[offset], &d_min[offset]);

    s.memcpy(&min[offset], &d_min[offset], streamBytes);
  }

  const int resstreamSize = N % nStreams;
  const int resstreamBytes = resstreamSize * sizeof(float);
  if (resstreamSize != 0) { // Catch last bit of data from potential unequal
                            // division between streams
    offset = nStreams * streamSize;
    sycl::queue &s = stream[nStreams];

    s.memcpy(&d_A[offset], &A[offset], resstreamBytes);
    s.memcpy(&d_B[offset], &B[offset], resstreamBytes);
    s.memcpy(&d_C[offset], &C[offset], resstreamBytes);
    s.memcpy(&d_D[offset], &D[offset], resstreamBytes);

    launch(s, resstreamSize, block_dim, &d_A[offset], &d_B[offset],
           &d_C[offset], &d_D[offset], &d_bi[offset], &d_ci[offset],
           &d_di[offset], &d_Q[offset], &d_R[offset], &d_Qint[offset],
           &d_Rint[offset], &d_del[offset], &d_theta[offset], &d_sqrtQ[offset],
           &d_x1[offset], &d_x2[offset], &d_x3[offset], &d_temp[offset],
           &d_min[offset]);

    s.memcpy(&min[offset], &d_min[offset], resstreamBytes);
  }

  // equivalent of cudaDeviceSynchronize
  for (int i = 0; i <= nStreams; ++i) {
    stream[i].wait();
  }

  sycl::free(d_A, q);
  sycl::free(d_B, q);
  sycl::free(d_C, q);
  sycl::free(d_D, q);
  sycl::free(d_E, q);

  sycl::free(d_bi, q);
  sycl::free(d_ci, q);
  sycl::free(d_di, q);
  sycl::free(d_theta, q);
  sycl::free(d_sqrtQ, q);

  sycl::free(d_Q, q);
  sycl::free(d_R, q);
  sycl::free(d_Qint, q);
  sycl::free(d_Rint, q);
  sycl::free(d_del, q);

  sycl::free(d_x1, q);
  sycl::free(d_x2, q);
  sycl::free(d_x3, q);

  sycl::free(d_min, q);
  sycl::free(d_temp, q);
}
