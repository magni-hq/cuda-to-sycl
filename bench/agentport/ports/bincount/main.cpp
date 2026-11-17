#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sycl/sycl.hpp>
#include "reference.h"

#define threadsPerBlock  256

// Memory types used for the bincount implementations
enum class DeviceMemoryType { SHARED, GLOBAL };

template <typename T>
static inline void gpuAtomicAddNoReturn(T *address, T val) {
  sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device,
                   sycl::access::address_space::global_space> ref(*address);
  ref.fetch_add(val);
}

template <typename T>
static inline void localAtomicAddNoReturn(T *address, T val) {
  sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                   sycl::access::address_space::local_space> ref(*address);
  ref.fetch_add(val);
}

template <typename input_t, typename IndexType>
static inline IndexType
getBin(input_t v, input_t minvalue, input_t maxvalue, IndexType nbins)
{
  IndexType bin = (v - minvalue) * nbins / (maxvalue - minvalue);
  // the last bin is inclusive at both ends, so that maxvalue is included
  if (bin == nbins) bin--;
  return bin;
}

template <typename output_t, typename input_t, typename IndexType,
          DeviceMemoryType MemoryType>
class bincount_kernel;

// Launch `repeat` histogram kernels and report the average time
template <typename output_t, typename input_t, typename IndexType,
          DeviceMemoryType MemoryType>
static void run_bincount(sycl::queue &q, int repeat,
                         size_t grid, size_t block, size_t shared_elems,
                         output_t *output, const input_t *input,
                         IndexType nbins, input_t minvalue, input_t maxvalue,
                         IndexType input_size, IndexType output_size)
{
  (void)output_size;
  const sycl::nd_range<1> range(sycl::range<1>(grid * block),
                                sycl::range<1>(block));

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    q.submit([&](sycl::handler &h) {
      if constexpr (MemoryType == DeviceMemoryType::SHARED) {
        sycl::local_accessor<output_t, 1> smem_acc(
            sycl::range<1>(shared_elems), h);
        h.parallel_for<bincount_kernel<output_t, input_t, IndexType, MemoryType>>(
          range, [=](sycl::nd_item<1> item) {
          const IndexType lid = item.get_local_id(0);
          const IndexType lsize = item.get_local_range(0);
          const IndexType gid = item.get_group(0) * lsize + lid;
          const IndexType stride = item.get_group_range(0) * lsize;
          output_t *smem =
              smem_acc.template get_multi_ptr<sycl::access::decorated::no>().get();

          // atomically add to work-group specific local memory
          // then atomically add to the global output tensor
          for (IndexType b = lid; b < nbins; b += lsize) smem[b] = 0;
          sycl::group_barrier(item.get_group());

          for (IndexType li = gid; li < input_size; li += stride) {
            const auto v = input[li];
            if (v >= minvalue && v <= maxvalue) {
              const IndexType bin = getBin<input_t, IndexType>(
                                    v, minvalue, maxvalue, nbins);
              localAtomicAddNoReturn(&smem[bin], (output_t)1);
            }
          }
          sycl::group_barrier(item.get_group());

          // Atomically update output bin count.
          for (IndexType b = lid; b < nbins; b += lsize)
            gpuAtomicAddNoReturn(&output[b], smem[b]);
        });
      } else {
        h.parallel_for<bincount_kernel<output_t, input_t, IndexType, MemoryType>>(
          range, [=](sycl::nd_item<1> item) {
          const IndexType lsize = item.get_local_range(0);
          const IndexType gid = item.get_group(0) * lsize + item.get_local_id(0);
          const IndexType stride = item.get_group_range(0) * lsize;
          // atomically add to the output tensor
          for (IndexType li = gid; li < input_size; li += stride) {
            const auto v = input[li];
            if (v >= minvalue && v <= maxvalue) {
              const IndexType bin = getBin<input_t, IndexType>(
                                    v, minvalue, maxvalue, nbins);
              gpuAtomicAddNoReturn(&output[bin], (output_t)1);
            }
          }
        });
      }
    });
  }
  q.wait();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average execution time of bincount kernel: %f (us)\n",
         (time * 1e-3f) / repeat);
}

/*
  Calculate the frequency of the input values.
    SHARED: Each work-group atomically adds to its own local-memory hist copy,
            then atomically updates the global tensor.
    GLOBAL: all work-items atomically update a single global hist copy.
 */
template <typename output_t, typename input_t, typename IndexType>
void eval(sycl::queue &q, IndexType input_size, int repeat)
{
  size_t input_size_bytes = sizeof(input_t) * input_size;

  input_t *input = (input_t*) malloc (input_size_bytes);

  // https://cplusplus.com/reference/random/normal_distribution/
  std::default_random_engine generator (123);
  std::normal_distribution<input_t> distribution(5.0,2.0);
  for (int i = 0; i < input_size; i++) {
    input[i] = distribution(generator);
  }

  auto min_iter = std::min_element(input, input+input_size);
  auto max_iter = std::max_element(input, input+input_size);

  input_t input_minvalue = *min_iter;
  input_t input_maxvalue = *max_iter;
  printf("Input min, max values: (%f %f)\n", (float)input_minvalue, (float)input_maxvalue);

  input_t *d_input = sycl::malloc_device<input_t>(input_size, q);
  q.memcpy(d_input, input, input_size_bytes).wait();

  // cudaDevAttrMaxSharedMemoryPerBlock is the default (non opt-in) per-block
  // limit, 48 KiB on NVIDIA GPUs. The SYCL local_mem_size query on the CUDA
  // backend may report the larger opt-in limit, so cap it at 48 KiB to run
  // the same set of kernel variants as the CUDA program.
  long long localMem =
      (long long)q.get_device().get_info<sycl::info::device::local_mem_size>();
  int maxSharedMemory = (int)std::min<long long>(localMem, 48 * 1024);

  printf("Maximum shared local memory size per block in bytes: %d\n", maxSharedMemory);

  for (IndexType nbins = 768; nbins <= 768 * 32; nbins = nbins * 2) {

    printf("\nNumber of bins: %d\n", nbins);
    IndexType sharedMem = nbins * sizeof(output_t);

    IndexType output_size = nbins;
    size_t output_size_bytes = sizeof(output_t) * output_size;
    output_t *output = (output_t*) malloc (output_size_bytes);

    // reference
    output_t *output_r = (output_t*) calloc (output_size, sizeof(output_t));
    reference<output_t, input_t, IndexType>(
      output_r, input, nbins, input_minvalue, input_maxvalue,
      input_size, output_size, repeat);

    output_t *d_output = sycl::malloc_device<output_t>(output_size, q);

    size_t grid = (input_size + threadsPerBlock - 1) / threadsPerBlock;
    size_t block = threadsPerBlock;

    // determine memory type to use in the kernel
    printf("bincount using global atomics\n");

    q.memset(d_output, 0, output_size_bytes);
    run_bincount<output_t, input_t, IndexType, DeviceMemoryType::GLOBAL>(
        q, repeat, grid, block, 0, d_output, d_input, nbins,
        input_minvalue, input_maxvalue, input_size, output_size);
    q.memcpy(output, d_output, output_size_bytes).wait();

    int status = memcmp(output, output_r, output_size_bytes);
    printf("%s\n", status ? "FAIL" : "PASS");

    if (sharedMem <= maxSharedMemory) {
      printf("\n");
      printf("bincount using global and local atomics\n");

      q.memset(d_output, 0, output_size_bytes);
      run_bincount<output_t, input_t, IndexType, DeviceMemoryType::SHARED>(
          q, repeat, grid, block, (size_t)nbins, d_output, d_input, nbins,
          input_minvalue, input_maxvalue, input_size, output_size);
      q.memcpy(output, d_output, output_size_bytes).wait();

      int status = memcmp(output, output_r, output_size_bytes);
      printf("%s\n", status ? "FAIL" : "PASS");
    }

    sycl::free(d_output, q);
    free(output);
    free(output_r);
  }

  sycl::free(d_input, q);
  free(input);
}

int main(int argc, char* argv[])
{
  if (argc != 3) {
    printf("Usage: %s <number of elements> <repeat>\n", argv[0]);
    return 1;
  }
  const int n = atoi(argv[1]);
  const int repeat = atoi(argv[2]);

  sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order()};

  eval<int, float, int>(q, n, repeat);

  return 0;
}
