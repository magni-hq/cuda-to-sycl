#include <sycl/sycl.hpp>

static inline void atomic_add_int(int *out, int v) {
  sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device,
                   sycl::access::address_space::global_space> ref(*out);
  ref.fetch_add(v);
}

static inline void atomic_reduction(sycl::nd_item<1> &item, const int *in, int *out, int arrayLength) {
  int sum = 0;
  int idx = item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
  int stride = item.get_local_range(0) * item.get_group_range(0);
  for (int i = idx; i < arrayLength; i += stride) {
    sum += in[i];
  }
  atomic_add_int(out, sum);
}

static inline void atomic_reduction_v2(sycl::nd_item<1> &item, const int *in, int *out, int arrayLength) {
  int sum = 0;
  int idx = item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
  int stride = item.get_local_range(0) * item.get_group_range(0) * 2;
  for (int i = idx * 2; i < arrayLength; i += stride) {
    sum += in[i] + in[i+1];
  }
  atomic_add_int(out, sum);
}

static inline void atomic_reduction_v4(sycl::nd_item<1> &item, const int *in, int *out, int arrayLength) {
  int sum = 0;
  int idx = item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
  int stride = item.get_local_range(0) * item.get_group_range(0) * 4;
  for (int i = idx * 4; i < arrayLength; i += stride) {
    sum += in[i] + in[i+1] + in[i+2] + in[i+3];
  }
  atomic_add_int(out, sum);
}

static inline void atomic_reduction_v8(sycl::nd_item<1> &item, const int *in, int *out, int arrayLength) {
  int sum = 0;
  int idx = item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
  int stride = item.get_local_range(0) * item.get_group_range(0) * 8;
  for (int i = idx * 8; i < arrayLength; i += stride) {
    sum += in[i] + in[i+1] + in[i+2] + in[i+3] + in[i+4] + in[i+5] + in[i+6] + in[i+7];
  }
  atomic_add_int(out, sum);
}

static inline void atomic_reduction_v16(sycl::nd_item<1> &item, const int *in, int *out, int arrayLength) {
  int sum = 0;
  int idx = item.get_group(0) * item.get_local_range(0) + item.get_local_id(0);
  int stride = item.get_local_range(0) * item.get_group_range(0) * 16;
  for (int i = idx * 16; i < arrayLength; i += stride) {
    sum += in[i] + in[i+1] + in[i+2] + in[i+3] + in[i+4] + in[i+5] + in[i+6] + in[i+7]
         + in[i+8] + in[i+9] + in[i+10] + in[i+11] + in[i+12] + in[i+13] + in[i+14] + in[i+15];
  }
  atomic_add_int(out, sum);
}
