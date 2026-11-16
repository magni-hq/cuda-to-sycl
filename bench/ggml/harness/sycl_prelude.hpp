// Stand-ins for the parts of ggml / ggml-sycl (llama.cpp, MIT license) and its
// dpct helper header that the extracted kernels reference.  The dpct pieces are
// copied from ggml/src/ggml-sycl/dpct/helper.hpp; kernels, helpers and launchers
// below this prelude are copied verbatim from the pinned commit by
// bench/ggml/ggml.py.
#include <sycl/sycl.hpp>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <utility>
#include <vector>

#define GGML_ASSERT(x) do { if (!(x)) { fprintf(stderr, "GGML_ASSERT(%s) failed\n", #x); abort(); } } while (0)
#define GGML_UNUSED(x) (void)(x)
#define GGML_PAD(x, n) (((x) + (n) - 1) & ~((n) - 1))
#define __dpct_inline__ __inline__ __attribute__((always_inline))
#define WARP_SIZE 32
#define SYCL_ROPE_BLOCK_SIZE 256
#define QK4_0 32
#define QK8_1 32

typedef sycl::half ggml_half;
typedef sycl::half2 ggml_half2;
typedef struct { ggml_half d; uint8_t qs[QK4_0 / 2]; } block_q4_0;
typedef struct { ggml_half2 ds; int8_t qs[QK8_1]; } block_q8_1;

namespace dpct {
typedef sycl::queue * queue_ptr;
class dim3 {
  public:
    unsigned x, y, z;
    constexpr dim3(unsigned x = 1, unsigned y = 1, unsigned z = 1) : x(x), y(y), z(z) {}
    dim3(const sycl::id<3> & r) : dim3(r[2], r[1], r[0]) {}
    operator sycl::range<3>() const { return sycl::range<3>(z, y, x); }
};
inline dim3 operator*(const dim3 & a, const dim3 & b) { return dim3{a.x * b.x, a.y * b.y, a.z * b.z}; }
template <typename T>
T permute_sub_group_by_xor(sycl::sub_group g, T x, unsigned int mask, unsigned int logical_sub_group_size = 32) {
    unsigned int id = g.get_local_linear_id();
    unsigned int start_index = id / logical_sub_group_size * logical_sub_group_size;
    unsigned int target_offset = (id % logical_sub_group_size) ^ mask;
    return sycl::select_from_group(g, x, target_offset < logical_sub_group_size ? start_index + target_offset : id);
}
inline float pow(const float a, const int b) { return sycl::pown(a, b); }
inline float pow(const float a, const float b) { return sycl::pow(a, b); }
inline void has_capability_or_fail(const sycl::device &, std::initializer_list<sycl::aspect>) {}
}  // namespace dpct
using queue_ptr = dpct::queue_ptr;

// device-info stubs (max work-group size 1024 on NVIDIA; 99 KiB local memory on L4)
struct ggml_sycl_device_info_stub {
    int max_work_group_sizes[1];
    struct { size_t smpbo; } devices[1];
};
static ggml_sycl_device_info_stub & ggml_sycl_info() {
    static ggml_sycl_device_info_stub info = {{1024}, {{99 * 1024}}};
    return info;
}
static int get_current_device_id() { return 0; }

// ---- harness utilities --------------------------------------------------------
static uint32_t harness_rng = 12345u;
static float harness_uniform() {  // deterministic in [-1, 1)
    harness_rng = harness_rng * 1664525u + 1013904223u;
    return (harness_rng >> 8) * (2.0f / 16777216.0f) - 1.0f;
}
static void harness_write(const char * path, const void * p, size_t n) {
    FILE * f = fopen(path, "wb");
    fwrite(p, 1, n, f);
    fclose(f);
}
static double harness_now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static int harness_iters(int argc, char ** argv) { return argc > 1 ? atoi(argv[1]) : 200; }
static sycl::queue & harness_queue() {
    static sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order()};
    return q;
}
