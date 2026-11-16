// Stand-ins for the parts of ggml / ggml-cuda (llama.cpp, MIT license) that the
// extracted kernels reference but that live in headers too large to pull in
// whole (ggml.h, ggml-common.h, common.cuh's device-info machinery).  Values
// match the pinned llama.cpp commit; kernels and launchers below this prelude
// are copied verbatim from that commit by bench/ggml/ggml.py.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#define GGML_ASSERT(x) do { if (!(x)) { fprintf(stderr, "GGML_ASSERT(%s) failed\n", #x); abort(); } } while (0)
#define GGML_UNUSED(x) (void)(x)
#define GGML_PAD(x, n) (((x) + (n) - 1) & ~((n) - 1))
#define GGML_CUDA_RESTRICT __restrict__
#define WARP_SIZE 32
#define GGML_CUDA_CC_PASCAL 600
#define GGML_CUDA_CC_VOLTA 700
#define GGML_CUDA_CC_TURING 750
#define GGML_CUDA_CC_AMPERE 800
#define GGML_CUDA_CC_HOPPER 900
#define CUDA_ROPE_BLOCK_SIZE 256
#define CUDA_SOFT_MAX_BLOCK_SIZE 1024
#define CUDA_QUANTIZE_BLOCK_SIZE 256
#define QK4_0 32
#define QK8_1 32
#define FP16_AVAILABLE

typedef uint32_t ggml_cuda_thread_mask_t;
constexpr ggml_cuda_thread_mask_t GGML_CUDA_FULL_THREAD_MASK = (ggml_cuda_thread_mask_t)0xffffffffffffffffULL;

typedef half ggml_half;
typedef half2 ggml_half2;
typedef struct { ggml_half d; uint8_t qs[QK4_0 / 2]; } block_q4_0;
typedef struct { ggml_half2 ds; int8_t qs[QK8_1]; } block_q8_1;

template <typename T, typename... Ts>
inline constexpr bool is_any = (std::is_same_v<T, Ts> || ...);
template<typename...>
inline constexpr bool ggml_cuda_dependent_false_v = false;

// convert.cuh's ggml_cuda_cast restricted to the float/half cases used here
template <typename dst_t, typename src_t>
__host__ __device__ inline dst_t ggml_cuda_cast(src_t x) {
    if constexpr (std::is_same_v<dst_t, src_t>) {
        return x;
    } else if constexpr (std::is_same_v<dst_t, half>) {
        return __float2half(float(x));
    } else if constexpr (std::is_same_v<src_t, half>) {
        return dst_t(__half2float(x));
    } else {
        return static_cast<dst_t>(x);
    }
}

// device-info stubs (NVIDIA L4: 99 KiB opt-in shared memory per block)
struct ggml_cuda_device_info_stub { struct { size_t smpbo; } devices[1]; };
static ggml_cuda_device_info_stub & ggml_cuda_info() {
    static ggml_cuda_device_info_stub info = {{{99 * 1024}}};
    return info;
}
static int ggml_cuda_get_device() { return 0; }
// upstream raises cudaFuncAttributeMaxDynamicSharedMemorySize; the harness sizes stay below 48 KiB
#define CUDA_SET_SHARED_MEMORY_LIMIT(kernel, nbytes) do { (void)(nbytes); } while (0)
struct ggml_backend_cuda_context {};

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
