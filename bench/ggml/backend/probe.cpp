// Toolchain probe for the translated ggml-cuda backend (see CMakeLists.txt).
//
// Built exactly like the translated libggml-cuda.so (DPC++, -fsycl, NVPTX,
// linked against the host build's libggml-base.so) and loaded by ggml through
// GGML_BACKEND_PATH. At load time it runs one SYCL kernel on the GPU and calls
// into ggml-base, then registers an empty backend ("CU2SYCL-PROBE", no
// devices) so the host tool carries on normally.
#include <sycl/sycl.hpp>

#include <cstdio>

#include "ggml-backend-impl.h"
#include "ggml.h"

namespace {

const char * probe_name(ggml_backend_reg_t) { return "CU2SYCL-PROBE"; }
size_t probe_device_count(ggml_backend_reg_t) { return 0; }
ggml_backend_dev_t probe_device(ggml_backend_reg_t, size_t) { return nullptr; }
void * probe_proc_address(ggml_backend_reg_t, const char *) { return nullptr; }

void probe_run() {
    try {
        sycl::queue q{sycl::gpu_selector_v};
        constexpr int n = 1 << 20;
        float * x = sycl::malloc_device<float>(n, q);
        q.parallel_for(sycl::nd_range<1>(n, 256), [=](sycl::nd_item<1> it) {
            const int i = (int) it.get_global_id(0);
            // a sub-group reduction exercises the same NVPTX lowering as warp shuffles
            x[i] = sycl::reduce_over_group(it.get_sub_group(), 1.0f, sycl::plus<float>());
        }).wait();
        float h[4];
        q.memcpy(h, x + n - 4, sizeof(h)).wait();
        sycl::free(x, q);
        const auto dev = q.get_device();
        std::fprintf(stderr, "cu2sycl-probe: OK device='%s' backend=%s sub_group=%g (expect 32) ggml_type_name(q4_0)=%s\n",
                     dev.get_info<sycl::info::device::name>().c_str(),
                     dev.get_backend() == sycl::backend::ext_oneapi_cuda ? "cuda" : "other", h[3],
                     ggml_type_name(GGML_TYPE_Q4_0));
    } catch (const sycl::exception & e) {
        std::fprintf(stderr, "cu2sycl-probe: FAIL %s\n", e.what());
    }
}

}  // namespace

static ggml_backend_reg_t ggml_backend_cu2sycl_probe_reg() {
    static ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ {probe_name, probe_device_count, probe_device, probe_proc_address},
        /* .context     = */ nullptr,
    };
    static const bool ran = (probe_run(), true);
    (void) ran;
    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cu2sycl_probe_reg)
