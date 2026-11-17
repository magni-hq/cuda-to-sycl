"""Translator bug classes found by the corpus sweep (GPUMD, cuda-samples,
llm.c, generated API tests, the wider HeCBench set).  Each test is a minimal
synthetic reproduction of one class, named after the sweep's class id."""
from __future__ import annotations

from conftest import translate as T
from test_translate import code_only, kernel_sig


def test_g1_runtime_api_through_alias_macros():
    t = T("#define gpuMalloc cudaMalloc\n#define gpuMemcpy cudaMemcpy\n"
          "#define gpuMemcpyHostToDevice cudaMemcpyHostToDevice\n"
          "#ifdef USE_HIP\n#define gpuFree hipFree\n#else\n#define gpuFree cudaFree\n#endif\n"
          "void h(int *hp) { int *d; gpuMalloc((void**)&d, 16); gpuMemcpy(d, hp, 16, gpuMemcpyHostToDevice); gpuFree(d); }\n")
    code = code_only(t.text)
    assert "cudaMalloc" not in code and "gpuMalloc(" not in code and "gpuFree(" not in code
    assert "cu2sycl::malloc_device((void**)&d, 16" in code
    assert "cu2sycl::usm_free(d" in code


def test_dm_qualifiers_through_macros():
    t = T("#define DEVICE __device__\n#define HD __host__ __device__\n"
          "DEVICE int f(const int *p) { __shared__ int s[4]; s[threadIdx.x] = __ldg(p); return s[0]; }\n"
          "HD int g(int x) { return x; }\n"
          "__global__ void k(const int *p, int *o) { o[0] = f(p) + g(1); }\n")
    code = code_only(t.text)
    assert "__shared__" not in code and "__ldg" not in code and "DEVICE" not in code.split("\n", 3)[-1]
    assert "const sycl::nd_item<1>& item" in kernel_sig(code, "f")


def test_g8_m1_intrinsics_in_function_macro_bodies():
    t = T("#define LDG(a, n) __ldg(a + n)\n#define IMUL(a, b) __mul24(a, b)\n"
          "__global__ void k(const double *p, double *o, int *q) { o[threadIdx.x] = LDG(p, threadIdx.x); q[0] = IMUL(q[1], q[2]); }\n")
    code = code_only(t.text)
    assert "__ldg" not in code and "__mul24" not in code
    assert "cu2sycl::ldg(p + " in code and "cu2sycl::mul24(q[1], q[2])" in code


def test_b2_compute_mode_enumerators_and_attribute():
    t = T("int h() { int m; cudaDeviceGetAttribute(&m, cudaDevAttrComputeMode, 0);\n"
          " return m != cudaComputeModeProhibited && m == cudaComputeModeDefault; }\n")
    code = code_only(t.text)
    assert "device_properties(0).computeMode" in code
    assert "m != 2 && m == 0" in code


def test_l1_l2_unsupported_libraries_are_reported():
    for hdr, lib in (("curand_kernel.h", "cuRAND"), ("cufft.h", "cuFFT"), ("cusolverDn.h", "cuSOLVER"),
                     ("cusparse.h", "cuSPARSE"), ("thrust/sort.h", "Thrust"), ("mma.h", "WMMA"),
                     ("cub/device/device_scan.cuh", "CUB device-wide")):
        t = T(f"#include <{hdr}>\n__global__ void k() {{}}\n")
        assert "UNSUPPORTED-LIB" in t.codes and lib in str(t.diags.items), hdr


def test_nv_nvtx_is_a_no_op_shim():
    t = T("#include <nvtx3/nvToolsExt.h>\nvoid h() { nvtxRangePush(\"x\"); nvtxRangePop(); }\n")
    assert '#include "cu2sycl/nvtx.hpp"' in t.text and "nvToolsExt.h" not in t.text
