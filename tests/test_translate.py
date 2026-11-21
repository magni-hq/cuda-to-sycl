"""Focused translation unit tests (assert on output substrings / regexes and
on diagnostics)."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import translate as T
from cu2sycl import Options, translate_sources

ROOT = Path(__file__).resolve().parents[1]
CORPUS = sorted((ROOT / "bench" / "kernels").glob("*/*.cu"))


def kernel_sig(text: str, name: str) -> str:
    """Parameter list of the first definition/declaration of `name`."""
    m = re.search(r"\b" + re.escape(name) + r"\((.*?)\)\s*[{;]", text)
    assert m, f"signature of {name} not found in:\n{text}"
    return m.group(1)


def code_only(text: str) -> str:
    """Output text without comments (and with preprocessor lines kept)."""
    from cu2sycl.lexer import K, tokenize
    return "".join(t.text for t in tokenize(text) if t.kind is not K.COMMENT)


def nd(text: str) -> list[int]:
    return [int(x) for x in re.findall(r"sycl::nd_range<(\d)>", text)]


# ---------------------------------------------------------------------------
# includes / qualifiers / preprocessor


def test_cuda_includes_replaced():
    t = T("#include <cuda_runtime.h>\n#include <cstdio>\n#include \"cuda.h\"\n__global__ void k() {}\n")
    assert t.text.count("#include <sycl/sycl.hpp>") == 1
    assert t.text.count('#include "cu2sycl/runtime.hpp"') == 1
    assert "cuda_runtime.h" not in t.text and "cuda.h" not in t.text
    assert "#include <cstdio>" in t.text


def test_fma_contraction_like_nvcc():
    src = "#include <cuda_runtime.h>\n__global__ void k(float *a) { a[0] = a[1] * a[2] + a[3]; }\n"
    assert '#include "cu2sycl/runtime.hpp"\n#pragma clang fp contract(fast)\n' in T(src).text
    assert "fp contract" not in T(src, fmad=False).text                 # nvcc --fmad=false


def test_fp16_bf16_includes_use_shim_once():
    t = T("#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n"
          "__global__ void k(half *a) { a[0] = __float2half(1.f); }\n")
    assert "cuda_fp16.h" not in t.text and "cuda_bf16.h" not in t.text
    assert t.text.count('#include "cu2sycl/fp16.hpp"') == 1
    assert t.text.index("cu2sycl/runtime.hpp") < t.text.index("cu2sycl/fp16.hpp")


def test_resolved_paths_are_cached():
    from cu2sycl.analysis import resolved
    resolved.cache_clear()
    res, _ = translate_sources({f"a/k{i}.cu": '#include "util.cuh"\n' for i in range(5)} |
                               {"a/util.cuh": "#pragma once\n"}, Options())
    assert all('#include "util.hpp"' in r.text for r in res if r.path.name != "util.cuh")
    info = resolved.cache_info()
    assert info.hits > info.misses


def test_includes_inserted_without_cuda_header():
    t = T("// header comment\n__global__ void k(int *a) { a[0] = 1; }\n")
    assert t.text.startswith("// header comment\n#include <sycl/sycl.hpp>")


def test_cuh_include_renamed_and_output_name():
    res, _ = translate_sources({"a/k.cu": '#include "util.cuh"\n', "a/util.cuh": "#pragma once\n"}, Options())
    by = {r.path.name: r for r in res}
    assert '#include "util.hpp"' in by["k.cu"].text
    assert by["k.cu"].out_path.name == "k.cpp" and by["util.cuh"].out_path.name == "util.hpp"


def test_qualifiers_removed():
    t = T("__global__ void k(int *a) {}\n__device__ int d() { return 1; }\n__host__ __device__ int hd() { return 2; }\n")
    for q in ("__global__", "__device__", "__host__"):
        assert q not in t.text
    # kernels are inlined into their SYCL kernel lambdas
    assert re.search(r"^__attribute__\(\(always_inline\)\) void k\(int \*a\)", t.text, re.M)
    # device functions are inlined like nvcc does
    assert re.search(r"^__attribute__\(\(always_inline\)\) int d\(\)", t.text, re.M)
    assert re.search(r"^__attribute__\(\(always_inline\)\) int hd\(\)", t.text, re.M)


def test_launch_bounds_removed():
    t = T("__global__ void __launch_bounds__(256, 2) k(int *a) { a[0] = 0; }\n")
    assert "__launch_bounds__" not in t.text
    assert re.search(r"void k\(int \*a\)", t.text)


def test_device_only_definitions_always_inline():
    # nvcc inlines __device__ helpers into the kernel; a real call in DPC++
    # copies by-value kernel structs into local memory, so they are forced
    t = T("struct P { int n[100]; };\n"
          "template <int B> inline __device__ void body(const P &p, float *o) { o[0] = p.n[B]; }\n"
          "__device__ float twice(float v);\n"
          "__device__ float twice(float v) { return 2 * v; }\n"
          "__host__ __device__ float both(float v) { return v; }\n"
          "__noinline__ __device__ float kept(float v) { return v; }\n"
          "struct S { __device__ int get() const { return 1; } };\n"
          "__global__ void k(const P p, float *o) { body<3>(p, o); o[1] = twice(kept(both(o[2]))); }\n"
          "void h(const P &p, float *o) { k<<<1, 32>>>(p, o); }\n")
    n = t.norm()
    assert "template <int B> inline __attribute__((always_inline)) void body(const P &p, float *o)" in n
    assert "__attribute__((always_inline)) float twice(float v) {" in n
    assert "float twice(float v);" in n                       # the prototype stays as it was
    assert "__attribute__((always_inline)) float both(float v)" in n   # __host__ __device__ too, as nvcc
    assert "__attribute__((noinline)) float kept(float v)" in n       # __noinline__: a call, as in CUDA
    assert "always_inline)) float kept" not in n
    assert "__attribute__((always_inline)) int get() const" in n
    # the kernel is inlined into its SYCL kernel lambda (the call is always_inline too)
    assert re.search(r"always_inline\)\) void k\(", n)


def test_forceinline_and_inline():
    t = T("__forceinline__ __device__ float sq(float x) { return x * x; }\n"
          "static __device__ __inline__ float cu(float x) { return x; }\n"
          "__device__ inline __forceinline__ float q(float x) { return x; }\n", inline=False)
    assert "__forceinline__" not in t.text and "__inline__" not in t.text
    assert re.search(r"inline\s+float sq\(float x\)", t.text)
    assert re.search(r"static inline\s+float cu", t.text)
    assert not re.search(r"inline\s+inline", t.text)
    t = T("static __device__ __inline__ float cu(float x) { return x; }\n")     # inlining on (the default)
    assert re.search(r"static __attribute__\(\(always_inline\)\) inline\s+float cu", t.text)


def test_device_functions_inlined_like_nvcc():
    t = T("__device__ float sq(float x) { return x * x; }\n"
          "__device__ int fact(int n) { return n < 2 ? 1 : n * fact(n - 1); }\n"
          "__device__ int ev(int n);\n__device__ int od(int n) { return n ? ev(n - 1) : 0; }\n"
          "__device__ int ev(int n) { return n ? od(n - 1) : 1; }\n"
          "__device__ __noinline__ float big(float x) { return x; }\n"
          "__forceinline__ __device__ float f1(float x) { return x; }\n"
          "struct S { __device__ float get() const { return 1.f; } };\n")
    code = code_only(t.text)
    assert "__attribute__((always_inline)) float sq(float x)" in code
    assert "__attribute__((always_inline)) float get() const" in code
    assert "inline __attribute__((always_inline)) float f1(float x)" in code
    assert "__attribute__((noinline)) float big(float x)" in code
    for name in ("fact", "od", "ev"):                    # recursion stays a call
        assert re.search(r"^int " + name + r"\(int n\)", code, re.M)
    assert "always_inline" not in code_only(T("__device__ float sq(float x) { return x; }\n", inline=False).text)


def test_cuda_arch_ifdef():
    t = T("#ifdef __CUDA_ARCH__\nint a;\n#endif\n#if defined(__CUDA_ARCH__)\nint b;\n#endif\n#ifndef __CUDA_ARCH__\nint c;\n#endif\n")
    assert "__CUDA_ARCH__" not in t.text
    assert "#ifdef __SYCL_DEVICE_ONLY__" in t.text
    assert "#if defined(__SYCL_DEVICE_ONLY__)" in t.text
    assert "#ifndef __SYCL_DEVICE_ONLY__" in t.text
    assert "CUDA-ARCH" not in t.codes


def test_cuda_arch_version_compare():
    # comparisons use a device-only macro (0 on the host, like CUDA) set from --cuda-arch
    t = T("#if __CUDA_ARCH__ >= 700\nint a;\n#elif !defined(__CUDA_ARCH__)\nint h;\n#endif\n", cuda_arch=720)
    assert "CUDA-ARCH" in t.codes
    assert "__CUDA_ARCH__" not in t.text
    assert "#if CU2SYCL_CUDA_ARCH >= 700" in t.text
    assert "#elif !defined(__SYCL_DEVICE_ONLY__)" in t.text
    assert "#define CU2SYCL_CUDA_ARCH_LEVEL 720" in t.norm()
    assert re.search(r"#if defined\(__SYCL_DEVICE_ONLY__\) && !defined\(CU2SYCL_CUDA_ARCH\)\s*"
                     r"#define CU2SYCL_CUDA_ARCH CU2SYCL_CUDA_ARCH_LEVEL", t.text)
    # the prologue precedes the first use
    assert t.text.index("#define CU2SYCL_CUDA_ARCH ") < t.text.index("#if CU2SYCL_CUDA_ARCH >=")


def test_cuda_arch_value_uses():
    # value uses (code, #define bodies) get the level, defined in both SYCL passes
    t = T("#ifdef __CUDA_ARCH__\n#define NDC f(__FILE__, __CUDA_ARCH__) // __CUDA_ARCH__\n#endif\n"
          "__device__ int g() { return __CUDA_ARCH__; }\n", cuda_arch=610)
    assert "#define NDC f(__FILE__, CU2SYCL_CUDA_ARCH_LEVEL) // __CUDA_ARCH__" in t.text
    assert "return CU2SYCL_CUDA_ARCH_LEVEL;" in t.text
    assert "#define CU2SYCL_CUDA_ARCH_LEVEL 610" in t.text
    assert T("#if defined __CUDA_ARCH__ && __CUDA_ARCH__ < 800\nint a;\n#endif\n").has(
        "#if defined __SYCL_DEVICE_ONLY__ && CU2SYCL_CUDA_ARCH < 800")


def test_extern_c():
    t = T('extern "C" __global__ void ck(int *a) { a[threadIdx.x] = 2; }\n'
          'extern "C" { __global__ void ck2(int *a) { a[0] = 3; } }\n'
          "void h(int *a) { ck<<<1, 4>>>(a); ck2<<<1, 1>>>(a); }\n")
    assert 'extern "C" __attribute__((always_inline)) void ck(int *a, const sycl::nd_item<1>& item)' in t.text
    assert 'extern "C" { __attribute__((always_inline)) void ck2(int *a) {' in t.text
    assert "ck(a, item);" in t.text and "ck2(a);" in t.text


def test_type_renames():
    t = T("void h() { cudaStream_t s; cudaEvent_t e; cudaError_t err = cudaSuccess; cudaDeviceProp p; }\n")
    assert t.has("cu2sycl::stream_t s;", "cu2sycl::event_t e;", "int err = 0;", "cu2sycl::device_prop p;")


# ---------------------------------------------------------------------------
# nd_item threading and index mapping


def test_kernel_gets_nd_item_and_1d_indices():
    t = T("__global__ void k(int *a) { a[threadIdx.x] = blockIdx.x + blockDim.x + gridDim.x; }\n"
          "void h(int *a) { k<<<2, 64>>>(a); }\n")
    assert "void k(int *a, const sycl::nd_item<1>& item)" in t.text
    assert t.has("unsigned(item.get_local_id(0))", "unsigned(item.get_group(0))",
                 "unsigned(item.get_local_range(0))", "unsigned(item.get_group_range(0))")
    assert "sycl::nd_range<1>(sycl::range<1>(2) * 64, sycl::range<1>(64))" in t.text
    assert "[=](sycl::nd_item<1> item)" in t.text and "k(a, item);" in t.text


def test_native_index_type():
    t = T("__global__ void k(int *a) { a[threadIdx.x] = 0; }\nvoid h(int *a) { k<<<1, 1>>>(a); }\n",
          index_type="native")
    assert "a[item.get_local_id(0)]" in t.text and "unsigned(" not in t.text


def test_2d_index_mapping_reverses_dimensions():
    t = T("__global__ void k(float *o, int w) { o[threadIdx.y * w + threadIdx.x] = blockIdx.y; }\n"
          "void h(float *o, int w) { dim3 b(16, 16); k<<<dim3(4, 4), b>>>(o, w); }\n")
    assert "sycl::nd_item<2>" in t.text
    assert t.has("unsigned(item.get_local_id(0)) * w + unsigned(item.get_local_id(1))",
                 "unsigned(item.get_group(0))")
    assert "sycl::nd_range<2>(sycl::range<2>(4, 4) * sycl::range<2>(b.y, b.x), sycl::range<2>(b.y, b.x))" in t.text


def test_3d_kernel():
    t = T("__global__ void k(int *o) { o[threadIdx.z] = threadIdx.x; }\n"
          "void h(int *o) { k<<<1, dim3(2, 2, 2)>>>(o); }\n")
    assert "sycl::nd_item<3>" in t.text
    assert t.has("unsigned(item.get_local_id(0))]", "= unsigned(item.get_local_id(2))")
    assert "sycl::range<3>(2, 2, 2)" in t.text


def test_unused_components_fold_to_constants():
    t = T("__global__ void k(int *o) { o[threadIdx.x] = threadIdx.y + blockDim.z; }\n"
          "void h(int *o) { k<<<1, 32>>>(o); }\n")
    # launched 1-D but uses .y/.z: the kernel needs the higher dimensionality
    assert nd(t.text) and nd(t.text)[0] == 3


def test_launch_dims_from_dim3_variables():
    src = """__global__ void k(int *o) { o[threadIdx.x] = 0; }
void h(int *o, int n, dim3 pg) {
  dim3 a(n);
  k<<<a, 32>>>(o);
}
void h2(int *o, int n) { dim3 g(n, 2), b(8); k<<<g, b>>>(o); }
"""
    t = T(src)
    assert nd(t.text) == [2, 2]  # dims unified across both launches (g has 2 comps)


def test_dim3_param_launch_is_3d():
    t = T("__global__ void k(int *o) { o[threadIdx.x] = 0; }\nvoid h(int *o, dim3 g, dim3 b) { k<<<g, b>>>(o); }\n")
    assert nd(t.text) == [3]
    assert "sycl::nd_range<3>(sycl::range<3>(g) * sycl::range<3>(b), sycl::range<3>(b))" in t.text


def test_dim3_member_assignment_forces_3d():
    t = T("__global__ void k(int *o) { o[threadIdx.x] = 0; }\n"
          "void h(int *o) { dim3 b(32); b.y = 2; k<<<1, b>>>(o); }\n")
    assert nd(t.text) == [3]


def test_scalar_launch_config_stays_1d():
    t = T("__global__ void k(int *o) { o[threadIdx.x] = 0; }\n"
          "void h(int *o, int n) { int threads = 128; k<<<(n + threads - 1) / threads, threads>>>(o); }\n")
    assert nd(t.text) == [1]
    assert "sycl::range<1>((n + threads - 1) / threads) * threads" in t.text


def test_no_nd_inference_option():
    t = T("__global__ void k(int *o) { o[threadIdx.x] = 0; }\nvoid h(int *o) { k<<<1, 32>>>(o); }\n", nd1=False)
    assert "sycl::nd_item<3>" in t.text and "item.get_local_id(2)" in t.text
    assert "sycl::range<3>(1, 1, 32)" in t.text


def test_item_name_clash_renamed():
    t = T("__global__ void k(int *item) { item[threadIdx.x] = 0; }\nvoid h(int *a) { k<<<1, 1>>>(a); }\n")
    assert "const sycl::nd_item<1>& nd_item" in t.text
    assert "nd_item.get_local_id(0)" in t.text


def test_lambda_item_renamed_when_args_mention_item():
    t = T("__global__ void k(int *a) { a[threadIdx.x] = 0; }\nvoid h(int *item) { k<<<1, 1>>>(item); }\n")
    assert "[=](sycl::nd_item<1> it)" in t.text and "k(item, it);" in t.text


# ---------------------------------------------------------------------------
# global-id peephole


@pytest.mark.parametrize("expr", [
    "blockIdx.x * blockDim.x + threadIdx.x",
    "blockDim.x * blockIdx.x + threadIdx.x",
    "threadIdx.x + blockIdx.x * blockDim.x",
    "threadIdx.x + blockDim.x * blockIdx.x",
    "(blockIdx.x * blockDim.x) + threadIdx.x",
    "threadIdx.x + (blockIdx.x * blockDim.x)",
])
def test_global_id_peephole(expr):
    t = T(f"__global__ void k(int *a) {{ int i = {expr}; a[i] = 0; a[{expr}] = 1; }}\n"
          "void h(int *a) { k<<<1, 1>>>(a); }\n")
    assert "int i = unsigned(item.get_global_id(0));" in t.text
    assert "a[unsigned(item.get_global_id(0))] = 1;" in t.text


def test_global_range_peephole():
    t = T("__global__ void k(int *a, int n) { for (int i = 0; i < n; i += blockDim.x * gridDim.x) a[i] = 0; }\n"
          "void h(int *a) { k<<<1, 1>>>(a, 4); }\n")
    assert "i += unsigned(item.get_global_range(0))" in t.text


def test_peephole_not_applied_when_operand_binds_tighter():
    t = T("__global__ void k(int *a) { int i = 2 * blockIdx.x * blockDim.x + threadIdx.x; int j = blockIdx.x * blockDim.x + threadIdx.x * 2; a[i + j] = 0; }\n"
          "void h(int *a) { k<<<1, 1>>>(a); }\n")
    assert "get_global_id" not in t.text


def test_peephole_disabled():
    t = T("__global__ void k(int *a) { int i = blockIdx.x * blockDim.x + threadIdx.x; a[i] = 0; }\n"
          "void h(int *a) { k<<<1, 1>>>(a); }\n", peephole=False)
    assert "get_global_id" not in t.text
    assert "unsigned(item.get_group(0)) * unsigned(item.get_local_range(0)) + unsigned(item.get_local_id(0))" in t.text


def test_peephole_2d():
    t = T("__global__ void k(int *a, int w) { int x = blockIdx.x * blockDim.x + threadIdx.x; int y = blockIdx.y * blockDim.y + threadIdx.y; a[y * w + x] = 0; }\n"
          "void h(int *a) { k<<<dim3(2, 2), dim3(8, 8)>>>(a, 16); }\n")
    assert "int x = unsigned(item.get_global_id(1));" in t.text
    assert "int y = unsigned(item.get_global_id(0));" in t.text


# ---------------------------------------------------------------------------
# __syncthreads / group functions


def test_syncthreads_family():
    t = T("__global__ void k(int *a) { __syncthreads(); int c = __syncthreads_count(a[0] > 0);"
          " int x = __syncthreads_and(c); int y = __syncthreads_or(c); a[0] = c + x + y; }\n"
          "void h(int *a) { k<<<1, 1>>>(a); }\n")
    assert "sycl::group_barrier(item.get_group());" in t.text
    assert "sycl::reduce_over_group(item.get_group(), (a[0] > 0) ? 1 : 0, sycl::plus<int>())" in t.text
    assert "sycl::all_of_group(item.get_group(), c)" in t.text
    assert "sycl::any_of_group(item.get_group(), c)" in t.text


def test_threadfence():
    t = T("__global__ void k(int *a) { __threadfence(); __threadfence_block(); }\nvoid h(int *a) { k<<<1,1>>>(a); }\n")
    assert "sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::device)" in t.text
    assert "sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::work_group)" in t.text


# ---------------------------------------------------------------------------
# __shared__ memory


def test_shared_hoisted_to_local_accessor():
    t = T("__global__ void k(float *o) { __shared__ float t[64]; __shared__ int s;"
          " t[threadIdx.x] = o[0]; s = 1; __syncthreads(); o[threadIdx.x] = t[0] + s; }\n"
          "void h(float *o) { k<<<1, 64>>>(o); }\n", shared="accessor")
    assert "__shared__" not in t.text
    sig = kernel_sig(t.text, "k")
    assert "float (&t)[64]" in sig and "int& s" in sig
    assert "sycl::local_accessor<float, 1> t_acc(sycl::range<1>(64), cgh);" in t.text
    assert "sycl::local_accessor<int, 1> s_acc(sycl::range<1>(1), cgh);" in t.text
    assert "*reinterpret_cast<float(*)[64]>(&t_acc[0])" in t.text and "s_acc[0]" in t.text
    assert "cu2sycl::submit(q, [&](sycl::handler& cgh)" in t.text


def test_shared_multi_declarator_and_2d():
    t = T("__global__ void k(float *o) { __shared__ float a[8], b[4][16]; a[0] = b[1][2]; o[0] = a[0]; }\n"
          "void h(float *o) { k<<<1, 1>>>(o); }\n", shared="accessor")
    sig = kernel_sig(t.text, "k")
    assert "float (&a)[8]" in sig and "float (&b)[4][16]" in sig
    assert "sycl::local_accessor<float, 1> b_acc(sycl::range<1>(4 * 16), cgh);" in t.text
    assert "*reinterpret_cast<float(*)[4][16]>(&b_acc[0])" in t.text


def test_volatile_shared():
    t = T("__global__ void k(int *o) { volatile __shared__ int vs[32]; vs[threadIdx.x] = 1; o[0] = vs[0]; }\n"
          "void h(int *o) { k<<<1, 32>>>(o); }\n", shared="accessor")
    assert "volatile int (&vs)[32]" in kernel_sig(t.text, "k")
    assert "sycl::local_accessor<int, 1> vs_acc" in t.text
    assert "*reinterpret_cast<volatile int(*)[32]>(&vs_acc[0])" in t.text


def test_group_local_option():
    t = T("__global__ void k(float *o) { __shared__ float t[64]; t[0] = 1; o[0] = t[0]; }\nvoid h(float *o) { k<<<1, 64>>>(o); }\n",
          shared="group-local")
    assert "float (&t)[64] = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[64]>(item.get_group());" in t.text
    assert "local_accessor" not in t.text


def test_templated_kernel_explicit_args_sizes_accessor():
    t = T("template <int BS> __global__ void tk(float *o) { __shared__ float t[BS * 2]; t[threadIdx.x] = 1; o[0] = t[0]; }\n"
          "void h(float *a) { tk<128><<<1, 128>>>(a); tk<32><<<1, 32>>>(a); }\n", shared="accessor")
    assert "float (&t)[BS * 2]" in kernel_sig(t.text, "tk")
    assert "sycl::local_accessor<float, 1> t_acc(sycl::range<1>(128 * 2), cgh);" in t.text
    assert "sycl::local_accessor<float, 1> t_acc(sycl::range<1>(32 * 2), cgh);" in t.text
    assert "tk<128>(a, item, *reinterpret_cast<float(*)[128 * 2]>(&t_acc[0]));" in t.text
    assert "SHM-GROUPLOCAL" not in t.codes


def test_templated_kernel_type_param_substituted():
    t = T("template <typename T, int N> __global__ void tk(T *o) { __shared__ T t[N]; t[0] = o[0]; o[0] = t[0]; }\n"
          "void h(double *a) { tk<double, 16><<<1, 16>>>(a); }\n", shared="accessor")
    assert "sycl::local_accessor<double, 1> t_acc(sycl::range<1>(16), cgh);" in t.text
    assert "*reinterpret_cast<double(*)[16]>(&t_acc[0])" in t.text


def test_deduced_template_kernel_falls_back_to_group_local():
    t = T("template <typename T> __global__ void dk(T *o) { __shared__ T t[256]; t[threadIdx.x] = o[0]; o[0] = t[0]; }\n"
          "void h(int *b) { dk<<<1, 256>>>(b); }\n", shared="accessor")
    assert "T (&t)[256] = *sycl::ext::oneapi::group_local_memory_for_overwrite<T[256]>(item.get_group());" in t.text
    assert "local_accessor" not in t.text
    assert "SHM-GROUPLOCAL" in t.codes
    assert "dk(b, item);" in t.text


def test_device_function_owning_shared_is_hoisted_through_callers():
    t = T("__device__ float helper() { __shared__ float buf[64]; buf[threadIdx.x] = 1; __syncthreads(); return buf[0]; }\n"
          "__device__ float mid() { return helper() * 2; }\n"
          "__global__ void k(float *o) { o[threadIdx.x] = mid(); }\n"
          "void h(float *f) { k<<<2, 64>>>(f); }\n", shared="accessor")
    assert "float helper(const sycl::nd_item<1>& item, float (&buf)[64])" in t.text
    assert "float mid(const sycl::nd_item<1>& item, float (&helper_buf)[64])" in t.text
    assert "return helper(item, helper_buf) * 2;" in t.text
    assert "void k(float *o, const sycl::nd_item<1>& item, float (&helper_buf)[64])" in t.text
    assert "sycl::local_accessor<float, 1> helper_buf_acc(sycl::range<1>(64), cgh);" in t.text
    assert "k(f, item, *reinterpret_cast<float(*)[64]>(&helper_buf_acc[0]));" in t.text


def test_dynamic_shared_memory():
    t = T("__global__ void k(float *o, int n) { extern __shared__ float dyn[]; extern __shared__ int dyn2[];"
          " dyn[threadIdx.x] = 1; dyn2[0] = 2; o[0] = dyn[0]; }\n"
          "void h(float *o, int n, cudaStream_t s) { k<<<1, 64, n * sizeof(float), s>>>(o, n); }\n")
    assert "cu2sycl::smem_chunk* dyn_smem" in kernel_sig(t.text, "k")
    assert "float (&dyn)[] = *reinterpret_cast<float (*)[]>(cu2sycl::smem_base(dyn_smem));" in t.text
    assert "int (&dyn2)[] = *reinterpret_cast<int (*)[]>(cu2sycl::smem_base(dyn_smem));" in t.text
    assert "cu2sycl::dynamic_smem dyn_smem_acc(sycl::range<1>(((n * sizeof(float)) + 15) / 16), cgh);" in t.text
    assert "cu2sycl::submit(cu2sycl::stream(s), " in t.text
    assert "k(o, n, item, &dyn_smem_acc[0]);" in t.text


def test_dynamic_shared_in_device_function_propagates():
    t = T("__device__ float ld(int i) { extern __shared__ float d[]; return d[i]; }\n"
          "__global__ void k(float *o) { o[0] = ld(0); }\n"
          "void h(float *o) { k<<<1, 1, 64>>>(o); }\n")
    assert "float ld(int i, cu2sycl::smem_chunk* dyn_smem)" in t.text
    assert "o[0] = ld(0, dyn_smem);" in t.text
    assert "dyn_smem_acc(sycl::range<1>((64 + 15) / 16), cgh)" in t.text


def test_dynamic_shared_without_size_warns():
    t = T("__global__ void k(float *o) { extern __shared__ float d[]; o[0] = d[0]; }\nvoid h(float *o) { k<<<1, 1>>>(o); }\n")
    assert "DYN-SMEM-SIZE" in t.codes


def test_alias_defined_only_for_old_cuda_is_not_expanded():
    # ggml vendors/cuda.h: the compat aliases exist only before CUDA 11.2
    t = T("#if CUDART_VERSION < 11020\n#define cublasComputeType_t cudaDataType_t\n#endif\n"
          "#define gpuMemcpy cudaMemcpy\n"
          "struct S { static const cublasComputeType_t ct; };\n"
          "void f(void *d, const void *s) { gpuMemcpy(d, s, 4, cudaMemcpyDeviceToDevice); }\n")
    assert "static const cublasComputeType_t ct;" in t.text
    assert "gpuMemcpy(" not in t.text.split("cudaMemcpyDeviceToDevice")[0].split("void f")[1]
    # vendors/musa.h renames the same CUDA name unconditionally (only included for MUSA builds)
    res, _ = translate_sources({
        "musa.h": "#pragma once\n#define cublasComputeType_t cudaDataType_t\n#define CUBLAS_COMPUTE_32F CUDA_R_32F\n",
        "k.cu": "#include <cublas_v2.h>\nstruct S { static inline const cublasComputeType_t ct = CUBLAS_COMPUTE_32F; };\n",
    }, Options())
    k = next(r.text for r in res if r.path.name == "k.cu")
    assert "const cublasComputeType_t ct = CUBLAS_COMPUTE_32F;" in k


def test_launch_bounds_become_maxntid_and_minnctapersm():
    # ggml mmq.cuh: '__launch_bounds__(get_nthreads(type, J), get_occupancy(type, J))'
    t = T("template <int nt, int occ> __global__ void __launch_bounds__(nt, occ) k(float *y) { y[threadIdx.x] = 1; }\n"
          "__global__ void __launch_bounds__(256) k2(float *y) { y[threadIdx.x] = 2; }\n"
          "__global__ void k3(float *y) { y[threadIdx.x] = 3; }\n"
          "void h(float *y) { k<128, 2><<<4, 128>>>(y); k2<<<4, 256>>>(y); k3<<<1, 32>>>(y); }\n")
    # the bounds are a helper next to the kernel (evaluated in its scope); the
    # launch's tag reads it
    assert ("template <int nt, int occ>\nconstexpr cu2sycl::launch_bounds_t k_lb_() { return "
            "{CU2SYCL_DEVICE_VALUE((int)(nt), 1024), CU2SYCL_DEVICE_VALUE((int)(occ), 1)}; }") in t.text
    assert "constexpr cu2sycl::launch_bounds_t c2s_lb0_v_ = k_lb_<128, 2>();" in t.text
    assert ("struct c2s_lb0_ { static constexpr int c2s_threads() { return c2s_lb0_v_.nt; } "
            "static constexpr int c2s_blocks() { return c2s_lb0_v_.mb; } };") in t.text
    # .maxntid: a kernel property passed with the launch; .minnctapersm: an
    # attribute of the lambda's call operator (the kernel stays a lambda)
    assert ("cu2sycl::bounds<c2s_lb0_>(), [=] CU2SYCL_MIN_BLOCKS(c2s_lb0_::c2s_blocks()) "
            "(sycl::nd_item<1> item) __attribute__((always_inline)) {") in t.text
    assert "{CU2SYCL_DEVICE_VALUE((int)(256), 1024), CU2SYCL_DEVICE_VALUE((int)(1), 1)}" in t.text
    assert t.text.count("cu2sycl::bounds<") == 2          # k3 has no bounds
    assert "bounded" not in t.text
    assert "__launch_bounds__" not in t.text


def test_launch_bounds_named_in_the_kernels_namespace():
    # vLLM fp8 quant: '__launch_bounds__(kFp8QuantBlockSize)' names a constant of
    # the kernel's namespace; the launch outside it reads the helper
    t = T("namespace nn {\nconstexpr int kB = 256;\n"
          "template <typename P> __global__ __launch_bounds__(kB) void k(float *a) { a[0] = 0; }\n}\n"
          "struct P8 {};\nvoid h(float *a) { nn::k<P8><<<2, 256>>>(a); }\n")
    assert "c2s_lb0_v_ = nn::k_lb_<P8>();" in t.text
    assert "CU2SYCL_DEVICE_VALUE((kB)" not in t.text


def test_launch_bounds_helper_from_an_included_cu_file():
    # a driver that #includes the .cu file defining the kernel uses its helper
    res, _ = translate_sources({
        "k.cu": "namespace nn {\nconstexpr int kB = 256;\n__global__ __launch_bounds__(kB) void k(float *a) { a[0] = 0; }\n}\n",
        "main.cu": '#include "k.cu"\nvoid h(float *a) { nn::k<<<2, 256>>>(a); }\n'}, Options())
    text = "\n".join(r.text for r in res)
    assert "c2s_lb0_v_ = nn::k_lb_();" in text and "CU2SYCL_DEVICE_VALUE((kB)" not in text


def test_launch_bounds_of_a_launch_in_a_generic_lambda():
    # ggml concat.cu: 'auto launch_kernel = [&](auto dim) { k<T, dim><<<...>>>(...); }'.
    # A local class cannot name the lambda's parameter 'dim', so the helper is
    # called in the lambda's own scope and the tag reads the constexpr result.
    t = T("template <typename T, int dim> __global__ void __launch_bounds__(128) k(T *a) { a[dim] = 0; }\n"
          "template <typename T> void h(T *a) {\n"
          "  auto launch_kernel = [&](auto dim) { k<T, dim><<<1, 128>>>(a); };\n"
          "  launch_kernel(std::integral_constant<int, 0>{});\n}\n")
    assert "constexpr cu2sycl::launch_bounds_t c2s_lb0_v_ = k_lb_<T, dim>();" in t.text
    tag = t.text.split("struct c2s_lb0_ {", 1)[1].split("};", 1)[0]
    assert "dim" not in tag and "c2s_lb0_v_.nt" in tag


def test_launch_bounds_text_at_the_launch_when_the_helper_is_not_usable():
    # deduced template arguments: no helper call; the bounds text is substituted
    t = T("template <typename T> __global__ void __launch_bounds__(256) d(T *a) { a[0] = 0; }\n"
          "void h(int *a) { d<<<1, 32>>>(a); }\n")
    assert "CU2SYCL_DEVICE_VALUE((256), 1024)" in t.text and "d_lb_<" not in t.text


def test_pragma_above_if_annotates_the_else_loop():
    # ggml gated-delta-net-mma: '#pragma unroll' above '#ifdef HIP / for / #else / for'
    # applies to the loop that survives preprocessing: no second pragma for it
    t = T("__global__ void k(float *m, int ne) {\n#pragma unroll\n#ifdef GGML_USE_HIP\n"
          "  for (int i = 0; i < ne; ++i) {\n    m[i] = 0;\n  }\n#else\n"
          "  for (int i = 0; i < ne; ++i) {\n    m[i] = 1;\n  }\n"
          "#endif\n}\n")
    assert "#pragma unroll 4" not in t.text
    t = T("__global__ void k(float *m, int ne) {\n  for (int i = 0; i < ne; ++i) {\n    m[i] = 1;\n  }\n}\n")
    assert "#pragma unroll 4" in t.text            # the same loop without one is annotated


def test_use_fast_math_maps_float_math_to_intrinsics():
    src = ("__global__ void k(float *y, double *d) {\n"
           "  y[0] = expf(y[1]) + powf(y[2], 0.5f) + std::sqrt(y[3]) + sqrtf(y[4]) + logf(y[5]);\n"
           "  d[0] = exp(d[1]); }\n")
    fast = translate_sources({"k.cu": src}, Options(fast_math=True))[0][0].text
    assert "sycl::native::exp(y[1])" in fast and "sycl::native::powr(y[2], 0.5f)" in fast
    assert "sycl::native::sqrt(y[4])" in fast and "sycl::native::log(y[5])" in fast
    assert "std::sqrt(y[3])" in fast and "exp(d[1])" in fast        # double / overloaded: unchanged
    plain = translate_sources({"k.cu": src}, Options())[0][0].text
    assert "sycl::exp(y[1])" in plain and "native" not in plain


def test_shared_kernel_launched_from_other_tu_uses_group_local():
    res, diags = translate_sources({
        "k.cu": "__global__ void k(float *o) { __shared__ float t[8]; t[0] = 1; o[0] = t[0]; }\n",
        "main.cu": "__global__ void k(float *o);\nvoid h(float *o) { k<<<1, 8>>>(o); }\n",
    }, Options(shared="accessor"))
    kt = next(r.text for r in res if r.path.name == "k.cu")
    assert "group_local_memory_for_overwrite<float[8]>" in kt
    assert any(d.code == "SHM-GROUPLOCAL" for d in diags.items)


# ---------------------------------------------------------------------------
# dimensionality unification through device calls


def test_device_function_called_from_kernels_of_different_dims_unified():
    t = T("__device__ int lane_and_sync(int *s) { __syncthreads(); return threadIdx.x + s[0]; }\n"
          "__global__ void k1(int *o) { __shared__ int s[4]; o[0] = lane_and_sync(s); }\n"
          "__global__ void k2(int *o) { __shared__ int s[4]; o[threadIdx.y] = lane_and_sync(s); }\n"
          "void h(int *o) { k1<<<1, 32>>>(o); dim3 b(8, 4); k2<<<1, b>>>(o); }\n")
    assert "int lane_and_sync(int *s, const sycl::nd_item<2>& item)" in t.text
    assert "void k1(int *o, const sycl::nd_item<2>& item" in t.text
    assert "void k2(int *o, const sycl::nd_item<2>& item" in t.text
    assert nd(t.text) == [2, 2]
    assert "sycl::range<2>(1, 32)" in t.text


def test_independent_kernels_keep_own_dims():
    t = T("__global__ void a(int *o) { o[threadIdx.x] = 0; }\n__global__ void b(int *o) { o[threadIdx.y] = 0; }\n"
          "void h(int *o) { a<<<1, 32>>>(o); b<<<1, dim3(4, 4)>>>(o); }\n")
    assert "void a(int *o, const sycl::nd_item<1>& item)" in t.text
    assert "void b(int *o, const sycl::nd_item<2>& item)" in t.text


def test_device_prototype_gets_implicit_params():
    t = T("__device__ void dp(float *x);\n__global__ void k(float *x) { dp(x); }\n"
          "__device__ void dp(float *x) { x[threadIdx.x] = 0; __syncthreads(); }\n"
          "void h(float *x) { k<<<1, 32>>>(x); }\n")
    assert t.text.count("void dp(float *x, const sycl::nd_item<1>& item)") == 2
    assert "void k(float *x, const sycl::nd_item<1>& item) { dp(x, item); }" in t.text


def test_device_function_without_builtins_unchanged():
    t = T("__device__ float sq(float x) { return x * x; }\n__global__ void k(float *o) { o[0] = sq(o[0]); }\n"
          "void h(float *o) { k<<<1, 1>>>(o); }\n")
    assert "float sq(float x) { return x * x; }" in t.text
    assert "o[0] = sq(o[0]);" in t.text
    assert "k(o);" in t.text  # no nd_item needed at all


def test_host_device_queries_item_itself():
    # no implicit item parameter: host code calls it with its CUDA arguments
    t = T("__host__ __device__ int tid() { return threadIdx.x; }\n__global__ void k(int *o) { o[0] = tid(); }\n"
          "void h(int *o) { k<<<1, 1>>>(o); int x = tid(); }\n")
    assert "HD-IMPLICIT" not in t.codes
    n = t.norm()
    assert "int tid() { const sycl::nd_item<1> item = cu2sycl::this_nd_item<1>();" in t.text
    assert "o[0] = tid();" in n and "int x = tid();" in n


def test_host_device_item_via_callee_and_macro_qualifier():
    t = T("#define HD __host__ __device__\n"
          "__device__ int lane() { return threadIdx.x; }\n"
          "HD int twice() { return 2 * lane(); }\n"
          "__device__ int outer() { return twice() + 1; }\n"
          "__global__ void k(int *o) { o[0] = outer(); }\nvoid h(int *o) { k<<<1, 1>>>(o); }\n")
    n = t.norm()
    assert "int lane(const sycl::nd_item<1>& item)" in n
    # (the pure-qualifier alias macro is expanded at its uses)
    assert "int twice() { const sycl::nd_item<1> item = cu2sycl::this_nd_item<1>(); return 2 * lane(item); }" in n
    # the HD function does not spread the item to its callers
    assert "int outer() { return twice() + 1; }" in n


def test_host_device_item_free_unifies_kernel_dims():
    # get_nd_item<D> must match the kernel: both kernels reaching 'tid' get D = 3
    t = T("__host__ __device__ int tid() { return threadIdx.x + threadIdx.y; }\n"
          "__global__ void k1(int *o) { o[0] = tid(); }\n"
          "__global__ void k3(int *o) { o[blockIdx.z] = tid(); }\n"
          "__global__ void other(int *o) { o[threadIdx.x] = 0; }\n"
          "void h(int *o) { k1<<<1, 4>>>(o); k3<<<dim3(1, 1, 2), dim3(2, 2)>>>(o); other<<<1, 4>>>(o); }\n")
    assert "cu2sycl::this_nd_item<3>()" in t.text
    assert "sycl::nd_range<3>(sycl::range<3>(1, 1, 1) * sycl::range<3>(1, 1, 4)" in t.text   # k1
    assert "void other(int *o, const sycl::nd_item<1>& item)" in t.text


def test_host_device_without_device_state_untouched():
    # same name, one overload uses the item: the other gets no query (it may be constexpr)
    t = T("__host__ __device__ constexpr int pick(int a, int b) { return a > b ? a : b; }\n"
          "__host__ __device__ float pick(float a) { return a + blockIdx.x; }\n"
          "__global__ void k(float *o) { o[0] = pick(1.f) + pick(1, 2); }\nvoid h(float *o) { k<<<1, 1>>>(o); }\n")
    assert "constexpr int pick(int a, int b) { return a > b ? a : b; }" in t.text
    assert "float pick(float a) { const sycl::nd_item<1> item = cu2sycl::this_nd_item<1>();" in t.text


def test_host_device_with_shared_memory_param_still_warns():
    t = T("__device__ int table[4];\n__host__ __device__ int get(int i) { return table[i]; }\n"
          "__global__ void k(int *o) { o[0] = get(threadIdx.x); }\nvoid h(int *o) { k<<<1, 1>>>(o); }\n")
    assert "HD-IMPLICIT" in t.codes


# ---------------------------------------------------------------------------
# macros


def test_macros_with_device_builtins_translated():
    t = T("#define TID (threadIdx.x + blockIdx.x * blockDim.x)\n#define SYNC() __syncthreads()\n"
          "__global__ void k(int *a) { a[TID] = 1; SYNC(); }\nvoid h(int *a) { k<<<1, 1>>>(a); }\n")
    assert "#define SYNC() sycl::group_barrier(item.get_group())" in t.text
    assert "item.get_local_id(2)" in t.text  # macros assume a 3-D item
    assert "void k(int *a, const sycl::nd_item<3>& item)" in t.text
    assert nd(t.text) == [3]


def test_macro_continuation_lines_translated():
    t = T("#define LOAD(dst, src) \\\n  dst[threadIdx.x] = src[threadIdx.x]; \\\n  __syncthreads()\n"
          "__global__ void k(int *a, int *b) { LOAD(a, b); }\nvoid h(int *a) { k<<<1, 1>>>(a, a); }\n")
    assert "threadIdx" not in t.text and "__syncthreads" not in t.text
    assert "\\\n" in t.text
    assert "sycl::group_barrier(item.get_group())" in t.text


def test_error_check_macro():
    src = """#define CUDA_CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \\
  fprintf(stderr, "%s\\n", cudaGetErrorString(e)); exit(1); } } while (0)
void h(float **pp, int n) { float *d; CUDA_CHECK(cudaMalloc(&d, n * sizeof(float))); CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaGetLastError()); }
"""
    t = T(src)
    assert "int e = (call); if (e != 0)" in t.text
    assert "cu2sycl::error_string(e)" in t.text
    assert "CUDA_CHECK(cu2sycl::malloc_device(&d, n * sizeof(float), q));" in t.text
    assert "CUDA_CHECK((cu2sycl::device_synchronize(), 0));" in t.text
    assert "CUDA_CHECK(cu2sycl::get_last_error());" in t.text
    assert "sycl::queue& q = cu2sycl::default_queue();" in t.text


def test_unrelated_macro_untouched():
    src = "#define SQ(x) ((x) * (x))\n#define N 256\n"
    assert T(src).text.endswith(src)


# ---------------------------------------------------------------------------
# atomics


def test_atomics_shared_vs_global():
    t = T("__global__ void k(int *g, float *d, double *dd) {\n"
          "  __shared__ int s; __shared__ unsigned c[2];\n"
          "  atomicAdd(&s, 1); atomicAdd(&c[1], 1u); atomicMax(&c[0], 3u);\n"
          "  atomicAdd(g, s); atomicAdd(&d[threadIdx.x], 1.0f); atomicAdd(dd, 1.0);\n"
          "  atomicCAS(g, 0, 1); atomicExch(g, 2); atomicInc((unsigned*)g, 10u); atomicDec((unsigned*)g, 10u);\n"
          "  atomicSub(g, 1); atomicMin(g, 1); atomicAnd(g, 1); atomicOr(g, 1); atomicXor(g, 1);\n"
          "}\nvoid h(int *g, float *d, double *dd) { k<<<1, 32>>>(g, d, dd); }\n")
    L = "sycl::access::address_space::local_space, sycl::memory_scope::work_group"
    assert f"cu2sycl::atomic_add<{L}>(&s, 1);" in t.text
    assert f"cu2sycl::atomic_add<{L}>(&c[1], 1u);" in t.text
    assert f"cu2sycl::atomic_max<{L}>(&c[0], 3u);" in t.text
    assert "cu2sycl::atomic_add(g, s);" in t.text
    assert "cu2sycl::atomic_add(&d[unsigned(item.get_local_id(0))], 1.0f);" in t.text
    assert "cu2sycl::atomic_add(dd, 1.0);" in t.text
    for n in ("cas", "exch", "inc", "dec", "sub", "min", "and", "or", "xor"):
        assert f"cu2sycl::atomic_{n}(" in t.text
    assert "atomicAdd" not in t.text


def test_atomics_on_hoisted_shared_from_callee_are_local():
    t = T("__device__ void bump() { __shared__ int cnt; atomicAdd(&cnt, 1); }\n"
          "__global__ void k(int *o) { bump(); }\nvoid h(int *o) { k<<<1, 1>>>(o); }\n")
    assert "cu2sycl::atomic_add<sycl::access::address_space::local_space, sycl::memory_scope::work_group>(&cnt, 1);" in t.text


def test_scoped_atomics():
    t = T("__global__ void k(int *g) { atomicAdd_block(g, 1); atomicAdd_system(g, 1); }\nvoid h(int *g) { k<<<1,1>>>(g); }\n")
    assert "cu2sycl::atomic_add<sycl::access::address_space::generic_space, sycl::memory_scope::work_group>(g, 1);" in t.text
    assert "cu2sycl::atomic_add<sycl::access::address_space::generic_space, sycl::memory_scope::system>(g, 1);" in t.text


# ---------------------------------------------------------------------------
# intrinsics / math


def test_ldg_address_of_element():
    t = T("__global__ void k(const float *a, float *o, int i) { o[0] = __ldg(&a[i]) + __ldg(a + i) + __ldg(&a[i + 1]); }\n"
          "void h(const float *a, float *o) { k<<<1,1>>>(a, o, 0); }\n")
    assert "o[0] = cu2sycl::ldg(&a[i]) + cu2sycl::ldg(a + i) + cu2sycl::ldg(&a[i + 1]);" in t.text


def test_min_max_device_and_host():
    t = T("__global__ void k(int *o) { o[0] = min(threadIdx.x, 3) + max(o[1], 2); }\n"
          "void h(int *o, int a, int b) { int m = min(a, b) + max(a, b); k<<<1,1>>>(o); std::min(a, b); }\n")
    assert "cu2sycl::min(unsigned(item.get_local_id(0)), 3) + cu2sycl::max(o[1], 2)" in t.text
    assert "int m = cu2sycl::min(a, b) + cu2sycl::max(a, b);" in t.text
    assert "std::min(a, b);" in t.text


def test_intrinsics_table():
    t = T("__global__ void k(float *o, unsigned u) { o[0] = rsqrtf(o[1]) + __expf(o[2]) + __fdividef(o[3], 2.0f)"
          " + __popc(u) + __clz(u) + __float_as_int(o[4]) + __saturatef(o[5]); }\n"
          "void h(float *o) { k<<<1,1>>>(o, 1u); }\n")
    assert t.has("sycl::rsqrt(o[1])", "sycl::native::exp(o[2])", "sycl::native::divide(o[3], 2.0f)",
                 "sycl::popcount(u)", "sycl::clz(u)", "sycl::bit_cast<int>(static_cast<float>(o[4]))",
                 "sycl::clamp(o[5], 0.0f, 1.0f)")


def test_device_printf():
    t = T('__global__ void k() { printf("%d\\n", threadIdx.x); }\nvoid h() { k<<<1,1>>>(); }\n')
    assert "sycl::ext::oneapi::experimental::printf(" in t.text


# ---------------------------------------------------------------------------
# warp operations


def test_faithful_shuffles():
    t = T("__global__ void k(float *o) { float v = o[threadIdx.x];\n"
          " v += __shfl_down_sync(0xffffffff, v, 1); v += __shfl_up_sync(0xffffffff, v, 2);\n"
          " v += __shfl_sync(0xffffffff, v, 0); v += __shfl_xor_sync(0xffffffff, v, 4); o[0] = v; }\n"
          "void h(float *o) { k<<<1, 32>>>(o); }\n")
    sg = "item.get_sub_group()"
    assert f"cu2sycl::shfl_down({sg}, v, 1)" in t.text
    assert f"cu2sycl::shfl_up({sg}, v, 2)" in t.text
    assert f"cu2sycl::shfl({sg}, v, 0)" in t.text
    assert f"sycl::permute_group_by_xor({sg}, v, 4)" in t.text
    assert "[[sycl::reqd_sub_group_size(32)]]" in t.text


def test_fast_shuffles():
    t = T("__global__ void k(float *o) { float v = o[0]; v += __shfl_down_sync(0xffffffff, v, 1);"
          " v += __shfl_up_sync(0xffffffff, v, 1); v += __shfl_sync(0xffffffff, v, 0); o[0] = v; }\n"
          "void h(float *o) { k<<<1, 32>>>(o); }\n", warp="fast")
    assert t.has("sycl::shift_group_left(item.get_sub_group(), v, 1)",
                 "sycl::shift_group_right(item.get_sub_group(), v, 1)",
                 "sycl::select_from_group(item.get_sub_group(), v, 0)")
    assert "cu2sycl::shfl" not in t.text


def test_shuffle_with_width_always_faithful():
    for warp in ("faithful", "fast"):
        t = T("__global__ void k(float *o) { o[0] = __shfl_down_sync(0xffffffff, o[0], 1, 16)"
              " + __shfl_xor_sync(0xffffffff, o[1], 1, 16); }\nvoid h(float *o) { k<<<1, 32>>>(o); }\n", warp=warp)
        assert "cu2sycl::shfl_down(item.get_sub_group(), o[0], 1, 16)" in t.text
        assert "cu2sycl::shfl_xor(item.get_sub_group(), o[1], 1, 16)" in t.text


def test_width_32_or_warpsize_drops_width():
    t = T("__global__ void k(float *o) { o[0] = __shfl_down_sync(0xffffffff, o[0], 1, 32) + __shfl_down_sync(0xffffffff, o[1], 1, warpSize); }\n"
          "void h(float *o) { k<<<1, 32>>>(o); }\n")
    assert "cu2sycl::shfl_down(item.get_sub_group(), o[0], 1)" in t.text
    assert "cu2sycl::shfl_down(item.get_sub_group(), o[1], 1)" in t.text


def test_legacy_shfl_down_with_width():
    t = T("__global__ void k(float *o) { o[0] = __shfl_down(o[0], 1, 16) + __shfl(o[1], 3) + __shfl_xor(o[2], 1); }\n"
          "void h(float *o) { k<<<1, 32>>>(o); }\n")
    assert "cu2sycl::shfl_down(item.get_sub_group(), o[0], 1, 16)" in t.text
    assert "cu2sycl::shfl(item.get_sub_group(), o[1], 3)" in t.text
    assert "sycl::permute_group_by_xor(item.get_sub_group(), o[2], 1)" in t.text
    assert "LEGACY-SHFL" in t.codes


def test_votes():
    t = T("__global__ void k(unsigned *o) { o[0] = __ballot_sync(0xffffffff, o[1] > 0) + __any_sync(0xffffffff, o[2])"
          " + __all_sync(0xffffffff, o[3]) + __activemask(); __syncwarp(); }\nvoid h(unsigned *o) { k<<<1, 32>>>(o); }\n")
    assert t.has("cu2sycl::ballot(item.get_sub_group(), o[1] > 0)",
                 "sycl::any_of_group(item.get_sub_group(), o[2])",
                 "sycl::all_of_group(item.get_sub_group(), o[3])",
                 "cu2sycl::activemask()", "sycl::group_barrier(item.get_sub_group())")
    assert "ACTIVEMASK" not in t.codes                      # the hardware mask on NVIDIA


def test_partial_mask_is_honoured():
    t = T("__global__ void k(int *o, unsigned m) { o[0] = __shfl_sync(0x0000ffff, o[0], 0);\n"
          " if (threadIdx.x < 16) { __syncwarp(m); o[1] = __ballot_sync(m, o[1] > 0) + __shfl_up_sync(m, o[2], 1, 16); } }\n"
          "void h(int *o) { k<<<1, 32>>>(o, 0xffffu); }\n")
    assert "PARTIAL-MASK" not in t.codes
    assert t.has("cu2sycl::shfl_m(item.get_sub_group(), 0x0000ffff, o[0], 0)",
                 "cu2sycl::syncwarp_m(item.get_sub_group(), m)", "cu2sycl::ballot_m(item.get_sub_group(), m, o[1] > 0)",
                 "cu2sycl::shfl_up_m(item.get_sub_group(), m, o[2], 1, 16)")


def test_partial_mask_reduction_still_warns():
    t = T("__global__ void k(int *o) { o[0] = __reduce_add_sync(0x0000ffff, o[0]); }\nvoid h(int *o) { k<<<1, 32>>>(o); }\n")
    assert "PARTIAL-MASK" in t.codes


def test_warpsize_constant():
    t = T("__global__ void k(int *o) { o[0] = warpSize; o[threadIdx.x / warpSize] = 1; }\nvoid h(int *o) { k<<<1, 32>>>(o); }\n")
    assert "o[0] = 32;" in t.text and "unsigned(item.get_local_id(0)) / 32" in t.text
    assert "warpSize" not in t.text


def test_reqd_sub_group_size_propagates_from_callee():
    t = T("__device__ int ws(int v) { return __shfl_down_sync(0xffffffff, v, 1); }\n"
          "__global__ void a(int *o) { o[0] = ws(o[0]); }\n__global__ void b(int *o) { o[0] = 1; }\n"
          "void h(int *o) { a<<<1, 32>>>(o); b<<<1, 32>>>(o); }\n")
    assert t.text.count("[[sycl::reqd_sub_group_size(32)]]") == 1


# ---------------------------------------------------------------------------
# __constant__ / __device__ symbols


def test_constant_and_device_symbols():
    t = T("__constant__ float coef[4] = {1, 2, 3, 4};\n__constant__ int scale = 3;\n__device__ unsigned counter;\n"
          "__device__ int tab[2][3];\n"
          "__device__ float w(int i) { return coef[i] * scale; }\n"
          "__global__ void k(float *o) { o[threadIdx.x] = w(threadIdx.x); atomicAdd(&counter, 1u); tab[0][0] = 1; }\n"
          "void h(float *o) { k<<<1, 4>>>(o); }\n")
    assert "cu2sycl::symbol<float[4]> coef{{1, 2, 3, 4}};" in t.text
    assert "cu2sycl::symbol<int> scale{3};" in t.text
    assert "cu2sycl::symbol<unsigned> counter;" in t.text
    assert "cu2sycl::symbol<int[2][3]> tab;" in t.text
    assert "float w(int i, float (&coef)[4], int& scale)" in t.text
    sig = kernel_sig(t.text, "k")
    for p in ("float (&coef)[4]", "int& scale", "unsigned& counter", "int (&tab)[2][3]"):
        assert p in sig
    assert "auto* coef_ptr = coef.ptr();" in t.text and "*coef_ptr" in t.text
    assert "cu2sycl::atomic_add(&counter, 1u);" in t.text


def test_memcpy_to_from_symbol():
    t = T("__constant__ float c[4];\n__device__ int z;\nvoid h(float *hp, int *zp, cudaStream_t s) {\n"
          " cudaMemcpyToSymbol(c, hp, sizeof(float) * 4);\n cudaMemcpyToSymbol(c, hp, 4, 8);\n"
          " cudaMemcpyFromSymbol(zp, z, sizeof(int));\n"
          " cudaMemcpyToSymbolAsync(c, hp, 4, 0, cudaMemcpyHostToDevice, s);\n}\n")
    assert "cu2sycl::memcpy_to_symbol(c, hp, sizeof(float) * 4);" in t.text
    assert "cu2sycl::memcpy_to_symbol(c, hp, 4, 8);" in t.text
    assert "cu2sycl::memcpy_from_symbol(zp, z, sizeof(int));" in t.text
    assert "cu2sycl::memcpy_to_symbol(c, hp, 4, 0, s, false);" in t.text


def test_variable_template_symbols():
    t = T("#define N 8\ntemplate <typename T>\n__constant__ T mask[N];\n"
          "template <typename T>\n__global__ void k(const T *in, T *out) { out[threadIdx.x] = in[0] * mask<T>[threadIdx.x]; }\n"
          "__global__ void m(float *o) { o[0] = mask<float>[0] + mask<int>[1]; }\n"
          "template <typename T> void h(const T *i, T *o, const T *hm) {\n"
          " cudaMemcpyToSymbol(mask<T>, hm, N * sizeof(T));\n k<<<1, N>>>(i, o);\n k<T><<<1, N>>>(i, o);\n}\n"
          "void g(float *o) { m<<<1, 1>>>(o); }\n")
    code = code_only(t.text)
    assert "template <typename T> cu2sycl::symbol<T[N]> mask;" in code
    # one parameter per instantiation, template arguments dropped in device code
    assert "T (&mask_T_)[N]" in kernel_sig(code, "k")
    assert "in[0] * mask_T_[" in code and "mask<T>[" not in code.split("cu2sycl_vt_t")[0]
    sig_m = kernel_sig(code, "m")
    assert "float (&mask_float_)[N]" in sig_m and "int (&mask_int_)[N]" in sig_m
    assert "auto* mask_float__ptr = mask<float>.ptr();" in code
    # deduced and explicit launches resolve 'mask<T>' like the kernel call does
    assert "static auto* mask_T__ptr() { return mask<T>.ptr(); }" in code
    assert "decltype(k__cu2sycl_vt(i, o))::mask_T__ptr()" in code
    assert "decltype(k__cu2sycl_vt<T>(i, o))::mask_T__ptr()" in code
    assert "cu2sycl::memcpy_to_symbol(mask<T>, hm, N * sizeof(T));" in code
    assert not t.codes


def test_managed_global_is_shared_usm_symbol():
    t = T("__managed__ int m;\n__managed__ int a[4];\n"
          "__global__ void k(int n) { m += n; a[0] = n; }\n"
          "int main() { m = 0; k<<<1, 1>>>(m); cudaDeviceSynchronize();\n"
          "  cudaMemcpyToSymbol(m, &m, sizeof(int)); int *p = &a[1]; return m + a[0] + *p; }\n"
          "int f(int m) { return m; }\n")
    assert "MANAGED-GLOBAL" in t.codes and "cu2sycl::symbol<int, true> m;" in t.text
    assert "(*m.ptr()) = 0;" in t.text and "auto n_arg = (*m.ptr());" in t.text
    assert "memcpy_to_symbol(m, &(*m.ptr())" in t.text
    assert "&(*a.ptr())[1]" in t.text and "return (*m.ptr()) + (*a.ptr())[0]" in t.text
    assert "int f(int m) { return m; }" in t.text            # a parameter of the same name


def test_local_shadowing_symbol_not_threaded():
    t = T("__device__ int val;\n__global__ void k(int *o, int val) { o[0] = val; }\nvoid h(int *o) { k<<<1,1>>>(o, 2); }\n")
    assert "int& val" not in kernel_sig(t.text, "k")


# ---------------------------------------------------------------------------
# host API mapping


def test_cuda_malloc_forms():
    t = T("struct B { float *ptr; };\nvoid h(int n) {\n float *a, *b, *c; int *m; double *hd; void *v; B buf; size_t bytes = n * 4;\n"
          " cudaMalloc(&a, n * sizeof(float));\n cudaMalloc((void**)&b, sizeof(float) * n);\n"
          " cudaMalloc(reinterpret_cast<void**>(&c), bytes);\n cudaMallocManaged(&m, n * sizeof(int));\n"
          " cudaMallocHost((void**)&hd, n * sizeof(double));\n cudaMalloc(&v, 64);\n cudaMalloc(&buf.ptr, 16);\n"
          " cudaFree(a); cudaFreeHost(hd);\n}\n")
    # cu2sycl::malloc_* keep cudaMalloc's signature and status (2 when the allocation fails)
    assert "cu2sycl::malloc_device(&a, n * sizeof(float), q);" in t.text
    assert "cu2sycl::malloc_device((void**)&b, sizeof(float) * n, q);" in t.text
    assert "cu2sycl::malloc_device(reinterpret_cast<void**>(&c), bytes, q);" in t.text
    assert "cu2sycl::malloc_shared(&m, n * sizeof(int), q);" in t.text
    assert "cu2sycl::malloc_host((void**)&hd, n * sizeof(double), q);" in t.text
    assert "cu2sycl::malloc_device(&v, 64, q);" in t.text
    assert "cu2sycl::malloc_device(&buf.ptr, 16, q);" in t.text
    assert "cu2sycl::usm_free(a, q);" in t.text and "cu2sycl::usm_free(hd, q);" in t.text
    assert t.text.count("sycl::queue& q = cu2sycl::default_queue();") == 1


def test_queue_name_avoids_clash():
    t = T("void h(int q) { float *a; cudaMalloc(&a, 4); }\n")
    assert "sycl::queue& q_ = cu2sycl::default_queue();" in t.text
    assert "cu2sycl::malloc_device(&a, 4, q_)" in t.text


def test_memcpy_memset():
    t = T("void h(float *d, float *hp, cudaStream_t s) {\n cudaMemcpy(d, hp, 16, cudaMemcpyHostToDevice);\n"
          " cudaMemcpyAsync(d, hp, 16, cudaMemcpyHostToDevice, s);\n cudaMemcpyAsync(d, hp, 16, cudaMemcpyHostToDevice);\n"
          " cudaMemset(d, 0, 16);\n cudaMemsetAsync(d, 0, 16, s);\n}\n")
    assert "q.memcpy(d, hp, 16).wait();" in t.text
    assert "cu2sycl::memcpy(cu2sycl::stream(s), d, hp, 16);" in t.text
    assert "cu2sycl::memcpy(q, d, hp, 16);" in t.text
    assert "q.memset(d, 0, 16).wait();" in t.text
    assert "cu2sycl::memset(cu2sycl::stream(s), d, 0, 16);" in t.text


def test_api_in_expression_returns_status():
    t = T("int h(float *d) { cudaError_t e = cudaMemcpy(d, d, 4, cudaMemcpyDefault);\n"
          " if (cudaDeviceSynchronize() != cudaSuccess) return 1; return e; }\n")
    assert "int e = (cu2sycl::memcpy_auto(q, d, d, 4), 0);" in t.text
    assert "if ((cu2sycl::device_synchronize(), 0) != 0) return 1;" in t.text


def test_streams_and_events():
    t = T("void h() { cudaStream_t s; cudaStreamCreate(&s); cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreateWithFlags(&b, cudaEventDisableTiming);\n"
          " cudaEventRecord(a); cudaEventRecord(b, s); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b);\n"
          " cudaStreamWaitEvent(s, a, 0); cudaStreamSynchronize(s); cudaStreamSynchronize(0); cudaEventDestroy(a); cudaStreamDestroy(s);\n"
          " if (cudaEventQuery(b) == cudaSuccess) {} }\n")
    assert t.has("s = cu2sycl::stream_create();", "a = cu2sycl::event_create();", "b = cu2sycl::event_create();",
                 "cu2sycl::event_record(a);", "cu2sycl::event_record(b, s);", "cu2sycl::event_synchronize(b);",
                 "ms = cu2sycl::event_elapsed_ms(a, b);", "cu2sycl::stream_wait_event(s, a);",
                 "cu2sycl::stream(s).wait();", "cu2sycl::legacy(q).wait();", "cu2sycl::event_destroy(a);",
                 "cu2sycl::stream_destroy(s);", "(cu2sycl::event_query(b) ? 0 : 600) == 0")


def test_device_queries():
    t = T("void h() { int n, d, v; cudaGetDeviceCount(&n); cudaSetDevice(0); cudaGetDevice(&d); cudaDeviceProp p;"
          " cudaGetDeviceProperties(&p, 0); cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, 0); }\n")
    assert t.has("n = cu2sycl::device_count();", "cu2sycl::set_device(0);", "d = cu2sycl::get_device();",
                 "p = cu2sycl::device_properties(0);", "cu2sycl::device_attribute(&v, 0, [](const cu2sycl::device_prop &p_) { return (int)(p_.multiProcessorCount); });")


def test_noop_and_unknown_apis():
    t = T("void h() { cudaDeviceReset(); cudaFuncSetCacheConfig(0, 0); cudaFooBar(1); }\n")
    assert "cudaDeviceReset" not in t.text
    assert "NOOP" in t.codes
    assert "UNSUPPORTED-API" in t.codes and "cudaFooBar(1);" in t.text
    assert "review the following translation diagnostics" in t.text


def test_no_comments_option():
    t = T("void h() { cudaFooBar(1); }\n", comments=False)
    assert "cu2sycl: review" not in t.text


# ---------------------------------------------------------------------------
# launches


def test_launch_with_stream_and_dynamic_smem():
    t = T("__global__ void k(float *o) { extern __shared__ float d[]; o[0] = d[0]; }\n"
          "void h(float *o, cudaStream_t st) { k<<<4, 128, 256, st>>>(o); k<<<4, 128, 0, 0>>>(o); }\n")
    assert "cu2sycl::submit(cu2sycl::stream(st), [&](sycl::handler& cgh) {" in t.text
    assert "dyn_smem_acc(sycl::range<1>((256 + 15) / 16), cgh)" in t.text
    assert "cu2sycl::submit(q, " in t.text
    assert "dyn_smem_acc(sycl::range<1>((0 + 15) / 16), cgh)" in t.text


def test_default_stream_spellings():
    for s in ("0", "NULL", "nullptr", "cudaStreamDefault", "cudaStreamLegacy"):
        t = T(f"__global__ void k(int *o) {{ o[0] = 1; }}\nvoid h(int *o) {{ k<<<1, 1, 0, {s}>>>(o); }}\n")
        assert "cu2sycl::launch(q," in t.text, s
        assert "cu2sycl::stream(" not in t.text, s


def test_launch_in_if_without_braces_and_else():
    t = T("__global__ void k(int *o, int n) { o[0] = n; }\nint f();\n"
          "void h(int *o, bool c) { if (c) k<<<1, 32>>>(o, f()); else k<<<1, 1>>>(o, 2); }\n")
    assert "auto n_arg = f();" in t.text
    n = t.norm()
    # the hoisting block must stay a single statement in the if-branch
    assert re.search(r"if \(c\) \{ .*?\} else cu2sycl::launch\(q,", n), t.text


def test_launch_in_for_and_lambda():
    t = T("__global__ void k(int *o) { o[threadIdx.x] = 1; }\n"
          "void h(int *o) { for (int i = 0; i < 3; ++i) k<<<1, 32>>>(o); auto f = [&]() { k<<<1, 32>>>(o); }; f(); }\n")
    assert t.text.count("cu2sycl::launch(q,") == 2
    assert "for (int i = 0; i < 3; ++i) cu2sycl::launch(q," in t.text
    assert "auto f = [&]() { cu2sycl::launch(q," in t.text
    assert "<<<" not in t.text


def test_launch_in_lambda_at_namespace_scope_uses_default_queue():
    t = T("__global__ void k(int *o) { o[0] = 1; }\nauto g = [](int *o) { k<<<1, 1>>>(o); };\n")
    # no enclosing named function body: launch must still be translated
    assert "<<<" not in t.text


def test_launch_args_needing_hoisting():
    t = T("__global__ void k(float *o, int n) { o[0] = n; }\nstruct P { float *ptr; int n; int get() const { return n; } };\n"
          "int get_n();\nvoid h(float *o, P p) { k<<<get_n(), 128>>>(o, get_n()); k<<<1, 1>>>(p.ptr, p.n); k<<<1, 1>>>(o, p.get()); }\n")
    assert "auto n_arg = get_n();" in t.text
    assert "k(o, n_arg" in t.text
    # members are copied out first: '[=]' on 'p.ptr' would capture all of 'p'
    assert "auto o_arg = p.ptr;" in t.text and "k(o_arg, n_arg" in t.text
    assert re.search(r"auto n_arg = p\.get\(\);", t.text)


def test_launch_global_variable_arg_is_hoisted():
    t = T("int g_n = 4;\n__global__ void k(int n) { }\nvoid h() { k<<<1, 1>>>(g_n); }\n")
    assert "auto n_arg = g_n;" in t.text and "k(n_arg" in t.text


def test_launch_constant_macro_args_stay_literal():
    # constant macros reach the kernel as literals (foldable), other names are hoisted
    t = T("#define MOD 17\n#define TWO_MOD (2 * MOD + 1u)\n#define CALL f()\nint f();\nint g_n = 4;\n"
          "__global__ void k(int a, unsigned b, int c, int d) { }\n"
          "void h() { k<<<1, 1>>>(MOD, TWO_MOD, CALL, g_n); }\n")
    assert "k(MOD, TWO_MOD, c_arg, d_arg" in t.text
    assert "auto c_arg = CALL;" in t.text and "auto d_arg = g_n;" in t.text


def test_launch_config_with_call_hoisted_for_multi_dim():
    t = T("__global__ void k(int *o) { o[threadIdx.y] = 0; }\nint f();\nvoid h(int *o) { k<<<dim3(f(), 2), dim3(8, 8)>>>(o); }\n")
    assert "const dim3 grid_(f(), 2);" in t.text
    assert "sycl::range<2>(grid_.y, grid_.x)" in t.text


def test_kernels_in_namespace_and_static_member():
    t = T("namespace ns { __global__ void nk(int *a) { a[threadIdx.x] = 0; } }\n"
          "struct S { static __global__ void sk(int *a); };\n__global__ void S::sk(int *a) { a[blockIdx.x] = 1; }\n"
          "void h(int *a) { ns::nk<<<1, 32>>>(a); S::sk<<<4, 1>>>(a); }\n")
    assert "namespace ns { __attribute__((always_inline)) void nk(int *a, const sycl::nd_item<1>& item)" in t.text
    assert "static __attribute__((always_inline)) void sk(int *a, const sycl::nd_item<1>& item);" in t.text
    assert "__attribute__((always_inline)) void S::sk(int *a, const sycl::nd_item<1>& item)" in t.text
    assert "ns::nk(a, item);" in t.text and "S::sk(a, item);" in t.text


def test_template_kernel_launch_keeps_template_args():
    t = T("template <typename T, int N> __global__ void k(T *a) { a[threadIdx.x] = N; }\n"
          "void h(float *a) { k<float, 4><<<1, 32>>>(a); }\n")
    assert "k<float, 4>(a, item);" in t.text


def test_launch_without_config_errors():
    t = T("__global__ void k() {}\nvoid h() { k<<<1>>>(); }\n")
    assert "LAUNCH-CONFIG" in t.codes


def test_unknown_kernel_warns():
    t = T("void h(int *a) { mystery<<<1, 1>>>(a); }\n")
    assert "UNKNOWN-KERNEL" in t.codes
    assert "mystery(a" in t.text


def test_dynamic_parallelism_errors():
    t = T("__global__ void child() {}\n__global__ void parent() { child<<<1, 1>>>(); }\nvoid h() { parent<<<1,1>>>(); }\n")
    assert "DYN-PARALLELISM" in t.codes


def test_kernel_with_no_params_gets_only_implicits():
    t = T("__global__ void k() { int x = threadIdx.x; (void)x; }\nvoid h() { k<<<1, 1>>>(); }\n")
    assert "void k(const sycl::nd_item<1>& item)" in t.text
    assert "k(item);" in t.text
    t2 = T("__global__ void k(void) { int x = threadIdx.x; (void)x; }\nvoid h() { k<<<1, 1>>>(); }\n")
    assert "void k(const sycl::nd_item<1>& item)" in t2.text


def test_default_args_implicit_before_defaults():
    t = T("__global__ void k(int *o, int n = 3) { o[threadIdx.x] = n; }\n"
          "void h(int *o) { k<<<1, 1>>>(o, 3); k<<<1, 1>>>(o); }\n")
    assert "void k(int *o, const sycl::nd_item<1>& item, int n = 3)" in t.text
    assert "k(o, item, 3);" in t.text and "k(o, item);" in t.text


def test_default_args_device_call():
    t = T("__device__ float g(float v, int w = 32);\n"
          "__device__ float g(float v, int w) { return v + threadIdx.x + w; }\n"
          "__global__ void k(float *p) { p[0] = g(p[1]); p[1] = g(p[1], 16); }\n")
    assert "float g(float v, const sycl::nd_item<1>& item, int w = 32);" in t.text
    assert "g(p[1], item)" in t.text and "g(p[1], item, 16)" in t.text


# ---------------------------------------------------------------------------
# whole-corpus smoke: no CUDA left over, no errors


@pytest.mark.parametrize("path", CORPUS, ids=[p.parent.name for p in CORPUS])
def test_corpus_translates_cleanly(path):
    t = T(path.read_text(encoding="utf-8"), name=path.name)
    assert not [d for d in t.diags.items if d.level == "error"], t.diags.items
    body = code_only(t.text)
    for tok in ("<<<", ">>>", "__global__", "__shared__", "__syncthreads", "threadIdx", "blockIdx",
                "cudaMalloc(", "cudaMemcpy(", "__constant__"):
        assert tok not in body, tok
    assert body.count("{") == body.count("}")
    assert body.count("(") == body.count(")")


def test_translation_is_deterministic():
    src = (ROOT / "bench" / "kernels" / "reduction" / "reduction.cu").read_text(encoding="utf-8")
    assert T(src).text == T(src).text


def test_cli_stdout_and_outdir(tmp_path):
    src = tmp_path / "k.cu"
    src.write_text("__global__ void k(int *a) { a[threadIdx.x] = 0; }\nvoid h(int *a) { k<<<1, 1>>>(a); }\n")
    env_path = str(ROOT / "src")
    import os
    env = dict(os.environ, PYTHONPATH=env_path)
    r = subprocess.run([sys.executable, "-m", "cu2sycl", str(src), "--stdout", "-q"], capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "sycl::nd_item<1>" in r.stdout
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-m", "cu2sycl", str(src), "-o", str(out), "-q",
                        "--report", str(tmp_path / "rep.json")], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert (out / "k.cpp").is_file()
    assert (out / "include" / "cu2sycl" / "runtime.hpp").is_file()
    assert (tmp_path / "rep.json").is_file()


def test_cli_error_exit_code(tmp_path):
    import os
    src = tmp_path / "k.cu"
    src.write_text("__global__ void k() {}\nvoid h() { k<<<1>>>(); }\n")
    r = subprocess.run([sys.executable, "-m", "cu2sycl", str(src), "--stdout"], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=str(ROOT / "src")))
    assert r.returncode == 1 and "LAUNCH-CONFIG" in r.stderr


# ---------------------------------------------------------------------------
# edge cases (several track known bugs)


def test_stream_multi_declarator():
    t = T("void h() { cudaStream_t s1, s2; cudaStreamCreate(&s1); cudaStreamCreate(&s2); }\n")
    n = t.norm()
    assert re.search(r"sycl::queue\s*\*\s*s1\s*,\s*\*\s*s2;", n) or \
        ("sycl::queue* s1;" in n and "sycl::queue* s2;" in n) or "cu2sycl::stream_t s1, s2;" in n, t.text


def test_event_multi_declarator_ok():
    # cudaEvent_t maps to a pointer typedef, so multiple declarators are safe
    t = T("void h() { cudaEvent_t a, b; }\n")
    assert "cu2sycl::event_t a, b;" in t.text


def test_same_shared_name_in_sibling_scopes():
    t = T("__global__ void k(float *o) { { __shared__ int t[4]; t[0] = 1; o[0] = t[0]; }"
          " { __shared__ float t[8]; t[0] = 2; o[1] = t[0]; } }\nvoid h(float *o) { k<<<1, 1>>>(o); }\n")
    sig = kernel_sig(t.text, "k")
    names = re.findall(r"\(&(\w+)\)", sig)
    assert len(names) == len(set(names)), sig



def test_templated_device_function_gets_item():
    t = T("template <typename T> __device__ T addtid(T x) { return x + threadIdx.x; }\n"
          "__global__ void k(float *o) { o[0] = addtid<float>(o[0]) + addtid(1.0f); }\nvoid h(float *o) { k<<<1, 1>>>(o); }\n")
    assert "template <typename T> __attribute__((always_inline)) T addtid(T x, const sycl::nd_item<1>& item)" in t.text
    assert "addtid<float>(o[0], item) + addtid(1.0f, item)" in t.text


def test_member_function_launch_hoists_members():
    t = T("__global__ void k(float *o, int n) { o[0] = n; }\n"
          "class R { float *d; int n; public: void run(cudaStream_t s) { k<<<n / 32, 32, 0, s>>>(d, n); } };\n")
    assert "auto o_arg = d;" in t.text and "auto n_arg = n;" in t.text
    assert "k(o_arg, n_arg" in t.text
    assert "cu2sycl::launch(cu2sycl::stream(s)," in t.text


def test_namespaced_symbol_copy():
    t = T("namespace cfg { __constant__ float coef[2]; }\nvoid h(float *src) { cudaMemcpyToSymbol(cfg::coef, src, 8); }\n")
    assert "namespace cfg { cu2sycl::symbol<float[2]> coef; }" in t.text
    assert "cu2sycl::memcpy_to_symbol(cfg::coef, src, 8);" in t.text


def test_memcpy_2d():
    t = T("void h(float *d, float *s) { cudaMemcpy2D(d, 16, s, 16, 16, 4, cudaMemcpyDeviceToDevice); }\n")
    assert "cu2sycl::memcpy_2d(q, d, 16, s, 16, 16, 4).wait();" in t.text


def test_extern_shared_with_align():
    t = T("__global__ void k(unsigned char *o) { extern __shared__ __align__(16) unsigned char raw[]; o[0] = raw[0]; }\n"
          "void h(unsigned char *o) { k<<<1, 1, 16>>>(o); }\n")
    assert "unsigned char (&raw)[] = *reinterpret_cast<unsigned char (*)[]>(cu2sycl::smem_base(dyn_smem));" in t.text


def test_extern_shared_array_reinterpreted_as_storage():
    # 'reinterpret_cast<T&>(smem_)' must alias the shared memory (CUDA's smem_ is an array)
    t = T("struct S { float a[64]; };\n"
          "__global__ void k(float *o) { extern __shared__ char smem_[]; auto &s = reinterpret_cast<S&>(smem_);\n"
          "  float *tail = reinterpret_cast<float *>(smem_ + sizeof(S)); s.a[0] = 1; tail[0] = 2; o[0] = s.a[0]; }\n"
          "void h(float *o) { k<<<1, 1, 512>>>(o); }\n")
    assert "char (&smem_)[] = *reinterpret_cast<char (*)[]>(cu2sycl::smem_base(dyn_smem));" in t.text
    assert "auto &s = reinterpret_cast<S&>(smem_);" in t.text


def test_shared_struct_atomic_member():
    t = T("struct C { int n; };\n__global__ void k(int *o) { __shared__ C c; atomicAdd(&c.n, 1); o[0] = c.n; }\n"
          "void h(int *o) { k<<<1, 1>>>(o); }\n", shared="accessor")
    assert "cu2sycl::atomic_add<sycl::access::address_space::local_space, sycl::memory_scope::work_group>(&c.n, 1);" in t.text
    assert "C& c" in kernel_sig(t.text, "k")


def test_cast_before_global_id_stays_64bit():
    t = T("__global__ void k(int *o) { size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; o[i] = 0; }\n"
          "void h(int *o) { k<<<1, 1>>>(o); }\n")
    # must stay 64-bit: either the untruncated global id or the expanded 64-bit arithmetic
    assert "(size_t)item.get_global_id(0)" in t.text or         "(size_t)unsigned(item.get_group(0)) * unsigned(item.get_local_range(0)) + unsigned(item.get_local_id(0))" in t.text
    assert "(size_t)unsigned(item.get_global_id" not in t.text


def test_dim3_int_grid_block_variable():
    t = T("__global__ void k(int *o) { o[threadIdx.x] = 0; }\nvoid h(int *o, int g) { dim3 block(256); k<<<g, block>>>(o); }\n")
    assert nd(t.text) == [1]
    assert "sycl::nd_range<1>(sycl::range<1>(g) * block.x, sycl::range<1>(block.x))" in t.text


def test_device_function_using_y_forces_2d_from_1d_launch():
    t = T("__device__ int row() { return threadIdx.y; }\n__global__ void k(int *o) { o[0] = row(); }\n"
          "void h(int *o) { k<<<1, 32>>>(o); }\n")
    assert "int row(const sycl::nd_item<2>& item)" in t.text
    assert "sycl::nd_range<2>(sycl::range<2>(1, 1) * sycl::range<2>(1, 32), sycl::range<2>(1, 32))" in t.text


def test_multiple_files_share_project_analysis():
    res, diags = translate_sources({
        "dev.cuh": "#pragma once\n__device__ inline int tid() { return threadIdx.x; }\n",
        "k.cu": '#include "dev.cuh"\n__global__ void k(int *o) { o[tid()] = 1; }\nvoid h(int *o) { k<<<1, 8>>>(o); }\n',
    }, Options())
    by = {r.path.name: r.text for r in res}
    assert "int tid(const sycl::nd_item<1>& item)" in by["dev.cuh"]
    assert "o[tid(item)] = 1;" in by["k.cu"]
    assert '#include "dev.hpp"' in by["k.cu"]


# ---------------------------------------------------------------------------
# constructs found by the HeCBench sweep


def test_launch_inside_macro_is_expanded():
    t = T("#define RUN(K, n) \\n  K<<<1, n>>>(o)\n"
          "__global__ void k(int *o) { o[threadIdx.x] = 1; }\n"
          "void h(int *o) { RUN(k, 32); }\n")
    assert "<<<" not in t.text and "k(o, item);" in t.text
    assert "macro RUN expanded" in t.text


def test_multiline_builtin_macro_gives_kernel_an_item():
    t = T("#define LOOP(i, n) \\n  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); \\n"
          "       i += blockDim.x * gridDim.x)\n"
          "__global__ void k(int *o, int n) { LOOP(i, n) { o[i] = i; } }\n"
          "void h(int *o) { k<<<1, 32>>>(o, 4); }\n")
    assert "void k(int *o, int n, const sycl::nd_item<3>& item)" in t.text


def test_struct_array_initializer_is_not_a_class_body():
    t = T("struct P { int d, s; };\nstruct P table[] = { {1, 2}, {3, 4} };\n")
    assert "struct P table[] = { {1, 2}, {3, 4} };" in t.text


def test_class_template_with_device_member_and_call_operator():
    t = T("template <typename T> struct F {\n"
          "  __device__ __forceinline__ void operator()(int n, T* p) { p[blockIdx.x] = n; }\n};\n"
          "template <typename Op> __global__ void k(Op op, float *p) { op(1, p); }\n"
          "void h(float *p) { k<<<1, 1>>>(F<float>(), p); }\n")
    assert "symbol<" not in t.text
    assert "void operator()(int n, T* p, const sycl::nd_item<1>& item)" in t.text
    assert "op(1, p, item);" in t.text


def test_warp_only_operators_query_their_sub_group():
    # a warp-reducing functor must not give every other functor (or conversion
    # operator) of the project an item parameter: it queries its sub-group
    t = T("struct R { __device__ float operator()(float v) const { return __shfl_xor_sync(0xffffffff, v, 1); } };\n"
          "struct T2 { __device__ float operator()(float v) const { return 2.f * v; } };\n"
          "struct C { float x; __device__ operator float() const { return x; } "
          "__device__ bool operator==(const C &o) const { return x == o.x; } };\n"
          "template <class Op> __device__ float apply(Op op, float v) { return op(v); }\n"
          "template <class Op> __global__ void k(float *o, Op op) { o[0] = apply(op, float(C{o[1]})); }\n"
          "void h(float *o) { k<<<1, 32>>>(o, R{}); k<<<1, 32>>>(o, T2{}); }\n")
    n = t.norm()
    assert "float operator()(float v) const { const cu2sycl::sg_item item{};" in n
    assert "float operator()(float v) const { return 2.f * v; }" in n
    assert "operator float() const { return x; }" in n
    assert "bool operator==(const C &o) const { return x == o.x; }" in n
    assert "float apply(Op op, float v) { return op(v); }" in n


def test_device_constructor_gets_implicit_args():
    t = T("struct L { int x; __device__ L(int p) { x = threadIdx.x + p; } };\n"
          "__global__ void k(int *o) { const L l(2); o[0] = l.x; }\nvoid h(int *o) { k<<<1, 1>>>(o); }\n")
    assert "L(int p, const sycl::nd_item<1>& item)" in t.text and "const L l(2, item);" in t.text


def test_stray_qualifiers_align_and_lambda():
    t = T("typedef struct __align__(8) { int a, b; } P;\n"
          "void h() { auto f = [=] __device__ (int i) { return i; }; }\n")
    assert "typedef struct __attribute__((aligned(8)))" in t.text and "[=] (int i)" in t.text



def test_global_minmax_kept_beside_namespaced_max():
    # CUTLASS/CuTe define cute::max; CUDA's ::max(float, float) (fmaxf) still
    # exists there, and FlashAttention's MaxOp<float> relies on it
    src = ("namespace ns { template <class A, class B> __device__ A max(A a, B b) { return a < b ? b : a; } }\n"
           "using namespace ns;\n"
           "__global__ void k(float *o) { o[0] = max(o[1], o[2]); }\n")
    t = T(src)
    assert "CU2SYCL_NO_GLOBAL_MINMAX" not in t.text
    assert "o[0] = max(o[1], o[2]);" in t.text
    t = T("__device__ int max(int a, int b) { return a > b ? a : b; }\n"
          "__global__ void k(int *o) { o[0] = max(o[1], o[2]); }\n")
    assert "CU2SYCL_NO_GLOBAL_MINMAX" in t.text           # a global one of its own


def test_user_min_macro_is_not_qualified():
    t = T("#define min(a, b) ((a) < (b) ? (a) : (b))\n"
          "__global__ void k(int *o) { o[0] = min(o[1], 3); }\n")
    assert "cu2sycl::min" not in t.text
    assert "CU2SYCL_NO_GLOBAL_MINMAX" in t.text


def test_cross_tu_device_function_is_sycl_external():
    res, _ = translate_sources({
        "f.cu": "__host__ __device__ double g(double x) { return x * 2; }\n",
        "main.cu": "double g(double);\n__global__ void k(double *o) { o[0] = g(o[1]); }\n"
                   "void h(double *o) { k<<<1, 1>>>(o); }\n",
    }, Options())
    ft = next(r.text for r in res if r.path.name == "f.cu")
    mt = next(r.text for r in res if r.path.name == "main.cu")
    assert "SYCL_EXTERNAL double g(double x)" in ft and "SYCL_EXTERNAL double g(double);" in mt


def test_local_helper_math_header_is_kept():
    res, _ = translate_sources({
        "a/main.cu": '#include "helper_math.h"\n__global__ void k(float *o) { o[0] = 1; }\n',
        "a/helper_math.h": "inline __host__ __device__ float sq(float x) { return x * x; }\n",
    }, Options())
    mt = next(r.text for r in res if r.path.name == "main.cpp" or r.path.name == "main.cu")
    assert '#include "helper_math.h"' in mt


def test_match_any_and_mul24():
    t = T("__global__ void k(int *o) { o[0] = __match_any_sync(0xffffffff, o[1]) + __mul24(o[2], 3); }\n")
    assert "cu2sycl::match_any(item.get_sub_group(), o[1])" in t.text
    assert "cu2sycl::mul24(o[2], 3)" in t.text


def test_launch_args_reading_host_memory_are_hoisted():
    t = T("__global__ void k(float f, float *o) { o[threadIdx.x] = f; }\n"
          "void h(float *factor, float *o, int n) { k<<<1, 32>>>(factor[n], o + n); }\n")
    assert "auto f_arg = factor[n];" in t.text and "k(f_arg, o + n, item);" in t.text


def test_device_memset_and_d2d_copy_do_not_block_without_streams():
    t = T("int main() { float *a, *b, h[4];\n  cudaMalloc(&a, 16); cudaMalloc(&b, 16);\n"
          "  cudaMemset(a, 0, 16);\n  cudaMemcpy(b, a, 16, cudaMemcpyDeviceToDevice);\n"
          "  cudaMemcpy(h, b, 16, cudaMemcpyDeviceToHost); }\n")
    assert "cu2sycl::memset(q, a, 0, 16);" in t.text
    assert "cu2sycl::memcpy(q, b, a, 16);" in t.text
    assert "q.memcpy(h, b, 16).wait();" in t.text


def test_memset_keeps_wait_when_streams_are_used():
    t = T("int main() { float *a; cudaStream_t s; cudaStreamCreate(&s);\n  cudaMalloc(&a, 16);\n"
          "  cudaMemset(a, 0, 16); }\n")
    # with streams, default-stream operations are ordered against blocking streams
    assert "cu2sycl::legacy(q).memset(a, 0, 16).wait();" in t.text


def test_struct_kernel_params_are_staged_by_reference():
    t = T("struct Meta { int sizes[512]; float *ptrs[64]; };\n"
          "__global__ void k(Meta m, float *o) { o[threadIdx.x] = m.sizes[threadIdx.x]; }\n"
          "void h(Meta m, float *o) { k<<<1, 32>>>(m, o); }\n")
    assert "void k(cu2sycl::arg_t<Meta> m, float *o, const sycl::nd_item<1>& item)" in t.text
    assert "auto m_arg = cu2sycl::stage(q, m);" in t.text
    assert "k(cu2sycl::unstage(m_arg), o, item);" in t.text


def test_struct_params_without_arrays_use_plain_staging():
    # no array member (also through a base class or a class-type member):
    # by value up to the plain threshold; any array keeps the default staging
    t = T("struct Inner { int v[4]; };\n"
          "struct Base { long s0; float *p0; };\n"
          "struct Flat : public Base { int n; double *q; void *r; };\n"
          "struct Nest { int n; Inner in; };\n"
          "struct WithOp { int n; __device__ int operator[](int i) const { return n + i; } };\n"
          "__global__ void k(Flat f, Nest s, WithOp w, float *o) {\n"
          "  o[threadIdx.x] = f.n + s.in.v[threadIdx.x & 3] + w[threadIdx.x]; }\n"
          "void h(Flat f, Nest s, WithOp w, float *o) { k<<<1, 32>>>(f, s, w, o); }\n")
    assert ("void k(cu2sycl::plain_arg_t<Flat> f, cu2sycl::arg_t<Nest> s, cu2sycl::plain_arg_t<WithOp> w, "
            "float *o, const sycl::nd_item<1>& item)") in t.text
    assert "auto f_arg = cu2sycl::stage_plain(q, f);" in t.text
    assert "auto s_arg = cu2sycl::stage(q, s);" in t.text
    assert "auto w_arg = cu2sycl::stage_plain(q, w);" in t.text


def test_modified_or_called_struct_params_stay_by_value():
    t = T("struct S { int n; __device__ int get() { return n; } };\n"
          "__global__ void k1(S s, int *o) { s.n = 3; o[0] = s.n; }\n"
          "__global__ void k2(S s, int *o) { o[0] = s.get(); }\n"
          "__device__ void bump(S &s) { s.n++; }\n"
          "__global__ void k3(S s, int *o) { bump(s); o[0] = s.n; }\n"
          "void h(S s, int *o) { k1<<<1, 1>>>(s, o); k2<<<1, 1>>>(s, o); k3<<<1, 1>>>(s, o); }\n")
    assert "cu2sycl::stage" not in t.text
    assert "void k1(S s, int *o)" in t.text and "void k3(S s, int *o" in t.text


def test_macro_with_component_parameter_is_expanded():
    t = T("#define CUID(c) (blockDim.c * blockIdx.c + threadIdx.c)\n"
          "__global__ void k(int *o) { o[CUID(y) * 64 + CUID(x)] = 1; }\n"
          "void h(int *o) { k<<<dim3(2, 2), dim3(8, 8)>>>(o); }\n")
    assert "get_global_id(0)" in t.text and "get_global_id(1)" in t.text


def test_kernel_pointer_launch_goes_through_host_stubs():
    t = T("__global__ void a(float *o) { o[threadIdx.x] = 1; }\n"
          "__global__ void b(float *o) { o[threadIdx.x] = 2; }\n"
          "void h(float *o, int w) { void (*kernel)(float *); if (w) kernel = &a; else kernel = &b;\n"
          "  if (kernel == &a) w = 3;\n  kernel<<<1, 32>>>(o); }\n")
    assert "void a_ptr_(float *o) {" in t.text and "void b_ptr_(float *o) {" in t.text
    assert "kernel = &a_ptr_; else kernel = &b_ptr_;" in t.text and "if (kernel == &a_ptr_)" in t.text
    assert "cu2sycl::launch_ptr(kernel, 1, 32, 0, nullptr, o);" in t.text


def test_coalesced_threads_maps_to_runtime():
    t = T("#include <cooperative_groups.h>\n"
          "__device__ int agg(int *c) { auto g = cooperative_groups::coalesced_threads();\n"
          "  int r = 0; if (g.thread_rank() == 0) r = atomicAdd(c, g.size()); return g.shfl(r, 0) + g.thread_rank(); }\n"
          "__global__ void k(int *c, int *o) { o[threadIdx.x] = agg(c); }\n")
    assert "auto g = cu2sycl::cg::coalesced_threads();" in t.text
    assert not [d for d in t.diags.items if d.level == "error"]


def test_typedef_alias_constructor_gets_implicit_args():
    t = T("template <int N> struct Load { int t; __device__ Load(int s) { t = threadIdx.x + s; } };\n"
          "__global__ void k(int *o) { typedef Load<4> L4; o[0] = L4(2).t; }\n")
    assert "L4(2, item).t" in t.text


def test_class_template_constructor_gets_implicit_args():
    t = T("template <int K, typename V> struct Sel { int l; V f;\n"
          "  __device__ Sel(V fill) : f(fill) { l = threadIdx.x % 32; } };\n"
          "template <typename V> __global__ void k(int *o, V z) {\n"
          "  Sel<8, V> s(z); Sel<4, V> u{z}; o[0] = s.l + u.l + Sel<2, V>(z).l; }\n"
          "void h(int *o) { k<float><<<1, 32>>>(o, 0.f); }\n")
    assert "Sel<8, V> s(z, item);" in t.text and "Sel<4, V> u{z, item};" in t.text
    assert "Sel<2, V>(z, item).l" in t.text


def test_commented_out_pragma_does_not_block_unrolling():
    t = T("#define V 8\n__global__ void k(const unsigned *a, unsigned *o) { unsigned e[V];\n"
          "  //#pragma unroll\n  for (unsigned i=0; i<V; i++) { e[i] = a[i]; }\n"
          "  #pragma unroll 2\n  for (unsigned i=0; i<V; i++) { o[i] = e[i]; }\n}\n")
    assert "  //#pragma unroll\n  #pragma unroll\n  for (unsigned i=0; i<V; i++) { e[i]" in t.text
    assert t.text.count("#pragma unroll") == 3           # the program's own 'unroll 2' is kept as is


def test_constant_loops_over_register_arrays_are_unrolled():
    t = T("template <int N>\n__global__ void k(float *o) {\n  float acc[N];\n"
          "  for (int i = 0; i < N; i++)\n    acc[i] = o[threadIdx.x * N + i];\n"
          "  for (int i = 0; i < 4; i++)\n    o[i] += 1;\n"
          "  for (int j = 0; j < N; j++)\n    o[j] = acc[j];\n}\n")
    assert t.text.count("#pragma unroll") == 2          # the loops over 'acc' only
    assert "  #pragma unroll\n  for (int i = 0; i < N; i++)" in t.text


def test_runtime_trip_innermost_loops_get_nvccs_unroll_factor():
    t = T("__global__ void k(const float *x, float *o, int n) {\n  float s = 0;\n"
          "  for (int j = 0; j < n; j++) {\n    s += x[j] * x[j];\n  }\n"
          "  for (int j = 0; j < n; j++) {\n    if (x[j] < 0) break;\n    s += 1;\n  }\n"
          "  for (int i = threadIdx.x; i < n; i += blockDim.x) {\n    o[i] = s;\n  }\n"
          "  for (int i = 0; i < n; i++) {\n    for (int j = 0; j < n; j++) {\n      s += x[j];\n    }\n  }\n"
          "  o[0] = s;\n}\n")
    # only the plain counted loops (the first, and the innermost of the nest); not
    # one with an early exit, a block-stride loop, or an outer loop
    assert t.text.count("#pragma unroll 4") == 2
    assert "  #pragma unroll 4\n  for (int j = 0; j < n; j++) {\n    s += x[j] * x[j];" in t.text
    assert "    #pragma unroll 4\n    for (int j = 0; j < n; j++) {\n      s += x[j];" in t.text
    t = T("#define N 64\n__global__ void k(float *o) {\n  for (int j = 0; j < N; j++) {\n    o[j] = 0;\n  }\n}\n")
    assert "#pragma unroll" not in t.text                   # constant trips are LLVM's own
    t = T("template <int S>\n__global__ void k(float *o) {\n  for (int i = 0; i < S; i++) {\n    o[0] += o[i];\n  }\n}\n"
          "template __global__ void k<8>(float *);\n")
    assert "#pragma unroll" not in t.text                   # a template bound is constant too
    t = T("__global__ void k(const float *x, float *o) {\n  const int m = 9;\n  float r[m];\n"
          "  for (int i = 0; i < m; i++) {\n    r[i] = x[i];\n  }\n  o[0] = r[3];\n}\n")
    assert t.text.count("#pragma unroll") == 1              # the register-array rule's only


def test_existing_unroll_pragmas_are_kept():
    t = T("__global__ void k(float *o) {\n  float a[8];\n  #pragma unroll 2\n  for (int i = 0; i < 8; i++)\n"
          "    a[i] = o[i];\n  o[0] = a[3];\n}\n")
    assert t.text.count("#pragma unroll") == 1


def test_pow_of_literals_is_folded_when_exact():
    t = T("#define R23 pow(0.5, 23.0)\n__global__ void k(double *o) { o[0] = R23 * pow(2.0, 10.0) + pow(3.0, 0.5); }\n")
    assert "#define R23 (0x1.0000000000000p-23)" in t.text
    assert "(0x1.0000000000000p+10)" in t.text and "pow(3.0, 0.5)" in t.text or "sycl::pow(3.0, 0.5)" in t.text


def test_implicit_item_through_class_template_static_member():
    # 'Policy<A, B>::reduce(v)' must get the implicit item like 'ns::f(v)'
    t = T("enum class M { SUM };\n"
          "template <M m, typename T> struct pol;\n"
          "template <typename T> struct pol<M::SUM, T> {\n"
          "  static __device__ T reduce(T v) { return v + __shfl_xor_sync(0xffffffff, v, 1); }\n"
          "};\n"
          "template <M m, typename T> __device__ T red(T v) { return pol<m, T>::reduce(v); }\n"
          "__global__ void k(float *y) { y[threadIdx.x] = red<M::SUM>(y[threadIdx.x]); }\n", inline=False)
    assert "pol<m, T>::reduce(v, item)" in t.text
    assert re.search(r"static T reduce\(T v, const sycl::nd_item<1>& item\)", t.text)


def test_qualifier_with_nested_template_args():
    from cu2sycl.analysis import qualifier
    from cu2sycl.source import SourceFile
    f = SourceFile("q.cu", "x = A<B<int>, C>::f(1); y = ns::g(2); z = h(3);")
    pos = {f.t(i): i for i in range(len(f.toks)) if f.t(i) in ("f", "g", "h")}
    assert qualifier(f, pos["f"]) == "A"
    assert qualifier(f, pos["g"]) == "ns"
    assert qualifier(f, pos["h"]) is None


def test_const_stream_parameter_stays_a_const_pointer():
    # `const cudaStream_t` is `sycl::queue * const`, not `const sycl::queue *`
    t = T("struct P { cudaStream_t s; P(const cudaStream_t s_) : s(s_) {} };\n")
    assert "const cu2sycl::stream_t s_" in t.text
    assert "const sycl::queue*" not in t.text


def test_simd_word_intrinsics():
    t = T("__global__ void k(unsigned *o, int *p) {\n"
          "  o[0] = __vsub4(o[1], o[2]); o[3] = __vcmpne4(o[1], o[2]); o[4] = __vcmpeq2(o[1], o[2]);\n"
          "  o[5] = __vabsss4(o[1]); o[6] = __byte_perm(o[1], o[2], 0x5410);\n"
          "  p[0] = __dp4a(p[1], p[2], p[3]); __nanosleep(100); if (p[0]) __trap();\n}\n")
    for s in ("cu2sycl::vsub4(o[1], o[2])", "cu2sycl::vcmpne4(o[1], o[2])", "cu2sycl::vcmpeq2(o[1], o[2])",
              "cu2sycl::vabsss4(o[1])", "cu2sycl::byte_perm(o[1], o[2], 0x5410)",
              "cu2sycl::dp4a(p[1], p[2], p[3])", "cu2sycl::nanosleep(100)", "cu2sycl::trap()"):
        assert s in t.text, s
    assert "__v" not in t.text and "__trap" not in t.text


def test_kernel_args_restrict_when_all_pointers_are_restrict():
    t = T("__global__ void a(const float * __restrict__ x, float * __restrict__ y, int n) { y[n] = x[n]; }\n"
          "__global__ void b(const float * __restrict__ x, float *y, int n) { y[n] = x[n]; }\n"
          "template <typename T> __global__ void c(T x, float * __restrict__ y) { y[0] = x[0]; }\n"
          "void h(float *x, float *y) { a<<<1, 32>>>(x, y, 1); b<<<1, 32>>>(x, y, 1); c<<<1, 32>>>(x, y); }\n")
    lams = [ln for ln in t.text.splitlines() if "[=](" in ln]
    assert len(lams) == 3
    # one plain pointer (or template-typed parameter) next to restrict ones cannot
    # alias them either: C's restrict already rules every such pair out
    assert all("kernel_args_restrict" in ln for ln in lams)


def test_ldg_through_walks_over_readonly_params():
    # exllamav2 gemm shape: a local pointer walks a 'const T* __restrict__' parameter
    # and is read through a vector cast; every read goes through the read-only cache
    t = T("struct alignas(16) v4 { int x, y, z, w; };\n"
          "__global__ void k(const unsigned * __restrict__ w, float * __restrict__ out, int n, int s) {\n"
          "  const unsigned *p = w + threadIdx.x * 4;\n"
          "  float acc = 0;\n"
          "  for (int i = 0; i < n; ++i) {\n"
          "    const v4 *p4 = (v4 *) p;\n"
          "    v4 q = *p4;\n"
          "    acc += q.x + q.w + p[1] + *(p + 2);\n"
          "    p += s;\n"
          "  }\n"
          "  out[threadIdx.x] = acc;\n"
          "}\n"
          "void h(unsigned *w, float *o) { k<<<1, 32>>>(w, o, 4, 128); }\n")
    n = code_only(t.text)
    assert "v4 q = cu2sycl::ldg(p4);" in n
    assert "cu2sycl::ldg(&p[1])" in n and "cu2sycl::ldg(p + 2)" in n
    assert "p += s;" in n


def test_ldg_walk_disqualified_by_other_uses():
    # passed to a function, address taken, assigned from a plain pointer, cast to a
    # writable pointer, or a param written through a cast: plain loads stay plain
    t = T("__device__ float use(const float *q) { return q[0]; }\n"
          "__global__ void a(const float * __restrict__ x, float * __restrict__ o) {\n"
          "  const float *p = x + threadIdx.x; o[0] = *p + use(p); }\n"
          "__global__ void b(const float * __restrict__ x, float * __restrict__ o) {\n"
          "  const float *p = x + threadIdx.x; const float **pp = &p; o[0] = *p + **pp; }\n"
          "__global__ void c(const float * __restrict__ x, const float *y, float * __restrict__ o) {\n"
          "  const float *p = x; if (threadIdx.x) p = y; o[0] = *p; }\n"
          "__global__ void d(const float * __restrict__ x, float * __restrict__ o) {\n"
          "  float *w = (float *) x; w[threadIdx.x] = 1.f; const float *p = x + 1; o[0] = *p; }\n"
          "__global__ void e(const float * __restrict__ x, float * __restrict__ o) {\n"
          "  const float *p = threadIdx.x ? x : o; o[1] = *p; }\n"
          "void h(float *x, float *o) { a<<<1, 32>>>(x, o); b<<<1, 32>>>(x, o); c<<<1, 32>>>(x, x, o);\n"
          "  d<<<1, 32>>>(x, o); e<<<1, 32>>>(x, o); }\n")
    n = code_only(t.text)
    assert "cu2sycl::ldg(p)" not in n
    assert "o[0] = *p" in n and "o[1] = *p" in n


def test_kernel_args_restrict_needs_at_most_one_plain_pointer():
    # exllamav2 gemm shape: restrict inputs plus one plain 'const half* r_weights'
    t = T("__global__ void a(const int * __restrict__ w, const float * __restrict__ s, float * __restrict__ c,\n"
          "                  const float *r, int n) { c[n] = w[n] * s[n] + (r ? r[n] : 0.f); }\n"
          "__global__ void b(const float * __restrict__ x, float *y, float *z, int n) { y[n] = x[n]; z[n] = y[n]; }\n"
          "__global__ void c(float *x, float *y, int n) { y[n] = x[n]; }\n"
          "template <typename T> __global__ void d(T x, T y, float * __restrict__ o) { o[0] = x[0] + y[0]; }\n"
          "void h(int *w, float *s, float *x, float *y) { a<<<1, 32>>>(w, s, x, nullptr, 1);\n"
          "  b<<<1, 32>>>(x, y, y, 1); c<<<1, 32>>>(x, y, 1); d<<<1, 32>>>(x, y, s); }\n")
    lams = [ln for ln in t.text.splitlines() if "[=](" in ln]
    assert len(lams) == 4
    assert "kernel_args_restrict" in lams[0]
    # two plain pointers (b, c) or two template-typed parameters (d) may alias each other
    assert not any("kernel_args_restrict" in ln for ln in lams[1:])


def test_higher_order_device_helper_is_always_inline():
    # ggml common.cuh ggml_cuda_unroll: a plain __device__ member template that
    # calls the lambda it is given
    t = T("template <int n> struct unroll {\n"
          "  template <typename Func, typename... Args>\n"
          "  __device__ void operator()(const Func & f, Args... args) const {\n"
          "    f(n - 1, args...); unroll<n - 1>{}(f, args...); }\n};\n"
          "template <> struct unroll<1> {\n"
          "  template <typename Func, typename... Args>\n"
          "  __device__ void operator()(const Func & f, Args... args) const { f(0, args...); }\n};\n"
          "template <typename T> __device__ T twice(T x) { return x + x; }\n"
          "__global__ void k(float *y) { float a[4];\n"
          "  unroll<4>{}([&](int i) { a[i] = y[i]; }); y[threadIdx.x] = twice(a[0]); }\n")
    # name-recursive (unroll<n> calls unroll<n - 1>) but a template member: still inlined
    assert t.text.count("__attribute__((always_inline)) void operator()") == 2


def test_forceinline_is_always_inline():
    # nvcc always inlines __forceinline__; without the attribute DPC++ may keep
    # ggml's big MMQ helpers out of line and their tile arrays on the stack
    t = T("static __device__ __forceinline__ int f(int x) { return x + 1; }\n"
          "__device__ inline __forceinline__ int g(int x) { return f(x); }\n"
          "__device__ __inline__ int h(int x) { return g(x); }\n"
          "__global__ void k(int *y) { y[0] = h(y[1]); }\n")
    assert "static __attribute__((always_inline)) inline int f(int x)" in t.text
    assert "__attribute__((always_inline)) inline int g(int x)" in t.text
    assert "inline int h(int x)" in t.text
    assert "__forceinline__" not in t.text and "__inline__" not in t.text


def test_cvta_generic_to_shared():
    t = T("__global__ void k(unsigned *o) {\n  __shared__ int s[32];\n"
          "  o[0] = (unsigned) __cvta_generic_to_shared(s + 1);\n}\n")
    assert "cu2sycl::cvta_generic_to_shared(s + 1)" in t.text
    assert "__cvta" not in t.text


def test_error_string_by_name_and_driver_basics():
    t = T("#define CHECK_GEN(e, ok, fn) do { if ((e) != (ok)) puts(fn(e)); } while (0)\n"
          "#define CHECK(e) CHECK_GEN(e, cudaSuccess, cudaGetErrorString)\n"
          "CUresult f(CUdevice d) { return d ? CUDA_SUCCESS : CUDA_SUCCESS; }\n"
          "const char *g(cudaError_t e) { return cudaGetErrorName(e); }\n")
    assert "CHECK_GEN(e, 0, cu2sycl::error_string)" in t.text
    assert "int f(int d) { return d ? 0 : 0; }" in t.text
    assert "cu2sycl::error_name(e)" in t.text                 # cudaGetErrorName: the enum name


def test_occupancy_queries_the_kernel():
    # the kernel argument names its host launch stub, through which the runtime
    # queries the compiled kernel (registers and static shared memory count)
    t = T("__global__ void k(int *a) { a[0] = 1; }\n"
          "void h() { int n; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k, 256, 1024); }\n")
    assert "cu2sycl::occupancy_max_active_blocks(&n, k_ptr_, 256, 1024)" in t.text
    assert "void k_ptr_(int *a)" in t.text


def test_api_args_keep_template_ids_whole():
    # ggml launch_fattn passes a template kernel (after launch-wrapper inlining):
    # 'k<3, 4>' is one argument, so the block size and shared memory stay in place
    t = T("template <int A, int B> __global__ void k(int *a) { a[0] = A + B; }\n"
          "typedef void (*kt)(int *);\n"
          "template <int A, int B> void w(kt fk, int n) {\n"
          "  int m; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&m, fk, n, 0); fk<<<1, n>>>(nullptr); }\n"
          "void h() { w<1, 2>(k<1, 2>, 64);\n"
          "  int m; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&m, k<3, 4>, 128, 16); }\n")
    assert "cu2sycl::occupancy_max_active_blocks(&m, k_ptr_<3, 4>, 128, 16)" in t.text
    assert "cu2sycl::occupancy_max_active_blocks(&m, k_ptr_<1, 2>, 64, 0)" in t.text
    assert "UNSUPPORTED-API" not in t.codes

def test_implicit_item_through_member_calls():
    # ggml mma.cuh: tile<I, J>::get_i reads threadIdx; called as t.get_i(l),
    # through a typedef (tile_C::get_i) and through a template parameter
    t = T("template <int I_> struct tile {\n"
          "  static __device__ int get_i(int l) { return threadIdx.x / 4 + l * I_; }\n"
          "};\n"
          "template <typename T> __device__ int use(const T &t) {\n"
          "  typedef tile<8> tile_C;\n"
          "  return t.get_i(0) + tile_C::get_i(1) + T::get_i(2);\n"
          "}\n"
          "__global__ void k(int *y) { tile<8> t; y[threadIdx.x] = use(t); }\n")
    assert "t.get_i(0, item) + tile_C::get_i(1, item) + T::get_i(2, item)" in t.text
    assert "use(t, item)" in t.text


def test_member_call_named_like_a_free_function_gets_item():
    # ggml gated-delta-net-mma.cu: a free store(m, x, r, c) reads threadIdx, so
    # every 'store' takes the item, including matrix::store called as m.store()
    # (also from a local lambda)
    t = T("struct matrix { float v[64];\n"
          "  __device__ void store(int r, float x) { v[r] = x; } };\n"
          "__device__ void store(matrix &m, float x) { m.v[threadIdx.x] = x; }\n"
          "__global__ void k(float *y) { matrix m; store(m, y[0]);\n"
          "  auto f = [&]() { m.store(1, y[1]); }; f(); y[2] = m.v[0]; }\n")
    assert "m.store(1, y[1], item)" in t.text
    assert "store(m, y[0], item)" in t.text


def test_hash_space_pragma_unroll_is_kept_single():
    # ggml conv2d.cu writes '#    pragma unroll'; no second pragma is added
    t = T("__global__ void k(float *y) { float a[4];\n"
          "  for (int i = 0; i < 4; ++i) a[i] = y[i];\n"
          "#    pragma unroll\n"
          "  for (int i = 0; i < 4; ++i) y[i] = a[i] * 2;\n}\n")
    assert t.text.count("#pragma unroll") == 1
    assert t.text.count("pragma unroll") == 2


def test_shared_with_attribute_is_hoisted():
    # ggml mmvq.cu: '[[maybe_unused]] __shared__ float tmp[..]'
    t = T("__global__ void k(float *y) {\n"
          "  [[maybe_unused]] __shared__ float tmp[32][33];\n"
          "  __shared__ [[maybe_unused]] int z;\n"
          "  tmp[threadIdx.x][0] = y[threadIdx.x]; __syncthreads(); y[threadIdx.x] = tmp[0][threadIdx.x] + z;\n"
          "}\n")
    assert "__shared__" not in t.text
    assert "float (&tmp)[32][33]" in t.text and "int& z" in t.text


def test_const_device_global_stays_a_plain_constant():
    # ggml upscale.cu: '__device__ const float a = -0.75f;' read by device helpers
    t = T("namespace bi { __device__ const float a = -0.75f;\n"
          "static __device__ float w(float x) { return (a + 2) * x; } }\n"
          "__global__ void k(float *y) { y[threadIdx.x] = bi::w(y[threadIdx.x]); }\n")
    assert "const float a = -0.75f;" in t.text
    assert "float& a" not in t.text and "symbol" not in t.text


def test_local_lambda_shadows_device_function_and_global_scope_call():
    t = T("__device__ float load(int i) { return threadIdx.x + i; }\n"
          "__global__ void k(const float *x, float *y) {\n"
          "  auto load = [=](int o) -> float { return x[o]; };\n"
          "  y[threadIdx.x] = load(1) + ::load(2);\n"
          "}\n")
    assert "load(1) + ::load(2, item)" in t.text
def test_driver_error_string_and_capture_status():
    t = T("#define CU_CHECK(err) CHECK_GEN(err, CUDA_SUCCESS, cu_err)\n"
          "static const char *cu_err(CUresult e) { const char *s; cuGetErrorString(e, &s); return s; }\n"
          "void h(cudaStream_t st) { cudaStreamCaptureStatus c; cudaStreamIsCapturing(st, &c);\n"
          "  if (c != cudaStreamCaptureStatusNone) return; }\n")
    assert "#define CU_CHECK(err) CHECK_GEN(err, 0, cu_err)" in t.text
    assert "(*(&s) = cu2sycl::error_string(e), 0);" in t.text
    assert "int c; c = 0;" in t.norm() and "if (c != 0) return;" in t.text


def test_cuda_arch_list_defined_with_level():
    t = T("#ifdef __CUDA_ARCH_LIST__\nint highest() { return __CUDA_ARCH_LIST__; }\n#endif\n", cuda_arch=720)
    assert re.search(r"#ifndef __CUDA_ARCH_LIST__\s*#define __CUDA_ARCH_LIST__ CU2SYCL_CUDA_ARCH_LEVEL", t.text)
    assert "#define CU2SYCL_CUDA_ARCH_LEVEL 720" in t.text
# ---------------------------------------------------------------------------
# launch wrappers inlined at their call sites

WRAPPER = (
    "#include <utility>\n"
    "#if CUDART_VERSION >= 12030\n#define USE_PDL\n#endif\n"
    "struct lparams { dim3 grid; dim3 block; size_t smem; cudaStream_t stream;\n"
    "  lparams(const dim3& g, const dim3& b, size_t s, cudaStream_t q) : grid(g), block(b), smem(s), stream(q) {} };\n"
    "template <typename Kernel, typename... Args>\n"
    "static void klaunch(Kernel kernel, const lparams & lp, Args&&... args) {\n"
    "#if defined(USE_PDL)\n"
    "    if (use_pdl(reinterpret_cast<const void *>(kernel))) {\n"
    "        cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);\n"
    "        return;\n"
    "    }\n"
    "#endif\n"
    "    kernel<<<lp.grid, lp.block, lp.smem, lp.stream>>>(std::forward<Args>(args)...);\n"
    "}\n")

SCALE = ("template <typename T, int B>\n"
         "__global__ void scale(T * x, T s, int n) {\n"
         "    __shared__ T buf[B];\n"
         "    int i = blockIdx.x * blockDim.x + threadIdx.x;\n"
         "    buf[threadIdx.x] = s; __syncthreads();\n"
         "    if (i < n) x[i] *= buf[threadIdx.x];\n"
         "}\n")


def test_launch_wrapper_inlined_with_template_kernel():
    t = T(WRAPPER + SCALE +
          "void run(float * x, int n, cudaStream_t st) {\n"
          "    const lparams lp(dim3((n + 255) / 256), dim3(256), 0, st);\n"
          "    klaunch(scale<float, 256>, lp, x, 2.0f, n);\n"
          "}\n", shared="accessor")
    code = code_only(t.text)
    # direct launch: implicit item and the hoisted __shared__ array are passed
    assert "scale<float, 256>(x, 2.0f, n, item, *reinterpret_cast<float(*)[256]>(&buf_acc[0]));" in code
    assert "std::forward" not in code.split("void run")[1]
    # a dim3 data member of the params struct is a 3-D range
    assert "const dim3 grid_ = lp.grid;" in code and "sycl::nd_range<3>" in code
    assert "cu2sycl::stream(lp.stream)" in code
    # the PDL branch (macro only defined for CUDA >= 12.3) is not copied
    assert "cudaLaunchKernelEx" not in code.split("void run")[1]
    # the wrapper is no longer instantiated: its body is a stub
    assert re.search(r"static void klaunch\([^)]*\) \{\s*static_assert\(sizeof\(Kernel\) == 0", code)
    assert "LAUNCH-WRAPPER" in t.codes and "UNKNOWN-KERNEL" not in t.codes


def test_launch_wrapper_kernel_from_local_ternary():
    t = T(WRAPPER +
          "template <bool G> __global__ void k(float * x) { x[threadIdx.x] = G; }\n"
          "void run(float * x, cudaStream_t st, bool g) {\n"
          "    const lparams lp(dim3(1), dim3(32), 0, st);\n"
          "    auto kernel = g ? k<true> : k<false>;\n"
          "    klaunch(kernel, lp, x);\n"
          "}\n")
    code = code_only(t.text)
    assert "auto kernel" not in code
    assert re.search(r"if \(g\) \{.*k<true>\(x, item\);.*\} else \{.*k<false>\(x, item\);", code, re.S)


def test_launch_wrapper_transitive_and_param_binding():
    # a helper taking the kernel as a function pointer and passing it on
    t = T(WRAPPER +
          "__global__ void z(float * x, int n) { if (threadIdx.x < n) x[threadIdx.x] = 0; }\n"
          "typedef void (*kt)(float *, int);\n"
          "template <int N>\n"
          "void helper(kt k, float * x, int n, cudaStream_t st) {\n"
          "    n = n * N;\n"
          "    const lparams lp(dim3(1), dim3(N), 0, st);\n"
          "    klaunch(k, lp, x, n);\n"
          "}\n"
          "void run(float * x, int n, cudaStream_t st) {\n"
          "    kt kp = z;\n"
          "    helper<4>(kp, x, n + 1, st);\n"
          "}\n")
    code = code_only(t.text)
    run = code.split("void run")[1]
    # 'n' is modified in the helper: bound to a fresh local, the template
    # argument is substituted, and the local kernel pointer is resolved
    assert "int n_ = n + 1;" in run and "n_ = n_ * 4;" in run
    assert "z(x, n_, item);" in run
    assert "kt kp" not in run
    assert "LAUNCH-WRAPPER" in t.codes


def test_launch_wrapper_inside_macro():
    t = T(WRAPPER + SCALE +
          "#define LAUNCH(T, B) \\\n"
          "    { const lparams lp(dim3((n + B - 1) / B), dim3(B), 0, st); \\\n"
          "      klaunch(scale<T, B>, lp, x, (T) 2, n); }\n"
          "void run(float * x, int n, cudaStream_t st) {\n"
          "    LAUNCH(float, 128)\n"
          "}\n", shared="accessor")
    code = code_only(t.text)
    assert "scale<float, 128>(x, (float) 2, n, item," in code


def test_launch_wrapper_unknown_kernel_left_alone():
    t = T(WRAPPER +
          "void run(void (*k)(float *), float * x, cudaStream_t st) {\n"
          "    const lparams lp(dim3(1), dim3(32), 0, st);\n"
          "    klaunch(k, lp, x);\n"
          "}\n")
    assert any(d.code == "LAUNCH-WRAPPER" and d.level == "warning" for d in t.diags.items)
    assert "static_assert(sizeof(Kernel) == 0" not in t.text


def test_launch_wrapper_copy_renames_shadowing_locals():
    # the copy's lambda parameter 'D' would shadow the caller's template
    # parameter; its local 'v' would hide the caller's 'v' in the kernel expr
    t = T("template <int D, bool V> __global__ void k(int * x) { x[threadIdx.x] = D + V; }\n"
          "template <typename K>\n"
          "void lw(K kern, int * x) {\n"
          "    auto f = [](const int D) { return D * 2; };\n"
          "    const int v = f(3);\n"
          "    kern<<<1, v>>>(x);\n"
          "}\n"
          "template <int D> void run(int * x) {\n"
          "    constexpr bool v = D > 2;\n"
          "    lw(k<D, v>, x);\n"
          "}\n"
          "template void run<4>(int *);\n")
    run = code_only(t.text).split("void run")[1]
    assert "const int D_) { return D_ * 2; }" in run
    assert "const int v_ = f(3);" in run and "k<D, v>(x, item);" in run


def test_launch_wrapper_kernel_assigned_in_branches():
    t = T("template <bool A, bool B> __global__ void k(int * x) { x[threadIdx.x] = A + B; }\n"
          "typedef void (*kt)(int *);\n"
          "template <typename K> void lw(K kern, int * x) { kern<<<1, 32>>>(x); }\n"
          "constexpr bool ok(int n) { return n > 1; }\n"
          "template <int N> void run(int * x, bool s) {\n"
          "    kt kp;\n"
          "    if (s) {\n"
          "        constexpr bool a = true;\n"
          "        if constexpr (ok(N)) {\n"
          "            constexpr bool b = false;\n"
          "            kp = k<a, b>;\n"
          "        } else {\n"
          "            kp = k<a, true>;\n"
          "        }\n"
          "    } else {\n"
          "        kp = k<false, false>;\n"
          "    }\n"
          "    lw(kp, x);\n"
          "}\n")
    run = code_only(t.text).split("void run")[1]
    assert "kt kp{}; int kp_sel = -1;" in run
    assert "kp_sel = 0;" in run and "kp_sel = 2;" in run and "kp = k" not in run
    assert re.search(r"if \(kp_sel == 0\) \{\s*if constexpr \(\(ok\(N\)\)\)", run)
    assert re.search(r"if constexpr \(\(!\(ok\(N\)\)\)\)", run)
    assert "k<true, false>(x, item);" in run and "k<true, true>(x, item);" in run
    assert "k<false, false>(x, item);" in run


def test_launch_wrapper_return_becomes_break():
    t = T("__global__ void k(int * x) { x[threadIdx.x] = 1; }\n"
          "template <typename K>\n"
          "void lw(K kern, int * x, int n) {\n"
          "    if (n == 0) return;\n"
          "    kern<<<1, n>>>(x);\n"
          "}\n"
          "void run(int * x, int n) { lw(k, x, n); n++; }\n")
    code = code_only(t.text)
    assert re.search(r"do \{\s*if \(n == 0\) break;.*k\(x, item\);.*\} while \(0\);", code, re.S)


def test_launch_member_argument_is_hoisted():
    # '[=]' on 'pool.ptr' would copy the whole (non-copyable) pool object
    t = T("struct pool { float * ptr; pool(const pool &) = delete; pool() {} };\n"
          "__global__ void k(float * x) { x[threadIdx.x] = 1; }\n"
          "void run() { pool p; k<<<1, 32>>>(p.ptr); }\n")
    assert "auto x_arg = p.ptr;" in t.text and "k(x_arg, item);" in t.text


def test_local_shadows_device_global_of_another_file():
    res, _ = translate_sources({
        "a.cu": "__device__ const float a = 1.0f;\n",
        "b.cu": "__global__ void k(float * o) { const float a = o[1]; o[0] = a; }\n"
                "void h(float * o) { k<<<1, 1>>>(o); }\n"}, Options())
    b = next(r.text for r in res if r.path.name == "b.cu")
    assert "a.ptr()" not in b and "k(o);" in b


def test_pack_expansion_launch_args_evaluated_on_host():
    # '(const int *) srcs[I]->data...' reads host structs: CUDA evaluates it at
    # launch on the host, so it must not run inside the device lambda
    t = T("struct ten { int * data; };\n"
          "template <typename... P> __global__ void k(int * o, P... ps) { o[threadIdx.x] = sizeof...(ps); }\n"
          "template <int... I> void h(int * o, ten * const * srcs) {\n"
          "    k<<<1, 32>>>(o, (const int *) srcs[I]->data...);\n"
          "}\n"
          "template <typename... A> void g(int * o, A... a) { k<<<1, 32>>>(o, a...); }\n")
    h = t.text.split("void h")[1].split("void g")[0]
    assert "auto pk0_ = std::make_tuple((const int *) srcs[I]->data...);" in h
    assert "std::apply([&](auto... p0_) { [[clang::always_inline]] k(o, item, p0_...); }, pk0_);" in h
    # a bare parameter pack is captured by value as before
    assert "k(o, item, a...);" in t.text.split("void g")[1]


def test_hoisted_launch_args_have_unique_names():
    # unnamed kernel parameters: names derived from the types must not clash
    t = T("__global__ void k(long long, long long, float * o) { o[0] = 1; }\n"
          "long long f(); void h(float * o) { k<<<1, 1>>>(f(), f(), o); }\n")
    names = re.findall(r"auto (\w+) = f\(\);", t.text)
    assert len(names) == 2 and len(set(names)) == 2
def test_cublas_and_cub_headers_map_to_shims():
    t = T("#include <cuda_runtime.h>\n#include <cublas_v2.h>\n#include <cublasLt.h>\n#include <cub/cub.cuh>\n"
          "#include <cub/block/block_scan.cuh>\n#include <cuda/iterator>\n#include <iterator>\n"
          "void f(cublasHandle_t h, cudaStream_t s) { cublasSetStream(h, s); }\n")
    assert t.text.count('#include "cu2sycl/cublas.hpp"') == 1
    assert t.text.count('#include "cu2sycl/cub.hpp"') == 1
    assert "cublas_v2.h" not in t.text and "cublasLt.h" not in t.text and "cub/" not in t.text
    assert "cuda/iterator" not in t.text and "#include <iterator>" in t.text
    assert "cublasSetStream(h, s)" in t.text and "cu2sycl::stream_t s" in t.text
    assert "UNSUPPORTED-API" not in t.codes


def test_shim_header_lookup():
    from cu2sycl.tables import shim_header
    assert shim_header("cublas_v2.h") == "cublas.hpp"
    assert shim_header("cublasLt.h") == "cublas.hpp"
    assert shim_header("cub/cub.cuh") == "cub.hpp"
    assert shim_header("cub/device/device_radix_sort.cuh") == "cub.hpp"
    assert shim_header("cuda/iterator") == "cub.hpp"
    assert shim_header("iterator") is None
    assert shim_header("cuda_fp16.h") == "fp16.hpp"
    assert shim_header("curand_kernel.h") == "curand.hpp"
    assert shim_header("curand.h") == "curand.hpp"


def test_curand_include_maps_to_runtime_header():
    t = T("#include <curand_kernel.h>\n"
          "__global__ void k(float *o) {\n"
          "  curandStatePhilox4_32_10_t s;\n"
          "  curand_init(1234, threadIdx.x, 0, &s);\n"
          "  o[threadIdx.x] = curand_uniform(&s);\n"
          "}\n")
    assert '#include "cu2sycl/curand.hpp"' in t.text
    assert "curand_kernel.h" not in t.text
    assert "curand_uniform(&s)" in t.text


def test_hadd_routes_through_overloaded_helper():
    # __hadd is both CUDA's integer halving add and the __half/__nv_bfloat16 add
    t = T("#include <cuda_fp16.h>\n"
          "__global__ void k(int *i, __half *h) {\n"
          "  i[0] = __hadd(i[1], i[2]);\n"
          "  h[0] = __hadd(h[1], h[2]);\n"
          "}\n")
    assert t.text.count("cu2sycl::hadd(") == 2
    assert "sycl::hadd(" not in t.text.replace("cu2sycl::hadd(", "")


def test_cub_block_collectives_get_the_item():
    t = T("#include <cub/cub.cuh>\n"
          "template <typename T, int B> __global__ void k(const T *in, T *out) {\n"
          "  using BlockScanT = cub::BlockScan<T, B>;\n"
          "  __shared__ typename BlockScanT::TempStorage ts;\n"
          "  T x = in[threadIdx.x], y, agg;\n"
          "  BlockScanT(ts).InclusiveSum(x, y, agg);\n"
          "  out[threadIdx.x] = y; }\n"
          "__device__ float bsum(float v) {\n"
          "  typedef cub::BlockReduce<float, 128> R;\n"
          "  __shared__ R::TempStorage ts;\n"
          "  return R(ts).Sum(v); }\n"
          "__global__ void k2(float *o) { cub::BlockLoad<float, 128, 2> ld; float r[2]; ld.Load(o, r);\n"
          "  o[0] = bsum(r[0]); }\n"
          "void h(float *p, float *q) { k<float, 128><<<1, 128>>>(p, q); k2<<<1, 128>>>(p); }\n")
    n = t.norm()
    assert "BlockScanT(ts, item).InclusiveSum(x, y, agg)" in n
    assert "using BlockScanT = cub::BlockScan<T, B>;" in n
    assert "typename BlockScanT::TempStorage" in n
    assert "typedef cub::BlockReduce<float, 128> R;" in n      # the typedef is not a construction
    assert "return R(ts, item).Sum(v)" in n
    assert re.search(r"float bsum\(float v, const sycl::nd_item<\d>& item\)", n)
    assert "cub::BlockLoad<float, 128, 2> ld(item);" in n


def test_cub_member_alias_of_traits_class_gets_the_item():
    t = T("#include <cub/cub.cuh>\n"
          "template <int B> struct Traits {\n"
          "  using LoadT = cub::BlockLoad<float, B, 4, cub::BLOCK_LOAD_WARP_TRANSPOSE>;\n"
          "  using ScanT = cub::BlockScan<float, B>; };\n"
          "template <class Kt> __global__ void k(const float *in, float *out) {\n"
          "  __shared__ typename Kt::LoadT::TempStorage ls;\n"
          "  __shared__ typename Kt::ScanT::TempStorage ss;\n"
          "  float v[4];\n"
          "  typename Kt::LoadT(ls).Load(in, v);\n"
          "  typename Kt::ScanT scan(ss);\n"
          "  scan.InclusiveSum(v, v);\n"
          "  out[threadIdx.x] = v[0]; }\n"
          "void h(float *p, float *q) { k<Traits<128>><<<1, 128>>>(p, q); }\n")
    n = t.norm()
    assert "typename Kt::LoadT(ls, item).Load(in, v)" in n
    assert "typename Kt::ScanT scan(ss, item);" in n
    assert "typename Kt::LoadT::TempStorage" in n and "TempStorage(" not in n
    assert re.search(r"void k\(const float \*in, float \*out, const sycl::nd_item<\d>& item", n)


def test_vector_type_reads_become_vector_loads():
    t = T("__global__ void k(const unsigned char *B, const float *A, int4 *o, int i) {\n"
          "  unsigned char lb[16]; float la[4];\n"
          "  reinterpret_cast<int4(&)[1]>(lb)[0] = reinterpret_cast<const int4*>(B)[i + 1];\n"
          "  reinterpret_cast<float4&>(la) = *reinterpret_cast<const float4 *>(A);\n"
          "  reinterpret_cast<int4*>(o)[i] = reinterpret_cast<const int4*>(B)[0];\n"
          "  int x = reinterpret_cast<const int4*>(B)[i].x;\n"
          "  volatile int4 *vp = reinterpret_cast<volatile int4*>(o); o[1].y = vp[0].x;\n"
          "  o[0].x = lb[3] + (int)la[1] + x; }\n"
          "void h(const unsigned char *b, const float *a, int4 *o) { k<<<1, 32>>>(b, a, o, 0); }\n")
    n = t.norm()
    # assignments land by memcpy (the destination may be a punned local array)
    assert "cu2sycl::vassign(reinterpret_cast<int4(&)[1]>(lb)[0] , reinterpret_cast<const int4*>(B) + (i + 1));" in n
    assert "cu2sycl::vassign(reinterpret_cast<float4&>(la) , reinterpret_cast<const float4 *>(A));" in n
    assert "cu2sycl::vassign(reinterpret_cast<int4*>(o)[i] , reinterpret_cast<const int4*>(B) + (0));" in n
    assert "int x = reinterpret_cast<const int4*>(B)[i].x;" in n           # member read: unchanged
    assert n.count("cu2sycl::vassign(") == 3 and "vload" not in n
    t = T("__global__ void k(const int4 *p, int *o) { int4 v = p[0]; const int4 w = reinterpret_cast<const int4*>(o)[1];\n"
          "  o[0] = v.x + w.y; }\nvoid h(const int4 *p, int *o) { k<<<1, 1>>>(p, o); }\n")
    assert "const int4 w = cu2sycl::vload(reinterpret_cast<const int4*>(o) + (1));" in t.norm()


def test_cub_alias_through_traits_member_alias():
    t = T("#include <cub/cub.cuh>\n"
          "template <bool V, int B> struct Pick { using Type = cub::BlockRadixSort<unsigned, B, 4>; };\n"
          "template <int B> __global__ void k(unsigned *o) {\n"
          "  using SortT = typename Pick<B != 0, B>::Type;\n"
          "  __shared__ typename SortT::TempStorage ts;\n"
          "  unsigned x[4] = {o[0], o[1], o[2], o[3]};\n"
          "  SortT(ts).Sort(x, 0, 16);\n"
          "  cub::BlockAdjacentDifference<unsigned, B>(ts.u.keys).SubtractLeft(x, x, cub::Sum()); o[0] = x[0]; }\n"
          "void h(unsigned *p) { k<64><<<1, 64>>>(p); }\n")
    n = t.norm()
    assert "SortT(ts, item).Sort(x, 0, 16)" in n
    assert "cub::BlockAdjacentDifference<unsigned, B>(ts.u.keys, item)" in n


def test_cub_namespace_alias_and_warp_reduce():
    t = T("#include <cub/cub.cuh>\nnamespace my_cub = cub;\n"
          "template <int B> __global__ void k(const float *in, float *out) {\n"
          "  typedef my_cub::BlockLoad<float, B, 2, my_cub::BLOCK_LOAD_WARP_TRANSPOSE> LoadT;\n"
          "  typedef my_cub::WarpReduce<float, 8> WR;\n"
          "  __shared__ typename LoadT::TempStorage lt;\n"
          "  __shared__ typename WR::TempStorage wr[B / 8];\n"
          "  float v[2];\n"
          "  LoadT(lt).Load(in, v);\n"
          "  float m = WR(wr[threadIdx.x / 8]).Reduce(v[0] + v[1], my_cub::Max());\n"
          "  out[threadIdx.x] = my_cub::BlockReduce<float, B>().Sum(m); }\n"
          "void h(float *p, float *q) { k<64><<<1, 64>>>(p, q); }\n")
    n = t.norm()
    assert "LoadT(lt, item).Load(in, v)" in n
    assert "WR(wr[unsigned(item.get_local_id(0)) / 8], item).Reduce(" in n
    assert "my_cub::BlockReduce<float, B>(item).Sum(m)" in n


def test_shared_anonymous_union_of_temp_storages():
    t = T("#include <cub/cub.cuh>\n"
          "template <int B> __global__ void k(const float *in, float *out) {\n"
          "  typedef cub::BlockLoad<float, B, 2, cub::BLOCK_LOAD_WARP_TRANSPOSE> Load;\n"
          "  typedef cub::BlockReduce<float, B> Reduce;\n"
          "  __shared__ union {\n"
          "    typename Load::TempStorage load;\n"
          "    typename Reduce::TempStorage reduce;\n"
          "  } temp_storage;\n"
          "  __shared__ struct Pair { half a; float b; } pairs[4], one;\n"
          "  float v[2];\n"
          "  Load(temp_storage.load).Load(in, v);\n"
          "  __syncthreads();\n"
          "  pairs[0].b = one.b;\n"
          "  out[threadIdx.x] = Reduce(temp_storage.reduce).Sum(v[0]); }\n"
          "void h(float *p, float *q) { k<64><<<1, 64>>>(p, q); }\n")
    n = t.norm()
    assert "__shared__" not in n
    assert "union cu2sycl_shared_k_temp_storage {" in n
    assert ("cu2sycl_shared_k_temp_storage& temp_storage = *sycl::ext::oneapi::group_local_memory_for_overwrite"
            "<cu2sycl_shared_k_temp_storage>(item.get_group());") in n
    assert re.search(r"struct Pair \{ half a; float b; \} ;", n)
    assert "Pair (&pairs)[4] = *sycl::ext::oneapi::group_local_memory_for_overwrite<Pair[4]>(" in n
    assert "Pair& one = " in n
    assert "Load(temp_storage.load, item).Load(in, v)" in n


def test_angle_include_of_project_cuh_is_renamed():
    res, _ = translate_sources({"a/k.cu": "#include <ops.cuh>\n#include <cub/cub.cuh>\n#include <other.cuh>\n",
                                "a/inc/ops.cuh": "#pragma once\n"}, Options())
    by = {r.path.name: r for r in res}
    assert "#include <ops.hpp>" in by["k.cu"].text
    assert "#include <other.cuh>" in by["k.cu"].text          # not a project file: left alone


def test_cub_unqualified_under_using_namespace():
    t = T("#include <cub/cub.cuh>\nusing namespace cub;\n"
          "__global__ void k(int *o) { BlockStore<int, 64, 1>().Store(o, (int (&)[1])o[threadIdx.x]); }\n"
          "void h(int *o) { k<<<1, 64>>>(o); }\n")
    assert "BlockStore<int, 64, 1>(item).Store(" in t.norm()


def test_malloc_status_and_free_memory():
    t = T("int h(float **pp, size_t n) { float *d; cudaError_t e = cudaMalloc(&d, n);\n"
          " if (e == cudaErrorMemoryAllocation) return 1; size_t f, tot; cudaMemGetInfo(&f, &tot);\n"
          " return cudaMallocManaged(pp, n) != cudaSuccess; }\n")
    assert "int e = cu2sycl::malloc_device(&d, n, q);" in t.text
    assert "if (e == 2) return 1;" in t.text
    assert "cu2sycl::mem_get_info(&f, &tot);" in t.text
    assert "return cu2sycl::malloc_shared(pp, n, q) != 0;" in t.text


def test_queue_is_looked_up_after_device_switch():
    # ggml_cuda_device_malloc: the default queue belongs to the device selected
    # by the helper, so it must not be taken once on function entry
    t = T("void set_dev(int d) { int c; cudaGetDevice(&c); if (c != d) cudaSetDevice(d); }\n"
          "cudaError_t dmalloc(void **p, size_t n, int d) { set_dev(d); return cudaMalloc(p, n); }\n"
          "void other(float *x) { cudaMemset(x, 0, 4); }\n")
    assert "return cu2sycl::malloc_device(p, n, cu2sycl::default_queue());" in t.text
    assert t.text.count("sycl::queue& q = cu2sycl::default_queue();") == 1   # only in other()
    assert "if (c != d) cu2sycl::set_device(d);" in t.text


def test_host_runtime_gaps():
    t = T("void h(void *buf, size_t n, char *pci, int *v, cudaStream_t s, float *a, float *b) {\n"
          " void *dp; cudaHostRegister(buf, n, cudaHostRegisterPortable | cudaHostRegisterReadOnly);\n"
          " cudaHostGetDevicePointer(&dp, buf, 0); cudaHostUnregister(buf);\n"
          " cudaDeviceCanAccessPeer(v, 0, 1); cudaDeviceEnablePeerAccess(1, 0);\n"
          " cudaMemcpyPeerAsync(a, 1, b, 0, n, s); cudaMemcpyPeerAsync(a, 1, b, 0, n, cudaStreamPerThread);\n"
          " cudaStreamCaptureStatus st; cudaStreamIsCapturing(s, &st); cudaRuntimeGetVersion(v);\n"
          " cudaDeviceGetPCIBusId(pci, 32, 0); cudaFuncAttributes fa; cudaFuncGetAttributes(&fa, h);\n"
          " cudaDeviceGetAttribute(v, cudaDevAttrCooperativeLaunch, 0); cudaStream_t ps = cudaStreamPerThread; }\n")
    assert t.has("cu2sycl::host_register(buf, n, 1u | 8u);",
                 "cu2sycl::host_get_device_pointer(reinterpret_cast<void**>(&dp), buf, 0);",
                 "cu2sycl::host_unregister(buf);", "cu2sycl::device_can_access_peer(v, 0, 1);",
                 "cu2sycl::device_enable_peer_access(1, 0);",
                 "cu2sycl::memcpy_peer(cu2sycl::stream(s), a, 1, b, 0, n, false);",
                 "cu2sycl::memcpy_peer(q, a, 1, b, 0, n, false);",
                 "int st; st = 0;", "cu2sycl::runtime_version(v);",
                 "cu2sycl::device_pci_bus_id(pci, 32, 0);",
                 "cu2sycl::func_attributes fa; cu2sycl::func_get_attributes(&fa, h);",
                 "cu2sycl::device_attribute(v, 0, [](const cu2sycl::device_prop &p_) { return (int)(p_.cooperativeLaunch); });",
                 "cu2sycl::stream_t ps = nullptr;")
    assert "UNSUPPORTED-API" not in t.codes and "NOOP" not in t.codes
FNPTR_TABLE = (
    "typedef void (*load_t)(int *x, int i);\n"
    "__device__ void load_a(int *x, int i) { x[i] = threadIdx.x; }\n"
    "__device__ void load_b(int *x, int i) { x[i] = 0; }\n"
    "struct fns { int n; load_t load; constexpr __host__ __device__ fns(int n, load_t l) : n(n), load(l) {} };\n"
    "template <int k> static constexpr __device__ fns get() { return k ? fns(1, load_a) : fns(2, load_b); }\n"
    "template <int k> static constexpr __device__ load_t get_load() { return get<k>().load; }\n"
    "template <int k> __global__ void kern(int *x) {\n"
    "  constexpr load_t load = get_load<k>();\n"
    "  load(x, 0);\n"
    "}\n"
    "void h(int *x) { kern<1><<<1, 32>>>(x); }\n")


def test_fnptr_constexpr_table_threads_item():
    t = T(FNPTR_TABLE, inline=False)
    n = t.norm()
    assert "typedef void (*load_t)(int *x, int i, const sycl::nd_item<1>& item);" in n
    assert "void load_b(int *x, int i, const sycl::nd_item<1>& item)" in n     # same type as load_a
    assert "load(x, 0, item);" in n
    assert "static constexpr fns get()" in n                 # taking an address is not a call
    assert "FNPTR-RUNTIME" not in t.codes


def test_fnptr_template_parameter_and_inline_declarator():
    t = T("using op_t = float (*)(float);\n"
          "__device__ float lane(float v) { return v + threadIdx.x; }\n"
          "__device__ float neg(float v) { return -v; }\n"
          "__device__ void st(int *o) { o[threadIdx.x] = 1; }\n"
          "template <op_t F, void (*G)(int *)> __global__ void k(float *x, int *o) { x[0] = F(x[0]); G(o); }\n"
          "void h(float *x, int *o) { k<lane, st><<<1, 32>>>(x, o); k<neg, st><<<1, 32>>>(x, o); }\n")
    n = t.norm()
    assert "using op_t = float (*)(float, const sycl::nd_item<1>& item);" in n
    assert "float neg(float v, const sycl::nd_item<1>& item)" in n
    assert "void (*G)(int *, const sycl::nd_item<1>& item)" in n
    assert "x[0] = F(x[0], item); G(o, item);" in n
    assert "FNPTR-RUNTIME" not in t.codes


def test_fnptr_untouched_without_implicits():
    t = T("typedef float (*op_t)(float);\n"
          "__device__ float twice(float v) { return 2 * v; }\n"
          "template <op_t F> __global__ void k(float *x) { x[threadIdx.x] = F(x[threadIdx.x]); }\n"
          "void h(float *x) { k<twice><<<1, 32>>>(x); }\n")
    assert "typedef float (*op_t)(float);" in t.text
    assert "F(x[unsigned(item.get_local_id(0))])" in t.text


def test_fnptr_runtime_pointers_are_diagnosed():
    t = T("typedef int (*op_t)(int);\n"
          "__device__ int lane(int v) { return v + threadIdx.x; }\n"
          "__device__ op_t d_op = lane;\n"
          "__device__ int apply(op_t f, int v) { return f(v); }\n"
          "__global__ void k(int *x) { x[0] = apply(lane, x[0]); }\n")
    assert t.codes.count("FNPTR-RUNTIME") == 2
    assert any(d.level == "error" and d.code == "FNPTR-RUNTIME" for d in t.diags.items)   # the __device__ variable
    assert "return f(v, item);" in t.text                    # still type-correct


def test_kernel_pointer_typedef_is_not_extended():
    t = T("typedef void (*kern_t)(float *);\n"
          "__global__ void ka(float *o) { o[threadIdx.x] = 1; }\n"
          "void h(float *o) { kern_t k = ka; k<<<1, 32>>>(o); }\n")
    assert "typedef void (*kern_t)(float *);" in t.text


def test_launch_grid_type_comes_from_the_launching_function():
    # ggml convert.cu: 'dim3 num_blocks' in one launcher, 'int num_blocks' in another
    t = T("__global__ void a(float *y) { y[blockIdx.y * 32 + threadIdx.x] = 1; }\n"
          "__global__ void b(float *y) { y[blockIdx.x * 32 + threadIdx.x] = 2; }\n"
          "void la(float *y, int n) { const dim3 num_blocks(n, 2, 1); a<<<num_blocks, 32>>>(y); }\n"
          "void lb(float *y, int n) { const int num_blocks = (n + 31) / 32; b<<<num_blocks, 32>>>(y); }\n")
    assert "num_blocks.z, num_blocks.y, num_blocks.x" in t.text
    assert "sycl::range<1>(num_blocks)" in t.text


def test_void_cast_of_status_api_and_isnanf_and_unsupported_apis():
    t = T("#include <cooperative_groups.h>\n"
          "namespace cg = cooperative_groups;\n"
          "__global__ void k(float *y) { const cg::grid_group g = cg::this_grid();\n"
          "  if (__isnanf(y[threadIdx.x])) y[threadIdx.x] = 0; g.sync(); }\n"
          "int main() { int id = -1; (void)cudaGetDevice(&id); cudaStream_t s = 0;\n"
          "  int a = cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed);\n"
          "  void *args[] = {nullptr}; int b = cudaLaunchCooperativeKernel((void *)k, 1, 32, args, 0, s);\n"
          "  return a + b + id; }\n")
    assert "(void)(id = cu2sycl::get_device());" in t.text
    assert "cu2sycl::bits_isnan(" in t.text and "__isnanf" not in t.text
    assert "cu2sycl::stream_begin_capture(s)" in t.text and "cu2sycl::unsupported_api(801)" in t.text
    assert "cg::grid_group" in t.text
    assert [d.level for d in t.diags.items if d.code == "COOP-GRID"] == ["warning", "warning"]


# ---------------------------------------------------------------------------
# cudaLaunchKernelEx / programmatic dependent launch

LEX_KERNEL = ("__global__ void k(const int * in, int * out, int a) {\n"
              "    extern __shared__ int tmp[];\n"
              "    cudaGridDependencySynchronize();\n"
              "    tmp[threadIdx.x] = in[threadIdx.x]; __syncthreads();\n"
              "    cudaTriggerProgrammaticLaunchCompletion();\n"
              "    out[threadIdx.x] = tmp[0] + a;\n"
              "}\n")


def test_launch_kernel_ex_direct_call_is_a_launch():
    t = T(LEX_KERNEL +
          "int run(const int * in, int * out, cudaStream_t s) {\n"
          "    cudaLaunchAttribute attr;\n"
          "    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;\n"
          "    attr.val.programmaticStreamSerializationAllowed = 1;\n"
          "    cudaLaunchConfig_t cfg = {};\n"
          "    cfg.gridDim = dim3(4); cfg.blockDim = dim3(64); cfg.dynamicSmemBytes = 256;\n"
          "    cfg.stream = s; cfg.attrs = &attr; cfg.numAttrs = 1;\n"
          "    CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, in, out, 3));\n"
          "    return 0;\n"
          "}\n")
    code = code_only(t.text)
    assert "cudaLaunchKernelEx" not in code
    assert "const auto &cfg_ex_ = cfg;" in code
    assert "cu2sycl::stream(cfg_ex_.stream)" in code
    assert "sycl::range<1>((cfg_ex_.dynamicSmemBytes + 15) / 16)" in code
    assert "sycl::nd_range<3>(sycl::range<3>(grid_ex_) * sycl::range<3>(block_ex_), sycl::range<3>(block_ex_))" in code
    assert "k(in, out, 3, item, &dyn_smem_acc[0]);" in code
    # device-side PDL calls are no-ops, not diagnostics
    assert "cudaGridDependencySynchronize" not in code and "cudaTriggerProgrammatic" not in code
    assert "DEVICE-API" not in t.codes and "UNSUPPORTED-API" not in t.codes


def test_launch_kernel_ex_status_forms():
    t = T("template <typename T> __global__ void z(T * x) { x[threadIdx.x] = 0; }\n"
          "cudaError_t a(float * x, cudaLaunchConfig_t * c) { return cudaLaunchKernelEx(c, z<float>, x); }\n"
          "void b(float * x, const cudaLaunchConfig_t & c, bool f) {\n"
          "    cudaError_t e = cudaLaunchKernelEx(&c, &z<float>, x);\n"
          "    if (f) e = cudaLaunchKernelEx(&c, z<float>, x);\n"
          "}\n")
    code = code_only(t.text)
    assert "cudaLaunchKernelEx" not in code
    assert "const auto &cfg_ex_ = *(c);" in code and "return 0;" in code
    assert "int e = 0;" in code
    assert re.search(r"if \(f\) \{\s*\{.*e = 0;\s*\}", code, re.S)
    assert code.count("z<float>(x, item);") == 3


def test_launch_kernel_ex_in_expression_is_reported():
    t = T(LEX_KERNEL +
          "bool run(const int * in, int * out, cudaLaunchConfig_t c) {\n"
          "    return cudaLaunchKernelEx(&c, k, in, out, 1) == cudaSuccess;\n"
          "}\n")
    assert "UNSUPPORTED-API" in t.codes


GGML_PDL = (
    "#include <utility>\n"
    "#if !defined(GGML_USE_HIP) && (CUDART_VERSION >= 12030 || CUDART_VERSION >= 11080)\n"
    "#define USE_PDL\n#endif\n"
    "#if CUDART_VERSION >= 11070\n#define USE_CUB\n#endif\n"
    "struct lparams { dim3 grid; dim3 block; size_t smem; cudaStream_t stream; };\n"
    "bool can_use_pdl(const void * k);\n"
    "template <typename Kernel, typename... Args>\n"
    "static void klaunch(Kernel kernel, const lparams & lp, Args&&... args) {\n"
    "#if defined(USE_PDL)\n"
    "    if (can_use_pdl(reinterpret_cast<const void *>(kernel))) {\n"
    "        cudaLaunchConfig_t cfg = {};\n"
    "        cfg.gridDim = lp.grid; cfg.blockDim = lp.block; cfg.dynamicSmemBytes = lp.smem; cfg.stream = lp.stream;\n"
    "        CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...));\n"
    "        return;\n"
    "    }\n"
    "#endif\n"
    "#ifdef USE_CUB\n"
    "    cub_marker();\n"
    "#endif\n"
    "    kernel<<<lp.grid, lp.block, lp.smem, lp.stream>>>(std::forward<Args>(args)...);\n"
    "}\n")


def test_launch_wrapper_copy_keeps_only_the_plain_launch_of_a_pdl_wrapper():
    # USE_PDL is defined for CUDART_VERSION 12000, but its block is a
    # cudaLaunchKernelEx alternative to the <<<>>> fallback: copies keep only
    # the fallback.  USE_CUB (also on at 12000) is kept like in the rest of the TU.
    t = T(GGML_PDL + LEX_KERNEL +
          "void run(const int * in, int * out, cudaStream_t s) {\n"
          "    const lparams lp = {dim3(2), dim3(32), 128, s};\n"
          "    klaunch(k, lp, in, out, 5);\n"
          "}\n")
    run = code_only(t.text).split("void run")[1]
    assert "can_use_pdl" not in run and "cfg_ex_" not in run
    assert "cub_marker();" in run
    assert run.count("k(in, out, 5, item, &dyn_smem_acc[0]);") == 1


def test_version_test_three_valued():
    from cu2sycl.wrappers import version_test
    assert version_test("CUDART_VERSION >= 11080") is True
    assert version_test("CUDART_VERSION >= 12080") is False
    assert version_test("!defined(GGML_USE_HIP) && CUDART_VERSION >= 11080") is None
    assert version_test("!defined(GGML_USE_HIP) && CUDART_VERSION >= 12080") is False
    assert version_test("defined(X) || CUDART_VERSION >= 11000") is True
    assert version_test("CUDART_VERSION < 11020") is False


def test_fp8_header_and_types_used_in_kernel():
    t = T("#include <cuda_fp8.h>\n"
          "__global__ void k(const unsigned char * q, float * o, const __nv_fp8x2_e4m3 * p, float2 * o2) {\n"
          "    __nv_fp8_e4m3 v; v.__x = q[threadIdx.x];\n"
          "    o[threadIdx.x] = static_cast<float>(v);\n"
          "    o2[threadIdx.x] = __half22float2(static_cast<half2>(__nv_cvt_fp8x2_to_halfraw2(p[threadIdx.x].__x, __NV_E4M3)));\n"
          "}\n")
    assert '#include "cu2sycl/fp8.hpp"' in t.text
    assert "v.__x = q[unsigned(item.get_local_id(2))];" in t.text or "v.__x = q[" in t.text
    assert "__nv_cvt_fp8x2_to_halfraw2(" in t.text
def test_shared_default_is_group_local_memory():
    t = T("__global__ void k(float *o) { __shared__ float t[64]; t[threadIdx.x] = o[threadIdx.x];\n"
          "  __syncthreads(); o[threadIdx.x] = t[63 - threadIdx.x]; }\nvoid h(float *o) { k<<<1, 64>>>(o); }\n")
    assert "group_local_memory_for_overwrite<float[64]>(item.get_group())" in t.text
    assert "local_accessor" not in t.text and "cu2sycl::launch(q," in t.text


# ---------------------------------------------------------------------------
# bug classes found by the agent-port benchmark (synthetic reproductions,
# written from the class description only; see bench/holdout/burned.json)

K1 = "__global__ void k(float *a, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) a[i] = 1.f; }\n"


def _no_scalar_range_of(text: str, *names: str) -> None:
    """No 'sycl::range<..>(.., name)' that treats a dim3 as a scalar extent."""
    for n in names:
        assert not re.search(r"sycl::range<\d>\((?:[^()]*,\s*)?" + re.escape(n) + r"\)", text) or \
            re.search(r"sycl::range<3>\(" + re.escape(n) + r"\)", text), text


def test_dim3_reference_parameter_launch():
    t = T(K1 + "void h(float *a, int n, const dim3 &g, const dim3 &b) { k<<<g, b>>>(a, n); }\n")
    assert "sycl::range<3>(g)" in t.text and "sycl::range<3>(b)" in t.text
    assert "range<3>(1, 1, g)" not in t.text


def test_dim3_auto_variable_launch():
    t = T(K1 + "void h(float *a, int n) { auto g = dim3((n + 255) / 256); auto b = dim3(256); k<<<g, b>>>(a, n); }\n")
    assert "range<3>(1, 1, g)" not in t.text and "sycl::range<3>(g)" in t.text


def test_dim3_struct_member_launch():
    src = K1 + ("struct Cfg { dim3 grid; dim3 block; };\n"
                "void h(float *a, int n, Cfg c, const Cfg *p) { k<<<c.grid, c.block>>>(a, n); k<<<p->grid, p->block>>>(a, n); }\n")
    t = T(src)
    assert "const dim3 grid_ = c.grid;" in t.text and "const dim3 grid_ = p->grid;" in t.text
    assert "(1, 1, c.grid)" not in t.text and "(1, 1, p->grid)" not in t.text


def test_member_config_of_unseen_type_uses_dim_x():
    # 1-D kernel, launch size taken from a member whose type is not visible: the
    # runtime helper accepts an integer or a dim3
    t = T(K1 + "struct Launch; int blocks_of(const Launch &);\n"
               "void h(float *a, int n, const Launch *l) { k<<<l->nblk, 256>>>(a, n); }\n")
    assert "cu2sycl::dim_x(l->nblk)" in t.text
    t2 = T(K1 + "void h(float *a, int n) { k<<<(n + 255) / 256, 256>>>(a, n); }\n")
    assert "dim_x" not in t2.text   # plain scalar launches are unchanged


def test_id_range_int_constant_launch_warns():
    t = T(K1 + "void h(float *a) { k<<<9000000, 256>>>(a, 0); }\n")
    assert "ID-RANGE-INT" in t.codes
    msg = next(d.message for d in t.diags.items if d.code == "ID-RANGE-INT")
    assert "-fno-sycl-id-queries-fit-in-int" in msg


def test_id_range_int_64bit_grid_warns():
    t = T(K1 + "void h(float *a, size_t n) { k<<<(n + 255) / 256, 256>>>(a, (int)n); }\n")
    assert "ID-RANGE-INT" in t.codes
    t = T(K1 + "void h(float *a, int n) { k<<<(long)(n + 255) / 256, 256>>>(a, n); }\n")
    assert "ID-RANGE-INT" in t.codes


def test_id_range_int_quiet_for_int_launches():
    t = T(K1 + "void h(float *a, int n) { int blocks = (n + 255) / 256; k<<<blocks, 256>>>(a, n); k<<<64, 256>>>(a, n); }\n")
    assert "ID-RANGE-INT" not in t.codes


def test_nv_atomic_builtins_translated():
    t = T("__global__ void k(int *c, float *f) {\n"
          "  __nv_atomic_fetch_add(c, 1, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);\n"
          "  int v = __nv_atomic_load_n(c, __NV_ATOMIC_ACQUIRE);\n"
          "  __nv_atomic_store_n(c + 1, v, __NV_ATOMIC_RELEASE, __NV_THREAD_SCOPE_BLOCK);\n"
          "  int e = 0; __nv_atomic_compare_exchange_n(c, &e, 5, false, __NV_ATOMIC_ACQ_REL, __NV_ATOMIC_RELAXED);\n"
          "  __nv_atomic_thread_fence(__NV_ATOMIC_SEQ_CST, __NV_THREAD_SCOPE_DEVICE);\n"
          "}\n")
    for op in ("fetch_add", "load_n", "store_n", "compare_exchange_n", "thread_fence"):
        assert f"cu2sycl::nv_atomic_{op}(" in t.text
    assert "__nv_atomic_" not in code_only(t.text).replace("cu2sycl::nv_atomic_", "")
    assert "UNSUPPORTED-API" not in t.codes


def test_unknown_nv_atomic_builtin_warns():
    t = T("__global__ void k(int *c) { __nv_atomic_frobnicate(c, 1); }\n")
    assert "UNSUPPORTED-API" in t.codes


def test_cuda_version_guard_warns():
    t = T("__device__ float ld(float *p) {\n#if CUDA_VERSION >= 12000\n"
          "  return __nv_atomic_load_n(p, __NV_ATOMIC_RELAXED);\n#else\n  return *(volatile float *)p;\n#endif\n}\n")
    assert "VERSION-GUARD" in t.codes
    assert "cu2sycl::nv_atomic_load_n(p, __NV_ATOMIC_RELAXED)" in t.text   # both branches are valid SYCL


def test_const_restrict_kernel_params_read_through_ldg():
    src = ("__global__ void k(const float *__restrict__ a, const int* __restrict__ idx, float *__restrict__ o,\n"
           "                  const float *b, const float* __restrict__ c) {\n"
           "  int i = threadIdx.x; float s = a[i] + a[idx[i]] + b[i]; const float *q = &a[i]; s += sizeof(a[0]);\n"
           "  o[i] = s * a[i + 1]; { const float *c = b; s += c[0]; }\n}\n"
           "__device__ float d(const float *__restrict__ a) { return a[0]; }\n")
    code = code_only(T(src).text)
    assert "float s = cu2sycl::ldg(&a[i]) + cu2sycl::ldg(&a[cu2sycl::ldg(&idx[i])]) + b[i];" in code
    assert "const float *q = &a[i]; s += sizeof(a[0]);" in code       # address / unevaluated: unchanged
    assert "o[i] = s * cu2sycl::ldg(&a[i + 1]);" in code
    assert "s += c[0];" in code                                    # redeclared name is not the parameter
    assert "return a[0];" in code                                  # device functions: kernel params only
    assert "ldg" not in code_only(T(src, ldg=False).text)


def test_device_abs_fabs_use_sycl_fabs():
    # C/C++ library fabs and floating abs become compare-and-select in DPC++ device code
    t = T("template <typename T> __device__ T g(T v) { return fabs(v) + abs(v) + std::fabs(v); }\n"
          "__global__ void k(float *o, const float *d, double *e, int n) {\n"
          " o[0] = abs(d[0]) + std::abs(d[1]) + fabs(d[2]) + g(d[3]); e[0] = fabs(e[1]); o[1] = abs(n) + std::abs(n); }\n"
          "void h(float x) { float y = abs(x); }\n")
    code = code_only(t.text)
    assert "return cu2sycl::fabs_any(v) + cu2sycl::abs_any(v) + cu2sycl::fabs_any(v);" in code
    assert "o[0] = sycl::fabs(d[0]) + sycl::fabs(d[1]) + sycl::fabs(d[2]) + g(d[3]);" in code
    assert "e[0] = sycl::fabs(e[1]);" in code
    assert "o[1] = abs(n) + std::abs(n);" in code          # integer abs stays
    assert "float y = abs(x);" in code                     # host code untouched


def test_f_suffixed_math_in_templates_qualified():
    # bug class 3d: an f-suffixed C math call whose argument type the type
    # inference cannot see (template parameter) stayed unqualified; it is now
    # mapped exactly as C defines it (argument converted to float)
    t = T("template <typename T> __device__ T f(T x) { return sqrtf(x); }\n"
          "template <typename T> __global__ void k(T *a) { a[0] = f(a[0]) + expf(a[1]); }\n"
          "void h(float *a) { k<float><<<1, 1>>>(a); }\n")
    assert "cu2sycl::sqrt_rn(static_cast<float>(x))" in t.text
    assert "sycl::exp(static_cast<float>(a[1]))" in t.text
    t = T("__global__ void k(double *a, int n) { a[0] = sqrtf(a[1]) + fabsf(n); }\n")
    # any non-float argument converts to float, as C does (fabsf left as is is slow on DPC++)
    assert "cu2sycl::sqrt_rn(static_cast<float>(a[1]))" in t.text and "sycl::fabs(static_cast<float>(n))" in t.text
    t = T("#define W 0.5f\n__global__ void k(float *a) { a[0] = fabsf(W * a[1]); }\n")
    assert "sycl::fabs(static_cast<float>(W * a[1]))" in t.text          # type the inference cannot see
    t = T("__global__ void k(float *a) { a[0] = sqrtf(a[1]); }\n")
    assert "cu2sycl::sqrt_rn(a[1])" in t.text                            # provably float: no cast


def test_cub_alias_with_the_class_name():
    # 'using BlockReduce = cub::BlockReduce<..>' (alias spelled like the CUB class,
    # no 'using namespace cub'): constructions through the alias still get the item
    t = T("#include <cub/cub.cuh>\n"
          "struct Add { __device__ float operator()(float a, float b) const { return a + b; } };\n"
          "template <typename T> __global__ void k(const T *in, float *out) {\n"
          "  using BlockReduce = cub::BlockReduce<float, 1024>;\n"
          "  __shared__ typename BlockReduce::TempStorage st;\n"
          "  float v = BlockReduce(st).Reduce((float)in[threadIdx.x], Add{}, blockDim.x);\n"
          "  if (threadIdx.x == 0) out[blockIdx.x] = v; }\n"
          "void h(const float *p, float *q) { k<float><<<1, 256>>>(p, q); }\n")
    n = t.norm()
    assert "using BlockReduce = cub::BlockReduce<float, 1024>;" in n
    assert "typename BlockReduce::TempStorage" in n
    assert "BlockReduce(st, item).Reduce(" in n


def test_kernel_defined_by_function_like_macro():
    # '#define DEFINE_K(name, ...) template <..., __VA_ARGS__> __global__ void name(...)':
    # the macro is expanded at its use so the kernel is seen (item, dynamic smem)
    t = T("struct P { float *o; int n; };\n"
          "#define DEFINE_K(kernelName, ...) \\\n"
          "template <typename T, __VA_ARGS__> \\\n"
          "__global__ void kernelName(__grid_constant__ const P params)\n"
          "DEFINE_K(kern, int M, bool B) {\n"
          "  extern __shared__ char smem[];\n"
          "  if (threadIdx.x < params.n) params.o[threadIdx.x] = M + smem[0];\n"
          "}\n"
          "int main() { P p; kern<float, 3, true><<<1, 32, 64>>>(p); }\n")
    assert "UNKNOWN-KERNEL" not in t.codes
    n = t.norm()
    assert "template <typename T, int M, bool B>" in n
    assert re.search(r"void kern\(const P params, const sycl::nd_item<1>& item, "
                     r"cu2sycl::smem_chunk\* dyn_smem\)", n)
    assert "kern<float, 3, true>(p, item, &dyn_smem_acc[0]);" in n


def test_static_local_kernel_args_are_copied_before_launch():
    # a lambda does not capture function-local statics: the kernel would use
    # the host variable itself; CUDA passes its value at launch
    t = T("__global__ void k(float *p, int n) { if (threadIdx.x < n) p[threadIdx.x] = 1.f; }\n"
          "void run(int n) {\n"
          "  static float *sink = nullptr;\n"
          "  static int calls = 0, m = 4;\n"
          "  float *local = sink;\n"
          "  k<<<1, 32>>>(sink, n);\n"
          "  k<<<1, 32>>>(local, m);\n"
          "  ++calls;\n"
          "}\n")
    n = t.norm()
    assert "auto p_arg = sink;" in n and "k(p_arg, n, item);" in n
    assert "auto n_arg = m;" in n and "k(local, n_arg, item);" in n


def test_qualifier_macros_mark_device_functions():
    # '#define DEV __forceinline__ __device__' (with a non-CUDA '#else inline'
    # definition, as libraries write it): functions declared with the macro are
    # device code; __forceinline__ inside the macro becomes always_inline
    t = T("#if defined(__CUDACC__)\n"
          "#define MY_HD __forceinline__ __device__ __host__\n"
          "#define MY_DEV __forceinline__ __device__\n"
          "#else\n#define MY_HD inline\n#define MY_DEV inline\n#endif\n"
          "MY_DEV int lane() { return threadIdx.x % 32; }\n"
          "MY_HD bool first() {\n#if defined(__CUDA_ARCH__)\n"
          "  return threadIdx.x == 0 && blockIdx.x == 0;\n#else\n  return false;\n#endif\n}\n"
          "__global__ void k(int *o) { o[threadIdx.x] = lane() + (first() ? 100 : 0); }\n"
          "int main() { int *o; k<<<1, 64>>>(o); return 0; }\n")
    n = t.norm()
    # (pure-qualifier alias macros are expanded at their uses, the CUDA definition)
    assert "inline __attribute__((always_inline)) int lane(const sycl::nd_item<1>& item)" in n
    assert "inline __attribute__((always_inline)) bool first() { const sycl::nd_item<1> item = " \
           "cu2sycl::this_nd_item<1>();" in n
    assert "lane(item) + (first() ? 100 : 0)" in n
    assert "__forceinline__" not in n and "MY_DEV" not in code_only(t.text).split("#endif", 1)[-1]
    assert "threadIdx" not in code_only(t.text).split("#else")[-1]


def test_define_pragma_becomes_Pragma_operator():
    # nvcc expands '#pragma' in an object-like macro body; clang needs _Pragma
    t = T("#if defined(__CUDA_ARCH__)\n#define MY_UNROLL #pragma unroll\n#define MY_NO_UNROLL #pragma unroll 1  // x\n"
          "#else\n#define MY_UNROLL\n#endif\n"
          "__global__ void k(int *o) { MY_UNROLL for (int i = 0; i < 4; ++i) o[i] = i; }\n"
          "void h(int *o) { k<<<1, 1>>>(o); }\n")
    assert '#define MY_UNROLL _Pragma("unroll")' in t.text
    assert '#define MY_NO_UNROLL _Pragma("unroll 1")  // x' in t.text


def test_host_device_constexpr_spells_query_at_each_use():
    t = T("__device__ int lane() { return threadIdx.x; }\n"
          "template <int N> __host__ __device__ constexpr int f(int a) { return a + lane() + threadIdx.x; }\n"
          "__global__ void k(int *o) { o[0] = f<1>(2); }\nvoid h(int *o) { k<<<1, 1>>>(o); }\n")
    n = t.norm()
    assert "constexpr int f(int a) { return a + lane(cu2sycl::this_nd_item<1>()) + " \
           "unsigned(cu2sycl::this_nd_item<1>().get_local_id(0)); }" in n


def test_pragma_macro_loop_gets_no_second_unroll():
    t = T("#define MY_UNROLL _Pragma(\"unroll\")\n"
          "__global__ void k(float *o) {\n  float r[4];\n  MY_UNROLL\n  for (int i = 0; i < 4; ++i) r[i] = o[i];\n"
          "  o[0] = r[0] + r[3];\n}\nvoid h(float *o) { k<<<1, 1>>>(o); }\n")
    assert "#pragma unroll" not in t.text


def test_mulhi_args_take_cuda_parameter_types():
    t = T("__global__ void k(int *o, int a, unsigned b) { o[0] = __umulhi(a, b); o[1] = __mulhi(a, b); }\n"
          "void h(int *o) { k<<<1, 1>>>(o, 1, 2u); }\n")
    assert "sycl::mul_hi((unsigned)(a), (unsigned)(b))" in t.text
    assert "sycl::mul_hi((int)(a), (int)(b))" in t.text


def test_driver_entry_point_and_tensor_map_stubs():
    t = T("#include <cuda.h>\nint main() {\n  cudaDriverEntryPointQueryResult st; void *p = nullptr;\n"
          "  int e = cudaGetDriverEntryPoint(\"cuTensorMapEncodeTiled\", &p, cudaEnableDefault, &st);\n"
          "  CUtensorMap m; CUtensorMapSwizzle s = CU_TENSOR_MAP_SWIZZLE_128B;\n"
          "  return e != 0 || st == cudaDriverEntryPointSuccess || s != 3;\n}\n")
    n = t.norm()
    assert "int e = cu2sycl::get_driver_entry_point(\"cuTensorMapEncodeTiled\", &p, &st);" in n
    assert "cu2sycl::tensor_map m; int s = 3;" in n
    assert "UNSUPPORTED-API" not in t.codes


def test_qualified_template_call_passes_item():
    # 'NS::f<T>(...)' (namespace spelled through a macro, as libraries do)
    t = T("#define MY_NS mylib\nnamespace MY_NS {\n"
          "template <typename T, bool B> __device__ void body(T *o) { o[blockIdx.x] = B ? threadIdx.x : 0; }\n}\n"
          "template <typename T> __global__ void k(T *o) { MY_NS::body<T, true>(o); }\n"
          "void h(int *o) { k<int><<<2, 4>>>(o); }\n")
    n = t.norm()
    assert "void k(T *o, const sycl::nd_item<1>& item) { MY_NS::body<T, true>(o, item); }" in n


def test_host_device_item_in_linearised_kernel_queries_flattened_item():
    # warp ops + a block not provably 1-D: the kernel runs with its block
    # flattened into the last dimension (cu2sycl::warp_nd_range), so the HD
    # function queries that nd_item<2> (diagnosed: it cannot see the N-D block)
    t = T("__host__ __device__ int tid() { return threadIdx.x; }\n"
          "__global__ void k(int *o, dim3 b) { o[threadIdx.x] = __shfl_sync(0xffffffffu, tid(), 0) + threadIdx.y; }\n"
          "void h(int *o, dim3 b) { k<<<dim3(2, 2), b>>>(o, b); }\n")
    assert "HD-ITEM-LINEAR" in t.codes
    assert "cu2sycl::this_nd_item<2>()" in t.text
    assert "cu2sycl::warp_item<2>" in t.text
    assert "cu2sycl::warp_nd_range(groups_, wg_)" in t.text


def test_device_function_passed_by_name_becomes_forwarding_lambda():
    t = T("struct Op { __host__ __device__ static void fma(float &d, float a) { d += a; } };\n"
          "namespace ns { __device__ int lane() { return threadIdx.x; } }\n"
          "__device__ float x() { return 1.f; }\n"
          "template <class Fn, class... A> __device__ auto apply(Fn fn, A&&... a) { return fn(a...); }\n"
          "__global__ void k(float *o) { float d = 0, x = 2; apply(Op::fma, d, 1.f);\n"
          "  o[0] = d + apply(ns::lane) + apply(Op::fma, d, x); }\n"
          "void h(float *o) { k<<<1, 1>>>(o); }\n")
    n = t.norm()
    assert "apply([](auto&&... cu2sycl_fa) -> decltype(auto) { return Op::fma(static_cast<decltype(cu2sycl_fa)&&>" \
           "(cu2sycl_fa)...); }, d, 1.f)" in n
    assert "apply([&](auto&&... cu2sycl_fa) -> decltype(auto) { return ns::lane(static_cast<decltype(cu2sycl_fa)&&>" \
           "(cu2sycl_fa)..., item); })" in n
    assert "(cu2sycl_fa)...); }, d, x)" in n        # unqualified names (often locals) stay


def test_nvcc_identity_guards_hold():
    t = T("#if defined(__NVCC__) || defined(__CUDACC_RTC__)\n#define HAS_LDSM 1\n#endif\n"
          "#ifdef __NVCC__\n#define A 1\n#endif\n#ifndef __NVCC__\n#define B 1\n#endif\n"
          "#if defined __NVCC__ && X  // c\n#endif\n__global__ void k() {}\nvoid h() { k<<<1, 1>>>(); }\n")
    # (__CUDACC_RTC__ is nvrtc's, undefined under nvcc)
    assert "#if 1 || 0\n#define HAS_LDSM 1" in t.text
    assert "#if 1 /* cu2sycl: ifdef __NVCC__ (defined under nvcc) */\n#define A 1" in t.text
    assert "#if 0 /* cu2sycl: ifndef __NVCC__ (defined under nvcc) */\n#define B 1" in t.text
    assert "#if 1 && X  // c" in t.text


def test_multi_backend_header_keeps_its_sycl_port():
    # a type with conversions per compiler (CUDA, HIP, SYCL): the CUDA ones are
    # dead here (no __CUDACC__), so the library's own SYCL branch must stay live
    t = T("struct H { unsigned short x;\n"
          "#if defined(__CUDACC__) || defined(__HIPCC__)\n  __host__ __device__ operator __half() const;\n#endif\n"
          "#ifdef SYCL_LANGUAGE_VERSION\n  operator sycl::half() const;\n#endif\n};\n"
          "#if defined(__SYCL_DEVICE_ONLY__)\nint d = 1;\n#endif\n"
          "__global__ void k() {}\nvoid h() { k<<<1, 1>>>(); }\n")
    assert "#ifdef SYCL_LANGUAGE_VERSION\n  operator sycl::half() const;" in t.text
    assert "#if defined(__SYCL_DEVICE_ONLY__)\nint d = 1;" in t.text
    # a source without its own CUDA / HIP tests: its SYCL branches stay dead
    u = T("#ifdef SYCL_LANGUAGE_VERSION\nint b = 1;\n#endif\n__global__ void k() {}\n")
    assert "#if 0 /* cu2sycl: ifdef SYCL_LANGUAGE_VERSION" in u.text


def test_linearised_launch_builds_warp_layout_on_host():
    # warp ops + 2-D block: launched 1-D; the id divisors are prepared on the host
    t = T("__global__ void k(int *o) { o[threadIdx.y * blockDim.x + threadIdx.x] =\n"
          "    __shfl_sync(0xffffffff, (int)blockIdx.y, 0); }\n"
          "void h(int *o, dim3 g, dim3 b) { k<<<g, b>>>(o); }\n")
    out = code_only(t.text)
    assert "cu2sycl::warp_layout<2> wl_(wg_, groups_);" in out or "cu2sycl::warp_layout<3> wl_(wg_, groups_);" in out
    assert "(it_, wl_)" in out and "(it_, wg_, groups_)" not in out


def test_alias_of_an_alias_macro_is_expanded():
    # '#define MAYBE_HD HD' where HD aliases CUDA qualifiers (defined per backend)
    t = T("#if defined(__CUDACC__)\n#define HD __host__ __device__\n#else\n#define HD\n#endif\n"
          "#define MAYBE_HD HD\n"
          "MAYBE_HD inline float twice(float x) { return 2.f * x; }\n"
          "__global__ void k(float *o) { o[threadIdx.x] = twice(o[threadIdx.x]); }\n")
    code = code_only(t.text)
    assert "MAYBE_HD" not in code and " HD " not in code
    assert "twice(float x)" in code


def test_class_template_header_closing_with_shift_token():
    # the header's last '>' is part of a '>>' token: still a class definition
    src = ("#include <type_traits>\n"
           "template <typename T, typename = std::enable_if_t<std::is_same_v<T, float>>>\n"
           "struct msf {\n  __device__ static float val() { return 1.f; }\n};\n"
           "__global__ void k(float *o) { o[0] = msf<float>::val(); }\n")
    out = code_only(T(src).text)
    assert "cu2sycl::symbol" not in out
    assert "struct msf {" in out and "msf<float>::val()" in out


def test_alias_macro_inside_another_macro_body_is_spelled_out():
    # the alias's #define is removed, so a macro that stays must not refer to it
    src = ("#define HD __forceinline__ __host__ __device__\n"
           "#define BINOP(NAME, OP) HD inline int NAME(int a, int b) { return a OP b; }\n"
           "BINOP(add, +)\n"
           "__global__ void k(int *o) { o[threadIdx.x] = add(o[threadIdx.x], 1); }\n")
    out = code_only(T(src).text)
    assert not re.search(r"\bHD\b", out), out
    assert "add(" in out


def test_runtime_bound_loop_annotated_by_pragma_macro_gets_no_second_unroll():
    src = ('#define MY_UNROLL _Pragma("unroll")\n'
           "__global__ void k(float *o, int n) {\n"
           "  MY_UNROLL\n"
           "  for (int i = 0; i < n; ++i) {\n"
           "    o[i] = 1.f;\n"
           "  }\n"
           "}\n")
    out = code_only(T(src).text)
    assert "#pragma unroll" not in out, out


def test_function_qualifier_macro_on_device_variable_is_not_part_of_its_type():
    # CUTLASS: '#define CUTLASS_DEVICE __forceinline__ __device__' also declares a global
    src = ("#define DEV __forceinline__ __device__\n"
           "DEV unsigned *log_buf;\n"
           "DEV void note(unsigned v) { if (log_buf) log_buf[0] = v; }\n"
           "__global__ void k() { note(threadIdx.x); }\n")
    out = code_only(T(src).text)
    assert "__forceinline__ unsigned" not in out and "__forceinline__" not in out, out


def test_conditionally_declared_device_symbol_is_passed_under_its_condition():
    # CUTLASS synclog: the symbol exists only with ENABLE_LOG, as do the kernel's uses:
    # those uses make no implicit parameter
    src = ("#ifndef LOG_H\n#define LOG_H\n#if defined(ENABLE_LOG)\n__device__ unsigned *log_buf;\n#endif\n"
           "__global__ void k(float *o) {\n#if defined(ENABLE_LOG)\n  if (log_buf) log_buf[0] = 1;\n#endif\n"
           "  o[threadIdx.x] = 1.f;\n}\nvoid run(float *o) { k<<<1, 32>>>(o); }\n#endif\n")
    t = T(src, name="log.cu")
    run0 = t.text[t.text.find("void run"):]
    assert "log_buf_ptr" not in run0 and "k(o, item);" in run0, run0
    assert "COND-SYMBOL" in t.codes
    # a use outside the condition still passes it, under the declaration's condition
    out = T(src.replace("#if defined(ENABLE_LOG)\n  if (log_buf)", "#if 1\n  if (log_buf)"), name="log.cu").text
    run = out[out.find("void run"):]
    assert re.search(r"#if \(\(defined \( ENABLE_LOG \)\)\)\s*\n\s*auto\* log_buf_ptr = log_buf\.ptr\(\);", run), run
    assert "std::add_pointer_t<unsigned*> log_buf_ptr = nullptr;" in run
    assert "LOG_H" not in run                      # the include guard is not a condition
    # unconditional symbols are unchanged
    plain = T("__device__ int g;\n__global__ void k(int *o) { o[0] = g; }\nvoid run(int *o) { k<<<1, 1>>>(o); }\n").text
    assert "auto* g_ptr = g.ptr();" in plain and "#if" not in plain[plain.find("void run"):]


def test_member_call_is_not_a_call_through_a_same_named_function_pointer_member():
    # pbrt-minus: 'mipmap->filter(...)' calls MIPMap::filter; a vendored library's struct has a
    # function-pointer member 'filter'. Linking the call to that pointer type kept the __host__
    # __device__ caller in the implicit-item graph, which then gave every 'evaluate' an item parameter.
    t = T("typedef int (*plugin_filter)(const void *, int);\n"
          "struct edit { plugin_filter filter; };\n"
          "namespace stat { __device__ float filter(float v) { return v + threadIdx.x; } }\n"
          "struct MIPMap { __host__ __device__ float filter(float u) const { return u * 2; } };\n"
          "struct Tex { const MIPMap *m; __host__ __device__ float evaluate(float u) const "
          "{ return m->filter(u); } };\n"
          "__global__ void k(const Tex *t, float *o) { o[threadIdx.x] = t->evaluate(o[0]) + stat::filter(1); }\n"
          "void h(const Tex *t, float *o) { k<<<1, 32>>>(t, o); }\n")
    n = t.norm()
    assert "float evaluate(float u) const" in n and "evaluate(float u, const sycl::nd_item" not in n
    assert "t->evaluate(o[0])" in n


def test_extra_qualification_on_members_is_dropped():
    t = T("class Prim {\n public:\n  __host__ __device__ Prim::Prim(int v) : v(v) {}\n"
          "  __host__ __device__ int Prim::get() const;\n"
          "  __host__ __device__ int twice() const { return Prim::scale(v); }\n"
          "  __host__ __device__ static int scale(int x) { return 2 * x; }\n  int v;\n};\n"
          "__host__ __device__ int Prim::get() const { return v; }\n"
          "__global__ void k(int *o) { Prim p(3); o[0] = p.get() + p.twice(); }\n")
    assert "Prim::Prim(" not in t.text and "Prim(int v) : v(v)" in t.text
    assert "int Prim::get() const;" not in t.text
    assert "return Prim::scale(v);" in t.text           # a qualified call is kept
    assert "int Prim::get() const {" in t.text          # the out-of-class definition keeps it


def test_device_copyable_class_templates_and_members():
    # pbrt-minus: SquareMatrix<N> and Bounds3<T> declare copy constructors; Transform holds
    # SquareMatrix<4> by value; all three reach kernels by value
    t = T("template <int N> class SquareMatrix {\n public:\n"
          "  __host__ __device__ SquareMatrix() {}\n"
          "  __host__ __device__ SquareMatrix(const SquareMatrix &o) { for (int i = 0; i < N; ++i) d[i] = o.d[i]; }\n"
          "  float d[N];\n};\n"
          "template <typename T> class Bounds3 {\n public:\n  __host__ __device__ Bounds3() {}\n"
          "  __host__ __device__ Bounds3(const Bounds3 &b) : lo(b.lo) {}\n  T lo;\n};\n"
          "class Transform {\n  SquareMatrix<4> m;\n public:\n  __host__ __device__ float get() const { return m.d[0]; }\n};\n"
          "class Plain {\n public:\n  __host__ __device__ int get() const { return v; }\n  int v;\n};\n"
          "__global__ void k(const Transform t, Bounds3<float> b, Plain p, float *o) { o[0] = t.get() + b.lo + p.get(); }\n"
          "void h(const Transform &t, Bounds3<float> b, Plain p, float *o) { k<<<1, 1>>>(t, b, p, o); }\n")
    n = t.norm()
    assert "template <int N> struct sycl::is_device_copyable<SquareMatrix<N>> : std::true_type {};" in n
    assert "template <typename T> struct sycl::is_device_copyable<Bounds3<T>> : std::true_type {};" in n
    assert "template <> struct sycl::is_device_copyable<Transform> : std::true_type {};" in n
    assert "is_device_copyable<Plain>" not in n          # trivially copyable: nothing to add


def test_static_member_function_declaration_gets_sycl_external():
    # pbrt-minus: 'static SampledSpectrum sample_Ld_volume(...)' declared in a class in a header,
    # defined in one .cu file and called from a kernel in another
    res, _ = translate_sources({
        "a/integ.h": "#pragma once\nstruct Integ {\n  __host__ __device__ static float ld(float x);\n"
                     "  __host__ __device__ float li(float x) const;\n};\n",
        "a/integ.cu": '#include "integ.h"\n__host__ __device__ float Integ::ld(float x) { return 2 * x; }\n'
                      "__host__ __device__ float Integ::li(float x) const { return ld(x); }\n",
        "a/wave.cu": '#include "integ.h"\n__global__ void k(float *o) { o[0] = Integ::ld(o[0]); }\n'
                     "void h(float *o) { k<<<1, 1>>>(o); }\n",
        "a/local.cu": "static __device__ float helper(float x) { return x; }\n"
                      "__global__ void k2(float *o) { o[0] = helper(o[0]); }\nvoid h2(float *o) { k2<<<1, 1>>>(o); }\n",
    }, Options())
    by = {Path(r.path).name: r.text for r in res}
    assert re.search(r"SYCL_EXTERNAL\s+static float ld\(", by["integ.h"])
    assert re.search(r"SYCL_EXTERNAL\s+float li\(", by["integ.h"])
    assert re.search(r"static [^;]*float helper\(", by["local.cu"])
    assert "SYCL_EXTERNAL" not in by["local.cu"].split("float helper(")[0]   # file-local stays so


def test_sycl_external_skips_host_functions_and_unnamed_namespaces():
    # pbrt-minus: a device 'filter' declared in a header and defined elsewhere makes the name
    # external; the host-only 'Prefilter::filter' and a kernel in an unnamed namespace share it
    res, _ = translate_sources({
        "a/f.h": "#pragma once\n__device__ float filter(float x);\n"
                 "struct Prefilter { const float *filter(const float *in); };\n",
        "a/f.cu": '#include "f.h"\n__device__ float filter(float x) { return x; }\n'
                  "const float *Prefilter::filter(const float *in) { return in; }\n",
        "a/use.cu": '#include "f.h"\n__global__ void k(float *o) { o[0] = filter(o[0]); }\n'
                    "void h(float *o) { k<<<1, 1>>>(o); }\n",
        "a/stat.cu": "namespace stat { namespace {\n__device__ float filter(float x) { return 2 * x; }\n"
                     "} }\n__global__ void k2(float *o) { o[0] = stat::filter(o[0]); }\n"
                     "void h2(float *o) { k2<<<1, 1>>>(o); }\n",
    }, Options())
    by = {Path(r.path).name: r.text for r in res}
    assert re.search(r"SYCL_EXTERNAL\s+float filter\(float x\);", by["f.h"])
    assert not re.search(r"SYCL_EXTERNAL\s+const float \*Prefilter::filter", by["f.cu"])
    assert "SYCL_EXTERNAL" not in by["stat.cu"]


def test_unqualified_min_with_a_member_min_in_the_project():
    # pbrt-minus: host code calls CUDA's global min(float, float); Point3 has a member 'min'
    t = T("struct P3 {\n  float x;\n  __host__ __device__ P3 min(const P3 &o) const { return P3{x < o.x ? x : o.x}; }\n"
          "  __host__ __device__ P3 lo(const P3 &a, const P3 &b) const { return min(b); }\n};\n"
          "float eps(float r) { return min(r * 1e-5f, 0.01f); }\n"
          "__global__ void k(float *o) { o[0] = max(o[0], 1.0f); }\n")
    assert "return cu2sycl::min(r * 1e-5f, 0.01f);" in t.text
    assert "return min(b);" in t.text                    # the member, inside its class
    assert "cu2sycl::max(o[0], 1.0f)" in t.text


def test_kernel_name_shared_with_a_data_member_in_another_file():
    # pbrt-minus: kernel 'filter' (statistical_denoiser.cu) and RGBFilm's member 'filter' (declared
    # in rgb_film.h, used in rgb_film.cu)
    res, _ = translate_sources({
        "a/film.h": "#pragma once\nstruct Filt { float r; };\nclass Film {\n  const Filt *filter;\n public:\n"
                    "  Film(const Filt *f);\n  float radius() const;\n  const Filt *get() const;\n};\n",
        "a/film.cu": '#include "film.h"\nFilm::Film(const Filt *f) : filter(f) {}\n'
                     "float Film::radius() const { return filter->r; }\n"
                     "const Filt *Film::get() const { return filter; }\n",
        "a/den.cu": "__global__ void filter(float *o) { o[threadIdx.x] = 0; }\n"
                    "void run(float *o) { filter<<<1, 32>>>(o); }\n"
                    "void *addr() { return (void *)filter; }\n",
    }, Options())
    by = {Path(r.path).name: r.text for r in res}
    assert "filter_ptr_" not in by["film.cu"]
    assert "return filter->r;" in by["film.cu"] and "return filter;" in by["film.cu"]
    assert "(void *)filter_ptr_" in by["den.cu"]                # the kernel's address: the launch stub
