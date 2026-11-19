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
    assert "(int)(p_.computeMode)" in code
    assert "m != 2 && m == 0" in code


def test_l1_l2_unsupported_libraries_are_reported():
    for hdr, lib in (("cusolverSp.h", "cuSOLVER sparse"), ("cusolverRf.h", "cuSOLVER refactorization")):
        t = T(f"#include <{hdr}>\n__global__ void k() {{}}\n")
        assert "UNSUPPORTED-LIB" in t.codes and lib in str(t.diags.items), hdr
    # cuRAND's device API and CUB's device-wide algorithms have runtime shims: not reported
    for hdr, shim in (("curand_kernel.h", "curand.hpp"), ("cub/device/device_scan.cuh", "cub.hpp")):
        t = T(f"#include <{hdr}>\n__global__ void k() {{}}\n")
        assert "UNSUPPORTED-LIB" not in t.codes and f'#include "cu2sycl/{shim}"' in t.text, hdr


def test_lib_thrust_cusparse_curand_headers_map_to_runtime_shims():
    for hdr, shim in (("thrust/sort.h", "thrust.hpp"), ("thrust/device_vector.h", "thrust.hpp"),
                      ("cusparse.h", "cusparse.hpp"), ("cusparse_v2.h", "cusparse.hpp"),
                      ("mma.h", "wmma.hpp"), ("curand.h", "curand.hpp"), ("curand_kernel.h", "curand.hpp"),
                      ("cufft.h", "cufft.hpp"), ("cufftXt.h", "cufft.hpp"),
                      ("cusolverDn.h", "cusolver.hpp"), ("cusolver_common.h", "cusolver.hpp")):
        t = T(f"#include <{hdr}>\n__global__ void k() {{}}\n")
        assert "UNSUPPORTED-LIB" not in t.codes, hdr
        assert f'#include "cu2sycl/{shim}"' in t.text and f"<{hdr}>" not in t.text, hdr


def test_nv_nvtx_is_a_no_op_shim():
    t = T("#include <nvtx3/nvToolsExt.h>\nvoid h() { nvtxRangePush(\"x\"); nvtxRangePop(); }\n")
    assert '#include "cu2sycl/nvtx.hpp"' in t.text and "nvToolsExt.h" not in t.text


def test_f1_f15_rounding_intrinsics_and_non_contracting_rn():
    t = T("__global__ void k(float *o, double d, long long l) {\n"
          " o[0] = __fadd_rd(o[1], o[2]) + __float2int_ru(o[3]) + __double2float_rz(d) + __ll2float_rd(l);\n"
          " o[4] = __fmul_rn(o[5], o[6]) + o[7]; }\n")
    code = code_only(t.text)
    for f in ("nv_fadd_rd", "nv_float2int_ru", "nv_double2float_rz", "nv_ll2float_rd", "nv_fmul_rn"):
        assert f"cu2sycl::{f}(" in code, f


def test_f3_f6_f7_cuda_only_math_and_int_intrinsics():
    t = T("__device__ float y1f(float x) { return x; }\n"     # the program's own function wins
          "__global__ void k(float *o, unsigned *u, int n) { float s, c; sincospif(o[0], &s, &c);\n"
          " o[1] = erfinvf(o[2]) + normcdff(o[3]) + rcbrtf(o[4]) + rhypotf(o[5], o[6]) + norm3df(o[0], o[1], o[2])\n"
          "  + rnorm3df(o[0], o[1], o[2]) + cyl_bessel_i0f(o[3]) + j0f(o[4]) + y1f(o[5]) + jnf(n, o[6]);\n"
          " u[0] = __funnelshift_l(u[1], u[2], 3) + __fns(u[3], 0, 1) + umin(u[4], 2u) + __ldcg(u + 5);\n"
          " __stcs(u + 6, u[7]); long long t = clock64(); }\n")
    code = code_only(t.text)
    for f in ("nv_sincospif", "nv_erfinvf", "nv_normcdff", "nv_rcbrtf", "nv_rhypotf", "nv_norm3df",
              "nv_rnorm3df", "nv_cyl_bessel_i0f", "nv_j0f", "nv_jnf", "funnelshift_l", "fns", "clock64"):
        assert f"cu2sycl::{f}(" in code, f
    assert "+ y1f(o[5]) +" in code and "sycl::min(" in code
    assert "(*(u + 5))" in code and "(*(u + 6) = (u[7]))" in code


def test_ldg_skips_parenthesised_address_and_bool():
    t = T("__global__ void k(const float *__restrict__ A, const bool *__restrict__ t, float *o) {\n"
          " int i = threadIdx.x; o[1] = *(&(A[i])); o[0] = A[i] + t[i]; }\n")
    code = code_only(t.text)
    assert "&(A[i])" in code and "cu2sycl::ldg(&A[i]) + t[i]" in code


def test_ls_legacy_default_stream_orders_against_blocking_streams():
    t = T("__global__ void k(float *x) { x[0] = 1; }\n"
          "int main() { float *d, h; cudaMalloc(&d, 4); cudaStream_t s, nb; cudaStreamCreate(&s);\n"
          " cudaStreamCreateWithFlags(&nb, cudaStreamNonBlocking);\n"
          " k<<<1, 1, 0, s>>>(d); cudaMemcpy(&h, d, 4, cudaMemcpyDeviceToHost); }\n")
    code = code_only(t.text)
    assert "s = cu2sycl::stream_create();" in code and "nb = cu2sycl::stream_create(1);" in code
    assert "cu2sycl::launch(cu2sycl::stream(s)," in code
    assert "cu2sycl::legacy(q).memcpy(&h, d, 4).wait();" in code
    # without streams the default queue is used directly (no ordering cost)
    assert "legacy" not in code_only(T("int main() { float *d; cudaMalloc(&d, 4); cudaMemset(d, 0, 4); }\n").text)


def test_g2_same_named_static_functions_in_two_files():
    from cu2sycl import Options, translate_sources
    a = ("static __global__ void reduce(const double *x, double *o) { __shared__ double s[32];\n"
         " s[threadIdx.x] = x[threadIdx.x]; __syncthreads(); *o = s[0]; }\n"
         "void ra(double *x, double *o) { reduce<<<1, 32>>>(x, o); }\n")
    b = ("__device__ double acc[1];\nstatic __global__ void reduce(const double *x, double *o) { *o = acc[0]; }\n"
         "void rb(double *o) { reduce<<<1, 1>>>(nullptr, o); }\n")
    res, _ = translate_sources({"a.cu": a, "b.cu": b})
    ta, tb = (code_only(r.text) for r in res)
    assert "reduce__a(const double *x, double *o, const sycl::nd_item<1>& item)" in ta and "acc" not in ta
    assert "reduce__b(const double *x, double *o, const double (&acc)[1])" in tb or \
        "reduce__b(const double *x, double *o, double (&acc)[1])" in tb
    assert "SYCL_EXTERNAL" not in ta + tb


def test_xt_same_fnptr_typedef_in_two_headers():
    from cu2sycl import Options, translate_sources
    hdr = ("#pragma once\n__device__ inline float warpSum(float v) { return v + __shfl_xor_sync(0xffffffff, v, 1); }\n"
           "using red_t = float (*)(float);\ntemplate <red_t R> __device__ inline float reduce(float v) { return R(v); }\n")
    main = '#include "red.cuh"\n__global__ void k(float *o) { *o = reduce<warpSum>(o[1]); }\n'
    res, _ = translate_sources({"a.cu": main, "red.cuh": hdr, "other.h": hdr})
    for r in res:
        if "red_t" in r.text:
            assert "using red_t = float (*)(float, const sycl::nd_item<1>& item);" in r.text, r.out_path


def test_fa_nk_dg_func_attribute_null_arg_and_user_cuda_names():
    t = T("#define cudaCheck(e) check_((e))\nvoid check_(int e);\n"
          "template <class T> void cudaFreeCheck(T **p) { cudaCheck(cudaFree(*p)); }\n"
          "__global__ void big(float *o, float *p) { extern __shared__ float s[]; o[0] = s[0]; }\n"
          "int main() { float *d; auto st = cudaFuncSetAttribute(big, cudaFuncAttributeMaxDynamicSharedMemorySize, 1 << 17);\n"
          " big<<<1, 32, 1 << 17>>>(d, NULL); cudaFreeCheck(&d); }\n")
    code = code_only(t.text)
    assert "st = cu2sycl::func_set_max_dynamic_smem(1 << 17);" in code
    assert "big(d, NULL, &dyn_smem_acc[0])" in code
    assert "UNSUPPORTED-API" not in t.codes


def test_f14_activemask_is_the_hardware_mask():
    assert "cu2sycl::activemask()" in T("__global__ void k(unsigned *o) { if (threadIdx.x < 3) o[0] = __activemask(); }\n").text


def test_cb_cub_alias_with_the_class_name_inside_a_kernel():
    t = T("#include <cub/cub.cuh>\n__global__ void k(const float *in, float *out) {\n"
          "  using BlockReduce = cub::BlockReduce<float, 128>;\n"
          "  __shared__ typename BlockReduce::TempStorage ts;\n"
          "  out[0] = BlockReduce(ts).Sum(in[threadIdx.x]) + BlockReduce().Sum(in[0]); }\n")
    code = code_only(t.text)
    assert "BlockReduce(ts, item).Sum(" in code and "BlockReduce(item).Sum(" in code


def test_cg1_cg2_thread_block_parameters_grid_group_thread_group():
    t = T("#include <cooperative_groups.h>\nnamespace cg = cooperative_groups;\n"
          "__device__ int sum(const cg::thread_block &cta, int v) { cg::sync(cta); return v + cta.thread_rank(); }\n"
          "__device__ unsigned rankOf(cg::thread_group g) { return g.thread_rank(); }\n"
          "__global__ void k(unsigned long long *o) { cg::grid_group grid = cg::this_grid();\n"
          " o[0] = grid.thread_rank() + sum(cg::this_thread_block(), 1) + rankOf(cg::this_thread_block()); }\n")
    code = code_only(t.text)
    assert "int sum(const cg::thread_block<1> &cta, int v)" in code
    assert "cg::grid_group grid = cg::this_grid(item);" in code
    assert "unsigned rankOf(cg::thread_group g)" in code


def test_ld_f13_g9_g12_g13_launch_forms_and_symbols():
    t = T("__global__ void k(int *o) { o[blockIdx.y * 64 + blockIdx.x * blockDim.x + threadIdx.x] += 1; }\n"
          "__global__ void s(float c, float *o) { o[threadIdx.x] = c; }\n"
          "struct Cfg { dim3 grid, block; };\nstruct Pot { float rc = 3.f; void run(float *d) { s<<<1, 4>>>(rc * rc, d); } };\n"
          "struct Term { int a; float w; };\n__constant__ Term terms[] = {{1, 0.5f}, {2, 1.5f}};\n"
          "namespace ns { __constant__ float coef[2] = {1.5f, 2.5f}; __global__ void kc(float *o) { o[0] = coef[1] + terms[0].w; } }\n"
          "int main() { int *d; float *e; dim3 block(32), grid(2, 4); k<<<dim3(grid), dim3(block)>>>(d);\n"
          " dim3 const g2(2, 4); k<<<g2, block>>>(d); Cfg c{dim3(2), dim3(8)}; auto blk = c.block; k<<<c.grid, blk>>>(d);\n"
          " ns::kc<<<1, 1>>>(e); }\n")
    code = code_only(t.text)
    assert "const dim3 grid_ = grid;" in code and "const dim3 block_ = block;" in code
    assert "sycl::range<3>(1, 1, blk)" not in code and "blk.x" in code
    assert "auto c_arg = rc * rc;" in code
    assert "cu2sycl::symbol<Term[2]> terms" in code and "Term (&terms)[2]" in code
    assert "auto* coef_ptr = ns::coef.ptr();" in code


def test_sd_ws_shared_complex_types_and_warpsize_names():
    t = T("#include <type_traits>\nstruct W { double m; int n; };\n"
          "__global__ void k(int *o) { __shared__ union { int a[32]; float b[32]; } u;\n"
          " __shared__ typename std::aligned_storage<sizeof(W), alignof(W)>::type ws[32];\n"
          " u.a[threadIdx.x] = 1; o[0] = u.a[0] + reinterpret_cast<W *>(ws)[0].n; }\n"
          "template <typename T> __device__ T sd(T v, unsigned d, int width = warpSize) {\n"
          " return __shfl_down_sync(0xffffffff, v, d, width); }\n"
          "__device__ int red(int v) { int warpSize = 32; return sd(v, warpSize / 2); }\n")
    code = code_only(t.text)
    assert "union cu2sycl_shared_k_u { int a[32]; float b[32]; } ;" in code
    assert "cu2sycl_shared_k_u& u = *sycl::ext::oneapi::group_local_memory_for_overwrite<cu2sycl_shared_k_u>" in code
    assert "::type (&ws)[32] = *sycl::ext::oneapi::group_local_memory_for_overwrite<" in code
    assert "int width = 32)" in code and "int warpSize = 32;" in code and "__shared__" not in code


def test_f12_gc_libm_conversions_and_static_launch_args():
    t = T("__global__ void k(float x, long long *o, float *f, int *b) { o[0] = lrintf(x); o[1] = llroundf(x); f[0] = nanf(\"\"); }\n"
          "void run(float x, long long *o, float *f) { static int *s_buf = nullptr; k<<<1, 1>>>(x, o, f, s_buf); }\n")
    code = code_only(t.text)
    assert "o[0] = static_cast<long>(sycl::rint(static_cast<float>(x)));" in code
    assert "quiet_NaN()" in code and "auto b_arg = s_buf;" in code


def test_sg_sources_own_sycl_branches_stay_dead():
    t = T("#if defined(SYCL_LANGUAGE_VERSION)\nint a = 1;\n#else\nint a = 2;\n#endif\n"
          "#ifdef SYCL_LANGUAGE_VERSION\nint b = 1;\n#endif\n#ifndef __SYCL_DEVICE_ONLY__\nint c = 3;\n#endif\n")
    assert "#if 0\nint a = 1;" in t.text
    assert "#if 0 /* cu2sycl: ifdef SYCL_LANGUAGE_VERSION" in t.text and "#if 1 /* cu2sycl: ifndef __SYCL_DEVICE_ONLY__" in t.text


def test_x1_x5_f8_pitched_3d_memory_host_funcs_occupancy_pools():
    t = T("__device__ int g[16];\nvoid CUDART_CB cb(void *p) {}\n"
          "int main() { float *d; size_t pitch; cudaMallocPitch((void **)&d, &pitch, 20, 3);\n"
          " cudaMemset2D(d, pitch, 0, 20, 3); cudaPitchedPtr pp; cudaMalloc3D(&pp, make_cudaExtent(20, 3, 2));\n"
          " cudaMemcpy3DParms m = {0}; m.srcPtr = pp; m.dstPtr = pp; m.extent = make_cudaExtent(20, 3, 2); cudaMemcpy3D(&m);\n"
          " size_t sz; cudaGetSymbolSize(&sz, g); cudaStream_t s; cudaStreamCreate(&s); cudaLaunchHostFunc(s, cb, nullptr);\n"
          " int mg, bs; cudaOccupancyMaxPotentialBlockSize(&mg, &bs, (void *)0, 0, 256);\n"
          " cudaMemPool_t mp; cudaDeviceGetDefaultMemPool(&mp, 0); unsigned long long th = ~0ull;\n"
          " cudaMemPoolSetAttribute(mp, cudaMemPoolAttrReleaseThreshold, &th); }\n")
    code = code_only(t.text)
    for f in ("malloc_pitch((void **)&d, &pitch, 20, 3", "memset_2d(", "malloc_3d(&pp", "memcpy_3d(", "get_symbol_size(&sz, g)",
              "launch_host_func(cu2sycl::stream(s), cb, nullptr)", "occupancy_max_potential_block_size(&mg, &bs, (void *)0, 0, 256)",
              "device_get_default_mem_pool(&mp, 0)", "mem_pool_set_attribute(mp"):
        assert f"cu2sycl::{f}" in code, f
    assert "UNSUPPORTED-API" not in t.codes


def test_f21_f17_hr_last_error_virtual_and_mapped_host_memory():
    t = T("struct B { __device__ virtual int f(int x) const { return x; } };\n"
          "__global__ void k(int *p) { p[threadIdx.x] = 1; }\n"
          "int main() { int *d; k<<<1, 2048>>>(d); int e = cudaGetLastError(); int f = cudaPeekAtLastError();\n"
          " float *a, *da; cudaHostGetDevicePointer((void **)&da, a, 0); }\n")
    assert "int e = cu2sycl::get_last_error(); int f = cu2sycl::peek_at_last_error();" in t.text
    assert "DEVICE-VIRTUAL" in t.codes and "HOST-MAPPED" in t.codes


def test_sb_headers_from_include_dirs_are_translated(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    app, shared, out = tmp_path / "app", tmp_path / "shared", tmp_path / "out"
    app.mkdir()
    shared.mkdir()
    (shared / "common.cuh").write_text("#pragma once\n__device__ __forceinline__ int lane_id() { return threadIdx.x & 31; }\n")
    (app / "main.cu").write_text('#include "common.cuh"\n__global__ void k(int *o) { o[threadIdx.x] = lane_id(); }\n')
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, "-m", "cu2sycl", str(app), "-I", str(shared), "-o", str(out), "-q"],
                       env={"PYTHONPATH": str(root / "src"), "SYSTEMROOT": "C:\Windows"}, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "lane_id(const sycl::nd_item<1>& item)" in (out / "common.hpp").read_text()
    assert '#include "common.hpp"' in (out / "main.cpp").read_text()


def test_dn_lb_gk_reserved_names_launch_bounds_macro_grid_constant():
    t = T("#define LAUNCH_BOUNDS(t, b)\nstruct P { int *o; };\n"
          "__global__ void LAUNCH_BOUNDS(128, 1) k(const __grid_constant__ P p) {\n"
          "  extern __shared__ char dyn_smem[]; dyn_smem[0] = 1; p.o[threadIdx.x] = dyn_smem[0]; }\n"
          "void h(P p) { k<<<1, 128, 16>>>(p); }\n")
    code = code_only(t.text)
    assert "void  k(const P p, const sycl::nd_item<1>& item, cu2sycl::smem_chunk* dyn_smem)" in code
    assert "char (&dyn_smem_user)[] = *reinterpret_cast<char (*)[]>(cu2sycl::smem_base(dyn_smem));" in code
    assert "__grid_constant__" not in code


def test_er_cr_ka_struct_return_cg_reduce_fn_op_auto_kernel_alias():
    t = T("#include <cooperative_groups.h>\nnamespace cg = cooperative_groups;\nstruct pr { float a, b; };\n"
          "__device__\nstruct pr compute(float x) { struct pr r = {x, 2 * x}; return r; }\n"
          "__device__ float op(float a, float b) { return a + b; }\n"
          "__global__ void k(float *o) { auto w = cg::tiled_partition<32>(cg::this_thread_block());\n"
          " o[threadIdx.x] = compute(threadIdx.x).b + cg::reduce(w, o[0], op); }\n"
          "template <typename T> __global__ void fill(T *o) { o[threadIdx.x] = 1; }\n"
          "int main() { float *d; int *e; k<<<1, 32>>>(d); auto kern = fill<int>; kern<<<1, 32>>>(e); }\n")
    code = code_only(t.text)
    assert "UNKNOWN-KERNEL" not in t.codes
    assert "void k(float *o, const sycl::nd_item<1>& item)" in code
    assert "cg::reduce(w, o[0], [](auto a_, auto b_) { return op(a_, b_); })" in code
    assert "fill<int>(e, item);" in code


def test_shared_alignas_and_nonconst_pointer_into_constant():
    t = T("__constant__ unsigned int c_Table[2][4];\n__constant__ float coef[4];\n"
          "__global__ void k(unsigned *o, float *f) { __shared__ alignas(alignof(float4)) float s[2][32];\n"
          " unsigned int *base = &c_Table[threadIdx.x][0]; s[0][threadIdx.x] = coef[0]; o[0] = base[0] + s[0][0]; }\n")
    code = code_only(t.text)
    assert "struct alignas(alignof(float4)) cu2sycl_aligned_s { float v[2][32]; };" in code
    assert "unsigned int (&c_Table)[2][4]" in code and "float (&coef)[4]" in code


def test_mi_rp_index_macros_and_staged_template_args():
    t = T("__global__ void k(int *o) {\n#define base (blockIdx.x * blockDim.x)\n#define IDX(i) (base + threadIdx.x + (i))\n"
          "  o[IDX(0)] = 2 * IDX(0);\n#undef IDX\n#undef base\n}\n"
          "template <typename T> __global__ void scale(T *d, int n, T v) { d[threadIdx.x] *= v; }\n"
          "void h(int *o, float *d) { k<<<2, 32>>>(o); scale<float><<<1, 32>>>(d, 32, 1.5); }\n")
    code = code_only(t.text)
    assert "void k(int *o, const sycl::nd_item<3>& item)" in code
    assert "static_cast<float>(1.5)" in code or "scale<float>(d, 32, 1.5, item)" in code


def test_frsqrt_rn_is_correctly_rounded():
    assert "cu2sycl::frsqrt_rn(static_cast<float>(x[0]))" in T("__global__ void k(float *x) { x[1] = __frsqrt_rn(x[0]); }\n").text


def test_suites_s02_s03_s07_s09_s13_s15():
    from cu2sycl import translate_sources
    res, d = translate_sources({"kernel.cu": "__global__ void k(int *d) { d[0] = 1; }\n",
                                "kernel.cpp": "int cpu_part(int x) { return x + 1; }\n",
                                "notes.h": "From: someone\nit's not C\n"})
    outs = {str(r.out_path).replace("\\\\", "/") for r in res}
    assert "kernel.cu.cpp" in outs and "kernel.cpp" in outs and "notes.h" in outs
    assert "NOT-CXX" in [x.code for x in d.items]
    t = T("__constant__ float cc[8];\n__device__ int nearest(float *c) { return (int)c[0]; }\n"
          "__global__ void k(int *d, float *pc, bool ro) { d[threadIdx.x] = nearest(ro ? cc : pc); }\n"
          "int main() { int *d; float *pc; k << < 1, 32 >> > (d, pc, true); cudaMemPrefetchAsync(d, 4, 0, (cudaStream_t)1);\n"
          " cudaThreadExit(); }\n")
    code = code_only(t.text)
    assert "float (&cc)[8]" in code and "const float (&cc)" not in code
    assert "cu2sycl::launch(q," in code and "q.prefetch(d, 4)" in code and "cudaThreadExit" not in code


# ---- batch 7 (large-project evaluation) ----

def test_b7_independent_programs_keep_their_own_same_named_functions():
    from cu2sycl import translate_sources
    prog = ("{decl}__device__ int check(int x) {{ return {body}; }}\n"
            "__global__ void search(int *o) {{ o[threadIdx.x] = check(threadIdx.x); }}\n"
            "int main() {{ int *d; cudaMalloc(&d, 128); search<<<1, 32>>>(d); return 0; }}\n")
    res, _ = translate_sources({
        "main.cu": prog.format(decl="", body="x * 2"),
        "experiments/e1.cu": prog.format(decl="__constant__ int dbg;\n", body="x + dbg"),
        "experiments/e2.cu": '#include "bits.cuh"\n' + prog.format(decl="", body="x + bits[x & 3]"),
        "experiments/bits.cuh": "__constant__ unsigned bits[4];\n"})
    out = {str(r.out_path).replace("\\", "/"): r.text for r in res}
    assert "int check(int x) {" in out["main.cpp"] and "dbg" not in out["main.cpp"]
    assert "int check(int x, int& dbg)" in out["experiments/e1.cpp"] and "bits" not in out["experiments/e1.cpp"]
    assert "unsigned (&bits)[4]" in out["experiments/e2.cpp"]


def test_b7_constant_symbols_used_only_through_macros():
    t = T("__constant__ int c[4];\n__constant__ float d[4];\n"
          "#define ID(i, j) ((i) * c[0] + (j))\n#define PB d[1]\n#define IJ(i) ID(i, 1)\n"
          "__device__ float helper(const float *m, int i) { return m[IJ(i)] * PB; }\n"
          "__global__ void k(const float *m, float *o) { int i = threadIdx.x; o[ID(i, 0)] = helper(m, i); }\n")
    code = code_only(t.text)
    assert "float helper(const float *m, int i, int (&c)[4], float (&d)[4])" in code
    assert "helper(m, i, c, d)" in code


def test_b7_kernels_declared_through_a_qualifier_macro():
    t = T("#define OPK_LAUNCH_BOUNDS(n) __global__ __launch_bounds__(n)\n"
          "OPK_LAUNCH_BOUNDS(256) void k(unsigned *o) { o[threadIdx.x] = __umulhi(o[threadIdx.x], 7u); }\n"
          "void h(unsigned *o) { k<<<1, 256>>>(o); }\n")
    code = code_only(t.text)
    assert "UNKNOWN-KERNEL" not in t.text and "threadIdx" not in code
    assert "void k(unsigned *o, const sycl::nd_item<1>& item)" in code and "sycl::mul_hi(" in code


def test_b7_std_float_math_names_and_recursion_diagnostic():
    t = T("__device__ int fact(int n) { return n <= 1 ? 1 : n * fact(n - 1); }\n"
          "__device__ float2 sqrtf(float2 v) { return make_float2(sqrtf(v.x), sqrtf(v.y)); }\n"
          "__device__ int2 mk(int s) { return mk(s, s); }\n__device__ int2 mk(int a, int b) { return make_int2(a, b); }\n"
          "__global__ void k(int *o, float *f) { o[0] = fact(o[1]); f[0] = std::log10f(f[1]); }\n")
    code = code_only(t.text)
    assert "sycl::log10(f[1])" in code and "log10f" not in code
    rec = [d for d in t.diags.items if d.code == "DEVICE-RECURSION"]
    assert [d.message.split("'")[1] for d in rec] == ["fact"]     # not the overload sets


def test_b7_unprovided_cub_device_algorithms_are_diagnosed():
    t = T("#include <cub/cub.cuh>\nvoid f(int *a, int *b, int *n, char *fl, int m) { void *t = 0; size_t s = 0;\n"
          " cub::DeviceSelect::Flagged(t, s, a, fl, b, n, m); cub::DeviceSelect::Unique(t, s, a, b, n, m);\n"
          " cub::DeviceHistogram::HistogramEven(t, s, a, b, 10, 0, 10, m); }\n")
    msgs = [d.message for d in t.diags.items if d.code == "UNSUPPORTED-LIB"]
    assert len(msgs) == 2 and "DeviceSelect::Unique" in msgs[0] and "DeviceHistogram" in msgs[1]


def test_b7_linked_source_joins_the_program_sharing_its_header():
    from cu2sycl import translate_sources
    hdr = "#pragma once\nstatic __device__ int tri(int x) { return x * (x + 1) / 2; }\n__global__ void tri(int *o);\n"
    a = ('#include "t.cuh"\n__global__ void k_a(int *o) { o[threadIdx.x] = tri((int)threadIdx.x) + 1; }\n'
         "int main() { int *d; cudaMalloc(&d, 64); tri<<<1, 16>>>(d); k_a<<<1, 16>>>(d); return 0; }\n")
    b = '#include "t.cuh"\n__global__ void tri(int *o) { o[threadIdx.x] = tri((int)threadIdx.x); }\n'
    other = ("__constant__ float metric[3];\n__global__ void m(float *o) { o[0] = metric[1]; }\n"
             "int main() { float *d; cudaMalloc(&d, 4); m<<<1, 1>>>(d); return 0; }\n")
    res, _ = translate_sources({"a.cu": a, "b.cu": b, "t.cuh": hdr, "other.cu": other})
    out = {str(r.out_path).replace("\\", "/"): r.text for r in res}
    h = code_only(out["t.hpp"])
    assert "static int tri(int x" in h and "SYCL_EXTERNAL static" not in h      # the static keeps its name
    assert "SYCL_EXTERNAL __attribute__((always_inline)) void tri(int *o" in h
    assert "metric" not in out["a.cpp"]                    # the other program's symbol stays there


def test_b7_cxx20_sources_get_a_note():
    t = T("#include <concepts>\ntemplate <typename T>\nconcept Arith = std::integral<T> || std::floating_point<T>;\n"
          "template <Arith T> __global__ void k(T *o) { o[0] = 1; }\n")
    assert [d.code for d in t.diags.items if d.code == "CXX20"] == ["CXX20"]


# ---- build-coverage batch (wild HeCBench + standard suites) ----

def test_bc_programs_sharing_a_helper_header_stay_separate():
    from cu2sycl import translate_sources
    prog = ('#include "../common/helper.h"\n__constant__ float c_{v}[{n}];\n'
            "__global__ void init(float *o) {{ o[threadIdx.x] = c_{v}[0] + twice(1.0f); }}\n"
            "int main() {{ float *d; cudaMalloc(&d, 64); init<<<1, 16>>>(d); return 0; }}\n")
    res, _ = translate_sources({
        "cfd/a.cu": prog.format(v="a", n=4), "cfd/b.cu": prog.format(v="b", n=8),
        "common/helper.h": "#pragma once\n__device__ inline float twice(float x) { return 2 * x; }\n",
        "common/timer.cpp": "#include <chrono>\ndouble now() { return 0.0; }\n"})
    out = {str(r.out_path).replace("\\", "/"): r.text for r in res}
    assert "float (&c_a)[4]" in out["cfd/a.cpp"] and "c_b" not in out["cfd/a.cpp"]
    assert "float (&c_b)[8]" in out["cfd/b.cpp"] and "c_a" not in out["cfd/b.cpp"]
    assert "common/timer.cpp" in out


def test_bc_member_call_with_explicit_template_arguments_gets_the_item():
    t = T("template <int N> struct W { template <bool A, bool B> __device__ void transform(float *o) "
          "{ o[threadIdx.x] = A + B + N; } };\n"
          "__global__ void k(float *o) { W<4> w; w.transform<true, false>(o); }\n")
    assert "w.transform<true, false>(o, item)" in code_only(t.text)


def test_bc_cuda_only_math_and_casts_in_host_code():
    t = T("#include <cmath>\nfloat h(int n, double d) { return rsqrtf(n) + erfinvf(0.5f); }\n"
          "__global__ void k(int *o, double x) { o[0] = __double2hiint(x) ^ __double2loint(x) ^ __float_as_int(x); }\n")
    code = code_only(t.text)
    assert "sycl::rsqrt(static_cast<float>(n))" in code and "cu2sycl::nv_erfinvf(" in code
    assert "sycl::bit_cast<int>(static_cast<float>(x))" in code and "__double2loint" not in code


def test_bc_const_constant_scalars_are_plain_constants():
    t = T("static __constant__ __const__ unsigned char mask = 15;\n__constant__ const int tab[2] = {1, 2};\n"
          "__global__ void k(int *o) { o[0] = tab[threadIdx.x & 1] & mask; }\nint h() { return mask << 4; }\n"
          "int main() { int *d; cudaMalloc(&d, 8); k<<<1, 2>>>(d); return h(); }\n")
    code = code_only(t.text)
    assert "static const unsigned char mask = 15;" in code and "const int tab[2] = {1, 2};" in code
    assert "symbol<" not in code and "void k(int *o, const sycl::nd_item<1>& item)" in code


def test_bc_api_calls_in_capture_less_lambdas_and_aliases_in_macro_bodies():
    t = T("#include <cstdio>\n#ifdef HIP\n#define gpuSuccess hipSuccess\n#else\n#define gpuSuccess cudaSuccess\n#endif\n"
          "#define CHECK(x) do { if ((x) != gpuSuccess) printf(\"err\\n\"); } while (0)\n"
          "int main() { auto alloc = [](size_t n) { float *p; CHECK(cudaMalloc(&p, n)); return p; };\n"
          " float *x = alloc(16); cudaFree(x); return 0; }\n")
    code = code_only(t.text)
    assert "!= 0) printf" in code and "gpuSuccess" not in code.split("#define CHECK")[1]
    assert "cu2sycl::malloc_device(&p, n, cu2sycl::default_queue())" in code
    assert "cudaErrorAssert" not in T("int f(int e) { return e == cudaErrorAssert; }\n").text


# ---- build-coverage batch 2 ----

def test_bc2_conditionals_inside_launch_arguments():
    t = T("__global__ void k(int n, int *o\n#ifdef DYN\n, int *w\n#endif\n) { o[0] = n; }\n"
          "void h(int n, int *o, int *w, int sm) {\n  k<<<1, 32\n#ifdef DYN\n      , sm\n#endif\n"
          "      >>>(n, o\n#ifdef DYN\n      , w\n#endif\n      );\n}\n")
    code = code_only(t.text)
    assert "LAUNCH-PP" not in t.text
    dyn, plain = code.split("void h(")[1].split("#else")
    assert "k(n, o, w);" in dyn and "k(n, o);" in plain


def test_bc2_namespace_scope_shared_variables():
    t = T("__shared__ unsigned counts[32];\nextern __shared__ float buf[];\n"
          "__device__ void put(float v) { buf[threadIdx.x] = v; }\n"
          "__global__ void k(unsigned *o) { counts[threadIdx.x] = 1; put(2.0f); __syncthreads(); o[0] = counts[0] + buf[1]; }\n"
          "__global__ void k2(float *o, float *buf) { o[0] = buf[0]; }\n"
          "void h(unsigned *o, float *p) { k<<<1, 32, 128>>>(o); k2<<<1, 1>>>(p, p); }\n")
    code = code_only(t.text)
    assert "__shared__" not in code
    assert "group_local_memory_for_overwrite<unsigned[32]>" in code      # the one user's own block memory
    assert "void k2(float *o, float *buf)" in code                        # a parameter shadows it: untouched


def test_bc2_headers_included_by_relative_path_outside_the_root(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path
    app, shared, out = tmp_path / "prog", tmp_path / "include", tmp_path / "out"
    (app / "sub").mkdir(parents=True)
    shared.mkdir()
    (shared / "util.cuh").write_text('#pragma once\n#include "more.h"\n'
                                     "__device__ __forceinline__ int lane_id() { return threadIdx.x & 31; }\n")
    (shared / "more.h").write_text("#pragma once\n__host__ __device__ inline int twice(int x) { return 2 * x; }\n")
    (app / "main.cu").write_text('#include "../include/util.cuh"\n#include "sub/k.cuh"\n'
                                 "int main() { int *d; cudaMalloc(&d, 64); k<<<1, 16>>>(d); return 0; }\n")
    (app / "sub" / "k.cuh").write_text('#include "../../include/util.cuh"\n'
                                       "__global__ void k(int *o) { o[threadIdx.x] = twice(lane_id()); }\n")
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, "-m", "cu2sycl", str(app), "-o", str(out), "-q"],
                       env=dict(os.environ, PYTHONPATH=str(root / "src")), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    ext = out / "_cu2sycl_ext" / "include"
    assert "lane_id(const sycl::nd_item<1>& item)" in (ext / "util.hpp").read_text()
    assert "__host__" not in (ext / "more.h").read_text()
    assert '#include "_cu2sycl_ext/include/util.hpp"' in (out / "main.cpp").read_text()
    assert '#include "../_cu2sycl_ext/include/util.hpp"' in (out / "sub" / "k.hpp").read_text()


def test_bc2_directives_inside_a_global_declaration():
    t = T("#if defined (__CUDACC__)\n__constant__\n#endif\n\n#ifdef _OPENMP\n#pragma omp declare target\n#endif\n"
          "static double tbl[] = {\n 1.0, 2.0 };\n__global__ void k(double *o) { o[0] = tbl[1]; }\n")
    assert t.text.count("#endif") == 2 and t.text.count("#if") == 2   # '#ifdef' counted by '#if'
    assert "cu2sycl::symbol<double[2]> tbl{{" in t.text
    assert t.text.index("#pragma omp declare target") < t.text.index("cu2sycl::symbol<double[2]>")


def test_bc2_qualifier_macros_with_storage_keywords_and_attributes():
    t = T("#if defined(__CUDACC__)\n#define FN inline __host__ __device__ __attribute__((always_inline))\n"
          "#else\n#define FN inline __attribute__((always_inline))\n#endif\n#define DI inline __device__\n"
          "FN float m(float a, float b) {\n#ifdef __CUDA_ARCH__\n return __fmul_rn(a, b);\n#else\n return a * b;\n#endif\n}\n"
          "DI float ld(const float *p) { return __ldg(p); }\n"
          "__global__ void k(float *o) { o[0] = m(o[1], ld(o + 2)); }\n")
    code = code_only(t.text)
    assert "__fmul_rn" not in code and "cu2sycl::nv_fmul_rn(" in code
    assert "__ldg" not in code


def test_bc2_cuda_only_math_inside_expression_macros_and_integer_arguments():
    t = T("#define VF(a, b) (expf(a) * rsqrtf(b))\n"
          "__global__ void k(float *o, int n) { o[0] = VF(o[1], o[2]) + rsqrtf(n); }\n"
          "float h(int n) { return VF(1.0f, 2.0f) * rsqrtf(n); }\n")
    code = code_only(t.text)
    assert "rsqrtf" not in code
    assert "sycl::rsqrt(o[2])" in code and code.count("sycl::rsqrt(static_cast<float>(n))") == 2


def test_bc2_host_global_pointer_in_call_arguments_is_not_a_local():
    t = T("unsigned *d_o;\nvoid h(unsigned *, unsigned *);\n"
          "__global__ void k(int a, unsigned *o) { o[threadIdx.x] = a; }\n"
          "void run(int a) { k<<<1, 32>>>(a, d_o); h(d_o, &d_o[3]); }\n")
    code = code_only(t.text)
    assert "auto o_arg = d_o;" in code and "k(a, o_arg, item)" in code


def test_bc2_files_including_a_sycl_header_get_the_preamble_first():
    from cu2sycl import translate_sources
    res, _ = translate_sources({
        "p/support/common.h": "#pragma once\n#define T double\n",
        "p/kernel.h": '#include "support/common.h"\nvoid run_host(T *x);\n',
        "p/support/part.h": "#pragma once\n#include <atomic>\ninline void sync_dev() { cudaDeviceSynchronize(); }\n",
        "p/host.cpp": '#include "kernel.h"\n#include "support/part.h"\nvoid run_host(T *x) { x[0] = 1; }\n',
        "p/main.cu": '#include "kernel.h"\n#include "support/part.h"\n__global__ void k(T *o) { o[0] = 2; }\n'
                     "int main() { T *o; cudaMalloc(&o, 8); k<<<1, 1>>>(o); sync_dev(); }\n"})
    host = next(r.text for r in res if r.path.name == "host.cpp")
    assert host.index("#include <sycl/sycl.hpp>") < host.index('#include "kernel.h"')
    assert '#include "cu2sycl/runtime.hpp"' in host
    kern = next(r.text for r in res if r.path.name == "kernel.h")
    assert "sycl.hpp" not in kern                         # includes no SYCL header itself


def _group(files):
    from cu2sycl import translate_sources
    res, _ = translate_sources(files)
    return {r.path.name: r.text for r in res}


def test_bc2_symbol_of_a_kernel_in_another_translation_unit_is_declared_extern():
    out = _group({"p/k.cu": "__constant__ float c[4];\n__global__ void scale(float *o) { o[threadIdx.x] = c[threadIdx.x]; }\n"
                            "void set_c(const float *h) { cudaMemcpyToSymbol(c, h, 16); }\n",
                  "p/main.cu": "__global__ void scale(float *o);\nvoid set_c(const float *h);\n"
                               "int main() { float *d; cudaMalloc(&d, 16); scale<<<1, 4>>>(d); }\n"})
    main = out["main.cu"]
    assert "extern cu2sycl::symbol<float[4]> c;" in main
    assert main.index("extern cu2sycl::symbol") < main.index("int main()") < main.index("c.ptr()")
    assert "extern cu2sycl::symbol" not in out["k.cu"] and "cu2sycl::symbol<float[4]> c;" in out["k.cu"]


def test_bc2_same_named_symbols_in_several_files_are_translation_unit_local():
    out = _group({"p/a.cu": "__constant__ float g[2] = {1, 2};\n__global__ void ka(float *o) { o[0] = g[1]; }\n"
                            "void ra(float *o) { ka<<<1, 1>>>(o); }\n",
                  "p/b.cu": "__constant__ float g[2] = {3, 4};\n__global__ void kb(float *o) { o[0] = g[0]; }\n"
                            "void rb(float *o) { kb<<<1, 1>>>(o); }\n",
                  "p/main.cu": "void ra(float *); void rb(float *);\nint main() { float *o; cudaMalloc(&o, 8); ra(o); rb(o); }\n"})
    assert "static cu2sycl::symbol<float[2]> g{{1, 2}};" in out["a.cu"]
    assert "static cu2sycl::symbol<float[2]> g{{3, 4}};" in out["b.cu"]


def test_bc2_launch_arguments_reading_host_globals_are_evaluated_before_the_launch():
    t = T("int Size;\nconst int Cap = 8;\nfloat *m_cuda;\n"
          "__global__ void Fan2(float *m, int n, int t) { m[threadIdx.x] = n - t; }\n"
          "void run(int t) { Fan2<<<1, 32>>>(m_cuda, Size-t, Cap*t); }\n")
    code = code_only(t.text)
    assert "auto n_arg = Size-t;" in code and "Fan2(m_arg, n_arg, Cap*t, item)" in code


def test_bc2_legacy_cublas_header():
    t = T('#include "cublas.h"\nint main() { float *d; cublasInit(); cublasAlloc(4, 4, (void **)&d);\n'
          "  cublasSgemm('N', 'N', 2, 2, 2, 1.0f, d, 2, d, 2, 0.0f, d, 2); cublasShutdown(); }\n")
    assert '#include "cu2sycl/cublas_legacy.hpp"' in t.text and "cublas.h" not in code_only(t.text)


def test_bc2_symbol_in_alternative_kernel_files_read_by_another_file_stays_external():
    k = ("__constant__ float4 atominfo[4];\n__global__ void cenergy(float *o) { o[0] = atominfo[0].x; }\n"
         "void copyatoms(float *h) { cudaMemcpyToSymbol(atominfo, h, 64); }\n")
    from cu2sycl import translate_sources
    res, _ = translate_sources({"p/v1/k.cu": k, "p/v2/k.cu": k.replace("o[0]", "o[1]"),
                                "p/main.cu": "__global__ void cenergy(float *);\n"
                                             "int main() { float *o; cudaMalloc(&o, 8); cenergy<<<1, 1>>>(o); }\n"})
    texts = {str(r.path).replace("\\", "/"): r.text for r in res}
    assert "static" not in texts["p/v1/k.cu"].split("atominfo;")[0].splitlines()[-1]
    assert "extern cu2sycl::symbol<float4[4]> atominfo;" in texts["p/main.cu"]


def test_lib_wmma_kernels_require_warp_sized_sub_groups():
    t = T("#include <mma.h>\nusing namespace nvcuda;\n"
          "__global__ void k(const half *a, float *c) {\n"
          "  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;\n"
          "  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;\n"
          "  wmma::fill_fragment(acc, 0.0f); wmma::load_matrix_sync(fa, a, 16);\n"
          "  wmma::store_matrix_sync(c, acc, 16, wmma::mem_row_major); }\n"
          "void h(const half *a, float *c) { k<<<1, 32>>>(a, c); }\n")
    assert '#include "cu2sycl/wmma.hpp"' in t.text and "[[sycl::reqd_sub_group_size(32)]]" in t.text


def test_bc3_nvcc_identity_macros_resolve_as_under_nvcc():
    t = T("#if !defined(__CUDACC_VER_MAJOR__) || !defined(__CUDACC_VER_MINOR__)\n#error need nvcc\n#endif\n"
          "#ifdef __CUDACC__\n#define HD __host__ __device__\n#else\n#define HD\n#endif\n"
          "#ifndef __CUDACC_RTC__\n#include <cstdio>\n#endif\n"
          "HD float sq(float x) { return x * x; }\n__global__ void k(float *o) { o[0] = sq(o[1]); }\n")
    assert "#if !1 || !1" in t.text
    assert "#if 1 /* cu2sycl: ifdef __CUDACC__ (defined under nvcc) */" in t.text
    assert "#if 1 /* cu2sycl: ifndef __CUDACC_RTC__ (undefined under nvcc) */" in t.text


def test_bc3_stream_capture_graphs_unless_the_program_edits_graph_nodes():
    src = ("__global__ void k(float *x) { x[threadIdx.x] += 1; }\n"
           "void run(float *x, cudaStream_t s) { cudaGraph_t g; cudaGraphExec_t e;\n"
           "  cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal); k<<<1, 32, 0, s>>>(x);\n"
           "  cudaStreamEndCapture(s, &g); cudaGraphInstantiate(&e, g, 0); cudaGraphLaunch(e, s);\n"
           "  cudaGraphExecDestroy(e); cudaGraphDestroy(g); }\n")
    code = code_only(T(src).text)
    assert "cu2sycl::stream_begin_capture(s)" in code and "cu2sycl::graph_launch(e, s)" in code
    assert "cu2sycl::graph_t g;" in code
    t2 = T(src + "void upd(cudaGraphExec_t e, cudaGraph_t g) { cudaGraphExecUpdate(e, g, nullptr); }\n")
    assert "cu2sycl::unsupported_api(900)" in t2.text and "stream_begin_capture" not in code_only(t2.text)


def test_bc3_device_array_symbols_used_as_pointers_in_host_code():
    t = T("__constant__ float cc[16];\n__device__ unsigned derr[1];\n__device__ int sc;\n"
          "float *centers() { return cc; }\n"
          "__global__ void k(float *o) { o[0] = cc[1] + derr[0] + sc; }\n"
          "void h(float *src) { cudaMemcpyToSymbol(cc, src, 64); cudaMemset(derr, 0, 4); }\n")
    code = code_only(t.text)
    assert "return (*cc.ptr());" in code and "(*derr.ptr())" in code
    assert "cu2sycl::memcpy_to_symbol(cc, src, 64)" in code and "(*sc.ptr())" not in code


def test_bc3_inline_ptx_is_kept_to_the_device_pass():
    t = T('__device__ float f(float a) { float r; asm("mov.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }\n'
          "__global__ void k(float *o) { if (o) asm volatile(\"membar.gl;\"); o[0] = f(o[1]); }\n")
    assert t.text.count("CU2SYCL_DEVICE_ASM(") == 2


def test_bc3_kernel_file_symbol_next_to_a_host_variable_of_the_same_name_is_local():
    from cu2sycl import translate_sources
    res, _ = translate_sources({
        "p/kernel.cu": "__constant__ float gaus[3][3] = {{1,2,1},{2,4,2},{1,2,1}};\n"
                       "__global__ void g(float *o) { o[0] = gaus[1][1]; }\nvoid call_g(float *o) { g<<<1,1>>>(o); }\n",
        "p/kernel.cpp": "float gaus[3][3] = {{1,2,1},{2,4,2},{1,2,1}};\nfloat cpu() { return gaus[1][1]; }\n",
        "p/main.cpp": "void call_g(float *); float cpu();\nint main() { return (int)cpu(); }\n"})
    kern = next(r.text for r in res if r.path.name == "kernel.cu")
    assert "static cu2sycl::symbol<float[3][3]> gaus" in kern


def test_bc3_namespace_shared_used_by_several_functions_is_passed_down_from_the_kernel():
    t = T("#define N 64\n__device__ __shared__ unsigned state[N];\n"
          "__device__ void seed(unsigned s) { state[threadIdx.x] = s; }\n"
          "__device__ unsigned next(int i) { return state[(threadIdx.x + i) % N]; }\n"
          "__global__ void k(unsigned *o) { seed(blockIdx.x); __syncthreads(); o[threadIdx.x] = next(1); }\n")
    code = code_only(t.text)
    assert "moved into its users" in t.text and "cu2sycl::symbol" not in code
    assert "void seed(unsigned (&state)[N], unsigned s" in code and "seed(state, " in code
    assert "group_local_memory_for_overwrite<unsigned[N]>" in code


def test_bc3_renamed_static_function_of_a_header_is_renamed_in_its_includers():
    from cu2sycl import translate_sources
    res, _ = translate_sources({
        "p/down.cuh": "__global__ void dk(float *o) { o[0] = 1; }\n"
                      "static void Downscale(float *o) { dk<<<1, 1>>>(o); }\n",
        "p/flow.cu": '#include "down.cuh"\nvoid flow(float *o) { Downscale(o); }\n',
        "p/gold.cu": "static void Downscale(float *o) { o[0] = 2; }\nvoid gold(float *o) { Downscale(o); }\n",
        "p/main.cu": "void flow(float *); void gold(float *);\nint main() { float *o = nullptr; flow(o); gold(o); }\n"})
    t = {r.path.name: r.text for r in res}
    assert "static void Downscale__down(" in t["down.cuh"] and "Downscale__down(o);" in t["flow.cu"]
    assert "Downscale__gold(o);" in t["gold.cu"]


def test_bc3_statement_macros_with_device_math_are_translated_in_place():
    t = T("#define TW() { float s, c; sincosf(a * k, &s, &c); o[k] = s + c + __expf(a); }\n"
          "__global__ void kern(float *o, float a) { int k = threadIdx.x; TW(); }\n")
    assert "cu2sycl::sincos(a * k, &s, &c)" in t.text and "sycl::native::exp(a)" in t.text


def test_bc3_large_constant_blocks_get_launch_bounds():
    t = T("__global__ void k(float *o) { o[threadIdx.y * 32 + threadIdx.x] = 1; }\n"
          "__global__ void s(float *o) { o[threadIdx.x] = 2; }\n"
          "void h(float *o) { dim3 t(32, 32, 1); dim3 b(1, 1, 1); k<<<b, t>>>(o); s<<<1, 256>>>(o); }\n")
    code = code_only(t.text)
    assert "CU2SYCL_DEVICE_VALUE((1024), 1024)" in code and code.count("cu2sycl::bounds<") == 1


def test_bc3_host_only_min_under_not_cudacc_keeps_the_global_overloads():
    # helper_math.h: scalar min/max for host compilers only, vector ones always
    t = T("#ifndef __CUDACC__\ninline int min(int a, int b) { return a < b ? a : b; }\n#endif\n"
          "struct u2 { unsigned x, y; };\n"
          "inline __host__ __device__ u2 min(u2 a, u2 b) { return u2{min(a.x, b.x), min(a.y, b.y)}; }\n"
          "__global__ void k(u2 *o) { o[0] = min(o[1], o[2]); }\n")
    assert "CU2SYCL_NO_GLOBAL_MINMAX" not in t.text


def test_bc3_program_scalar_min_still_hides_the_global_overloads():
    t = T("inline int min(int a, int b) { return a < b ? a : b; }\n"
          "__global__ void k(int *o) { o[0] = min(o[1], o[2]); }\n")
    assert "#define CU2SYCL_NO_GLOBAL_MINMAX" in t.text


def test_bc3_multi_backend_header_leaves_cudacc_alone():
    # its own SYCL port stands in for the __CUDACC__ branch (c10::Half)
    t = T("struct H { unsigned short x;\n"
          "#if defined(__CUDACC__) || defined(__HIPCC__)\n  int cuda_only() const;\n#endif\n"
          "#ifdef SYCL_LANGUAGE_VERSION\n  int sycl_port() const;\n#endif\n};\n"
          "__global__ void k() {}\nvoid h() { k<<<1, 1>>>(); }\n")
    assert "#if defined(__CUDACC__) || defined(__HIPCC__)" in t.text


def test_bc3_define_with_a_comment_running_past_its_line_translates():
    # rodinia heartwall: '#define fp float /* the type,\n   documented */'
    t = T("#define fp float /* the type used,\n   documented here */\n#define fp float\n"
          "__global__ void k(fp *o) { o[0] = 1; }\nvoid h(fp *o) { k<<<1, 1>>>(o); }\n")
    assert "void k(fp *o" in t.text


def test_bc4_line_continuation_before_the_first_macro_parameter():
    # channelSum: a backslash-newline right after '(' of a macro whose body launches
    bs = "\\"
    t = T("template <int B> __global__ void k(int *o) { o[0] = B; }\n"
          f"#define DISPATCH(            {bs}\n    size, Func, ...)               {bs}\n"
          f"  do {{ if (size >= 128) Func<128><<<1, 128>>>(__VA_ARGS__);    {bs}\n"
          "       else Func<64><<<1, 64>>>(__VA_ARGS__); } while (0)\n"
          "void h(int *o, int n) { DISPATCH(n, k, o); }\n")
    code = code_only(t.text)
    assert "if (n >= 128)" in code and "size >= 128" not in code


def test_bc4_launch_with_hoisted_args_in_a_macro_argument_ends_its_statement():
    # d3q19-bgk: 'HANDLE_KERNEL_ERROR(k<<<g, b>>>(p->x, ...));' with '__VA_ARGS__;' in the body
    t = T("#define CHECK(...) __VA_ARGS__; cudaPeekAtLastError();\n"
          "struct V { int *x; };\n__global__ void k(int *o, int n) { o[0] = n; }\n"
          "void h(V *p, int n) { CHECK(k<<<1, n>>>(p->x, n)); }\n")
    code = code_only(t.text)
    block = code[code.index("CHECK({"):]
    assert block.split("\n")[-2].strip().endswith("});") or "        });\n}" in block


def test_bc4_constexpr_device_object_of_a_struct_defined_in_place():
    # ssim gdt: 'constexpr struct ZeroTy { __both__ operator float() const; } __device__ zero;'
    t = T("constexpr struct ZeroTy {\n  __host__ __device__ operator float() const { return 0; }\n} __device__ zero;\n"
          "__global__ void k(float *o) { o[0] = (float)zero; }\nvoid h(float *o) { k<<<1, 1>>>(o); }\n")
    code = code_only(t.text)
    assert "symbol<struct>" not in code and "} zero;" in code


def test_bc4_device_get_limit():
    t = T("void h() { size_t v; cudaDeviceGetLimit(&v, cudaLimitMallocHeapSize); }\n")
    assert "cu2sycl::device_get_limit(&v, cudaLimitMallocHeapSize)" in code_only(t.text)


def test_bc4_omp_header_falls_back_to_the_serial_api():
    t = T("#include <omp.h>\n__global__ void k(int *o) { o[0] = 1; }\n"
          "void h(int *o) { double t = omp_get_wtime(); k<<<1, 1>>>(o); (void)t; }\n")
    assert "#if __has_include(<omp.h>)\n#include <omp.h>\n#else\n#include \"cu2sycl/omp_serial.hpp\"\n#endif" in t.text


def test_bc4_block_size_from_a_template_parameter_bounds_the_kernel():
    # cub blockScan: Test<1024, ...>() launches k<BT><<<g, BT>>>; DPC++'s code needs the bound
    t = T("template <int BT> __global__ void k(int *o) { o[threadIdx.x] = BT; }\n"
          "template <int BT> void test(int *o) { k<BT><<<4, BT>>>(o); }\n"
          "void h(int *o) { test<1024>(o); test<64>(o); }\n")
    code = code_only(t.text)
    assert "CU2SYCL_DEVICE_VALUE((BT), 1024)" in code and "cu2sycl::bounds<" in code


def test_bc4_fast_math_float_overloads_of_sin_and_cos():
    # parboil mri-q: 'cos(expArg)' on a float with nvcc -use_fast_math
    t = T("__global__ void k(float *o, double *d, float x) { o[0] = sin(x) + cos(o[1]); d[0] = sin(d[1]); }\n"
          "void h(float *o, double *d) { k<<<1, 1>>>(o, d, 1.f); }\n", fast_math=True)
    code = code_only(t.text)
    assert "sycl::native::sin(x)" in code and "sycl::native::cos(o[1])" in code
    assert "sycl::native::sin(d[1])" not in code


def test_bc4_kernel_after_a_declaration_macro_without_semicolon():
    # ssim (gdt vec.h): '_define_binary_functor(min)' expands to whole function
    # definitions and has no ';', so the kernel after it is its own declaration
    t = T("#define DEF_OP(op, f) inline int op(int a, int b) { return f(a, b); }\n"
          "__device__ int lo(int a, int b) { return a < b ? a : b; }\n"
          "DEF_OP(mn, lo)\n"
          "__global__ void k(int *o) { o[threadIdx.x] = 1; }\n"
          "void h(int *o) { k<<<1, 32>>>(o); }\n")
    assert "UNKNOWN-KERNEL" not in t.codes
    assert "void k(int *o, const sycl::nd_item<" in code_only(t.text)


def test_r5_constant_array_bound_from_a_using_directive():
    # miniFE: 'float gauss_pts_c[numGaussPointsPerDim]' declared under 'using namespace Hex8'
    t = T("namespace Hex8 { enum { numGaussPointsPerDim = 2 }; }\nusing namespace Hex8;\n"
          "__constant__ float gauss_pts_c[numGaussPointsPerDim];\n"
          "__device__ float f(int i) { return gauss_pts_c[i]; }\n"
          "__global__ void k(float *o) { o[threadIdx.x] = f(threadIdx.x); }\n"
          "void h(float *o) { k<<<1, 2>>>(o); }\n")
    assert "float f(int i, decltype(::gauss_pts_c)::type& gauss_pts_c)" in code_only(t.text)


def test_r5_same_named_kernels_of_separate_programs_keep_their_own_symbols():
    # Altis cfd: euler3d.cu and pre_euler3d.cu both define cuda_compute_flux; only
    # pre_euler3d's reads the ff_fc_* constants
    from cu2sycl import translate_sources
    a = ("__constant__ float ff_variable[5];\n"
         "__global__ void cuda_compute_flux(float *o) { o[0] = ff_variable[0]; }\n"
         "void a(float *o) { cuda_compute_flux<<<1, 1>>>(o); }\n")
    b = ("__constant__ double ff_variable[5];\n__constant__ double ff_fc[1];\n"
         "__global__ void cuda_compute_flux(double *o) { o[0] = ff_variable[0] + ff_fc[0]; }\n"
         "void b(double *o) { cuda_compute_flux<<<1, 1>>>(o); }\n")
    res, _ = translate_sources({"a.cu": a, "b.cu": b})
    ta, tb = (code_only(r.text) for r in res)
    assert "ff_fc" not in ta and "extern" not in ta
    assert "decltype(::ff_variable)::type& ff_variable" in ta and "ff_fc" in tb


def test_r5_complex_is_included_before_the_programs_headers():
    # Altis where: OptionParser.h has 'using namespace std;' and comes before the
    # runtime include; thrust.hpp's <complex> would then see an ambiguous clog
    t = T('#include "OptionParser.h"\n#include <thrust/scan.h>\n__global__ void k(int *o) { o[0] = 1; }\n'
          "void h(int *o) { k<<<1, 1>>>(o); }\n")
    lines = t.text.splitlines()
    assert lines.index(next(l for l in lines if l.startswith("#include <complex>"))) < \
        lines.index('#include "OptionParser.h"')


def test_r5_explicit_graph_kernel_nodes():
    t = T("__global__ void k(float *x, int n) { x[threadIdx.x] = n; }\n"
          "void h(float *x, cudaStream_t s) { int n = 4; cudaGraph_t g; cudaGraphCreate(&g, 0); cudaGraphNode_t a, b;\n"
          " void *args[] = {&x, &n}; cudaKernelNodeParams p = {0}; p.func = (void *)k; p.gridDim = dim3(1);\n"
          " p.blockDim = dim3(4); p.kernelParams = args; cudaGraphAddKernelNode(&a, g, nullptr, 0, &p);\n"
          " cudaGraphAddKernelNode(&b, g, &a, 1, &p); cudaGraphAddDependencies(g, &a, &b, 1);\n"
          " cudaGraphExec_t e; cudaGraphInstantiate(&e, g, nullptr, nullptr, 0); cudaGraphLaunch(e, s); }\n")
    code = code_only(t.text)
    assert "cu2sycl::graph_add_kernel_node(&a, g, nullptr, 0, &p)" in code
    assert "cu2sycl::graph_add_dependencies(g, &a, &b, 1)" in code
    assert "cu2sycl::graph_launch(e, s)" in code and "UNSUPPORTED-API" not in t.codes


def test_r5_texture_object_apis_stay_as_written():
    t = T("__global__ void k(cudaTextureObject_t t, float *o) { o[0] = tex2D<float>(t, 0.5f, 0.5f); }\n"
          "void h(float *o, cudaArray *a) { cudaResourceDesc r = {}; r.resType = cudaResourceTypeArray;\n"
          " r.res.array.array = a; cudaTextureDesc d = {}; cudaTextureObject_t t;\n"
          " cudaCreateTextureObject(&t, &r, &d, NULL); k<<<1, 1>>>(t, o); cudaDestroyTextureObject(t); }\n")
    assert "cudaCreateTextureObject(&t, &r, &d, NULL)" in t.text and "UNSUPPORTED-API" not in t.codes


# --- round 6: library mixes, runtime queries ---------------------------------

def test_r6_cuda_pipeline_is_translated_not_refused():
    t = T("#include <cuda/pipeline>\n#include <cooperative_groups/memcpy_async.h>\n"
          "namespace cg = cooperative_groups;\n"
          "__global__ void k(const float *g, float *o) { __shared__ float s[64];\n"
          " __shared__ cuda::pipeline_shared_state<cuda::thread_scope_block, 2> st;\n"
          " auto b = cg::this_thread_block(); auto p = cuda::make_pipeline(b, &st);\n"
          " p.producer_acquire(); cuda::memcpy_async(b, s, g, sizeof(s), p); p.producer_commit();\n"
          " p.consumer_wait(); o[threadIdx.x] = s[threadIdx.x]; p.consumer_release(); }\n")
    assert "UNSUPPORTED-LIB" not in t.codes
    assert '#include "cu2sycl/cuda_pipeline_lib.hpp"' in t.text


def test_r6_pointer_attributes_and_bus_id_lookup_are_runtime_apis():
    t = T("void h(float *d) { cudaPointerAttributes a; cudaPointerGetAttributes(&a, d); int dev;\n"
          " cudaDeviceGetByPCIBusId(&dev, \"0000:01:00.0\"); int v; cudaDeviceGetAttribute(&v, cudaDevAttrMaxPitch, 0); }\n")
    assert "UNSUPPORTED-API" not in t.codes and "DEVICE-ATTR" not in t.codes
    assert "cudaPointerGetAttributes(&a, d)" in t.text and "(int)(p_.memPitch)" in t.text


def test_r6_func_attributes_and_block_size_pass_the_kernel():
    t = T("__global__ void k(float *x) {}\n"
          "void h() { cudaFuncAttributes fa; cudaFuncGetAttributes(&fa, k); int g, b;\n"
          " cudaOccupancyMaxPotentialBlockSize(&g, &b, k, 64, 512); }\n")
    assert "cu2sycl::func_get_attributes(&fa, k_ptr_)" in t.text
    assert "cu2sycl::occupancy_max_potential_block_size(&g, &b, k_ptr_, 64, 512)" in t.text


def test_r6_device_attribute_held_in_a_variable():
    t = T("int h(int dev) { auto get = [dev](int *dst, cudaDeviceAttr a) { return cudaDeviceGetAttribute(dst, a, dev); };\n"
          " int m; return get(&m, cudaDevAttrComputeCapabilityMajor); }\n")
    assert "cu2sycl::device_attribute_by_id(dst, (int)(a), dev)" in t.text
    assert "DEVICE-ATTR" not in t.codes and "cudaDevAttrComputeCapabilityMajor" in t.text
