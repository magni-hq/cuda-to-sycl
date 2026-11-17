"""Kernel addresses: host launch stubs, launches through kernel pointers,
cudaLaunchKernel with argument arrays, and cudaLaunchKernelEx with
template-id kernels."""
from __future__ import annotations

from conftest import translate as T
from test_translate import code_only

SELECT = (
    "typedef void (*fp_kernel)(const float*, float*, int);\n"
    "template <bool A, int M> __global__ void k(const float* a, float* c, int n) {\n"
    "  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) c[i] = a[i] * M; }\n"
    "fp_kernel pick(int m) { if (m == 1) return k<true, 1>; if (m == 2) return k<true, 2>; return NULL; }\n"
    "void run(const float* a, float* c, int n, int m, cudaStream_t stream) {\n"
    "  fp_kernel kern = pick(m);\n"
    "  if (kern == k<true, 2>) n = n - 1;\n"
    "  kern<<<(n + 127) / 128, 128, 0, stream>>>(a, c, n);\n}\n")


def test_selector_returns_stub_instantiations():
    t = T(SELECT)
    code = code_only(t.text)
    assert "template <bool A, int M>\nvoid k_ptr_(const float* a, float* c, int n) {" in code
    assert "return k_ptr_<true, 1>;" in code and "return k_ptr_<true, 2>;" in code
    assert "if (kern == k_ptr_<true, 2>)" in code
    # the typedef keeps the original signature (no implicit item parameter)
    assert "typedef void (*fp_kernel)(const float*, float*, int);" in code
    assert "cu2sycl::launch_ptr(kern, (n + 127) / 128, 128, 0, stream, a, c, n);" in code
    assert "KERNEL-PTR" in t.codes and "UNKNOWN-KERNEL" not in t.codes


def test_stub_launches_the_kernel_like_a_direct_launch():
    code = code_only(T(SELECT).text)
    stub = code.split("void k_ptr_")[1].split("\n}\n")[0]
    assert "(void)cu2sycl::kernel_ptr<&k_ptr_<A, M>>::registered;" in stub
    assert "cu2sycl::take_pending_launch()" in stub
    assert "cu2sycl::stream(cfg_pl_.stream)" in stub
    assert "k<A, M>(a, c, n, item);" in stub


def test_stub_launch_does_not_widen_the_kernel():
    # the stub forwards a dim3; it must not make a 1-D kernel 3-D
    code = code_only(T(SELECT).text)
    assert "const sycl::nd_item<1>& item" in code and "nd_item<3>" not in code


def test_direct_launches_are_unchanged():
    t = T("__global__ void k(float* o) { o[threadIdx.x] = 1; }\n"
          "void h(float* o) { k<<<1, 32>>>(o); }\n")
    assert "k_ptr_" not in t.text and "launch_ptr" not in t.text


def test_launch_kernel_with_argument_array_and_dynamic_smem():
    t = T("struct P { float* o; int n; };\n"
          "template <typename T, int B> __global__ void K(const __grid_constant__ P p, int s) {\n"
          "  extern __shared__ float sm[]; sm[threadIdx.x] = s; __syncthreads();\n"
          "  p.o[blockIdx.x * B + threadIdx.x] = sm[threadIdx.x]; }\n"
          "template <typename T> cudaError_t go(P p, int s, cudaStream_t st) {\n"
          "  auto kernel = K<T, 64>;\n"
          "  cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 256);\n"
          "  int nb; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kernel, 64, 256);\n"
          "  void* args[] = {(void*)&p, (void*)&s};\n"
          "  return cudaLaunchKernel((void*)kernel, dim3(4), dim3(64), args, 256, st);\n}\n")
    code = code_only(t.text)
    assert "auto kernel = K_ptr_<T, 64>;" in code
    assert "cu2sycl::launch_kernel((void*)kernel, dim3(4), dim3(64), args, 256, st)" in code
    assert "void K_ptr_(const P p, int s)" in code   # (__grid_constant__ is dropped before parsing)
    assert "(cfg_pl_.smem + 15) / 16" in code
    assert "UNSUPPORTED-API" not in t.codes and "UNKNOWN-KERNEL" not in t.codes


def test_pointer_in_nested_lambda_with_address_of():
    t = T("struct P { float* o; };\n"
          "template <int N, bool F> __global__ void K(const P p) {\n"
          "  extern __shared__ char sm[]; p.o[threadIdx.x] = F ? N : sm[0]; }\n"
          "void go(P p, bool f, cudaStream_t st) {\n"
          "  [&] { if (f) { constexpr bool kF = true; [&] {\n"
          "    auto kernel = &K<4, kF>;\n"
          "    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);\n"
          "    kernel<<<2, 32, 65536, st>>>(p); }(); } }();\n}\n")
    code = code_only(t.text)
    assert "auto kernel = &K_ptr_<4, kF>;" in code
    # an 'auto' alias of one kernel, never reassigned: the kernel itself is launched
    assert "sycl::nd_range<1>(sycl::range<1>(2) * 32, sycl::range<1>(32))" in code
    assert "K<4, kF>(p, item, &dyn_smem_acc[0]);" in code and "launch_ptr" not in code
    assert "UNKNOWN-KERNEL" not in t.codes


def test_pointer_table_and_subscript_launch():
    t = T("__global__ void a(int* o) { o[0] = 1; }\n__global__ void b(int* o) { o[0] = 2; }\n"
          "void (*const tbl[])(int*) = {a, &b};\n"
          "void h(int* o, int i) { tbl[i]<<<1, 1>>>(o); }\n")
    code = code_only(t.text)
    assert "= {a_ptr_, &b_ptr_};" in code
    assert "cu2sycl::launch_ptr(tbl[i], 1, 1, 0, nullptr, o);" in code


def test_unnamed_and_defaulted_parameters_in_stub():
    t = T("__global__ void k(const float*, float* c, int n = 4) { c[threadIdx.x] = n; }\n"
          "void h(float* c) { void (*p)(const float*, float*, int) = k; p<<<1, 1>>>(nullptr, c, 2); }\n")
    code = code_only(t.text)
    assert "void k_ptr_(const float* p0_, float* c, int n = 4) {" in code
    assert "k(p0_, c, item, n);" in code


def test_prototype_gets_stub_prototype():
    t = T("__global__ void k(int* o);\n"
          "void (*get())(int*) { return k; }\n"
          "__global__ void k(int* o) { o[threadIdx.x] = 3; }\n")
    code = code_only(t.text)
    assert "void k_ptr_(int* o);" in code and "return k_ptr_;" in code
    assert code.count("void k_ptr_(int* o) {") == 1


def test_overloaded_kernels_register_by_signature():
    t = T("__global__ void k(int* o) { o[0] = 1; }\n__global__ void k(float* o) { o[0] = 2; }\n"
          "void (*p)(int*) = k;\n")
    code = code_only(t.text)
    assert "static_cast<void (*)(int* o)>(&k_ptr_)" in code
    assert "static_cast<void (*)(float* o)>(&k_ptr_)" in code


def test_local_variable_named_like_a_kernel_is_not_renamed():
    t = T("__global__ void kernel(int* o) { o[0] = 1; }\n"
          "void h(int* o) { int kernel = 3; o[0] = kernel; kernel<<<1, 1>>>; }\n"
          "void g(int* o) { kernel<<<1, 1>>>(o); }\n")
    assert "kernel_ptr_" not in t.text


def test_launch_ex_keeps_template_ids_whole():
    t = T("template <int E, int V, typename S> __global__ void g(const float* i, float* o, bool f) { o[0] = i[0]; }\n"
          "void h(const float* i, float* o, cudaLaunchConfig_t* cfg, int a, int b) {\n"
          "  constexpr int EX = 4;\n"
          "  cudaLaunchKernelEx(cfg, g<EX, 2, float>, i, o, a < b);\n}\n")
    code = code_only(t.text)
    assert "g<EX, 2, float>(i, o, a < b);" in code


def test_split_args_template_ids_vs_comparisons():
    from cu2sycl.source import SourceFile
    f = SourceFile("x.cu", "f(k<A, B, C>, a < b, c > d, g<T>(x), y);")
    lp = 1
    parts = [f.compact(a, b) for a, b in f.split_args(lp + 1, f.close_of(lp))]
    assert parts == ["k<A,B,C>", "a<b", "c>d", "g<T>(x)", "y"]


def test_member_named_like_a_kernel_in_another_file_is_not_renamed():
    from cu2sycl import Options, translate_sources
    srcs = {
        "a.cu": "__global__ void scale(float* x) { x[threadIdx.x] *= 2.f; }\n"
                "void* addr() { return (void*)scale; }\n",
        "b.cu": "struct Opts { float scale; int n; float twice() const { return scale * 2.f; } };\n"
                "float get(const Opts& o) { return o.scale + o.twice(); }\n"
                "void set(Opts& o, float scale) { o.scale = scale; }\n",
    }
    results, _ = translate_sources(srcs, Options())
    out = {r.path.name if hasattr(r.path, "name") else str(r.path): r.text for r in results}
    a = next(t for p, t in out.items() if p.endswith("a.cpp") or p.endswith("a.cu"))
    b = next(t for p, t in out.items() if p.endswith("b.cpp") or p.endswith("b.cu"))
    assert "scale_ptr_" in code_only(a)          # the kernel's address still names its stub
    assert "scale_ptr_" not in code_only(b)
    assert "float scale;" in b and "return scale * 2.f;" in b and "o.scale = scale;" in b
