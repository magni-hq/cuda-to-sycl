"""Kernel addresses taken inside macros, __ldg in macro bodies, builtins in
default arguments."""
from __future__ import annotations

from conftest import translate as T
from test_translate import code_only


def test_kernel_address_inside_function_like_macro():
    src = ("typedef void (*fp_kernel)(const float*, float*, int);\n"
           "template <bool A, int M> __global__ void __launch_bounds__(128) k(const float* a, float* c, int n) {\n"
           "  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) c[i] = a[i] * M; }\n"
           "fp_kernel pick(int m, int bit) {\n"
           "#define SELECT(M) \\\n  if (m == M) { if (bit == 4) return k<true, M>; }\n"
           "  SELECT(1);\n  SELECT(2);\n  return NULL;\n}\n"
           "void run(const float* a, float* c, int n, int m) {\n"
           "  fp_kernel kern = pick(m, 4);\n  kern<<<1, 128>>>(a, c, n);\n}\n")
    code = code_only(T(src).text)
    assert "return k_ptr_<true, 1>;" in code and "return k_ptr_<true, 2>;" in code
    assert "void k_ptr_(const float* a, float* c, int n) {" in code


def test_macro_selection_for_kernel_addresses():
    from cu2sycl.macros import _uses_kernel_as_value, kernel_names
    ks = kernel_names({"a.cu": "template <int N> __global__ void kk(int) {}\n__global__ void k2(int);\n"})
    assert ks == {"kk", "k2"}
    assert not _uses_kernel_as_value("kk<4><<<1, 1>>>(x)", ks)
    assert not _uses_kernel_as_value("k2(x)", ks)
    assert _uses_kernel_as_value("return kk<4>;", ks)
    assert _uses_kernel_as_value("table[i] = k2", ks)


def test_ldg_in_macro_body_is_translated():
    src = ("#define LDG(arg) __ldg(arg)\n"
           "struct H { unsigned short x; };\n"
           "__global__ void k(const H* p, H* o) { o[threadIdx.x] = LDG(p + threadIdx.x); }\n")
    code = T(src).text
    # an expression macro around an intrinsic is expanded at its uses
    assert "o[unsigned(item.get_local_id(0))] = cu2sycl::ldg(p + unsigned(item.get_local_id(0)));" in code
    assert "__ldg" not in code


def test_index_builtin_default_argument_is_passed_by_the_caller():
    src = ("template <int V> __device__ __forceinline__ void put(float* s, const unsigned tx = threadIdx.x,\n"
           "    const unsigned ty = threadIdx.y, int c = 3) { s[ty * V + tx] = c; __syncthreads(); }\n"
           "__global__ void k(float* s) { put<4>(s); put<4>(s, 1); }\n"
           "void run(float* s) { k<<<dim3(1), dim3(4, 4)>>>(s); }\n")
    code = code_only(T(src).text)
    assert "const unsigned tx,\n" in code and "const unsigned ty, int c = 3)" in code
    assert "put<4>(s, item, unsigned(item.get_local_id(1)), unsigned(item.get_local_id(0)));" in code
    assert "put<4>(s, item, 1, unsigned(item.get_local_id(0)));" in code
    assert "threadIdx" not in code


def test_dependent_member_template_call_gets_template_keyword():
    src = ("template <typename A, typename B> struct vc {\n"
           "  template <int N> static void cast(float* d, const float* s) { d[0] = s[N]; } };\n"
           "template <typename S, typename T, int N> __device__ void cf(float* d, const float* s) {\n"
           "  vc<T, S>::cast<N>(d, s);\n  vc<T, S>::template cast<N>(d, s);\n}\n")
    code = code_only(T(src).text)
    assert code.count("vc<T, S>::template cast<N>(d, s);") == 2


def test_two_dimensional_extern_shared_array():
    src = ("#define W 16\n__global__ void k(int* p) { extern __shared__ int rows[][W];\n"
           "  rows[1][threadIdx.x] = 1; p[0] = rows[1][2]; }\n")
    code = code_only(T(src).text)
    assert "int (&rows)[][W] = *reinterpret_cast<int (*)[][W]>(cu2sycl::smem_base(dyn_smem));" in code


def test_lambda_trailing_return_type_and_scoped_enumerator():
    src = ("__global__ void k(int* p) { p[0] = 1; }\n"
           "cudaError_t run(int* p, cudaStream_t st) {\n"
           "  auto go = [&](auto kernel) -> cudaError_t { kernel<<<1, 32, 0, st>>>(p); return cudaSuccess; };\n"
           "  cudaStreamCaptureStatus s;\n  cudaStreamIsCapturing(st, &s);\n"
           "  if (s == cudaStreamCaptureStatus::cudaStreamCaptureStatusActive) return cudaSuccess;\n"
           "  return go(k);\n}\n")
    code = code_only(T(src).text)
    assert "-> cudaError_t" not in code and "::1" not in code
    assert "if (s == 1)" in code


def test_align_with_nested_parentheses_in_extern_shared():
    src = ("__global__ void k(float* p) { extern __shared__ __align__(sizeof(float)) char raw[];\n"
           "  float* b = reinterpret_cast<float*>(raw); b[threadIdx.x] = 1.f; p[0] = b[0]; }\n")
    code = code_only(T(src).text)
    assert "char (&raw)[] = *reinterpret_cast<char (*)[]>(cu2sycl::smem_base(dyn_smem));" in code


def test_bare_index_builtin_as_dim3_value():
    src = ("__device__ void h(int* p, const dim3 tid = threadIdx) { p[tid.x + tid.y] = 1; }\n"
           "__global__ void k(int* p) { const dim3& t = threadIdx; p[t.x] = 0; h(p); }\n"
           "void run(int* p) { k<<<dim3(2, 2), dim3(4, 4)>>>(p); }\n")
    code = code_only(T(src).text)
    assert "const dim3& t = dim3(unsigned(item.get_local_id(1)), unsigned(item.get_local_id(0)), 0u);" in code
    assert "void h(int* p, const sycl::nd_item<2>& item, const dim3 tid)" in code
    assert "h(p, item, dim3(unsigned(item.get_local_id(1)), unsigned(item.get_local_id(0)), 0u));" in code
    assert "threadIdx" not in code


def test_qualifier_macro_makes_device_code():
    src = ("#ifdef __CUDACC__\n#define HD __host__ __device__\n#else\n#define HD\n#endif\n"
           "#define FI inline __attribute__((always_inline)) __device__\n"
           "FI int tid() { return threadIdx.x; }\n"
           "template <int N> struct S { FI static void put(int* p) { asm volatile(\"mov.b32 %0, 1;\" : \"=r\"(p[tid()])); } };\n"
           "HD int sq(int x) { return x * x; }\n"
           "__global__ void k(int* p) { S<1>::put(p); p[1] = sq(2); }\n")
    code = code_only(T(src).text)
    # FI may stay as written or be expanded at its use; either way tid is device code with the item
    assert "int tid(const sycl::nd_item<1>& item) { return unsigned(item.get_local_id(0)); }" in code
    assert "__device__" not in code
    assert "CU2SYCL_DEVICE_ASM(asm volatile" in code
    assert "S<1>::put(p, item);" in code


def test_function_like_launch_bounds_macro():
    src = ("#ifdef __CUDACC__\n#define LB(n) __launch_bounds__(n)\n#else\n#define LB(n)\n#endif\n"
           "template <int B> __global__ LB(B) void k(int* p) { p[threadIdx.x] = 1; }\n"
           "void run(int* p) { k<128><<<1, 128>>>(p); }\n")
    code = code_only(T(src).text)
    assert "template <int B> __attribute__((always_inline)) void k(int* p, const sycl::nd_item<1>& item)" in code
    assert "k<128>(p, item);" in code


def test_member_call_with_same_named_free_function():
    src = ("namespace mm { __device__ void st(float* p) { p[threadIdx.x] = 0; } }\n"
           "struct S { float* b; __device__ void st(int o) { mm::st(b + o); } };\n"
           "__global__ void k(float* p) { S s{p}; S* q = &s; s.st(1); q->st(2); }\n")
    code = code_only(T(src).text)
    assert "s.st(1, item);" in code and "q->st(2, item);" in code
