"""Structural parser tests."""
from __future__ import annotations

from pathlib import Path

import pytest

from cu2sycl.parse import parse
from cu2sycl.source import Rewriter, SourceFile

ROOT = Path(__file__).resolve().parents[1]
CORPUS = sorted((ROOT / "bench" / "kernels").glob("*/*.cu"))


def P(src: str, name: str = "t.cu"):
    f = SourceFile(name, src)
    return f, parse(f)


def fn(u, name):
    hits = [x for x in u.functions if x.name == name]
    assert hits, f"function {name!r} not found in {[x.name for x in u.functions]}"
    return hits


# ---------------------------------------------------------------------------
# lossless model


@pytest.mark.parametrize("path", CORPUS, ids=[p.parent.name for p in CORPUS])
def test_corpus_rewriter_identity(path):
    text = path.read_text(encoding="utf-8")
    f = SourceFile(path, text)
    assert Rewriter(f).render_file() == text


@pytest.mark.parametrize("path", CORPUS, ids=[p.parent.name for p in CORPUS])
def test_corpus_parses_kernels_and_launches(path):
    text = path.read_text(encoding="utf-8")
    f, u = P(text, str(path))
    kernels = [x for x in u.functions if x.is_kernel and x.body]
    assert kernels, "expected at least one __global__ definition"
    assert u.launches, "expected at least one kernel launch"
    names = {k.name for k in u.functions if k.is_kernel}
    for ln in u.launches:
        assert ln.callee in names
        assert len(ln.cfg) >= 2
    # every body is a matched brace pair
    for x in u.functions:
        if x.body:
            assert f.t(x.body[0]) == "{" and f.t(x.body[1]) == "}"
            assert f.match[x.body[0]] == x.body[1]


def test_rewriter_preserves_trivia_around_edit():
    f = SourceFile("t.cu", "int  /*c*/ a = 1;  // tail\n")
    rw = Rewriter(f)
    a = [i for i in range(len(f.sig)) if f.t(i) == "a"][0]
    rw.replace(a, a + 1, "bb")
    assert rw.render_file() == "int  /*c*/ bb = 1;  // tail\n"


def test_rewriter_nested_render():
    f = SourceFile("t.cu", "f(g(x), y);")
    rw = Rewriter(f)
    x = [i for i in range(len(f.sig)) if f.t(i) == "x"][0]
    rw.replace(x, x + 1, "X")
    rw.replace(0, len(f.sig) - 1, lambda r: "wrap(" + r(0, len(f.sig) - 1) + ")")
    assert rw.render_file() == "wrap(f(g(X), y));"


def test_bracket_matching_and_split_commas():
    f = SourceFile("t.cu", "f(a, g(b, c), static_cast<int>(d), x[1, 2]);")
    lp = 1
    rp = f.close_of(lp)
    parts = [f.compact(a, b) for a, b in f.split_commas(lp + 1, rp)]
    assert parts == ["a", "g(b,c)", "static_cast<int>(d)", "x[1,2]"]


# ---------------------------------------------------------------------------
# functions


def test_kernel_and_device_qualifiers():
    _, u = P("""
__global__ void k(float *a, int n) { }
__device__ float d(float x) { return x; }
__host__ __device__ int hd(int) { return 0; }
__device__ __forceinline__ int fi() { return 1; }
static __device__ __inline__ int si() { return 1; }
void host() {}
""")
    k, = fn(u, "k")
    assert k.is_kernel and k.is_device_code and k.body
    assert k.param_names() == ["a", "n"]
    d, = fn(u, "d")
    assert d.is_device and not d.is_kernel
    hd, = fn(u, "hd")
    assert hd.is_host_device
    assert "__forceinline__" in fn(u, "fi")[0].qual_names
    assert "__inline__" in fn(u, "si")[0].qual_names
    h, = fn(u, "host")
    assert not h.is_device_code


def test_launch_bounds_is_a_qualifier():
    f, u = P("__global__ void __launch_bounds__(256, 2) k(int *p) { p[0] = 1; }")
    k, = fn(u, "k")
    assert "__launch_bounds__" in k.qual_names
    assert k.param_names() == ["p"]


def test_prototype_and_definition():
    _, u = P("""
__device__ float helper(float x);
__global__ void k(float *o);
__global__ void k(float *o) { o[0] = helper(1.0f); }
__device__ float helper(float x) { return x * 2; }
""")
    hs = fn(u, "helper")
    assert len(hs) == 2
    assert sum(1 for h in hs if h.body is None) == 1
    ks = fn(u, "k")
    assert [k.body is None for k in ks] == [True, False]


def test_variable_with_ctor_args_is_not_a_function():
    _, u = P("void h() { } dim3 grid(4, 4); int x(3);")
    assert [x.name for x in u.functions] == ["h"]


def test_templates():
    _, u = P("""
template <int BS, typename T>
__global__ void k(T *a) { }
template <class T> __device__ T sq(T x) { return x * x; }
template <typename T, int N = 4, template <class> class C = X>
__global__ void k3(T *a) { }
""")
    k, = fn(u, "k")
    assert [(p.name, p.kind) for p in k.tparams] == [("BS", "value"), ("T", "type")]
    assert k.is_template
    sq, = fn(u, "sq")
    assert [(p.name, p.kind) for p in sq.tparams] == [("T", "type")]
    k3, = fn(u, "k3")
    assert [p.name for p in k3.tparams][:2] == ["T", "N"]


def test_namespaces_and_qualnames():
    _, u = P("""
namespace a { namespace b {
__global__ void k(int *p) { }
} }
inline namespace v1 { __device__ int f() { return 0; } }
namespace { __global__ void anon(int *p) { } }
""")
    assert fn(u, "k")[0].qualname == "a::b::k"
    assert fn(u, "f")[0].qualname == "v1::f"
    assert fn(u, "anon")[0].qualname == "anon"


def test_extern_c_block_and_single():
    _, u = P("""
extern "C" { __global__ void c1(int *p) { } }
extern "C" __global__ void c2(int *p) { }
""")
    assert fn(u, "c1")[0].is_kernel
    assert fn(u, "c2")[0].is_kernel


def test_class_members_and_out_of_class_definition():
    _, u = P("""
struct S : public Base {
  int v;
 public:
  static __global__ void sk(int *a);
  __device__ int get() const { return v; }
  S() : v(0) {}
};
__global__ void S::sk(int *a) { a[0] = 1; }
template <typename T> class C { __host__ __device__ T id(T x) { return x; } };
""")
    sks = fn(u, "sk")
    defs = [x for x in sks if x.body]
    assert defs and defs[0].qualname == "S::sk"
    protos = [x for x in sks if x.body is None]
    assert protos and protos[0].in_class
    get, = fn(u, "get")
    assert get.in_class and get.qualname == "S::get"
    idf, = fn(u, "id")
    assert idf.qualname == "C::id" and idf.is_host_device


def test_operators_parsed():
    _, u = P("struct V { float x; __device__ V operator+(const V& o) const { return V{x + o.x}; } };")
    assert any("operator" in x.name for x in u.functions)


def test_param_names_with_arrays_defaults_and_restrict():
    _, u = P("__global__ void k(const float* __restrict__ a, int n = 4, float m[3], unsigned int) { }")
    k, = fn(u, "k")
    assert k.param_names()[:3] == ["a", "n", "m"]


def test_void_param_list():
    _, u = P("__global__ void k(void) { }")
    assert fn(u, "k")[0].param_ranges() == []


# ---------------------------------------------------------------------------
# globals


def test_device_globals():
    _, u = P("""
__constant__ float coef[4] = {1, 2, 3, 4};
__device__ unsigned counter;
__device__ int a = 3, b[2][3];
static __constant__ int sc = 5;
extern __device__ int ext;
__managed__ int man;
int plain;
""")
    g = {x.name: x for x in u.globals}
    assert set(g) == {"coef", "counter", "a", "b", "sc", "ext", "man"}
    assert g["coef"].space == "constant" and g["coef"].dims == ["4"]
    assert g["coef"].init.strip() == "{1, 2, 3, 4}"
    assert g["counter"].space == "device" and g["counter"].type_text == "unsigned"
    assert g["b"].dims == ["2", "3"] and g["b"].type_text == "int"
    assert g["a"].init.strip() == "3"
    assert g["sc"].is_static
    assert g["ext"].is_extern
    assert g["man"].space == "managed"


def test_globals_in_namespace():
    _, u = P("namespace cfg { __constant__ int N = 8; }")
    assert [x.name for x in u.globals] == ["N"]


# ---------------------------------------------------------------------------
# bodies: launches and __shared__


def test_launch_forms():
    f, u = P("""
__global__ void k(int *a);
namespace ns { __global__ void nk(int *a); }
template <int N> __global__ void tk(int *a);
void h(int *a, cudaStream_t s) {
  k<<<1, 32>>>(a);
  k<<<dim3(2, 2), dim3(8, 8), 128, s>>>(a);
  ns::nk<<<1, 1>>>(a);
  tk<64><<<2, 64>>>(a);
  if (a) k<<<1, 1>>>(a);
  auto l = [&]() { k<<<1, 1>>>(a); };
}
""")
    lns = u.launches
    assert [ln.callee for ln in lns] == ["k", "k", "nk", "tk", "k", "k"]
    assert len(lns[0].cfg) == 2 and len(lns[1].cfg) == 4
    assert f.text_of(*lns[1].cfg[3]) == "s"
    assert f.text_of(*lns[2].callee_range) == "ns::nk"
    assert lns[3].targs == ["64"]
    assert all(ln.is_stmt for ln in lns)
    assert [f.text_of(*a) for a in lns[1].args] == ["a"]


def test_launch_no_args():
    _, u = P("__global__ void k(); void h() { k<<<1, 1>>>(); }")
    assert u.launches[0].args == []


def test_shift_is_not_launch():
    _, u = P("void h(int a) { int b = a << (1); int c = a<<<0; }")
    # 'a<<<0;' has no '>>>' -> not a launch
    assert u.launches == []


def test_shared_declarations():
    _, u = P("""
template <int BS>
__global__ void k(float *o) {
  __shared__ float a[16], b[4][8];
  __shared__ int s;
  volatile __shared__ int vs[32];
  extern __shared__ float dyn[];
  __shared__ __align__(16) float al[BS];
  __shared__ T t[BS * 2];
}
""")
    sd = {x.name: x for x in u.shared}
    assert set(sd) == {"a", "b", "s", "vs", "dyn", "al", "t"}
    assert sd["a"].dims == ["16"] and sd["a"].multi and sd["b"].multi
    assert sd["b"].dims == ["4", "8"] and sd["b"].type_text == "float"
    assert sd["s"].dims == [] and not sd["s"].multi
    assert sd["vs"].is_volatile and sd["vs"].type_text == "int"
    assert sd["dyn"].is_extern and sd["dyn"].dims == [""]
    assert sd["al"].type_text == "float" and sd["al"].dims == ["BS"]
    assert sd["t"].dims == ["BS * 2"]
    assert all(x.owner.name == "k" for x in u.shared)


def test_preprocessor_balanced_lines_are_skipped():
    _, u = P("""
#define K(x) __global__ void x(int *p) { }
#if 0
int dead;
#endif
__global__ void real(int *p) { }
""")
    assert [x.name for x in u.functions] == ["real"]


def test_shared_in_device_function():
    _, u = P("__device__ int f() { __shared__ int buf[8]; return buf[0]; }")
    assert u.shared[0].owner.name == "f" and u.shared[0].key == "f::buf"


def test_preprocessor_unbalanced_if_branch():
    _, u = P("""
#define K(x) __global__ void x(int *p) { }
#if 0
__global__ void hidden(int *p) {
#endif
__global__ void real(int *p) { }
""")
    assert "real" in [x.name for x in u.functions]


def test_brace_opened_in_each_conditional_branch():
    # ggml fattn-tile: '#ifdef A for (...) { #else for (...) { #endif ... }'
    src = ("__device__ void a(int *x) {\n"
           "#ifdef FAST\n"
           "    for (int i = 0; i < 4; i += 2) {\n"
           "#else\n"
           "    for (int i = 0; i < 4; ++i) {\n"
           "#endif\n"
           "        x[i] = i;\n"
           "    }\n"
           "}\n"
           "__device__ void b(int *x) { x[0] = threadIdx.x; }\n"
           "__global__ void k(int *x) { a(x); b(x); }\n")
    f, u = P(src)
    assert [g.name for g in u.functions] == ["a", "b", "k"]


def test_branches_nvcc_rules_out_are_dead():
    # nvcc defines __CUDACC__: '#ifndef __CUDACC__' code is host-compiler only,
    # and the '#else' of '#ifdef __CUDACC__' / '#if defined(__NVCC__)' too
    _, u = P("""
#ifndef __CUDACC__
int host_min(int a, int b) { return a; }
#endif
#ifdef __CUDACC__
__device__ int dev_a(int a) { return a; }
#else
int host_b(int a) { return a; }
#endif
#if !defined(__CUDACC__)
int host_c(int a) { return a; }
#elif defined(__NVCC__)
__device__ int dev_c(int a) { return a; }
#endif
#if defined(__CUDACC_RTC__)
int rtc_d(int a) { return a; }
#else
int live_d(int a) { return a; }
#endif
""")
    assert [x.name for x in u.functions] == ["dev_a", "dev_c", "live_d"]
