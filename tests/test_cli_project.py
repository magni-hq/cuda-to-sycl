"""Whole-project translation through the CLI: headers that C sources include
stay valid C, and files without any CUDA construct are left as written."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cu2sycl.cli import main  # noqa: E402


def _project(tmp: Path, files: dict[str, str]) -> Path:
    src = tmp / "src"
    for name, text in files.items():
        p = src / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return src


def test_header_included_by_c_source_keeps_its_c_text(tmp_path):
    hdr = ('#ifndef UTIL_H\n#define UTIL_H\n#include <cuda_runtime.h>\n'
           'typedef struct { float4 p; int n; } Item;\nvoid run_kernel(Item *it, int n);\n#endif\n')
    src = _project(tmp_path, {
        "util.h": hdr,
        "main.c": '#include "util.h"\nint main(void) { Item it; run_kernel(&it, 1); return 0; }\n',
        "kern.cu": '#include "util.h"\n__global__ void k(Item *it) { it->n = threadIdx.x; }\n'
                   'void run_kernel(Item *it, int n) { k<<<1, n>>>(it); }\n',
    })
    out = tmp_path / "out"
    assert main([str(src), "-o", str(out), "-q", "--no-runtime"]) == 0
    t = (out / "util.h").read_text(encoding="utf-8")
    assert "#ifdef __cplusplus" in t and "#else /* C */" in t
    c_part = t.split("#else /* C */", 1)[1]
    assert hdr in c_part                        # the C compiler sees the original header
    assert "sycl" not in c_part
    assert "#include <sycl/sycl.hpp>" in t.split("#else /* C */", 1)[0] or "cu2sycl" in t.split("#else", 1)[0]
    # not included by any C source: plain translation
    assert "#ifdef __cplusplus" not in (out / "kern.cpp").read_text(encoding="utf-8")


def test_files_without_cuda_are_left_as_written(tmp_path):
    vendored = ('#pragma once\n#if defined(_MSC_VER)\n#define LIB_FORCEINLINE __forceinline\n#else\n'
                '#define LIB_FORCEINLINE inline __attribute__((always_inline))\n#endif\n'
                'static LIB_FORCEINLINE int lib_add(int a, int b) { return a + b; }\n')
    src = _project(tmp_path, {
        "third_party/lib.h": vendored,
        "kern.cu": '#include "third_party/lib.h"\n__global__ void k(int *x) { x[0] = lib_add(1, 2); }\n',
    })
    out = tmp_path / "out"
    assert main([str(src), "-o", str(out), "-q", "--no-runtime"]) == 0
    assert (out / "third_party" / "lib.h").read_text(encoding="utf-8") == vendored


def test_header_with_cuda_is_still_translated(tmp_path):
    src = _project(tmp_path, {
        "dev.cuh": "#pragma once\n__device__ inline int twice(int v) { return 2 * v; }\n",
        "kern.cu": '#include "dev.cuh"\n__global__ void k(int *x) { x[threadIdx.x] = twice(x[threadIdx.x]); }\n',
    })
    out = tmp_path / "out"
    assert main([str(src), "-o", str(out), "-q", "--no-runtime"]) == 0
    hdr = next(p for p in out.rglob("dev.*"))
    assert "__device__" not in hdr.read_text(encoding="utf-8")


def test_plain_header_including_cuda_headers_gets_renamed_includes(tmp_path):
    # an umbrella '.h' with no CUDA of its own that includes '.cuh' files
    src = _project(tmp_path, {
        "types/all.h": '#pragma once\n#include "a.cuh"\n#include "b.cuh"\n',
        "types/a.cuh": "#pragma once\n__device__ inline int one() { return 1; }\n",
        "types/b.cuh": "#pragma once\n__device__ inline int two() { return 2; }\n",
        "kern.cu": '#include "types/all.h"\n__global__ void k(int *x) { x[0] = one() + two(); }\n',
    })
    out = tmp_path / "out"
    assert main([str(src), "-o", str(out), "-q", "--no-runtime"]) == 0
    text = (out / "types" / "all.h").read_text(encoding="utf-8")
    assert '"a.cuh"' not in text and '"b.cuh"' not in text
    assert (out / "types" / "a.hpp").exists() and '"a.hpp"' in text


def test_header_using_a_project_macro_for_cuda_is_translated(tmp_path):
    src = _project(tmp_path, {
        "defs.h": "#pragma once\n#define CPU_GPU __host__ __device__\n",
        "vec.hxx": '#pragma once\n#include "defs.h"\nstruct V { float x; CPU_GPU V(float a) : x(a) {} };\n',
        "kern.cu": '#include "vec.hxx"\n__global__ void k(float *o) { V v(1.f); o[0] = v.x; }\n',
    })
    out = tmp_path / "out"
    assert main([str(src), "-o", str(out), "-q", "--no-runtime"]) == 0
    t = (out / "vec.hxx").read_text(encoding="utf-8")
    assert "CPU_GPU" not in t   # the macro is expanded in the translation, so the header must be translated


def test_header_inside_root_but_outside_the_inputs_is_translated(tmp_path):
    base = tmp_path / "proj"
    (base / "lib").mkdir(parents=True)
    (base / "src").mkdir()
    (base / "lib" / "api.h").write_text("#pragma once\n#include <cuda_runtime.h>\nvoid enc(cudaStream_t s);\n")
    (base / "src" / "a.cu").write_text('#include "../lib/api.h"\nvoid enc(cudaStream_t s) { cudaStreamSynchronize(s); }\n')
    (base / "test").mkdir()
    (base / "test" / "t.cu").write_text('#include "../lib/api.h"\nint main() { enc(0); }\n')
    out = tmp_path / "out"
    assert main([str(base / "src"), str(base / "test"), "-o", str(out), "-q", "--no-runtime"]) == 0
    t = (out / "lib" / "api.h").read_text(encoding="utf-8")
    assert "cudaStream_t" not in t and "cu2sycl" in t


def test_same_macro_name_in_two_files_expands_each_files_own(tmp_path):
    a = ('template <int K> __global__ void ka(float *d) { d[0] += K; }\n'
         '#define LAUNCH(k, d) ka<k><<<1, 1>>>(d)\nvoid ra(float *d) { LAUNCH(3, d); }\n')
    b = a.replace("ka", "kb").replace("ra", "rb")
    src = _project(tmp_path, {"a.cu": a, "b.cu": b})
    out = tmp_path / "out"
    assert main([str(src), "-o", str(out), "-q", "--no-runtime"]) == 0
    ta, tb = (out / "a.cpp").read_text(encoding="utf-8"), (out / "b.cpp").read_text(encoding="utf-8")
    assert "kb<" not in ta and "ka<3>" in ta
    assert "ka<" not in tb and "kb<3>" in tb


def test_angle_bracket_include_from_an_include_dir_is_translated(tmp_path):
    inc = tmp_path / "inc"
    inc.mkdir()
    (inc / "helper.h").write_text('#pragma once\n#include <cuda_runtime.h>\n#include "detail.h"\n'
                                  'inline void check(cudaError_t e) { if (e != cudaSuccess) {} }\n')
    (inc / "detail.h").write_text("#pragma once\ntypedef cudaStream_t stream_handle;\n")
    src = _project(tmp_path, {"main.cu": "#include <helper.h>\nint main() { check(cudaDeviceSynchronize()); }\n"})
    out = tmp_path / "out"
    assert main([str(src), "-I", str(inc), "-o", str(out), "-q", "--no-runtime"]) == 0
    texts = {p.name: p.read_text(encoding="utf-8") for p in out.rglob("*.h")}
    assert "helper.h" in texts and "detail.h" in texts
    assert "cudaStream_t" not in texts["detail.h"]


def test_c_source_translated_as_cpp_gets_cpp_spellings():
    from cu2sycl.translate import c_as_cpp
    t = c_as_cpp("void *my_alloc(int);\nstatic _Bool ok(int *restrict p) { char *b = my_alloc(4); int *q; "
                 "q = malloc(8); return b != 0; }\n", {"my_alloc"})
    assert "bool ok(int *__restrict p)" in t
    assert "char *b = (char *)my_alloc(4)" in t and "q = (int *)malloc(8)" in t


def test_static_overload_next_to_an_included_overload_keeps_its_name(tmp_path):
    src = _project(tmp_path, {
        "math.h": "#pragma once\ntemplate <typename T> __host__ __device__ T FMA(T a, T b, T c) { return a * b + c; }\n",
        "normal.h": '#pragma once\n#include "math.h"\nstruct N3 { float x, y, z; };\n'
                    "static inline __host__ __device__ N3 FMA(float a, const N3 &b, const N3 &c) "
                    "{ return {FMA(a, b.x, c.x), FMA(a, b.y, c.y), FMA(a, b.z, c.z)}; }\n",
        "other.cu": "static __device__ float FMA(float a, float b) { return a * b; }\n"
                    "__global__ void ko(float *o) { o[0] = FMA(2.f, 3.f); }\n",
        "main.cu": '#include "normal.h"\n__global__ void k(N3 *n) { n[1] = FMA(2.f, n[0], n[0]); }\n',
    })
    out = tmp_path / "out"
    assert main([str(src), "-o", str(out), "-q", "--no-runtime"]) == 0
    assert "FMA__" not in (out / "normal.h").read_text(encoding="utf-8")
    assert "FMA__other" in (out / "other.cpp").read_text(encoding="utf-8")


def test_empty_parameter_macro_defined_in_two_files(tmp_path):
    a = "#define TID() threadIdx.x\n__global__ void ka(int *o) { o[TID()] = 1; }\n"
    b = "#define TID() (threadIdx.x + 1)\n__global__ void kb(int *o) { o[TID()] = 2; }\n"
    src = _project(tmp_path, {"a.cu": a, "b.cu": b})
    out = tmp_path / "out"
    assert main([str(src), "-o", str(out), "-q", "--no-runtime"]) == 0
    assert "+ 1" not in (out / "a.cpp").read_text(encoding="utf-8")


def test_wrapper_macro_around_an_expanded_macro_is_expanded_too(tmp_path):
    src = _project(tmp_path, {"a.cu": (
        "typedef void (*kf)(float *);\n"
        "template <int A, int B> __global__ void k(float *d) { d[0] = A + B; }\n"
        "#define EXPAND(x) x\n#define CASE(v, a, b) case v: return &k<a, b>;\n"
        "kf pick(int m) { switch (m) { EXPAND(CASE(0, 1, 2)) EXPAND(CASE(1, 3, 4)) } return nullptr; }\n")})
    out = tmp_path / "out"
    assert main([str(src), "-o", str(out), "-q", "--no-runtime"]) == 0
    t = (out / "a.cpp").read_text(encoding="utf-8")
    assert "EXPAND(" not in t.split("expanded at its uses")[-1] and "k_ptr_<1, 2>" in t


def test_c_source_void_pointer_into_a_member_and_volatile_shared_pointers():
    from cu2sycl.translate import c_as_cpp
    t = c_as_cpp("void f(struct s *c, int n) { c->buf = malloc(n); unsigned char *q = memchr(c->buf, 1, n); }")
    assert "c->buf = cu2sycl::c_void_ptr{malloc(n)}" in t and "(unsigned char *)memchr" in t


def test_c_source_int_to_enum_argument_and_void_pointer_dereference():
    from cu2sycl.translate import c_as_cpp, cast_enum_args, enum_param_functions
    fns = enum_param_functions({"h.h": "enum code { A = 1 };\nconst char *name_of(enum code c);\n"})
    t = cast_enum_args(c_as_cpp("void f(int m, void **img) { name_of(m); unsigned char *d = *img; }\n"
                                "const char *name_of(enum code c) { return 0; }\n"), fns)
    assert "name_of((enum code)(m))" in t
    assert "const char *name_of(enum code c)" in t           # the definition is left alone
    assert "= (unsigned char *)*img;" in t.replace("char*", "char *")


def test_c_function_prototypes_keep_c_linkage_in_cpp_translations(tmp_path):
    src = _project(tmp_path, {
        "exif.h": "#pragma once\nstruct tags;\nvoid exif_destroy(struct tags *t);\nint exif_add(struct tags **t, const char *s);\n",
        "exif.c": '#include "exif.h"\nvoid exif_destroy(struct tags *t) { (void)t; }\n'
                  "int exif_add(struct tags **t, const char *s) { (void)t; (void)s; return 0; }\n",
        "enc.c": '#include "exif.h"\n#include <cuda_runtime.h>\n'
                 "void enc(void) { void *p; cudaMalloc(&p, 4); exif_destroy(0); }\n",
    })
    out = tmp_path / "out"
    assert main([str(src), "-o", str(out), "-q", "--no-runtime"]) == 0
    t = (out / "exif.h").read_text(encoding="utf-8")
    cpp = t.split("#else /* C */")[0]
    assert 'extern "C" void exif_destroy(struct tags *t);' in cpp and 'extern "C" int exif_add(' in cpp
    assert 'extern "C"' not in t.split("#else /* C */")[1]          # the C branch is the original text


def test_c_definitions_with_the_return_type_on_its_own_line_are_found(tmp_path):
    src = _project(tmp_path, {
        "huff.h": "#pragma once\nstruct enc;\nint\nhuff_encode(struct enc* e);\n",
        "huff.c": '#include "huff.h"\n/* Documented at declaration */\nint\nhuff_encode(struct enc* e)\n'
                  "{\n    (void)e;\n    return 0;\n}\n",
        "enc.c": '#include "huff.h"\n#include <cuda_runtime.h>\n'
                 "int enc(void) { void *p; cudaMalloc(&p, 4); return huff_encode(0); }\n",
    })
    out = tmp_path / "out"
    assert main([str(src), "-o", str(out), "-q", "--no-runtime"]) == 0
    cpp = (out / "huff.h").read_text(encoding="utf-8").split("#else /* C */")[0]
    assert 'extern "C"' in cpp and "huff_encode" in cpp
