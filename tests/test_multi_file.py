"""Multi-file programs (separate compilation, -rdc): pure-Python checks of the
translation.  The end-to-end builds of tests/projects/ run in
tests/test_programs.py (SYCL CPU device) and tools/modal_gpu_programs.py."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from cu2sycl import translate_sources
from test_translate import code_only

ROOT = Path(__file__).resolve().parents[1]


def _tr(files: dict[str, str]) -> dict[str, str]:
    res, _ = translate_sources(files)
    return {Path(r.out_path).name: code_only(r.text) for r in res}


def test_projects_manifests_name_existing_sources():
    sys.path.insert(0, str(ROOT / "tools"))
    import projects as P
    assert P.names()
    for n in P.names():
        m = json.loads((P.PROJ_DIR / n / "project.json").read_text())
        for s in m["sources"]:
            assert (P.PROJ_DIR / n / s).is_file(), (n, s)
    assert P.translated_name("k.cu", ["k.cu", "main.cpp"]) == "k.cpp"
    assert P.translated_name("main.cu", ["main.cu", "main.cpp"]) == "main.cu.cpp"


HDR = "#pragma once\n__global__ void kern(float *o);\n"


def test_file_local_symbols_of_the_kernel_tu_reach_launches_in_other_files():
    # a.cu: 'static __device__' and unnamed-namespace '__constant__' symbols read by
    # kern; main.cu launches kern through the header: CUDA uses a.cu's symbols
    a = ('#include "k.h"\nstatic __device__ int cnt;\nnamespace { __constant__ float sc[2] = {1, 2}; }\n'
         "__global__ void kern(float *o) { o[threadIdx.x] = sc[0]; atomicAdd(&cnt, 1); }\n"
         "void run(float *o) { kern<<<1, 4>>>(o); }\n")
    b = ('#include "k.h"\nstatic __device__ int cnt;\nnamespace { __constant__ float sc[2]; }\n'
         "void other() { int z = 0; cudaMemcpyToSymbol(cnt, &z, 4); cudaMemcpyToSymbol(sc, &z, 4); }\n")
    main = '#include "k.h"\nint main() { float *o; cudaMalloc(&o, 16); kern<<<1, 4>>>(o); }\n'
    t = _tr({"a.cu": a, "b.cu": b, "main.cu": main, "k.h": HDR})
    used = set(re.findall(r"\b(cu2sycl_sym_a_\w+)\(\)", t["main.cpp"]))
    assert {u.rsplit("_", 1)[-1] for u in used} == {"sc", "cnt"}
    assert "extern cu2sycl::symbol" not in t["main.cpp"]
    assert "static_cast<std::add_pointer_t<float[2]>>(cu2sycl_sym_a_" in t["main.cpp"]
    for u in used:
        assert f"void* {u}();" in t["main.cpp"]
    # the owner file defines them, after (outside) the unnamed namespace
    defs = dict(re.findall(r"void\* (cu2sycl_sym_a_\w+)\(\) \{ return (\w+)\.ptr\(\); \}", t["a.cpp"]))
    assert set(defs) == used and sorted(defs.values()) == ["cnt", "sc"]
    assert t["a.cpp"].rindex("namespace {") < t["a.cpp"].index("void* cu2sycl_sym_a_")
    assert "cu2sycl_sym" not in t["b.cpp"]
    # a.cu's own launch names its symbols directly
    assert "auto* sc_ptr = sc.ptr();" in t["a.cpp"]


def test_launch_in_the_kernel_tu_needs_no_accessor():
    a = ("static __constant__ float sc[2];\n__global__ void kern(float *o) { o[0] = sc[1]; }\n"
         "void run(float *o) { kern<<<1, 1>>>(o); }\n")
    t = _tr({"a.cu": a, "main.cu": "void run(float *o);\nint main() { run(nullptr); }\n"})
    assert "cu2sycl_sym" not in t["a.cpp"] + t["main.cpp"]


def test_template_kernel_explicitly_instantiated_in_its_own_file():
    # kernels.cu defines the template and instantiates it; main.cu launches
    # through the header declaration: the device code must be emitted there
    hdr = "#pragma once\ntemplate <typename T> __global__ void fill(T *p, T v, int n);\n"
    k = ('#include "k.cuh"\ntemplate <typename T> __global__ void fill(T *p, T v, int n) {\n'
         "  int i = threadIdx.x; if (i < n) p[i] = v; }\n"
         "template __global__ void fill<int>(int *, int, int);\n")
    main = '#include "k.cuh"\nint main() { int *d; cudaMalloc(&d, 64); fill<int><<<1, 16>>>(d, 3, 16); }\n'
    t = _tr({"k.cu": k, "k.cuh": hdr, "main.cu": main})
    assert "template <typename T> SYCL_EXTERNAL" in t["k.hpp"]
    assert "template <typename T> SYCL_EXTERNAL" in t["k.cpp"]
    inst = next(ln for ln in t["k.cpp"].splitlines() if "fill<int>(int *" in ln)
    assert inst.startswith("template ") and "SYCL_EXTERNAL" not in inst


def test_template_used_only_in_its_own_file_stays_internal():
    k = ("template <typename T> __global__ void fill(T *p, T v) { p[threadIdx.x] = v; }\n"
         "void run(int *d) { fill<<<1, 4>>>(d, 1); }\n")
    t = _tr({"k.cu": k, "main.cu": "void run(int *d);\nint main() { run(nullptr); }\n"})
    assert "SYCL_EXTERNAL" not in t["k.cpp"]


def test_namespace_qualified_symbol_in_device_code():
    src = ("namespace cfg { __constant__ int c_n = 8; __constant__ float c_w[3]; }\n"
           "__device__ float w(int i) { return cfg::c_w[i % 3]; }\n"
           "__global__ void k(float *o) { for (int j = 0; j < cfg::c_n; ++j) o[j] = w(j); }\n"
           "int main() { float *o; k<<<1, 1>>>(o); int n = 4; cudaMemcpyToSymbol(cfg::c_n, &n, 4); }\n")
    t = _tr({"a.cu": src})["a.cpp"]
    assert "float w(int i, float (&c_w)[3]) { return c_w[i % 3]; }" in t
    assert "j < c_n;" in t and "cfg::c_w[" not in t
    assert "auto* c_n_ptr = cfg::c_n.ptr();" in t and "auto* c_w_ptr = cfg::c_w.ptr();" in t
    assert "cu2sycl::memcpy_to_symbol(cfg::c_n, &n, 4);" in t


def test_extern_symbols_across_files_keep_one_definition():
    hdr = "#pragma once\nextern __constant__ float c[4];\nextern __device__ int cnt;\n"
    g = '#include "g.cuh"\n__constant__ float c[4];\n__device__ int cnt = 5;\n'
    k = ('#include "g.cuh"\n__global__ void kern(float *o) { o[0] = c[1]; atomicAdd(&cnt, 1); }\n'
         "void run(float *o) { kern<<<1, 1>>>(o); }\n")
    t = _tr({"g.cuh": hdr, "g.cu": g, "k.cu": k})
    assert "extern cu2sycl::symbol<float[4]> c;" in t["g.hpp"]
    assert "cu2sycl::symbol<int> cnt{5};" in t["g.cpp"] and "static" not in t["g.cpp"]
    assert "auto* c_ptr = c.ptr();" in t["k.cpp"] and "cu2sycl_sym" not in t["k.cpp"]


def test_header_defined_device_variable_is_one_per_including_file():
    # nvcc without -rdc: each .cu including the header has its own 'cnt'; a launch
    # in main.cu of a kernel defined in a.cu uses a.cu's copy
    hdr = "#pragma once\n__device__ int cnt;\n__global__ void kern(int *o);\n"
    a = '#include "h.cuh"\n__global__ void kern(int *o) { atomicAdd(&cnt, 1); o[0] = cnt; }\n'
    main = ('#include "h.cuh"\nint main() { int *o; cudaMalloc(&o, 4); kern<<<1, 1>>>(o);\n'
            "  int c; cudaMemcpyFromSymbol(&c, cnt, 4); }\n")
    t = _tr({"h.cuh": hdr, "a.cu": a, "main.cu": main})
    assert "static cu2sycl::symbol<int> cnt;" in t["h.hpp"]
    assert re.search(r"auto\* cnt_ptr = static_cast<std::add_pointer_t<int>>\(cu2sycl_sym_a_\w+_cnt\(\)\);",
                     t["main.cpp"])
    assert "cu2sycl::memcpy_from_symbol(&c, cnt, 4);" in t["main.cpp"]     # main's own copy
    assert re.search(r"void\* cu2sycl_sym_a_\w+_cnt\(\) \{ return cnt.ptr\(\); \}", t["a.cpp"])
