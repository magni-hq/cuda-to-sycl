"""--sub-group-size / --warp-size-symbol (warpwidth.py): which kernels switch to
narrower sub-groups, and what is rewritten for them."""
from __future__ import annotations

from conftest import translate as T

NARROW = dict(narrow_width=16, warp_size_symbols=("WARP_SIZE", "phys_warp"))

PRELUDE = """#define WARP_SIZE 32
static constexpr __host__ __device__ int phys_warp() { return 32; }
template <int width = WARP_SIZE>
__device__ float warp_sum(float x) {
    for (int o = width / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffff, x, o, width);
    return x;
}
"""


def _notes(t):
    return [d.message for d in t.diags.items if d.code == "WARP-WIDTH"]


def test_generic_kernel_runs_narrow_and_pins_defaulted_width():
    t = T(PRELUDE + """
__global__ void k(const float *x, float *y) {
    constexpr int w = phys_warp();
    float v = warp_sum(x[threadIdx.x]);
    if (threadIdx.x % WARP_SIZE == 0) y[threadIdx.x / w] = v;
}
void h(const float *x, float *y) { k<<<1, 64>>>(x, y); }
""", **NARROW)
    assert "warp_sum<16>(" in t.text                    # default '= WARP_SIZE' made explicit
    assert "constexpr int w = 16;" in t.text             # declared constexpr function
    assert "% 16 == 0" in t.text                         # declared macro
    assert "reqd_sub_group_size(16)" in t.text
    assert any("'k' runs with 16-lane" in n for n in _notes(t))


def test_warpsize_builtin_follows_the_kernel_width():
    t = T("""__global__ void k(float *y) {
    float v = y[threadIdx.x];
    for (int o = warpSize / 2; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    if (threadIdx.x % warpSize == 0) y[0] = v;
}
void h(float *y) { k<<<1, 32>>>(y); }
""", **NARROW)
    assert "for (int o = 16 / 2;" in t.text and "reqd_sub_group_size(16)" in t.text


def test_literal_32_lane_constructs_keep_32():
    cases = {
        "shfl_width": "v += __shfl_xor_sync(0xffffffff, v, 1, 32);",
        "shfl_offset": "v += __shfl_xor_sync(0xffffffff, v, 16);",
        "lane_mod": "if (threadIdx.x % 32 == 0) y[0] = v;",
        "lane_and": "const int lane = threadIdx.x & 31; y[lane] = v;",
        "warp_shift": "const int warp_id = threadIdx.x >> 5; y[warp_id] = v;",
        "partial_mask": "v += __shfl_down_sync(0x0000ffff, v, 1);",
        "full_mask_cmp": "if (__ballot_sync(0xffffffff, v > 0) == 0xffffffff) y[0] = v;",
        "template_32": "v = warp_sum<32>(v);",
    }
    for name, stmt in cases.items():
        t = T(PRELUDE + f"""
__global__ void k(float *y) {{
    float v = warp_sum(y[threadIdx.x]);
    {stmt}
}}
void h(float *y) {{ k<<<1, 64>>>(y); }}
""", **NARROW)
        assert "reqd_sub_group_size(32)" in t.text, name
        assert "warp_sum<16>" not in t.text, name           # nothing rewritten for it
        assert any("keeps 32-lane" in n for n in _notes(t)), name


def test_quant_block_arithmetic_is_not_a_lane_construct():
    # '% 32' on a block index (no lane / warp / threadIdx in the statement) is fine
    t = T(PRELUDE + """
__global__ void k(const float *x, float *y, int n) {
    const int blk = n / 32;
    float v = warp_sum(x[blk]);
    y[blockIdx.x] = v;
}
void h(const float *x, float *y) { k<<<1, 64>>>(x, y, 64); }
""", **NARROW)
    assert "reqd_sub_group_size(16)" in t.text


def test_helper_that_fixes_the_width_is_not_shared_with_a_32_lane_kernel():
    t = T(PRELUDE + """
__device__ float head(float v) { return __shfl_sync(0xffffffff, v, WARP_SIZE - 1); }
__global__ void narrow(float *y) { y[threadIdx.x] = head(y[threadIdx.x]); }
__global__ void wide(float *y) { float v = head(y[threadIdx.x]); if (threadIdx.x % 32 == 0) y[0] = v; }
void h(float *y) { narrow<<<1, 64>>>(y); wide<<<1, 64>>>(y); }
""", **NARROW)
    assert t.text.count("reqd_sub_group_size(32)") == 2
    assert any("'narrow' keeps 32-lane" in n and "'head'" in n for n in _notes(t))


def test_template_helper_with_defaulted_width_is_shared():
    # warp_sum takes the width from its default: each caller pins its own width
    t = T(PRELUDE + """
__global__ void narrow(float *y) { y[threadIdx.x] = warp_sum(y[threadIdx.x]); }
__global__ void wide(float *y) { float v = warp_sum(y[threadIdx.x]); if (threadIdx.x % 32 == 0) y[0] = v; }
void h(float *y) { narrow<<<1, 64>>>(y); wide<<<1, 64>>>(y); }
""", **NARROW)
    assert "reqd_sub_group_size(16)" in t.text and "reqd_sub_group_size(32)" in t.text
    assert "warp_sum<16>(" in t.text and "warp_sum(y[" in t.text    # pinned in narrow only


def test_function_parameter_default_is_pinned():
    t = T("""#define WARP_SIZE 32
__device__ float shfl(float v, int lane, int width = WARP_SIZE) { return __shfl_sync(0xffffffff, v, lane, width); }
__global__ void k(float *y) { y[threadIdx.x] = shfl(y[threadIdx.x], 0); }
void h(float *y) { k<<<1, 64>>>(y); }
""", **NARROW)
    assert ", 0, item, 16)" in t.text                   # the omitted width, after the added item
    assert "reqd_sub_group_size(16)" in t.text


def test_host_warp_size_read_feeds_only_narrow_launches():
    t = T(PRELUDE + """
struct info_t { int warp_size; };
static info_t info;
void init() { cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0); info.warp_size = prop.warpSize; }
__global__ void k(float *y) { y[threadIdx.x] = warp_sum(y[threadIdx.x]); }
void launch(float *y, int ws) { k<<<1, ws * 2>>>(y); }
void h(float *y) { const int ws = info.warp_size; launch(y, ws); }
""", **NARROW)
    assert "const int ws = 16;" in t.text
    assert "reqd_sub_group_size(16)" in t.text


def test_host_warp_size_read_feeding_both_widths_keeps_32():
    t = T(PRELUDE + """
struct info_t { int warp_size; };
static info_t info;
void init() { cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0); info.warp_size = prop.warpSize; }
__global__ void narrow(float *y) { y[threadIdx.x] = warp_sum(y[threadIdx.x]); }
__global__ void wide(float *y) { float v = warp_sum(y[threadIdx.x]); if (threadIdx.x % 32 == 0) y[0] = v; }
void h(float *y) { const int ws = info.warp_size; narrow<<<1, ws>>>(y); wide<<<1, ws>>>(y); }
""", **NARROW)
    assert "reqd_sub_group_size(16)" not in t.text
    assert "const int ws = info.warp_size;" in t.text
    assert any("'narrow' keeps 32-lane" in n and "host function 'h'" in n for n in _notes(t))


def test_default_options_are_unchanged():
    src = PRELUDE + """
__global__ void k(float *y) { y[threadIdx.x] = warp_sum(y[threadIdx.x]); }
void h(float *y) { k<<<1, 64>>>(y); }
"""
    a = T(src)
    b = T(src, warp_size_symbols=("WARP_SIZE",))     # symbols alone change nothing
    assert a.text == b.text and "reqd_sub_group_size(32)" in a.text and not _notes(a)


def test_shared_array_sized_32_keeps_32():
    # one slot per 32-lane warp of a 1024-thread block: 64 slots needed at 16 lanes
    t = T(PRELUDE + """
__global__ void k(float *y) {
    __shared__ float part[32];
    float v = warp_sum(y[threadIdx.x]);
    if (threadIdx.x % WARP_SIZE == 0) part[threadIdx.x / WARP_SIZE] = v;
    __syncthreads();
    y[threadIdx.x] = part[0];
}
void h(float *y) { k<<<1, 1024>>>(y); }
""", **NARROW)
    assert "reqd_sub_group_size(32)" in t.text or ", 1, 32>(" in t.text   # (bounded launch)
    assert any("__shared__ array sized 32" in n for n in _notes(t))


def test_static_assert_on_the_width_keeps_32():
    t = T(PRELUDE + """
template <int n>
__global__ void k(float *y) {
    constexpr int w = phys_warp();
    static_assert(n <= w, "n too large");
    y[threadIdx.x] = warp_sum(y[threadIdx.x]);
}
void h(float *y) { k<32><<<1, 64>>>(y); }
""", **NARROW)
    assert "reqd_sub_group_size(32)" in t.text
    assert any("static_assert on the warp width" in n for n in _notes(t))


def test_width_in_launch_template_arguments_is_a_host_read():
    t = T(PRELUDE + """
template <int block_size>
__global__ void k(float *y) {
    float v = warp_sum(y[threadIdx.x]);
    if constexpr (block_size > WARP_SIZE) { v *= 2.0f; }
    y[threadIdx.x] = v;
}
void h(float *y) { const dim3 b(WARP_SIZE, 1, 1); k<WARP_SIZE><<<1, b>>>(y); }
""", **NARROW)
    assert "reqd_sub_group_size(16)" in t.text
    assert "k<16>" in t.text or "<16>" in t.text.split("void h")[1]
    assert "dim3 b(16, 1, 1)" in t.text.replace("sycl::range<3>", "dim3") or "(16, 1, 1)" in t.text


def test_width_derived_from_the_warp_size_is_not_the_width():
    # np = nwarps / ncols grows when the warp shrinks: warp_sum<np> may exceed it
    t = T(PRELUDE + """
template <int nthreads, int ncols>
__global__ void k(float *y) {
    constexpr int w = phys_warp();
    constexpr int nwarps = nthreads / w;
    constexpr int np = nwarps > ncols ? nwarps / ncols : 1;
    y[threadIdx.x] = warp_sum<np>(y[threadIdx.x]);
}
void h(float *y) { k<256, 4><<<1, 256>>>(y); }
""", **NARROW)
    assert "reqd_sub_group_size(32)" in t.text
    assert any("not the warp width" in n for n in _notes(t))


def test_width_template_parameter_bound_to_the_width_at_every_call():
    t = T(PRELUDE + """
template <int ws>
__device__ float twice(float v) { return warp_sum<ws>(v) * 2.0f; }
__global__ void k(float *y) {
    constexpr int w = phys_warp();
    y[threadIdx.x] = twice<w>(y[threadIdx.x]);
}
void h(float *y) { k<<<1, 64>>>(y); }
""", **NARROW)
    assert "reqd_sub_group_size(16)" in t.text


ONLY_FN = dict(narrow_width=16, warp_size_symbols=("phys_warp",))   # WARP_SIZE not declared


def test_undeclared_macro_equal_to_32_counts_as_a_literal():
    t = T(PRELUDE + """
__global__ void k(float *y) {
    constexpr int w = phys_warp();
    float v = warp_sum<w>(y[threadIdx.x]);
    if (threadIdx.x % WARP_SIZE == 0) y[0] = v;
}
void h(float *y) { k<<<1, 64>>>(y); }
""", **ONLY_FN)
    assert "reqd_sub_group_size(32)" in t.text
    assert any("% 32" in n or "'%" in n for n in _notes(t))


def test_width_parameter_defaulted_to_an_undeclared_macro_is_checked_per_call():
    t = T(PRELUDE + """
__global__ void explicit_w(float *y) {
    constexpr int w = phys_warp();
    y[threadIdx.x] = warp_sum<w>(y[threadIdx.x]);
}
__global__ void defaulted(float *y) { y[threadIdx.x] = warp_sum(y[threadIdx.x]); }
void h(float *y) { explicit_w<<<1, 64>>>(y); defaulted<<<1, 64>>>(y); }
""", **ONLY_FN)
    assert "reqd_sub_group_size(16)" in t.text and "reqd_sub_group_size(32)" in t.text
    assert any("'defaulted' keeps 32" in n and "WARP_SIZE" in n for n in _notes(t))
    assert any("'explicit_w' runs with 16" in n for n in _notes(t))


def test_code_for_particular_widths_keeps_32():
    # ggml conv3d: 'warp_size == 32 ? threadIdx.x : threadIdx.x % (BN / 2)' handles 32 and 64 only
    t = T(PRELUDE + """
__global__ void k(float *y) {
    constexpr int ws = phys_warp();
    const int lane = ws == 32 ? threadIdx.x : threadIdx.x % 16;
    y[lane] = warp_sum<ws>(y[threadIdx.x]);
}
void h(float *y) { k<<<1, 64>>>(y); }
""", **ONLY_FN)
    assert "reqd_sub_group_size(32)" in t.text
    assert any("compares the warp width with 32" in n for n in _notes(t))
