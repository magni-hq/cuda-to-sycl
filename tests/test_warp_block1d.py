"""Warp-op kernels on multi-dimensional grids: a plain nd_item<N> when every
launch has a 1-D block, cu2sycl::warp_item<N> (1-D relaunch) otherwise."""
from __future__ import annotations

import pytest

from conftest import translate as T

_ROWWARP = """
__global__ void rowsum(const float *x, float *y, int n) {
  float v = x[(blockIdx.z * gridDim.y + blockIdx.y) * n + threadIdx.x];
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o, 32);
  if (threadIdx.x == 0) y[blockIdx.z * gridDim.y + blockIdx.y] = v;
}
"""


def _run(body: str):
    return T(_ROWWARP + "void run(const float *x, float *y) {\n" + body + "}\n")


@pytest.mark.parametrize("decl, block", [
    ("", "32"),
    ("", "dim3(32, 1, 1)"),
    ("", "dim3(32)"),
    ("  const dim3 blk(32, 1, 1);\n", "blk"),
    ("  const dim3 grid(1, 4, 2), blk(32, 1, 1);\n", "blk"),
])
def test_1d_block_keeps_nd_item(decl, block):
    t = _run(decl + f"  rowsum<<<dim3(1, 4, 2), {block}>>>(x, y, 32);\n")
    assert "cu2sycl::warp_item" not in t.text
    assert "const sycl::nd_item<3>& item" in t.text


@pytest.mark.parametrize("decl", [
    "  dim3 blk(32, 2, 1);\n",
    "  dim3 blk(32, 1, 1);\n  blk.y = 2;\n",
    "  dim3 blk(32, 1, 1);\n  blk = dim3(16, 2, 1);\n",
])
def test_multi_d_block_stays_linear(decl):
    t = _run(decl + "  rowsum<<<dim3(1, 4, 2), blk>>>(x, y, 32);\n")
    assert "cu2sycl::warp_item<3>" in t.text


def test_mixed_launches_stay_linear():
    t = _run("  rowsum<<<dim3(1, 4, 2), dim3(32, 1, 1)>>>(x, y, 32);\n"
             "  rowsum<<<dim3(1, 4, 2), dim3(16, 2, 1)>>>(x, y, 32);\n")
    assert "cu2sycl::warp_item<3>" in t.text


def test_block_from_parameter_stays_linear():
    t = T(_ROWWARP + "void run(const float *x, float *y, dim3 blk) {\n"
          "  rowsum<<<dim3(1, 4, 2), blk>>>(x, y, 32);\n}\n")
    assert "cu2sycl::warp_item<3>" in t.text
