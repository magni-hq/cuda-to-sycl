"""Translation choices that keep nvcc's code quality (registers, not local memory)."""
from __future__ import annotations

from conftest import translate as T


def test_loop_to_min_bounded_count_is_unrolled():
    # 'mc = min(rows, M)' bounds the trip count by a constant: nvcc unrolls the
    # loop (guarding each copy) so 'acc' stays in registers
    src = ("template <int M> __global__ void k(const float* a, float* o, int rows) {\n"
           "  float acc[M][2] = {};\n"
           "  int mc = min(rows - (int)blockIdx.x, M);\n"
           "  for (int m = 0; m < mc; m++) { acc[m][0] += a[m]; acc[m][1] += 2 * a[m]; }\n"
           "  for (int m = 0; m < mc; m++) o[m] = acc[m][0] + acc[m][1];\n"
           "  for (int m = 0; m < rows; m++) o[m] += acc[0][0];\n"
           "}\n"
           "void run(const float* a, float* o, int r) { k<4><<<1, 32>>>(a, o, r); }\n")
    t = T(src).text
    assert t.count("#pragma unroll\n  for (int m = 0; m < mc; m++)") == 2
    assert "#pragma unroll\n  for (int m = 0; m < rows; m++)" not in t


def test_kernel_call_in_launch_lambda_is_force_inlined():
    src = ("__global__ void k(float* o) { extern __shared__ float s[]; s[threadIdx.x] = 1; o[threadIdx.x] = s[0]; }\n"
           "void run(float* o) { k<<<1, 32, 128>>>(o); }\n")
    t = T(src).text
    assert "[[clang::always_inline]] k(o, item, &dyn_smem_acc[0]);" in t


def test_few_trip_loop_with_long_body_is_unrolled():
    # nvcc fully unrolls a 4-trip loop even when its body is long; the
    # per-thread byte array indexed by the induction variable then stays in
    # registers.  A 32-trip loop with the same body is left alone.
    body = "".join(f"    acc += a[{k}] * (float)(b[i * 4 + {k % 4}] >> {k % 8});\n" for k in range(22))
    src = ("__global__ void k(const float* a, const unsigned char* g, float* o) {\n"
           "  unsigned char b[16];\n"
           "  for (int j = 0; j < 16; j++) b[j] = g[threadIdx.x * 16 + j];\n"
           "  float acc = 0.f;\n"
           "  for (int i = 0; i < 4; i++) {\n" + body + "  }\n"
           "  for (int i = 0; i < 32; i++) {\n" + body + "  }\n"
           "  o[threadIdx.x] = acc;\n"
           "}\n"
           "void run(const float* a, const unsigned char* g, float* o) { k<<<1, 32>>>(a, g, o); }\n")
    t = T(src).text
    assert "#pragma unroll\n  for (int i = 0; i < 4; i++)" in t
    assert "#pragma unroll\n  for (int i = 0; i < 32; i++)" not in t
