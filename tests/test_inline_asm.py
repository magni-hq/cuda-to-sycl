"""Inline PTX in device code is kept verbatim but guarded so only the NVPTX
device pass sees it (cu2sycl/inline_asm.py, runtime cu2sycl/ptx.hpp)."""
from __future__ import annotations

import re

from conftest import translate as T


def _code(text: str) -> str:
    from cu2sycl.lexer import K, tokenize
    return "".join(t.text for t in tokenize(getattr(text, "text", text)) if t.kind is not K.COMMENT)


MMA = r'''
__device__ void mma(const unsigned *a, const unsigned *b, float *c) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
               : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
                 "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}
__global__ void k(float *out) {
  unsigned a[4] = {0, 0, 0, 0}, b[2] = {0, 0};
  float c[4] = {0, 0, 0, 0};
  mma(a, b, c);
  out[threadIdx.x] = c[0];
}
'''


def test_device_asm_is_guarded_and_verbatim():
    out = _code(T(MMA))
    m = re.search(r"CU2SYCL_DEVICE_ASM\((asm volatile\(.*?\))\);", out, re.S)
    assert m, out
    body = m.group(1)
    assert '"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "' in body
    assert '"=f"(c[3])' in body and '"r"(b[1])' in body
    assert out.count("CU2SYCL_DEVICE_ASM(") == 1
    t = T(MMA)
    assert t.codes.count("INLINE-PTX") == 1   # diagnosed once per file


def test_asm_operands_are_translated():
    src = r'''
__global__ void k(unsigned *out) {
  __shared__ unsigned buf[64];
  unsigned r;
  asm volatile("mov.u32 %0, %1;" : "=r"(r) : "r"(buf[threadIdx.x]));
  out[threadIdx.x + blockIdx.x * blockDim.x] = r;
}
'''
    out = _code(T(src))
    m = re.search(r"CU2SYCL_DEVICE_ASM\(asm volatile\((.*?)\)\);", out, re.S)
    assert m, out
    assert "threadIdx" not in m.group(1)
    assert "get_local_id" in m.group(1)


def test_asm_without_volatile_and_gnu_spellings():
    src = r'''
__device__ unsigned lane() { unsigned r; asm("mov.u32 %0, %%laneid;" : "=r"(r)); return r; }
__device__ unsigned lane2() { unsigned r; __asm__ __volatile__("mov.u32 %0, %%laneid;" : "=r"(r)); return r; }
__global__ void k(unsigned *o) { o[threadIdx.x] = lane() + lane2(); }
'''
    out = _code(T(src))
    assert 'CU2SYCL_DEVICE_ASM(asm("mov.u32 %0, %%laneid;" : "=r"(r)))' in out
    assert 'CU2SYCL_DEVICE_ASM(__asm__ __volatile__("mov.u32 %0, %%laneid;" : "=r"(r)))' in out


def test_asm_in_control_flow_and_templates():
    src = r'''
template <int N>
__device__ void wait() {
  if (N == 0) asm volatile("cp.async.wait_all;\n" ::);
  else asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__global__ void k() { wait<0>(); wait<2>(); }
'''
    out = _code(T(src))
    assert 'if (N == 0) CU2SYCL_DEVICE_ASM(asm volatile("cp.async.wait_all;\\n" ::));' in out
    assert 'else CU2SYCL_DEVICE_ASM(asm volatile("cp.async.wait_group %0;\\n" ::"n"(N)));' in out


def test_host_asm_untouched():
    src = r'''
static inline unsigned long long tsc() {
  unsigned lo, hi;
  asm volatile("rdtsc" : "=a"(lo), "=d"(hi));
  return ((unsigned long long)hi << 32) | lo;
}
int main() { return (int)(tsc() & 0); }
'''
    out = _code(T(src))
    assert "CU2SYCL_DEVICE_ASM" not in out
    assert 'asm volatile("rdtsc" : "=a"(lo), "=d"(hi));' in out


def test_host_device_asm_guarded():
    src = r'''
__host__ __device__ inline unsigned swap16(unsigned x) {
#ifdef __CUDA_ARCH__
  unsigned r;
  asm("prmt.b32 %0, %1, 0, 0x1032;" : "=r"(r) : "r"(x));
  return r;
#else
  return (x << 16) | (x >> 16);
#endif
}
__global__ void k(unsigned *o) { o[0] = swap16(o[0]); }
'''
    out = _code(T(src))
    assert 'CU2SYCL_DEVICE_ASM(asm("prmt.b32 %0, %1, 0, 0x1032;" : "=r"(r) : "r"(x)))' in out


def test_cvta_and_pipeline_are_runtime_functions():
    src = r'''
#include <cuda_pipeline.h>
__global__ void k(const float4 *g, float4 *o) {
  __shared__ float4 s[32];
  __pipeline_memcpy_async(&s[threadIdx.x], &g[threadIdx.x], sizeof(float4));
  __pipeline_commit();
  __pipeline_wait_prior(0);
  unsigned a = (unsigned)__cvta_generic_to_shared(&s[threadIdx.x]);
  o[threadIdx.x] = s[threadIdx.x ^ (a & 0)];
}
'''
    out = _code(T(src))
    assert "#include <cuda_pipeline.h>" not in out
    assert "__pipeline_memcpy_async(&s[" in out
    assert "cu2sycl::cvta_generic_to_shared(&s[" in out


def test_missing_operand_comma_is_inserted():
    # nvcc accepts adjacent operands without a comma; clang needs it
    src = r'''
__device__ float add2(unsigned x, unsigned y, float z) {
  float r;
  asm volatile("add.f32 %0, %3, %3;" : "=f"(r) : "r"(x) "r"(y), "f"(z));
  return r;
}
__device__ void nop(int a) { asm volatile("" :: "r"(a) "r"(a + 1)); }
__global__ void k(float *out) { nop(1); out[threadIdx.x] = add2(1u, 2u, 3.f); }
'''
    out = _code(T(src))
    assert '"r"(x), "r"(y), "f"(z)' in out or '"r"(x),"r"(y), "f"(z)' in out, out
    assert '"r"(a),' in out and '"r"(a + 1)' in out, out
    # the template string and well-formed operand lists are untouched
    assert '"add.f32 %0, %3, %3;"' in out
    assert out.count('"f"(z)') == 1 and '"f"(z),' not in out
