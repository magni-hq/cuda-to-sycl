# LLM kernels through cu2sycl

Open-source LLM CUDA kernels (vLLM, FlashAttention-2, FlashInfer, Marlin, AWQ,
GPTQ, bitsandbytes, exllamav2, Apex/Megatron, Mamba, ...) translated with cu2sycl
and compared with nvcc on an NVIDIA L4 (sm_89). The survey of kernels, their CUDA
features and what is in scope is in [catalog.md](catalog.md); results are in
[`bench/results/llmk.md`](../results/llmk.md).

```
python bench/llmk/llmk.py stage [--only a,b]                    # copy pinned sources, translate (local, pure Python)
python -m modal run bench/llmk/llmk_modal.py::stage [--only a,b]  # same, translation in Modal containers (FlashAttention-2 takes ~25 min)
python -m modal run bench/llmk/llmk_modal.py::main [--only a,b]   # build (CPU) + run (one L4) + report
python -m modal run bench/llmk/llmk_modal.py::sh --only a --cmd '...'   # probes (PTX dumps, ...) [--gpu]
```

Sources are cloned at the commits pinned in [sources.json](sources.json) under
`$LLMK_SRC` (default `../llmk-src`); `stage` refuses a clone at another commit.

## A kernel directory

`bench/llmk/<name>/` holds a CUDA driver `main.cu` and a `kernel.json`:

```json
{
 "sources": [
  {"repo": "vllm", "path": "csrc/layernorm_kernels.cu", "dest": "vllm/csrc/layernorm_kernels.cu",
   "strip": {"drop_includes": ["torch_utils.h"], "cut_from": "^void rms_norm\\("}},
  {"repo": "vllm", "glob": ["csrc/type_convert.cuh"]},
  {"repo": "pytorch", "glob": ["torch/headeronly/**/*.h"], "dest_dir": "."}
 ],
 "includes": ["."], "defines": ["-DFOO=1"], "nvcc_flags": ["--expt-relaxed-constexpr"], "cuda_arch": 890
}
```

- Each source entry copies upstream files **byte for byte** into the staged
  directory (`dest`, or `<repo>/<path>`, or `dest_dir/<path>`). The only allowed
  change is removing a PyTorch extension's binding layer: `strip.drop_includes`
  blanks `#include` lines whose path starts with one of the prefixes, and
  `strip.cut_from` drops the file from the first line matching the regex (the
  host wrappers taking `torch::Tensor`). `configure` generates a CMake
  `configure_file` header (e.g. PyTorch's `cmake_macros.h`). Everything removed
  is listed in the staged `PROVENANCE.json` with the upstream sha256.
- `main.cu` includes the upstream file(s) and `common/llmk.cuh`, reproduces the
  stripped host wrapper's launch configuration (grid, block, template arguments,
  dynamic shared memory), checks every case against a CPU reference
  (`llmk::compare`, tolerance per dtype) and times it with `llmk::time_us`
  (CUDA events around a batch of launches, median of 25 batches after warm-up).
  It prints one `LLMK case=<label> us=<t> err=<e> ok=<0|1>` line per case and
  ends with `return llmk::finish();`.
- Shapes are LLM shapes (Llama-3-8B: hidden 4096, 32 query / 8 KV heads,
  head_dim 128, intermediate 14336; decode batch 1–16 and prefill 512–4096
  tokens), a few cases per kernel, total run time well under 30 s per binary.
- The whole driver is translated by cu2sycl unchanged; the two builds are
  `nvcc -O3 -arch=sm_89` and DPC++ 7.2 `-fsycl-targets=nvptx64-nvidia-cuda
  --offload-arch=sm_89 -O3`, run back to back in one L4 container, order
  alternating per round; each case keeps its best round and passes only if
  every round passed.
- `unit_ptx` is not an upstream kernel: from-scratch semantic tests of the
  inline-PTX features the kernels use (mma.sync f16/bf16/s8, ldmatrix ±trans,
  cp.async with zero fill, prmt/lop3/shfl) and a tensor-core throughput probe.

## Code-generation gaps of the DPC++ CUDA backend

Remaining slowdowns traced to DPC++/LLVM rather than to the translation
(PTX/SASS of both builds via `tools/dump_isa.sh`, timings with ncu):

- **No induction-variable widening on NVPTX.** For `int idx = k * row + i`
  inside an unrolled loop, nvcc's PTX addresses `out[idx]`, `out[idx + 1]`, ...
  as one 64-bit base plus constant offsets. Upstream LLVM keeps
  `sext(add nsw (or disjoint i, j), k * row)` per element: IndVarSimplify does
  not widen (the NVPTX cost model rates a 64-bit add at twice a 32-bit one),
  and the constant of the unrolled `i + j` (an `or disjoint` after
  InstCombine) is not split out of the sign extension either. Alias analysis
  and ptxas then cannot tell the elements apart, and a read-modify-write loop
  serialises its global loads behind the stores. vLLM `topkGating`'s
  renormalisation loop (`output[idx] *= scale` over k experts) pays k round
  trips instead of k/4: 5.92 vs 4.99 us for topk_softmax_bf16_e128k8_t16
  under ncu, same instruction mix otherwise. No translator rewrite of the
  kernel's own index arithmetic is sound in general.
- **No read-only (`ld.global.nc`) loads through derived pointers** (worked
  around for local walks): SYCL kernels are `weak_odr`, so LLVM does not infer
  `readonly` on their pointer arguments, and NVPTX emits `ld.global.nc` only
  for `noalias readonly` kernel arguments; `[[intel::kernel_args_restrict]]`
  adds `noalias` only. The translation reads `const T* __restrict__`
  parameters, and local pointer-to-const walks over them (exllamav2's
  `b_ptr += size_n`), through `cu2sycl::ldg`. Pointers kept in structs (a
  `MatrixView`'s `data`) are still plain `ld.global`.
- **Dynamic shared memory is declared `.align 4`** (worked around): the
  translation states the 16-byte alignment of its `local_accessor<smem_chunk>`
  with `cu2sycl::smem_base`, without which Marlin's 16-byte B fragments
  (`Vec<int, 4>`) load as four `ld.shared.b32`.

## Open cases below 0.95x

All 185 checked cases pass (`bench/results/llmk.md`). The geomean over all
timed cases is 0.993 in device time and 0.967 in stream time. Device and
stream ratios of the same case move between Modal containers:
- **Stream time of short launches.** It follows the host CPU of the container.
  An A/B of the 91e30f3 and nightly builds of vLLM MoE in one container gives
  equal stream ratios (t16: 0.82 for both). The previous run's container had
  given 0.91.
- **Large bf16 quantization.** In one container CUDA keeps the 48 MB working
  set in L2 and ours runs at 0.82x. In another both are DRAM bound, at 0.99x.

The cases below 0.95x in device time in this run:

- **vLLM paged attention v1, b1 l512 (0.80).** nvcc's SASS has 94 registers
  and 1576 instructions; ours has 48 and 1056. The extra is address math and
  predicates. With 32 blocks the kernel is latency bound; at b16 ours is
  faster (1.16x). No generic cause found.
- **vLLM MoE top-k softmax, 128 experts / k 8 (0.83 at t16, 0.92 at t4096).**
  Ours runs fewer instructions (592 vs 856 SASS), and the renormalization loop
  pays the missing induction-variable widening described above.
- **vLLM fp8/int8 dynamic quantization, bf16 at t4096 (0.84-0.85).** The gap
  appears only when the input stays in L2; see above. Ours converts bf16 to
  float in two or three instructions where nvcc uses one PRMT, because c10's
  BFloat16 takes its SYCL branch (`sycl::ext::oneapi::bfloat16`, shift-based).
- **Marlin m16 / m1 n14336 (0.84 / 0.88 device, 0.99 stream).** A repeat
  (3 rounds) gives 1.00 / 0.98 device and 0.99 stream, so this was noise.
  The worst Marlin case in the repeat is m1 n4096: 0.93 device, 1.00 stream.
- **FlashInfer top-p sampling (0.85-0.87).** One 1024-thread block loops
  over BlockReduce, BlockScan and barriers. Nsight Compute (cold caches)
  measures 22% more executed instructions than nvcc (117k vs 96k at b1)
  and 64 vs 39 registers. Two fixes changed it by less than 1%: the cuRAND
  Philox state no longer goes to the stack, and a warp-shuffle second stage
  for BlockReduce on generic types.
- **FasterTransformer MMHA t1024 (0.88), FlashInfer single prefill causal q512
  (0.92).** MMHA is at parity under Nsight Compute with cold caches (72.8 vs
  74.1 us). With warm L2 it is 32.9 vs 35.9 us (0.92), at the same L2 hit
  rate (85%) and with fewer instructions (1.008M vs 1.028M). The difference
  is fixed-latency `wait` stalls (1.80 vs 1.34 per issue): dependent
  arithmetic chains, not memory. Prefill q512 is not investigated.
- **vLLM int8 dynamic quantization bf16 t4096, Nsight Compute.** With warm L2
  we execute 47% more instructions (10.2M vs 6.9M) at equal time while DRAM
  bound. The gap shows once the input stays in L2 and the kernel becomes
  issue-bound. The excess is 64-bit address arithmetic (the missing
  induction-variable widening above) and the bf16 conversion.
- **Close to the line (0.90-0.95):** vLLM fused add-RMSNorm t16, bnb NF4 GEMV,
  flash-attention causal prefill, vLLM activation, causal conv1d channel-last
  l2048, vLLM AWQ dequantize, Megatron masked softmax s512, mamba scan l2048,
  exllamav2 GPTQ.
- Building flash-attention without `-fgpu-flush-denormals-to-zero` costs it
  about 0.5% (geomean 0.963 -> 0.958 in an A/B). On NVPTX that flag also
  flushes f16 math and f16-to-f32 conversions, which nvcc's `--ftz=true` does not.
