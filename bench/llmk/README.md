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
