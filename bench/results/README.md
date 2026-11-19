# Benchmark results

Every published number about cu2sycl comes from one of the files below. How to rerun the
benchmarks is in [../README.md](../README.md). Superseded intermediate results are kept in
[archive/](archive/) for the record; nothing current depends on them.

## Canonical result docs

Start with the held-out results: they measure code the translator was never tuned on.

**Held-out code (not used for tuning)**

| doc | what it measures |
|---|---|
| [holdout_rolling.md](holdout_rolling.md) | The headline. Fresh batches of about 100 recent public GitHub CUDA programs, each scored before and after a development step: output match with CUDA and speed, cu2sycl vs SYCLomatic. Aggregates only. |
| [holdout_audit.md](holdout_audit.md) | Independent audit: the first fresh 100-program batch, how much each scoring rule moved each tool, and 4 held-out LLM kernels. Verdict: the tuned-suite numbers are partly overfit. |
| [holdout.md](holdout.md) | 47 sealed HeCBench programs outside the tuning suite: CUDA vs HeCBench's hand-written SYCL vs cu2sycl. Raw data: `holdout.json`. |
| [real_projects.md](real_projects.md) | Eight whole open-source CUDA repositories built and tested through cu2sycl: none built in the pre-registered run. |
| [agentport.md](agentport.md) | LLM agents porting CUDA to SYCL with and without cu2sycl (through its MCP server), on sealed small programs and large projects. |

**Tuning suites (cu2sycl was developed against these, so the numbers are optimistic)**

| doc | what it measures |
|---|---|
| [hecbench.md](hecbench.md) | 183 self-contained HeCBench programs on an NVIDIA L4: CUDA vs HeCBench's hand-written SYCL vs cu2sycl, per program. Raw data: `hecbench.json`. |
| [hecbench_syclomatic.md](hecbench_syclomatic.md) | The same 183 programs with Intel SYCLomatic (`c2s`) added as a fourth variant. |
| [hecbench_gpus.md](hecbench_gpus.md) | The 183-program suite on NVIDIA L4, A10 and A100. Raw data: `hecbench.json`, `hecbench_A10G.json`, `hecbench_A100.json`; per-program tables in [archive/hecbench_A10G.md](archive/hecbench_A10G.md) and [archive/hecbench_A100.md](archive/hecbench_A100.md). |
| [modal.md](modal.md) | 12 small CUDA programs on an NVIDIA L4: CUDA, cu2sycl, SYCLomatic and an expert hand-written SYCL port. |
| [local.md](local.md) | The same 12 programs on a SYCL CPU device. |
| [llmk.md](llmk.md) | 185 cases of 23 LLM inference kernels (vLLM, FlashInfer, FlashAttention, ...) on an NVIDIA L4, device time vs nvcc. |

**llama.cpp / ggml**

| doc | what it measures |
|---|---|
| [ggml_gap.md](ggml_gap.md) | llama.cpp's CUDA backend translated by cu2sycl vs nvcc on an NVIDIA L4: speed, perplexity and test-backend-ops on Qwen2.5-0.5B and Llama-3.1-8B. The "Third round" table is the latest. Raw data: `ggml_gap_final.json`, `ggml_r3_*.json`, `ggml_heldout_*.json`, `ollama.json`, `ggml_native_sycl_nvidia.json`. |
| [intel_arc.md](intel_arc.md) | The same translated backend on an Intel Arc B390 against llama.cpp's own hand-written SYCL backend. The native backend is faster there. Raw data: `intel_arc.json`. |
| `ggml.json` | Translation coverage of llama.cpp's CUDA sources (written by `bench/ggml/report.py`). |

## Glossary

The result docs use some internal terms:

- **Strict match / wild rule:** a variant passes when every stable result line CUDA prints appears in
  the same order with equal numbers (relative 1e-3, absolute 1e-5), the exit code is equal, and no
  failure text is printed.
- **HeCBench-style verdict:** the looser pass rule of `hecbench.md`: no failure output, CUDA's exit
  code, a PASS line if CUDA prints one, and CUDA's checksums.
- **D1-D8:** the scoring-rule additions made to the strict match during development, each applied to
  every variant alike. D1: recover run arguments from the program's Makefile or README. D2: link
  libomp for OpenMP programs. D3: stage sibling directories and scrub `tmp/` between runs. D4: ignore
  `__FILE__` path stems in output. D5: build every variant with fast math when the CUDA Makefile
  does. D6: ignore timing lines (with units, Parboil timers). D7: ignore rates, speedups and header
  blocks. D8: treat `-0` and `0` as equal. Their effect on each tool is measured in
  [holdout_audit.md](holdout_audit.md), section 2.
- **Phase C:** an earlier published evaluation of cu2sycl, SYCLomatic and a raw LLM agent on 458
  HeCBench programs (183 tuning-suite plus 275 others, the "wild" set), scored with rules D1-D4.
  Its report and the D1-D8 scoring harness (`4e93c99`) were on the `test/corpus-sweep` branch,
  which is now archived as the git tag `archive/agentport-phase-c`.
- **Tuned / wild / held-out:** tuned programs were used while developing the translator; the wild
  set is the other HeCBench programs; held-out programs were sealed and never used for tuning.
- **Burned:** a held-out program whose failure led to a translator change. Clean-set figures leave
  burned programs out.
- **Batch, round:** the rolling held-out evaluation draws a new batch of programs for each
  development round and scores it once before and once after that round.
- **Amendment N:** a dated change to a pre-registration (`PREREG.md`), committed before the runs it
  affects.
- **sm89p, sm89t:** labels of two builds of the translated llama.cpp CUDA backend for the L4
  (`sm_89`): the second-round build and the third-round build. sm_72 marks the first translation.
- **Device time / stream time (llmk):** device time excludes per-launch host submission; stream time
  includes it.
