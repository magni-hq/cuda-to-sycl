# Holdout audit: does cu2sycl generalise beyond its tuning sets?

An independent check of cu2sycl's headline numbers. The sessions that develop cu2sycl tuned
directly on HeCBench, on the 340-program wild corpus, on 23 LLM kernels and on one Ollama model, and
they changed the scoring rules part-way through. This audit measures cu2sycl on code nobody tuned on,
and measures how much each scoring-rule change moved each variant. Nothing in the translator was
changed. Per-program results of the new sealed sets stay private (`bench/holdout2/_private/`,
git-ignored); this report gives aggregates only.

## Pinned versions

| item | commit / version |
|---|---|
| translator (Tasks 1, 3) | cuda-to-sycl `main` `0001ee6` |
| translator (Task 2, Phase C as published) | `70d015a` |
| scoring rules (wild harness, D1–D8) | `4e93c99`, on the former `test/corpus-sweep` branch, now archived as tag `archive/agentport-phase-c` (read with `git show`, never edited) |
| pre-registration of the held-out set | `59ad7f5` (`bench/holdout2/PREREG.md`), pushed before any translation |
| held-out list | `bench/holdout2/_private/list.json`, sha256 `d21bb4929095cc3dc8b604866980dd3bff537da2643e74bc53d0222dab11dd6a` |
| toolchains | CUDA 12.9.1, DPC++ 7.2.0 (`nvptx64`, `sm_89`), SYCLomatic 20260928 |
| GPU | NVIDIA L4. All variants of a program run in one container. Every scored run in this report was on driver 610.57.04 (vetting also used 620.70.06). |

## 1. Fresh held-out wild set (100 GitHub programs)

### Method

The full method is in `bench/holdout2/PREREG.md`.

**Search.**
- GitHub repositories with `language:Cuda`, created 2025-06-01 to 2026-10-31.
- Every repository named in an existing corpus here was excluded (393 repositories).
- That left 9,929 repositories. A seeded random pool of 900 was drawn from them.

**Repo filters.**
- Dropped: repos that ship any SYCL or DPCT code, and copies of HeCBench, llm.c or cuda-samples (24 repos).

**Program units.**
- A unit is a file with `main()` plus the other sources in its directory.
- 410 units were dropped because they need a library the container lacks.
- At most 3 units per repo were then vetted: 1,360 units in total.

**Vetting (CUDA only; cu2sycl never ran during selection).**
- 844 of the 1,360 units build with plain nvcc.
- 628 of those run cleanly twice.
- 499 are eligible. Eligible means the run takes at most 30 s, prints at least one stable result line under the scoring rules, and is not a duplicate.

**Draw.**
- 100 programs, seeded, from 92 repos.
- At most 2 programs per repo, 35 of them multi-file, with caps per domain.
- Run arguments: from a README for 17 programs (the D1 approach); none for the other 83.

**Scoring.**
- Scored once with the paired harness (`score_modal.py` + `score.py`).
- Run order: cuda, cu2sycl, SYCLomatic, cuda, all in the same L4 container.
- The match rule is the strict wild rule, with D4–D8 inside `wild.output_match`.

**Known bias.**
- The set is the kind of program a plain nvcc command builds and that runs in under 30 s.
- Recent GitHub CUDA is dominated by small learning-style programs: median 141 lines, max 1,658.
- So the set is smaller and simpler per program than HeCBench.
- The set skews towards ML (22), primitives (22) and linear algebra (18).

### Results

| | held-out (100, fresh) | tuned wild (HeCBench wild corpus, same day) | Phase C wild (275, published) |
|---|---|---|---|
| translator / rules | 0001ee6 / D1–D8 | 0001ee6 / D1–D8 | 70d015a / D1–D4 |
| CUDA builds / clean runs | 100 / 100 | 277 / 153 of 342 | 275 / 218 |
| cu2sycl translates | 99 | 336 of 342 | – |
| cu2sycl builds (of CUDA-built) | 86 / 100 | 271 / 277 | 193 / 275 |
| **cu2sycl output matches CUDA** | **77 / 100 (77%)** | **145 / 153 (94.8%)** | 130 / 218 (59.6%) |
| cu2sycl speed vs CUDA on matches (geomean / median) | 0.867x / 1.001x | 0.911x / 0.996x | 0.898x / 0.990x |
| cu2sycl matches below 0.8x / below 0.5x | 12 / 7 of 77 | 22 / 9 of 145 | – |
| SYCLomatic builds | 71 / 100 | – (not in the wild harness) | 145 / 275 |
| **SYCLomatic output matches CUDA** | **59 / 100** | – | 93 / 218 (42.7%) |
| SYCLomatic speed on matches (geomean / median) | 0.706x / 0.978x | – | 0.856x / 0.996x |

How to read the comparison columns:
- The **tuned wild** column re-sweeps the HeCBench wild corpus (`bench/wild`, `4e93c99` harness) at `0001ee6` the same day, under the same rules. Its scored set is the 153 programs that run cleanly with their Makefile arguments.
- Earlier runs reported 142 matches. Those were scored before D7/D8; under the current rules the sweep gives 145.

Head to head on the held-out set:
- Both translators match on 59 programs. Only cu2sycl matches on 18. Only SYCLomatic matches on none.
- On the 59 common programs, cu2sycl is at 0.864x and SYCLomatic at 0.706x.
- By size: cu2sycl matches 55/65 single-file programs but only 22/35 multi-file ones. SYCLomatic matches 44/65 and 15/35.
- cu2sycl's weakest domains are ML (13/22) and image/signal (5/8). Primitives (20/22) and linear algebra (14/18) hold up.

### Why cu2sycl fails on 23 held-out programs (first cause per program)

| cause | programs |
|---|---|
| builds but output differs (wrong or missing line) | 8 |
| crashes at run time (abort where CUDA recovers from a device fault) | 1 |
| DPC++ build error: undeclared identifier | 3 |
| DPC++ build error: other compile errors, one each: wrong overload or constructor (3), unknown type, redefinition, missing header, unsupported template, variable-length array initialiser, recursion in a kernel | 9 |
| refused at translation (`UNSUPPORTED-LIB`, cuBLAS + WMMA mix) | 1 |
| DPC++ build error caused by this audit's harness (`-fopenmp` passed to DPC++ for an OpenMP program; the wild harness never passes it) | 1 |

A manual read of the 9 run-time failures, done after scoring and not changing the score:
- **6 are shared with SYCLomatic**, which suggests the cause is the program or the output rather than cu2sycl:
  - two benchmark tables whose bandwidth columns carry no unit;
  - device `printf` order;
  - jitter in a printed error statistic of a passing attention test;
  - two programs whose CUDA result is reproducible but whose SYCL result differs for both translators (one histogram, one warp-level reduction).
- **3 are specific to cu2sycl:**
  - two print `cudaFuncGetAttributes` register and occupancy values;
  - one is the fault-recovery crash above.

If you counted the unit-less tables, `printf` order, error-statistic jitter and the harness `-fopenmp` slip in cu2sycl's favour, it would reach at most 82/100. The pre-registered strict score stays **77/100**.

Most build failures are in multi-file programs (13 of the 23 failures).

## 2. Scoring-rule effect table (Phase C, 458 programs, 386 scored)

### Method

**Where the data comes from.**
- Phase C as published: cu2sycl `70d015a`, rules D1–D4, 293/237/348 passes.
- The re-scoring reproduces that 293/237/348 exactly from the cached Phase C runs.

**Scoring-only rules (D4, D6, D7, D8).**
- Toggled on the cached outputs, with no new runs.

**Build- and run-side rules: only the affected programs were re-run** (`rules_modal.py`, same image and commands as Phase C):
- **D1 off:** the 63 wild programs whose arguments came from `runargs.py` were run with no arguments.
- **D5 on:** the 23 programs whose CUDA Makefile builds with fast math. Every variant gets fast math, including SYCLomatic and the agent.
- **D2 off:** the 58 OpenMP programs were rebuilt without libomp.
- **D3 off:** hybridsort was run without the `tmp/` scrub.

**Noise control.**
- Every changed configuration ran in the same container as a fresh control run of the Phase C configuration.
- Against the cached Phase C result, the controls flipped 2 cu2sycl, 2 SYCLomatic and 3 agent outcomes out of 83 programs. That is the noise floor of a ±1 or ±2 change.

**D3's sibling-directory staging.** It already existed in the wild harness before D3, so it changes no scoring input. Its real effect was on what the agents saw while porting, and that cannot be re-measured without re-porting.

### Cumulative, in the order the rules were adopted (passes; speed geomean on passes)

| rules | scored | cu2sycl | SYCLomatic | raw agent |
|---|---|---|---|---|
| none | 344 | 269 (0.973x) | 216 (0.900x) | 311 (0.959x) |
| + D1 run-argument recovery | 386 | 292 (+23) | 236 (+20) | 347 (+36) |
| + D2 libomp | 386 | 292 (+0) | 236 (+0) | 347 (+0) |
| + D3 sibling dirs / scrub | 386 | 292 (+0) | 236 (+0) | 347 (+0) |
| + D4 `__FILE__` stems = **Phase C as published** | 386 | 293 (+1) (0.956x) | 237 (+1) (0.890x) | 348 (+1) (0.961x) |
| + D5 fast math | 386 | 293 (+0) | 237 (+0) | 348 (+0) |
| + D6 timing lines (units, Parboil timers) | 386 | 296 (+3) | 239 (+2) | 352 (+4) |
| + D7 rates, speedups, header blocks | 386 | 298 (+2) | 243 (+4) | 360 (+8) |
| + D8 signed zero = **current rules** | 386 | 298 (+0) (0.958x) | 243 (+0) (0.887x) | 361 (+1) (0.951x) |

### Leave one out (current rules minus one)

| rule removed | cu2sycl | SYCLomatic | raw agent |
|---|---|---|---|
| D1 (also unscores 42 programs) | −23 | −20 | −40 |
| D2 | 0 | 0 | 0 |
| D3 | 0 | 0 | 0 |
| D4 | −1 | −1 | −1 |
| D5 | 0 (speed 0.958 → 0.958) | 0 (0.887 → 0.897) | 0 (0.951 → 0.959) |
| D6 | −3 | −3 | −5 |
| D7 | −2 | −4 | −8 |
| D8 | 0 | 0 | −1 |

Each rule on its own, starting from no rules, gives the same picture: D1 +23/+20/+36, D4 +1/+1/+1, D6 +3/+2/+3, D7 +2/+3/+5, D8 0/0/+1, and D2, D3 and D5 zero.

**Does any rule favour cu2sycl? No.**
- **D1** adds the most passes for every variant, but it adds more for the raw agent (+36) than for cu2sycl (+23).
- **The rules adopted after Phase C (D5–D8)** together add +5 for cu2sycl, +6 for SYCLomatic and +13 for the agent.
- **Measured against each variant's failures**, the D6–D8 gain is about the same for all three: 5/93 for cu2sycl, 6/149 for SYCLomatic, 13/38 for the agent.
- **D5** changes no pass on Phase C. Its speed effect is within run-to-run noise.

By group, under current vs published rules:

| group | cu2sycl | SYCLomatic | agent |
|---|---|---|---|
| tuned (of 168) | 163 → 165 | 144 → 145 | 156 → 158 |
| wild (of 218) | 130 → 133 | 93 → 98 | 192 → 203 |

## 3. Held-out LLM kernels

**What was tested.**
- 4 kernels from 2025–26 vLLM source files that none of the 23 tuned drivers use:
  - FP8/int8 per-token-group quantisation;
  - attention-state (LSE) merge;
  - fused QK-RMSNorm + RoPE;
  - a DeepSeek-V3-style MoE grouped top-k router.
- Kernels from sglang, lmdeploy and TensorRT-LLM were considered and rejected on the CUDA side: none of them compiles standalone without its framework runtime.

**How.**
- Drivers were written from the CUDA side and validated with nvcc before any translation: 27/27 cases pass under CUDA.
- They were then translated with `0001ee6` and measured once with the unchanged `bench/llmk` harness on one L4.
- Drivers and per-case results are private.

| kernel kind | cases passed | device-time geomean vs nvcc | worst case |
|---|---|---|---|
| FP8/int8 group quantisation | 7/7 | 1.036x | 0.981x |
| attention-state merge | 7/7 | 1.003x | 0.987x |
| fused QK-norm + RoPE | 7/7 | 1.045x | 0.980x |
| MoE grouped top-k router | 0/6 (DPC++ build fails) | – | – |
| **total** | **21/27** | 1.028x over the 21 passing cases | |

- The router fails to build for two reasons: a cooperative-groups reduction on `bf16` that has no SYCL overload, and a constructor-signature mismatch in the translation.
- The three kernels that work are memory-bound elementwise or reduction kernels.
- The one with heavier templates and cooperative groups is the one that broke.
- For the 2–3 µs decode cases, stream time (which includes host submission per launch) is 0.73–0.85x. That is the same launch-overhead pattern seen in the tuned suite.
- Caveat: all four held-out kernels come from vLLM, the repository most of the tuned set also comes from.

## Verdict

The headline numbers are partly overfit, but not reward-hacked.
- **Correctness drops off the tuned set.** On the tuned HeCBench wild corpus cu2sycl matches 94.8% of runnable programs. On 100 fresh GitHub programs it matches 77%. That number comes from programs that are smaller and simpler than HeCBench, so this is not a harder test. Multi-file programs fall to 22/35, and ML code to 13/22.
- **The speed claim mostly survives.**
  - On matching programs the median is ~1.00x on every set.
  - The geomean is 0.87x on the held-out set against 0.91x on the tuned wild corpus, dragged down by a tail of 7 programs below 0.5x. That is not the ~1.0x of the tuned HeCBench suite.
  - On three held-out LLM kernels that build, cu2sycl is at parity with nvcc (1.00–1.05x). The fourth does not build.
- **cu2sycl still clearly beats SYCLomatic on unseen code**: 77 vs 59 matches, never worse on a single program, and 0.86x vs 0.71x on the programs both handle.
- **The mid-tuning rule changes did not tilt the scoreboard towards cu2sycl.**
  - Every rule was applied to all variants alike.
  - The largest change (D1, run-argument recovery) and the later timing-line rules helped the raw agent more than cu2sycl.
  - The rules adopted after Phase C moved cu2sycl by +5 of 386 programs.
- **The gap is in coverage, not in the scoring.** The gap between tuned and held-out comes from translator coverage of code shapes the tuning sets never exercised: multi-file projects, cuBLAS/WMMA mixes, uncommon templates and runtime queries.

## Reproduce

```
python bench/holdout2/discover.py; python bench/holdout2/select.py pool
python -m modal run bench/holdout2/vet_modal.py --stage analyze; python bench/holdout2/select.py units
python -m modal run bench/holdout2/vet_modal.py --stage build; python -m modal run bench/holdout2/vet_modal.py --stage run
python bench/holdout2/select.py final          # must reproduce the sha256 above
python -m modal run bench/holdout2/score_modal.py; python bench/holdout2/score.py
python -m modal run bench/holdout2/rules_modal.py; python bench/holdout2/rules_score.py
```

GitHub default branches move, so re-running the discovery draws a different pool. The vetted commits are recorded in the private list.
