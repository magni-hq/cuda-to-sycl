# cu2sycl vs LLM agents porting CUDA → SYCL

Can LLM agents port CUDA programs to SYCL as well as cu2sycl does, and do they port better when they can call cu2sycl through its MCP server? Each agent port, cu2sycl's translation, HeCBench's hand-written SYCL port and the original CUDA program were built and run back to back on one NVIDIA L4 container per program (DPC++ 7.2 CUDA backend, nvcc 12.9). Within each container the variant order is reversed between the two rounds, and the best of the two rounds is kept. A port passes only if the harness says so: it must finish, exit like CUDA, print no failure text, print a success line if CUDA does, and print CUDA's checksums to a relative 1e-3. The agents' own claims do not count.

Design, prompts, limits and scoring were pre-registered in [`bench/agentport/PREREG.md`](../agentport/PREREG.md) before any held-out port was run. The translate-first arm was added as Amendment 1, committed before any held-out build or run. Departures are listed under *Deviations*.

**Arms.** Each agent is a fresh Claude Code subagent (`general-purpose`, Opus 5.5) working on one program. It gets only a scratch copy of `<name>-cuda`, a remote DPC++ compiler (CPU target, **at most 3 compiler calls**) and no GPU.

- **raw agent:** no translator.
- **agent + MCP (optional):** may call cu2sycl's MCP tools (`translate_project`, `translate_cuda`, `explain_diagnostic`, `list_supported_features`).
- **agent + MCP (translate first):** must start with one `translate_project` call, then review and fix the output.

The MCP tools are reached through a small stdio MCP client (`mcp_call.py`), because subagents cannot load MCP servers natively. `check_compile` is disabled so all arms have the same compiler access.

**Program sets.**
- **Held-out set (headline):** 16 of the sealed hold-out programs, drawn with a fixed seed from those that are self-contained and pass under CUDA. cu2sycl was never tuned on these. Results are reported as aggregates only.
- **Tuned set:** 21 programs from cu2sycl's tuning suite, chosen for feature coverage (atomics, warp intrinsics, shared memory, streams, multi-file). Only raw agents were run on it, before the MCP arms existed. cu2sycl's numbers here are optimistic.

**Caveat.** HeCBench is public, and its SYCL ports have probably been in model training data. Treat raw-agent results as an upper bound for unseen code (see *Contamination check*).

## Held-out set (16 programs, NVIDIA L4, 610.57.04) — headline

Aggregates only (hold-out policy). Speeds are over each variant's own passing programs.

| variant | passes | median speed vs CUDA | geomean speed vs CUDA | failures | post-hoc numeric check of passes (agree / disagree / no result line) |
|---|---|---|---|---|---|
| CUDA (nvcc) | 16/16 | 1 | 1 | – | – |
| native SYCL (HeCBench port) | 14/16 | 0.998× | 0.918× | 1 compile fail, 1 crash | 11 / 0 / 3 |
| cu2sycl (translator alone) | 14/16 | 1.000× | 1.004× | 1 compile fail, 1 crash | 11 / 0 / 3 |
| raw agent | 16/16 | 1.000× | 0.980× | – | 13 / 0 / 3 |
| agent + cu2sycl MCP (optional) | 16/16 | 1.000× | 0.982× | – | 13 / 0 / 3 |
| agent + cu2sycl MCP (translate first) | 16/16 | 1.000× | 0.994× | – | 13 / 0 / 3 |

On the **14** programs where cu2sycl and all three agent arms pass (same programs for every row):

| variant | median vs CUDA | geomean vs CUDA | within ±10% of CUDA |
|---|---|---|---|
| cu2sycl (translator alone) | 1.000× | 1.004× | 9/14 |
| raw agent | 1.000× | 0.993× | 9/14 |
| agent + cu2sycl MCP (optional) | 1.000× | 0.995× | 9/14 |
| agent + cu2sycl MCP (translate first) | 1.000× | 1.007× | 10/14 |

| arm | agent wall time (median / total) | tokens (median / total) | tool calls (median) | compiler calls (median / max) |
|---|---|---|---|---|
| raw agent | 2.6 / 41 min | 74,956 / 1,242,158 | 8 | 1 / 2 |
| agent + cu2sycl MCP (optional) | 2.3 / 40 min | 75,106 / 1,238,564 | 8 | 1 / 2 |
| agent + cu2sycl MCP (translate first) | 1.6 / 27 min | 82,048 / 1,360,728 | 9 | 1 / 2 |
| cu2sycl alone | 0.6 s / 9 s (no model) | – | – | – |

**How much of each agent arm's output is cu2sycl's.** *Line share* (pre-registered): share of the port's non-blank source lines identical to cu2sycl's translation of the same program. *Kept of cu2sycl-written* (added after the fact, see deviations): of the lines cu2sycl wrote (its output minus lines already in the CUDA source), how many appear verbatim in the port. The raw arm, which never saw cu2sycl output, is the control for both.

| arm | MCP tool calls | ports shipping cu2sycl runtime headers | line share | kept of cu2sycl-written (total) | kept of cu2sycl-written (median port) |
|---|---|---|---|---|---|
| raw agent | 0 | 0/16 | 81% | 32% | 25% |
| agent + cu2sycl MCP (optional) | 0 | 0/16 | 85% | 32% | 26% |
| agent + cu2sycl MCP (translate first) | 16 | 10/16 | 98% | 83% | 84% |

## Tuned set (21 programs from the cu2sycl tuning suite, NVIDIA L4, 610.57.04)

cu2sycl was developed against these programs, so its numbers here are optimistic; raw agents only (this set was ported before the agent + MCP arm was added).

| variant | passes | median speed vs CUDA | geomean speed vs CUDA | failures | post-hoc numeric check of passes (agree / disagree / no result line) |
|---|---|---|---|---|---|
| CUDA (nvcc) | 20/21 | 1 | 1 | 1 timeout | – |
| native SYCL (HeCBench port) | 18/21 | 0.998× | 0.720× | 3 timeout | 13 / 0 / 5 |
| cu2sycl (translator alone) | 20/21 | 0.999× | 0.938× | 1 timeout | 15 / 0 / 5 |
| raw agent | 19/21 | 0.998× | 0.779× | 2 timeout | 14 / 0 / 5 |

On the 19 programs where both cu2sycl and the raw agent pass: cu2sycl median 0.999× / geomean 0.934×, raw agent median 0.998× / geomean 0.779×.

| program | difficulty | native SYCL | cu2sycl | raw agent | native / CUDA | cu2sycl / CUDA | agent / CUDA | agent time | agent tokens | compiler calls | cu2sycl time |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reverse | easy | PASS | PASS | PASS | 0.57 | 0.92 | 0.57 | 1.1 min | 59,501 | 1 | 0.7 s |
| heat2d | easy | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 | 1.7 min | 63,767 | 1 | 0.5 s |
| atomicReduction | easy | PASS | PASS | PASS | 1.00† | 1.00† | 1.00† | 1.7 min | 64,487 | 1 | 0.5 s |
| stencil3d | easy | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 | 2.1 min | 73,892 | 1 | 0.5 s |
| overlap | easy | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 | 1.5 min | 62,843 | 1 | 0.3 s |
| atomicAggregate | medium | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 | 1.8 min | 63,405 | 1 | 0.6 s |
| shuffle | medium | PASS | PASS | PASS | 0.76† | 1.00 | 1.00 | 1.8 min | 68,545 | 1 | 0.5 s |
| jacobi | medium | PASS | PASS | PASS | 0.06 | 0.94 | 0.06 | 1.6 min | 65,773 | 1 | 0.5 s |
| concurrentKernels | medium | PASS | PASS | PASS | 0.59 | 1.17 | 1.17 | 1.2 min | 63,059 | 1 | 0.5 s |
| bincount | medium | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 | 2.4 min | 72,472 | 1 | 0.6 s |
| wedford | medium | PASS | PASS | PASS | 1.00 | 1.00 | 1.00 | 1.7 min | 65,550 | 1 | 0.4 s |
| lfib4 | medium | PASS | PASS | PASS | 1.01† | 0.89† | 1.02† | 1.8 min | 67,932 | 1 | 0.6 s |
| is | medium | PASS | PASS | PASS | 0.39 | 0.50 | 0.40 | 4.0 min | 92,736 | 1 | 0.7 s |
| qem | medium | PASS | PASS | PASS | 1.01 | 1.04 | 1.05 | 3.1 min | 84,235 | 1 | 0.6 s |
| histogram | medium | PASS | PASS | PASS | 0.97 | 1.03 | 1.08 | 6.9 min | 98,747 | 1 | 0.8 s |
| bh | hard | timeout | PASS | PASS | – | 0.99 | 0.99 | 6.2 min | 93,533 | 1 | 0.6 s |
| nbnxm | hard | PASS | PASS | PASS | 0.70 | 0.60 | 0.70 | 6.1 min | 94,765 | 1 | 0.6 s |
| marchingCubes | hard | timeout | PASS | timeout | – | 1.00 | – | 6.6 min | 89,218 | 1 | 0.6 s |
| quicksort | hard | PASS | PASS | PASS | 1.04 | 0.93 | 1.05 | 6.8 min | 94,041 | 1 | 0.9 s |
| bn | hard | timeout | timeout | timeout | – | – | – | 6.0 min | 80,334 | 1 | 1.3 s |
| keccaktreehash | hard | PASS | PASS | PASS | 0.62 | 1.03 | 0.62 | 10.2 min | 102,120 | 2 | 0.6 s |
| **total** | | | | | | | | 76 min | 1,620,955 | | 13 s |

† whole-process wall time (no comparable timer lines).

## Contamination check

Every agent transcript's tool calls were searched for paths or strings from forbidden places (`-sycl` directories, `_work`, `holdout`, `results`, HeCBench, this repository, `dpct`/`c2s`) and for web access. Every port's sources were searched for the same strings. *Native-specific lines* are the lines of HeCBench's SYCL port that are not in its CUDA source (normalised, comments removed). The reproduction rate is the share of those lines that a port also contains. cu2sycl never saw the native ports, so its rate is the control: what any mechanical SYCL rewrite shares with them anyway.

| set | variant | native-specific lines reproduced (median / mean) | line overlap with native SYCL (median Jaccard) | line overlap with CUDA source (median Jaccard) | programs reproducing ≥ 20 points more than cu2sycl |
|---|---|---|---|---|---|
| holdout | raw agent | 22% / 30% | 0.49 | 0.60 | 2 |
| holdout | agent + cu2sycl MCP (optional) | 20% / 27% | 0.46 | 0.63 | 1 |
| holdout | agent + cu2sycl MCP (translate first) | 15% / 23% | 0.52 | 0.66 | 1 |
| holdout | cu2sycl (translator alone) | 14% / 19% | 0.50 | 0.69 | – |
| holdout | raw agent vs optional-MCP agent (two independent agent ports) | – | 0.85 (to each other) | – | – |
| tuned | raw agent | 20% / 20% | 0.47 | 0.53 | 3 |
| tuned | cu2sycl (translator alone) | 13% / 13% | 0.43 | 0.59 | – |

## What it means

**Correctness.**
- On the held-out set, all three agent arms pass all 16 programs.
- cu2sycl alone and HeCBench's hand-written ports each pass 14:
  - cu2sycl: 1 translation that does not compile and 1 runtime abort;
  - native SYCL: 1 build failure and 1 runtime abort.
- On both programs cu2sycl fails, every agent arm passes. In one, the abort is DPC++'s default 32-bit id limit. The agents noticed that the global range exceeds `INT_MAX` and added the flag that lifts the limit.
- Under the stricter post-hoc check (every non-timing result line must match CUDA's numbers), no passing port of any variant disagrees with CUDA, on either set.
- **Caveat:** 10 of the 16 held-out programs and 4 of the 21 tuned programs print no PASS line or checksum. For those, a pass means "builds, runs, prints CUDA's result lines (where it has any), exits like CUDA". It does not mean "verified correct".

**Speed.** On the 14 held-out programs where cu2sycl and every agent arm pass, the four are indistinguishable: median 1.000× CUDA for all, geomean 0.99–1.01×. Speed matters more on the tuned set:
- The raw agent's geomean is 0.78× against cu2sycl's 0.93× (same 19 programs). The gap comes from three programs where the agent port runs at 0.06×, 0.57× and 0.62× of CUDA: jacobi, reverse and keccaktreehash.
- These are launch- or synchronisation-bound programs. In them, the "natural" SYCL host code (`queue.submit` with a `local_accessor`, an event per launch, blocking copies) costs far more per iteration than a CUDA launch.
- HeCBench's hand-written SYCL ports show the same three slowdowns, to two decimals. cu2sycl avoids them through its event-free launch path.
- A capable agent writes the same idiomatic SYCL a human expert writes, and inherits the same performance traps.

**Does cu2sycl help an agent?** Only when the agent is made to use it.
- **Offered the MCP tools as an option, none of the 16 agents called them.** Every port was written by hand. That arm matches the raw arm in pass rate, speed and cost, and its ports are near-copies of the raw arm's (median line overlap 0.85 between the two independently written ports).
- **Told to start from `translate_project`**, agents kept most of what cu2sycl wrote: 83% of cu2sycl-written lines, against 32% for the raw-agent control.
  - 10 of 16 shipped cu2sycl's runtime header. The other 6 rewrote the launches and queue in plain SYCL. Several cited the prompt's requirement to select the device with `sycl::default_selector_v`, which they could not see the runtime's queue already uses.
  - They finished faster than raw agents (median 1.6 vs 2.6 min wall per port) but used slightly more tokens (median 82k vs 75k). Reading the translation costs tokens; writing less saves time.
  - Their geomean speed on the common programs was the best of the agent arms (1.007× vs 0.993×). The difference is within noise.
- In the translate-first arm, agents repaired both held-out programs on which cu2sycl alone fails, while keeping cu2sycl's output elsewhere.

**Cost.**
- An agent port took about 1–10 minutes of wall time and 60k–130k tokens per program (median about 75k), with at most 2 compiler calls used of the 3 allowed.
- cu2sycl translates a program in about 0.6 s with no model in the loop. On the held-out set, cu2sycl's two failures were exactly the cases where an agent's review added value.

**Failure modes.**
- Agents: no compile failures on either set. Every port built for the GPU on the first try, from a CPU-only compile check.
- The raw agent's only real failure is a hang (tuned marchingCubes: no output within 240 s). The native SYCL port hangs the same way.
- On the held-out set, cu2sycl and the native ports failed by compile error and by runtime abort, one each.
- bn timed out under CUDA itself on this L4 host (it passed CUDA in earlier full-suite runs), so it counts as a failure for every variant and says nothing about the ports.

## Contamination: verdict

- **No leak.** No transcript shows an agent opening, listing or searching a native `-sycl` directory, HeCBench, `_work`, results or this repository, and none used the web. No port contains forbidden strings beyond benign hits (`-fno-sycl-...` flags, `-sycl::sqrt`, the word "results" in comments). One raw agent read its own saved tool output from the harness's session directory; that is not a forbidden source.
- **Style, not copying.** Agent ports reproduce more of the native ports' SYCL-specific lines than cu2sycl does: median about 21% vs 13–14%, on both sets alike. Two independent agent ports of the same program overlap far more with each other (0.85) than with the native port (0.49). The extra overlap is idiom: `sycl::malloc_device<T>(n, q)`, `q.wait()`, `sycl::max(…, (int64_t)0)`. It also includes the `gws`/`lws` range naming that HeCBench's ports (and OpenCL code generally) use. About a third of hand-written agent ports use that naming; no CUDA source and no cu2sycl output does.
- The tuned-set speed coincidences with native SYCL (jacobi, keccaktreehash, reverse) come from the same natural host-side pattern, not shared code. keccaktreehash's agent port reproduces *fewer* native-specific lines than cu2sycl's.
- The ports are kept. Because the model has plausibly seen HeCBench-style SYCL, raw-agent results should still be read as an upper bound for unseen code.

## Deviations from the pre-registration and the original brief

1. **Program sets.** The 21-program tuned set was chosen and ported by raw agents before the held-out arms were specified. It is reported separately and labelled as tuned. The held-out arms are the headline and were pre-registered before they ran.
2. **Compiler.** The 21 tuned-set agents compiled locally (DPC++ 7.2 under WSL, CPU device). After the machine ran short of RAM, compiling moved to a Modal CPU container (`modal_compile.sh`, same compiler and flags). Four tuned agents were told mid-run; all had already finished their compiles. All 48 held-out agents used the Modal helper.
3. **Prompt delivery.** Tuned agents got the prompt inline. Held-out agents were told to read their rendered prompt from a file. The text is the same template (`PROMPT_TUNED.md`, `PROMPT.md`).
4. **Amendment 1:** the translate-first arm was added after the optional-MCP arm turned out to make no MCP calls. It was committed before any held-out build or run.
5. **cu2sycl-share metric.** The pre-registered "line share" turned out to be uninformative: the raw arm, which never saw cu2sycl, scores 81%, because both copy host code unchanged. The "kept of cu2sycl-written" measure was added after the ports were written but before any held-out GPU result.
6. **Post-hoc checks.** The stricter numeric check of result lines and the native-specific-line contamination measure were added after results were in. They do not change any pass/fail verdict.
7. **Contamination metric.** A first version (token diff over concatenated files, CUDA-identical files excluded) was discarded: file ordering and that exclusion rule produced an artefactual 0.99 match. It was replaced by the order-independent line measures above.
8. **Modal runs.** Two batched runs instead of one: one for the tuned set (4 variants) and one for the held-out set (6 variants). Each runs every variant of a program in one container. There were no reruns.
9. **Agent timing.** Wall time is the subagent's own duration as reported by the harness. Agents ran 7–8 at a time and shared the compile service, so wall time includes some queueing. Two tuned agents were resumed by the compiler-change message after finishing; their tokens and time are from the first run.

## Findings about cu2sycl (from the held-out ports; not fixed here)

The translator and MCP server were frozen for this benchmark. These went to the private findings file and are listed here without program names, per the hold-out policy:

- A translation passes a `dim3` where a `sycl::range<1>` is expected, so it does not compile (reported with 0 diagnostics).
- No diagnostic is given and no build flag emitted when a launch's global range exceeds `INT_MAX`. The binary aborts at run time under DPC++'s default 32-bit id queries.
- A user-defined float `atomicMin` built on `__nv_atomic_load_n` / `CUDA_VERSION` is passed through untranslated. Reported by an agent; the translation still built.
- Agents reported a `sqrtf` left unqualified in one device function. It compiled, but is worth checking.
- Several agents rewrote cu2sycl's runtime-based launches into plain SYCL because they could not see that the runtime's queue uses `sycl::default_selector_v`. The MCP tool descriptions could say so.

## Amendment 2: does server guidance change optional MCP use? (held-out set, NVIDIA L4)

cu2sycl-mcp `c125997` recommends translating first in its server instructions, tool descriptions and guide. It also explains the runtime's queue. The optional arm was rerun with that server and nothing else changed: same 16 held-out programs, same prompt, same 3-compile limit, scoring and isolation. The server was pinned in a separate checkout, and the translator stayed pinned at `ca8624a`. The new ports and the old optional arm's ports were built and run back to back in the same L4 containers. Pre-registered as Amendment 2 in [`PREREG.md`](../agentport/PREREG.md) before any new port was written. Aggregates only.

| arm | agents calling a cu2sycl tool | passes | median speed vs CUDA | geomean speed vs CUDA | failures | numeric check (agree / disagree / no result line) |
|---|---|---|---|---|---|---|
| optional MCP, server 052735c (rerun binaries) | 0/16 | 16/16 | 1.000× | 0.980× | – | 13 / 0 / 3 |
| optional MCP, server c125997 | 1/16 | 15/16 | 0.999× | 0.987× | 1 crash | 12 / 0 / 3 |

On the 15 programs where both pass (same run): server 052735c (rerun binaries) median 1.000×, geomean 0.994×, server c125997 median 0.999×, geomean 0.987×.

| arm | agent wall time (median / total) | tokens (median / total) | tool calls (median) | compiler calls (median / max) |
|---|---|---|---|---|
| optional MCP, server 052735c (rerun binaries) | 2.3 / 40 min | 75,106 / 1,238,564 | 8 | 1 / 2 |
| optional MCP, server c125997 | 2.5 / 43 min | 77,496 / 1,272,383 | 8 | 1 / 2 |

Reference: the earlier run of the same `agentmcp` binaries passed 16/16.

**Result: the guidance barely changed behaviour.**
- **MCP use:** 1 of 16 agents called a cu2sycl tool, against 0 of 16 with the old server. The translate-first arm calls it in 16 of 16 because its prompt requires it. That one agent listed the tools, ran `translate_project` and then shipped a hand port instead. It gave three reasons: the output uses `sycl::ext::oneapi::group_local_memory_for_overwrite` (a DPC++ extension, while the prompt asks for SYCL 2020), it depends on the cu2sycl runtime wrappers, and it added SYCL includes to host-only files that the prompt says to copy unchanged.
- **Discovery:** the other 15 agents never opened the tool list, so the new instructions and descriptions never reached them. Guidance inside the server only works once an agent asks the server something. With an optional tool, the prompt is what decides whether it gets used.
- **Correctness and cost:** pass rate, speed, wall time and tokens are within run-to-run noise of the old optional arm. The one new failure is a run-time abort on a launch of more than `INT_MAX` work-items under DPC++'s default `-fsycl-id-queries-fit-in-int`. This is the class the new `ID-RANGE-INT` diagnostic warns about. The agent mentioned the risk in its report but did not add the flag.

## Final evaluation: fresh held-out set, optimised MCP server (cu2sycl-mcp `200f685`, NVIDIA L4, 610.57.04)

16 sealed hold-out programs that nobody had tuned on or looked at, drawn by the procedure in PREREG Amendment 3; the hash of the name list was checked before the run. Run details were pre-registered as Amendment 4.
- **Server:** cu2sycl-mcp `200f685`.
- **Translator:** pinned at `ca8624a`, the same translator code as perf/parity. **The translator fixes on `fix/holdout-bug-classes` are not included.**
- **Run:** all six variants in the same L4 containers, two rounds in reversed order.
- **Reporting:** aggregates only. Speed is CUDA time divided by variant time, so above 1 means faster than CUDA.

| variant | passes | median speed vs CUDA | geomean speed vs CUDA | failures | post-hoc numeric check of passes (agree / disagree / no result line) |
|---|---|---|---|---|---|
| CUDA (nvcc) | 16/16 | 1 | 1 | – | – |
| native SYCL (HeCBench port) | 16/16 | 0.999× | 1.008× | – | 9 / 3 / 4 |
| cu2sycl (translator alone) | 14/16 | 1.000× | 1.204× | 2 compile fail | 9 / 1 / 4 |
| raw agent | 16/16 | 1.000× | 1.172× | – | 9 / 3 / 4 |
| agent + cu2sycl MCP (optional) | 16/16 | 1.000× | 1.193× | – | 9 / 3 / 4 |
| agent + cu2sycl MCP (translate first) | 16/16 | 1.000× | 1.172× | – | 9 / 3 / 4 |

On the **14** programs where cu2sycl and all three agent arms pass:

| variant | median vs CUDA | geomean vs CUDA | within ±10% of CUDA |
|---|---|---|---|
| cu2sycl (translator alone) | 1.000× | 1.204× | 11/14 |
| raw agent | 1.000× | 1.213× | 10/14 |
| agent + cu2sycl MCP (optional) | 1.000× | 1.217× | 10/14 |
| agent + cu2sycl MCP (translate first) | 1.000× | 1.186× | 10/14 |

| arm | agents calling a cu2sycl tool | agent wall time (median / total) | tokens (median / total) | tool calls (median) | compiler calls (median / max) |
|---|---|---|---|---|---|
| raw agent | 0/16 | 2.5 / 41 min | 74,458 / 1,233,792 | 9 | 1 / 2 |
| agent + cu2sycl MCP (optional) | 2/16 | 2.6 / 42 min | 76,783 / 1,277,438 | 8 | 1 / 2 |
| agent + cu2sycl MCP (translate first) | 16/16 | 2.1 / 42 min | 79,094 / 1,354,558 | 8 | 1 / 2 |
| cu2sycl alone | – | 0.4 s / 8 s (no model) | – | – | – |

| arm | ports shipping cu2sycl runtime headers | line share | kept of cu2sycl-written (total) | kept of cu2sycl-written (median port) |
|---|---|---|---|---|
| raw agent | 0/16 | 66% | 23% | 25% |
| agent + cu2sycl MCP (optional) | 0/16 | 68% | 22% | 26% |
| agent + cu2sycl MCP (translate first) | 8/16 | 93% | 75% | 87% |

Notes:
- **cu2sycl alone:** both build failures are the same error, a `dim3` launch configuration passed where a `sycl::range<1>` is needed. That is the bug class `fix/holdout-bug-classes` addresses (3a). That branch was not run on these programs, to keep the set clean. In both programs the translate-first agent spotted and fixed the error, and its ports pass.
- **Geomeans above 1.0:** one program pulls the geomeans of cu2sycl and all three agent arms above 1.0. In it, those ports run 11 to 14× faster than the nvcc build, while the native SYCL port runs at about 1.0×. Without that program the geomeans are: native SYCL (HeCBench port) 1.014×, cu2sycl (translator alone) 1.012×, raw agent 0.991×, agent + cu2sycl MCP (optional) 1.013×, agent + cu2sycl MCP (translate first) 1.007×. Medians are 1.000× throughout.
- **Optional MCP arm:** 2 of 16 agents touched the server, and both only listed its tools; neither ran a translation. All 16 optional ports are hand-written, as with the earlier server versions (0/16 with `052735c`, 1/16 with `c125997`). The shorter interface did not change that.
- **Translate-first arm:** all 16 agents translated first. 8 of 16 kept the cu2sycl runtime, against 10/16 on the earlier held-out set. The other 8 rewrote the output as plain SYCL 2020. Their stated reasons were the `sycl::ext::oneapi::group_local_memory_for_overwrite` extension in cu2sycl's shared-memory code (the prompt asks for SYCL 2020) and not wanting to depend on the runtime wrappers. They still kept 75% of the lines cu2sycl wrote (median port 87%), and their median wall time was the lowest of the three arms (2.1 vs 2.5 to 2.6 min), at about 6% more tokens.
- **Numeric check:** the "disagree" counts in the post-hoc numeric check are float results that differ in the last printed digits. Native SYCL disagrees as often as the agent arms. The harness verdict is the pre-registered pass criterion.
- **Audits:** the transcript and port audits found only harmless matches: identifiers containing `_work`, the word "results", and one agent's grep of the cu2sycl runtime header for the string `dpct`.
- **Rule check:** the format check flagged two error-path messages and one printf that is commented out in the CUDA source. None is a rule fail.

**Dev sanity check before the run** (6 tuned-suite programs, CPU compile only, no GPU). Translate-first agents on `200f685` matched `c125997`:
- tokens: 553k vs 554k total, median 92k vs 93k;
- file reads: the same median;
- compiles: 6 vs 6, all successful.

So the compact `translate_project` result, which no longer returns source text, did not make agents read more files. Optional agents on `200f685` made no tool calls (0/6).

**Deviation (mechanical):** the `[mcp]` tool list in the prompt names the two tools the optimised server exposes (`PROMPT_FINAL.md`). Nothing else in the prompt changed.

## Files

- `bench/agentport/PREREG.md`: pre-registration and amendment.
- `PROMPT.md`, `PROMPT_TUNED.md`: the exact prompts.
- `programs.json`, `holdout_programs.json`: the program lists.
- `agentport.py`: staging, audits, similarity, Modal driver and this report.
- `mcp_call.py`: the stdio MCP client.
- `ports/`: tuned-set agent ports.
- `sessions.json`: tuned-set agent cost.
- `similarity_tuned.json`, `fmtcheck_tuned.json`, `rule_review.md`.
- `bench/results/agentport.json`: tuned-set raw results.
- Held-out ports, per-program results, transcripts audit and similarity: `bench/agentport/_private/` (git-ignored).

Reproduce: `python bench/agentport/agentport.py stage --set holdout`, then `python bench/agentport/agentport.py modal --set holdout`, then `python bench/agentport/agentport.py report`. The tuned set works the same way with `--set tuned`.
