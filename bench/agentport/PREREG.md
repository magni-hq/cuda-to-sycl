# Pre-registration: agents porting CUDA → SYCL, with and without cu2sycl

Written and committed **before** any held-out port was run. Nothing below is
changed after seeing results; any departure is listed as a deviation in
`bench/results/agentport.md`.

## Question

Do LLM agents port CUDA programs to SYCL better with the cu2sycl MCP server
than without it, and how do both compare with cu2sycl alone and with
HeCBench's hand-written SYCL ports?

## Arms (variants in the harness)

| variant | what it is |
|---|---|
| `cuda` | the HeCBench CUDA program, nvcc (reference for checksums and speed) |
| `sycl` | HeCBench's hand-written SYCL port |
| `cu2sycl` | `python -m cu2sycl <name>-cuda`, default options, no edits |
| `agent` | an LLM agent porting by hand (raw: no translator) |
| `agentmcp` | an LLM agent with the cu2sycl MCP tools |

Agents: Claude Code subagents (`general-purpose`), model Opus 5.5, one fresh
agent per program and arm, no conversation context. Prompts: `PROMPT.md`
(held-out, both arms; the MCP arm adds the `[mcp]` blocks, one paragraph plus
a clause in the rules) and `PROMPT_TUNED.md` (tuned set, raw arm, run before
this pre-registration). Each held-out agent is told to read its rendered
prompt from a file and follow it; the file is its only instruction.

## Programs

- **Held-out set (headline)**, `holdout_programs.json`: 16 programs drawn with
  seed 20261116 from the 36 sealed hold-out programs that need no sibling
  directories or extracted archives and pass under CUDA. Both agent arms.
- **Tuned set** (`programs.json`): 21 programs from `bench/hecbench/suite.json`,
  hand-picked for feature coverage, ported by raw agents *before* this
  pre-registration. cu2sycl was developed against this suite, so it is reported
  separately and labelled as such. No agent + MCP arm on this set.

## Limits per port

- At most **3 compiler invocations** (DPC++ 7.2, `clang++ -fsycl -O2
  -std=c++17`, CPU/spir64 target) through `_tools/modal_compile.sh`, which
  compiles in a Modal CPU container. No run of the program (no GPU locally).
- MCP tool calls (`translate_project`, `translate_cuda`, `explain_diagnostic`,
  `list_supported_features`) are unlimited and do not count as compiles.
  `check_compile` is disabled so both arms have the same compiler access.
- The MCP server is reached through `mcp_call.py` (a minimal stdio MCP
  client; subagents cannot load MCP servers natively), with
  `CU2SYCL_MCP_ROOTS` set to the agent's own program directory.

## Isolation

Each agent gets a scratch directory with only a copy of `<name>-cuda` and an
empty `out/`. It is told not to read the native `-sycl` port, HeCBench,
this repository, `bench/`, `_work/`, results, or other agents' outputs, and
not to use the web. After the runs, every transcript's tool calls and every
port are searched for paths/strings from forbidden places (`-sycl`, `_work`,
`holdout`, `results`, `hecbench`, `cuda-to-sycl`, `dpct`/`c2s`; raw arm also
`cu2sycl`), and the findings are reported.

## Scoring (harness; agents' own claims are ignored)

- Build: the port's `port.json` sources/flags, compiled for `sm_89` with
  `-fsycl-targets=nvptx64-nvidia-cuda -O3 -std=c++17`.
- Run: all five variants of a program in **one** L4 container, order
  `cuda, cu2sycl, sycl, agent, agentmcp` in round 1 and reversed in round 2,
  cool-down after long or killed runs, one batched L4 run per set.
- PASS = `hec.verdict`: built, no timeout, no failure text, exit code equal to
  CUDA's, prints a success line if CUDA does, and checksum lines equal to
  CUDA's within 1e-3 relative.
- **Rule fail**: a port that changes the program's verification, output
  format or problem size fails that program even if the harness passes it.
  Checked by `agentport.py fmtcheck` (every printf/puts format string of the
  CUDA program must appear in the port) plus a manual read of every flagged
  port; decisions go into `rule_overrides.json` with a reason.
- Speed: `hec.compare` (geomean over the program's own timer lines, else wall
  time), each variant vs CUDA, best of 2 rounds. Aggregates: pass rate, median
  and geomean speed over each variant's own passes, and over programs where
  both agent arms pass.
- Cost: agent wall time, tokens and tool calls from the Agent tool result;
  compiler calls from the transcripts; cu2sycl translate time (best of 3,
  local CPU).
- "cu2sycl share" of an agent + MCP port: fraction of its non-blank source
  lines (runtime headers excluded) that match cu2sycl's own default
  translation of the same program (difflib line matching).

## Reporting

`bench/results/agentport.md`: held-out arms first, **aggregates only**;
per-program held-out data stays in the git-ignored `bench/agentport/_private/`.
Tuned set: per-program table.

Caveat to state: HeCBench is public, so models may have seen its native SYCL
ports in training; raw-agent results are likely an upper bound.

## Frozen versions

| | commit |
|---|---|
| cuda-to-sycl (cu2sycl translator, `src/`) | `ca8624afc39149160acddef1d36b40d57bc14fcd` |
| cu2sycl-mcp | `052735caec88660497e44e217aa3b52bd4105681` |
| HeCBench | `4426c9fbdbb5e54b3776bf04a72774f8da4973b3` |
| DPC++ | intel/llvm v7.2.0 release (`sycl_linux.tar.gz`) |

The MCP server imports cu2sycl from this repository's `src/` at the commit
above (`CU2SYCL_SRC` → `PYTHONPATH`), not from a shared checkout. Neither
tool is edited during the benchmark; bugs found go into the report.

## Amendment 1 (before any held-out GPU result was seen)

After the 32 held-out ports of the two pre-registered agent arms were written,
the transcripts showed that **none of the 16 agent + MCP agents called a
cu2sycl tool**: told they *may* use the translator, all ported by hand. That
arm therefore measures "an agent that was offered cu2sycl" and says nothing
about agents working *from* cu2sycl output. A third held-out arm is added,
registered here and committed before any held-out build or run:

| variant | what it is |
|---|---|
| `agentmcpt` | agent + cu2sycl MCP, **translate first**: same prompt as `agentmcp` plus one paragraph requiring a first `translate_project` call into the output directory, after which the agent reviews and fixes the output as it sees fit |

Same 16 programs, model, compiler helper, 3-compile limit, isolation,
scoring and reporting as the other arms. The `agent` and `agentmcp` prompts
are unchanged (the new `[mcpt]` block renders to nothing for them). All three
agent arms are built and run in the same single CPU build pass and the same
batched L4 run as `cuda`, `sycl` and `cu2sycl`.

## Amendment 2 (before any port of the new arm was written)

Question: does the MCP server's own guidance change whether an agent that is
merely *offered* cu2sycl uses it? cu2sycl-mcp `c125997` makes
"`translate_project` first, then review" the recommended workflow in the
server instructions, the tool descriptions and the guide, and explains the
runtime's queue (in-order `sycl::queue` on `sycl::default_selector_v`).

| variant | what it is |
|---|---|
| `agentmcp2` | the optional `agentmcp` arm rerun with cu2sycl-mcp `c125997` instead of `052735c` |

Identical to `agentmcp` in everything else: the same 16 held-out programs,
the same rendered prompt (`PROMPT.md` with the `[mcp]` blocks, no `[mcpt]`
block; only the scratch paths differ), model, compiler helper, 3-compile limit,
isolation and audit, scoring and reporting. The translator imported by the
server stays pinned at `ca8624a`. The server runs from a separate checkout of
cu2sycl-mcp at `c125997` with its own environment.

One client change: `mcp_call.py list` now also prints the server's
`instructions` field, as a native MCP client passes it to the model. This
counts as part of the guidance under test. It does not affect the earlier
arms' results, since none of their agents called `list` or any other tool.

Run: a CPU build and one L4 run of `cuda`, `agentmcp2` and the old `agentmcp`
ports in the same containers (rounds reversed, best of two), so the two
optional arms are compared on the same run. Report against `agentmcp`: MCP
call rate (agents with ≥1 cu2sycl tool call), passes, speed vs CUDA, wall
time and tokens; aggregates only.

Also report the translate-first arm's MCP call rate (16/16 by design) for
reference; it is not rerun.

## Amendment 3 (final-evaluation set; drawn, not run)

The cu2sycl MCP server is about to be optimised, and the 16 held-out programs
above are now its known benchmark. The final evaluation therefore uses a fresh
set that nobody has tuned on or looked at.

Selection (`finaleval_select.py`, seed `20261117`):
- Start from the sealed hold-out programs (`bench/holdout/manifest.json`).
- Use the same self-contained rule as the first draw: no `deps`, no `extract`,
  no `../<other>/` paths in the arguments.
- Keep only programs whose CUDA build passes in `bench/results/holdout.json`.
  Only the `cuda` verdict is read.
- Drop the burned programs (`bench/holdout/burned.json`) and the 16 programs
  in `holdout_programs.json`.
- Draw `random.Random(20261117).sample(sorted(eligible), min(16, n))`, with at
  least 12 required.

Result: 20 eligible, 16 drawn. The names are kept only in the git-ignored
`_private/finaleval_programs.json`. Committed record:

    sha256("\n".join(sorted(names)) + "\n") =
    b87de60172cc19cf49942467bd9b5b1fc7ea4e9be274a398251f87b5ccf7ee58

The names are not shared with any other session or with the MCP's developers.
The set is run once, when the optimised MCP commit is fixed. Arms: raw
`agent`, optional `agentmcp` and translate-first `agentmcpt`, all against
that commit. Prompts, limits, isolation, scoring and reporting are as above,
and the report gives aggregates only. The hash is checked before the run.

## Amendment 4 (final-evaluation run details; before any final-set port was written)

- **Server:** cu2sycl-mcp `200f685`, the optimised server. It runs from its own pinned checkout and environment; the translator it imports stays pinned at `ca8624a`. perf/parity has no translator changes after `ca8624a`.
- **Not included:** the translator fixes on `fix/holdout-bug-classes`.
- **Prompt:** `PROMPT_FINAL.md`. It is `PROMPT.md` with one mechanical change: the `[mcp]` tool list names the two tools the server now has (`translate_project`, `translate_cuda`). `explain_diagnostic` and `list_supported_features` no longer exist. `check_compile` stays blocked in the client, as before.
- **Arms:** raw `agent`, optional `agentmcp` and translate-first `agentmcpt`. Each arm uses the same rendered prompt as before, apart from that tool list.
- **Run:** one CPU build and one L4 run of all six variants in the same containers: `cuda`, native `sycl`, `cu2sycl` at `ca8624a`, and the three agent arms.
- **Unchanged:** scoring, the rule-fail check, isolation audits and aggregates-only reporting.
- **Before the run:** a dev sanity check of `200f685` against `c125997` ran on 6 tuned-suite programs (CPU compile only). It showed no regression in tokens, file reads, compiles or compile success. No held-out program was involved.

## Amendment 5 (broad agent baseline; before any port of it was written)

Question: across every program we can build and run, how does cu2sycl alone
compare with an LLM agent porting the program by hand (the raw `agent` arm)?
Requested scope: all of HeCBench's tuning suite plus the wild tracks.

- **Arm:** raw `agent` only. The prompt is `PROMPT.md` rendered without the
  `[mcp]`/`[mcpt]` blocks, which is the same text the held-out raw arm got.
  Model Opus 5.5, `general-purpose` subagent, one fresh agent per program, no
  conversation context. At most 3 compiler calls through the remote DPC++
  helper (Modal CPU container, own app `cu2sycl-agentport-broad`). Isolation
  rules and the transcript/port audit are unchanged.
- **Programs, in this order:**
  1. All 183 programs of `bench/hecbench/suite.json`, alphabetically.
     cu2sycl was developed against these, so they are reported as their own
     group. The 21 tuned-set raw ports from before the pre-registration used
     `PROMPT_TUNED.md` (a different prompt and a local compiler), so they are
     ported again with `PROMPT.md`. The old ports are kept for reference only.
  2. Every program of the HeCBench wild corpus (`bench/wild/corpus.json`)
     whose CUDA version builds with nvcc in the wild sweep, alphabetically.
  3. Every program of the suites track (`bench/suites/corpus.json`: Rodinia,
     Parboil, SHOC, PolyBench/GPU, proxy apps, …) whose CUDA version builds,
     once that track has finished, alphabetically.
  Sealed hold-out programs are never included. The wild and suites corpora
  already exclude them, and 12 untouched hold-out programs stay reserved.
- **Concurrency:** at most 2 agents at a time (laptop memory).
- **Scoring:** as before, and done by the harness only. The agent port
  (`port.json`), CUDA (nvcc) and cu2sycl (latest `main` at scoring time) are
  built on Modal CPU containers. All three run back to back in the same L4
  container: CUDA, cu2sycl, agent, then CUDA again.
  - **PASS:** the wild sweep's strict rule. Every stable non-timing CUDA output
    line must appear in order with equal numbers (relative 1e-3), the exit code
    must match, and there must be no failure text. `hec.verdict` is also
    reported.
  - **Speed:** vs CUDA, from program timers, else wall time.
  - **Rule fail:** the format check `fmtcheck` plus a manual read of flagged
    ports.
  - **No run reference:** programs whose CUDA build has no clean run (inputs
    missing from the repository, CUDA failing) are scored on "builds" only.
  - **Re-scoring:** when the compiler-gaps work merges into `main`, cu2sycl is
    re-measured on the new `main` and both numbers are reported.
- **Reporting:** pass rate and speed vs CUDA for agent vs cu2sycl, overall and
  per group (tuned suite / wild / each suite), plus per-port agent wall time,
  tokens and tool calls. These sets are not sealed, so per-program tables are
  allowed.

### Amendment 5 deviations (recorded before any GPU scoring of the broad set)

- **D1, run arguments of wild programs.** The wild sweep's argument parser
  (`hec._run_args`) accepts only a `run:` recipe with a single line, so 74
  wild programs got no arguments. Most of them then only print their usage
  text, and the CUDA run counts as not clean.
  - **New rule:** the fixed rule in `bench/wild/runargs.py` takes the first
    `./$(program)` line of the Makefile `run:` recipe, with simple Makefile
    variables filled in. If there is none, it takes the first `./main` line of
    the README. Otherwise the program keeps no arguments.
  - **Coverage:** the rule recovers arguments for 63 of the 74 programs
    (stored as `args_d1` in `broad_programs.json`). The rule was fixed before
    any of these programs was run with the new arguments.
  - **Scoring:** the same `args_d1` is used for every variant (CUDA, cu2sycl,
    SYCLomatic, agent).
  - **Ports already written:** ports written from a prompt that said "no
    arguments" (ports up to and including 201) are kept as written. If such a
    port hard-codes the no-argument behaviour, it is scored as written and
    noted.
  - **Remaining prompts:** for ports 202 onward, the prompt names the
    recovered arguments.
- **D2, OpenMP.** The DPC++ 7.2 image has no `libomp`, so `-fopenmp` did not
  link in the agents' compile helper, and ports dropped OpenMP from their CPU
  reference code. The scoring image installs `libomp-dev` for all variants
  alike. The agents' compile helper is unchanged during the run.
- **D3, sibling directories.** The broad program directories were staged
  without the sibling directories that 27 wild programs use (`../include`,
  `../<other>-cuda`, and host files from `../<name>-sycl`), so the agents
  could not see those files. From port 217 onward they are staged with
  `_stage_deps`, which now also scans the CUDA sources' `#include "../…"`
  paths and drops any staged file containing SYCL code.
  - **Files from `-sycl` directories:** only host files that the CUDA
    program's own build compiles or includes are staged, and no file whose
    name mentions sycl, dpct or c2s. Exactly 6 such files were staged, each
    named in the CUDA Makefile and none containing SYCL code:
    `debayer-sycl/util.h`, `extend2-sycl/read_data.{h,cpp}`,
    `spgeam-sycl/utils.h`, `spsort-sycl/utils.h`, and
    `wordcount-sycl/main.cpp` (the host `main` that the CUDA build compiles).
  - **Upstream DPCT output:** the upstream `hybridsort-cuda` directory ships
    a `tmp/` folder of SYCLomatic output (`*.dp.cpp`). It was staged with
    port 285. The transcript shows only a directory listing of `tmp/`; no
    file in it was read. That port is scored and flagged. Staging and
    scoring now exclude `tmp/`, `*.dp.cpp` and `*.dp.hpp` for every variant
    (CUDA, cu2sycl, SYCLomatic, agent).
  - **Possible hints:** the CUDA headers `msm/msm.h` and
    `rmsnorm-quant/fp8_e4m3.h` have their own `#if SYCL` branches upstream.
    They are part of the input, and the report lists them with hybridsort
    in a "possible hints" footnote.
  - **Prompt wording:** from port 221 on, the prompt of each such program
    names the staged sibling directories as part of the input, in 18 prompts.
    The agent of port 220 (blockexchange) read them without being told it
    could. The 4 programs ported
  earlier were affected: dwconv, aes, bfs and blas-gemmStridedBatched. Their
  agents rewrote the missing headers themselves, and they are scored as
  written and noted. At scoring, every variant is built with the same staged
  sibling directories.

- **D4, source-file names in output.** Some programs print `__FILE__`, for
  example `ECL-APSP v1.0 (main.cu)`. A SYCL build prints `main.cpp` there, and
  a SYCLomatic build prints `main.dp.cpp`. `wild._line_eq` now compares such
  file names by their stem: `main.cu`, `main.cpp` and `main.dp.cpp` all
  compare as `main`. It is the single strict-match routine, used by the wild,
  suites and broad scoring and applied to every variant. The rule was set
  before any GPU scoring of the broad set.

- **Scoring harness notes** (`broad_modal.py` / `broad_score.py`; fixed before the full
  scoring run, after an 8-program plumbing check):
  - **Variants:** cu2sycl is `main` at `70d015a`. SYCLomatic uses the same c2s command as
    the HeCBench four-way run. The agent arm builds each port's `port.json` sources and flags
    exactly as given. Every variant runs in the same L4 container, in the order CUDA,
    cu2sycl, SYCLomatic, agent, CUDA.
  - **Translator include paths:** cu2sycl gets the CUDA build's `-I` directories, the same
    harness fix as the wild sweep (`a11e11d`), so headers reached through them are
    translated.
  - **Run-time inputs:** non-source files from the CUDA directory are placed next to the
    SYCLomatic and agent binaries, as cu2sycl's output already carries them. Agents were
    asked to port sources, not to copy inputs.
  - **Rule read:** the manual rule read of the agent ports (prompt: only SYCL 2020 and
    C++17) was done on the sources before any scoring result was seen.
    - Three ports use NVIDIA-specific device code: clock, gsplat3d and atomicIntrinsics.
    - Eighteen ports use oneAPI extensions, mostly `bfloat16`; the others are queue
      priority, peer access and experimental device queries.
    - The report gives agent PASS both as measured and counting only rule-clean ports.
    - fmtcheck flags 134 ports. Almost all of these drop CUDA error-path messages; any
      dropped result line is caught by the strict match.
  - **Fixes during the full run** (no scoring result was used to make them):
    - Two build shards crashed because a `../../` reference became a `..` sibling
      dependency. The filter now drops `.` and `..`, and the 76 affected programs were
      re-run in full with the same image and translator.
    - D2 parity for `omp.h`. DPC++ clang does not search libomp-dev's header directory,
      but nvcc's gcc host compiler has its own copy. The image now links libomp's
      `omp.h` into `/usr/local/include`. This affected only qkv, which was re-run for
      every variant; cu2sycl and SYCLomatic now fail it for real reasons (cuBLASLt,
      oneMKL).
    - cu2sycl runs with `-q`, so a translation refusal leaves no text in the log. The
      42 refused programs were re-translated locally without `-q` to record the
      reason. Every one is `[UNSUPPORTED-LIB]` (Thrust, cuSPARSE, cuRAND, ...), and the
      report lists them by library.

## Amendment 6 (MCP final evaluation 2: remaining small hold-out programs plus a sealed large-project set; before any port of it was written)

The earlier evaluations used small, single-file HeCBench programs. This
evaluation adds real multi-file projects of increasing size and with varied
build flows, chosen so that no agent can have memorised a port of them.

**Tools under test.**
- cu2sycl-mcp `7e11e89`, pinned in its own checkout and environment.
  `translate_project` now has a `check` option and returns `build` and
  `compile` fields; the tool set is the same three tools.
- The translator it imports is cu2sycl `main` = `514e917`. The compiler-gaps
  fixes after that point are not included.
- `check_compile` stays blocked in the client.
- For `translate_project`'s `check`, `CU2SYCL_SYCLCXX` points to
  `remote_cxx.py cxx`, which runs DPC++ 7.2 `clang++` (CPU target) in a Modal
  container on the translated tree. Using it does not count toward the compiler
  limit, because it only syntax-checks cu2sycl's own output.

**Arms.** Raw `agent`, optional `agentmcp` and translate-first `agentmcpt`.
Model, isolation rules and audits are as before. At most 2 agents run at a time
(laptop memory), and on the large set the arms run in sequence, one arm after
another.

### Small set
- **Programs:** the 13 hold-out programs that are in neither the first draw
  (`holdout_programs.json`) nor Amendment 3's set and whose CUDA build passes in
  `bench/results/holdout.json`. 7 of them read inputs from, or compile host
  files in, sibling directories.
- **Staging:** sibling directories are staged next to the CUDA program. From a
  native-port (`-sycl`) directory, only the referenced data files and plain
  host files with no SYCL code are copied (`_stage_deps`).
- **Prompt:** `PROMPT_FINAL.md` unchanged (its tool list already names the two
  translate tools).
- **Limits:** 3 compiler calls through the remote helper.
- **Scoring:** as in Amendments 3–4, aggregates only.
- **Names:** kept in `_private/final2_programs.json`, with
  `sha256("\n".join(sorted(names)) + "\n") = 6e7b3b0c19ce6ace3ed49858a67c6be640c822b8e1eaddb930e4274d11c8a81e`.

### Large set (sealed)

**Selection rules, applied in order:**
0. Candidates are GitHub repositories with CUDA as a main language, created
   after 2026-06-15 (after the model's training cutoff), that build with nvcc
   12.9 for sm_89 and run on one L4 with a fixed input and their own
   validation. Rule 0 excludes anything needing PyTorch, OpenGL, ROS, MPI,
   multiple GPUs, an SSD back end or model weights.
1. No public SYCL/HIP/oneAPI/dpct/Kokkos/AdaptiveCpp/Metal port exists. This
   was checked with GitHub repo, code and fork-branch searches and web searches.
   Projects that are copies of, or derived from, older public code are also
   excluded.
2. A memorisation probe: a fresh Opus 5.5 agent with no tools was given the
   first 50 lines of 3 seeded-random source files per project and asked to
   continue each one by 40 lines. A project is dropped if it says it
   recognises the project and any continuation reaches a difflib ratio ≥ 0.8
   with the real lines.
3. Gaps in size and flow are filled with synthetic projects. Each was written
   for this benchmark by a separate agent from its own spec, never published,
   never shown to the porting prompts, and validated on an L4 against a CPU
   reference in the project.

**Candidates removed by each rule:**
- 22 shortlisted from about 260 search hits (the rest were inference engines
  needing model weights or Blackwell-only, tutorials or demos).
- Rule 0 removed 11.
- Rule 1 removed 2 (a public HIP/Metal fork branch; an AdaptiveCpp fork) plus
  1 derivative of older public code.
- Rule 2 removed 1 (two excerpts reproduced near-verbatim from a well-known
  book's code).
- Kept: 7 public projects and 2 synthetic ones.

**The 9 projects (anonymous ids `large-01` … `large-09` in prompts and reports until the run is done).**

| band (non-blank CUDA/C++ lines) | projects | flows covered |
|---|---|---|
| ~1k (594–1,000) | 4 public | Makefile single-TU; inline PTX; multi-TU with host C++; CMake with header-only templates, cuRAND host API and ctest |
| ~4–6k (3.75k, 5.65k) | 1 public, 1 synthetic | CMake single TU with inline PTX and a random search checked by its own verifier; a 32-TU Makefile torch-extension-style op library (dispatch macros, TensorIterator-style templates, half/bf16, cuBLAS GemmEx, CUB, streams/events) |
| ~8–10k (8.2k, 10.0k) | 1 public, 1 synthetic | a Makefile fp64/fp32 dual build validated against reference solutions; a 42-TU CMake app with `-rdc`, NVRTC with the driver API, cuBLAS, cuSPARSE, Thrust, 3 streams and header-only templates |
| 34k (plus 20k test code) | 1 public | CMake, 47 TUs plus tests, cuSPARSE/cuBLAS/cuFFT, Thrust/CUB, streams, ctest |

No suitable post-cutoff public project in the 15–30k band passed the rules. That gap is stated, not filled.

**Seal.** Names, repositories, commits (a tree hash for the synthetic
projects), CUDA build commands, test commands, pass checks and budgets are
recorded in `_private/large/set.json`.
- `sha256` of the sorted `repo@commit` lines, each followed by a newline:
  `1cbfdc0231f20d4fcb688ad26d2f010425a54c0223ad31659126b283e880183a`.
- `sha256(set.json)`: `8c91f14ea928dc159d75c99a84be8b2dc19e90ef081778b86ef7423743ae046a`.

These projects are kept out of the bug-hunting tracks and out of everything sent to the compiler-gaps work.

**Prompt.** `PROMPT_LARGE.md`. The agent ports the whole project and writes
`build_sycl.sh`, which builds every tested program at the CUDA build's paths
using `$SYCLCXX`, `$SYCL_TARGET_FLAGS` and `$JOBS`. The build environment has
no CUDA toolkit, CUDA libraries or oneMKL, so library calls must be ported too.
Two remote helpers share the compiler budget:
- `modal_build.sh`, which runs `build_sycl.sh` for the CPU target on 8 cores;
- `modal_compile.sh`, for single files.

**Budgets.** These scale with L, the project's non-blank CUDA/C++ lines:
- compiler/build calls `= min(25, 3 + ceil(L/2000))`;
- wall time `= min(480, 60 + floor(L/100))` minutes;
- tokens `= min(15M, 4M + 200·L)`.

The agent is told the call and time limits. Hitting the time or token ceiling
counts as a fail: an agent still running at its wall-time limit is stopped, and
tokens are read from the transcript afterwards.

**Scoring.** Done by the harness on Modal.
- **Builds:** CUDA with the project's own build; the port with
  `build_sycl.sh` and `SYCL_TARGET_FLAGS="-fsycl
  -fsycl-targets=nvptx64-nvidia-cuda -Xsycl-target-backend
  --offload-arch=sm_89"`. Both build on 8-CPU containers.
- **Runs:** each project's test commands, for CUDA, then the port, then CUDA
  again, in the same L4 container.
- **Pass:** every check in `set.json` holds, by type:
  - exact for integer/combinatorial results;
  - the project's own reference or validation checks;
  - numeric tolerance for floating-point outputs, as recorded per project.
- **Partial:** the port builds but not every check holds. "TU share" is the
  fraction of the port's translation units that compile on their own for the
  GPU target, reported for every port, including ports that do not build.
- **Reported per size band and per flow:** pass/partial/fail, speed vs CUDA
  (program timers, else wall time), agent wall time, tokens and compiler calls.
- **Disclosure:** per-project results may be reported after the run.
- **cu2sycl alone:** reported for reference as its per-TU compile share on
  each project.

## Amendment 7 (MCP final evaluation 3: a fresh sealed small set and large-project set; before any port of them was written)

Amendment 6's sets are now known. This evaluation draws new ones with the same
method, and adds projects that lean on CUDA libraries, where cu2sycl alone was
weakest in Amendment 5's broad run.

**Tools under test.**
- cu2sycl-mcp `677bb09`, frozen, pinned in its own checkout and environment.
  `translate_project` now returns a `hand_port` list for each refused library
  call instead of an error. The tool set is the same.
- The translator it imports is cuda-to-sycl `main` = `c1d7c43`, the merge of
  the library-coverage batch.
- `check_compile` stays blocked in the client. The `check` option of
  `translate_project` runs through `remote_cxx.py cxx`, as in Amendment 6.

**Arms.** Raw `agent`, optional `agentmcp` and translate-first `agentmcpt`.
Model, isolation rules and transcript audits are as before.
- At most 2 agents run at a time.
- The large set runs first.
- On each set the arms run one after another.

### Selection (both sets)

The rules are Amendment 6's rules 0–3, unchanged, with these additions:
- **Rule 0:** each test command takes about 5–180 s on the L4 (small programs:
  at least one command does).
- **Rule 1:** creation and first commit after 2026-06-15 were both verified.
  Every repository on Amendment 6's shortlist, and every program used in an
  earlier set, was excluded beforehand.
- **Rule 2:** the probe was rerun with seed `20261118` (56 excerpts).
- **Small set:** single programs of about 150–1,500 non-blank lines with their
  own validation (a CPU reference, an analytic answer, ctest or a PASS line).
  Trivial demos are excluded, and of near-identical repositories (one
  template) at most one is kept. HeCBench programs are not used.

**Candidates removed by each rule:**
- About 300 GitHub search hits (language CUDA, created after the cutoff,
  at least 2 stars, plus keyword searches for library users) gave 98 clones.
- 52 were examined in detail: 18 projects of up to 10k lines, 12 of 10k lines
  or more, and 22 small programs.
- **Rule 0** removed 23. Reasons: no self-validation; validation that fails
  on CUDA itself; external dependencies built from source; no build with nvcc
  12.9; mostly generated code; a Python driver; test runs under 2 s with
  duplicate coverage.
- **Rule 1** removed 8:
  - 1 with a partial HIP backend in the repository;
  - 5 derived from older public code (credits, adapted classes, ported
    techniques);
  - 1 whose first commit predates the cutoff;
  - 1 more after the probe. The prober recognised it, and a utility header
    turned out to be copied almost verbatim from an older public library.
- **Rule 2** removed none. One other excerpt reached a ratio of 0.83 without
  being recognised, so that project was kept.
- **Withdrawn:** one 108k-line candidate was admitted from the reserve to
  fill the 50k+ band, then withdrawn before sealing. Its own tests fail on
  CUDA for its main number format, so the remaining checks would cover a
  small part of the code. Its 25 builds of about 12 minutes per arm were also
  out of proportion. The 50k+ band is therefore stated as a gap, not filled.
- **Kept:** 20 public projects (11 small, 9 large).

**Synthetic projects (rule 3).** Five were written, each by a separate agent:
one large project for the 15–30k band and four small programs to bring the
small set to 15.
- Each brief named an application domain only (groundwater flow and
  contaminant transport; web-graph ranking; seismic event detection;
  particle-based fluid neighbour search; portfolio stress testing). It did not
  name libraries or API calls, and told the writer to choose APIs only by what
  the application needs.
- The writers could read only their own folder, a Modal script pattern and an
  output-format example. They could not read translator source, runtime
  headers, support tables, notes or results. A first brief for the large
  project listed API calls; it was stopped before any file was written and
  replaced.
- Each project validates against CPU references in the project (statistical
  tolerances for random-number results, so any RNG backend can pass). Each
  passed twice on an L4. They were never published or shown to the porting
  prompts.

### The sets (anonymous ids until the run is done)

**Small set `s3-01` … `s3-15`** (348–1,396 non-blank lines; 11 public, 4 synthetic).
- Flows: CMake (ctest in 7), Makefile, and single `nvcc` lines.
- Features (projects per feature): cuFFT 6, cuRAND 3, Thrust 4, CUB 4,
  cuBLAS 1, cuSPARSE 1, cuSOLVER 1, CUDA graphs 2, cooperative groups 1,
  inline PTX 1, `-rdc` 1.

**Large set `l3-01` … `l3-10`:**

| band (non-blank CUDA/C++ lines) | projects | flows and features |
|---|---|---|
| ~1–1.6k | 3 public | Makefile with CUDA graphs and Thrust; CMake with cuSPARSE/cuBLAS, graphs and ctest; CMake with cuSPARSE SpMM and ctest |
| 2.3k, 4.7k | 2 public | CMake with CUB and ctest; CMake with cuBLAS, cuSOLVER, cuFFT, cuRAND, Thrust and yaml-cpp |
| 9.6–11.1k | 3 public | CMake with 32 generated TUs, vendored inline-PTX big-number code, GMP and ctest; a Makefile CFD solver with cuBLAS and generated adjoint code, linking PETSc on the host, checked by a regression script; a Makefile SVD code with cuBLAS/cuBLASLt, cuSOLVER, cuRAND, Thrust, FP16/BF16 |
| 16.0k, 16.5k | 1 synthetic, 1 public | CMake, 77 TUs: cuFFT, cuRAND (host and device), cuBLAS, cuSPARSE, cuSOLVER, CUB, Thrust, CUDA graphs, 40 ctest tests; CMake, 41 TUs, inline PTX, CUDA graphs, fused kernels, 22 ctest tests |
| 50k+ | none | gap (see above) |

Two public projects need a one-line source fix to build with nvcc 12.9 (a
missing `;`, and a braced initializer list in a range-for). It is part of their
recorded CUDA build command, so ports see it too.

**Seal.** Names, repositories, commits (the synthetic projects' local commit
hashes), CUDA build commands, test commands, machine-readable checks,
environment, input generators and budgets are recorded in
`_private/large3/set.json`.
- `sha256` of the sorted `repo@commit` lines, each followed by a newline:
  `b324949e7c910dc04d648f09afb4ebb23f5987af544f233db82ac5b482fce2e2`.
- `sha256(set.json)`: `ff4ccbbd61aee57f7cbfb93c0be481c49c5b5b8d421f7cbf7d39ade5bee53913`.

These projects are kept out of the bug-hunting tracks and out of everything
sent to the compiler work until the run is reported.

### Prompt and budgets

Both sets use `PROMPT_LARGE.md`, so small programs are now ported as projects,
with `build_sycl.sh`. One sentence is added after "neither is oneMKL": "Host
(non-CUDA) system libraries are installed as for the CUDA build: yaml-cpp,
GoogleTest, GMP, PETSc (with OpenMPI) and NumPy."
- The agents' remote build helper is a separate deployment of
  `compile_modal.py` with those host libraries. It matches the scoring image
  apart from the CUDA toolkit.
- The budget formulas are unchanged and apply to both sets, with L the
  project's non-blank CUDA/C++ lines:
  - compiler/build calls `= min(25, 3 + ceil(L/2000))`;
  - wall time `= min(480, 60 + floor(L/100))` minutes;
  - tokens `= min(15M, 4M + 200·L)`.
- That gives 4 calls and 63–70 minutes for the small programs, and 4–12 calls
  and 70–225 minutes for the large ones.

### Scoring

Scoring is Amendment 6's harness (`large_score.py`, `large_modal.py`): the
same build and run stages, TU share and pass/partial/fail definitions, and the
same CUDA, port, CUDA order on one L4. Changes:
- **Checks are data, not code.** Each project's `checks2` in `set.json`
  lists required and forbidden substrings, line counts, numbers (exact,
  tolerance, bounds, or within a tolerance of CUDA run 1) and output files.
  `prep` commands generate fixed inputs once in the CUDA tree (copied into
  every port tree). An `env` field gives a test environment (for example
  OpenMPI's run-as-root switches for the PETSc project, and a per-run work
  directory). Amendment 6's per-id checks are unchanged.
- **Exec bits.** Files starting with `#!` get their executable bit back in
  every tree before building, because the Volume upload drops file modes.
  This applies equally to CUDA and all arms.
- **Line endings.** Sources are exported from the pinned commits without
  line-ending conversion.
- **CUDA-only validation before sealing:** all 25 CUDA builds succeed, and
  all 25 projects pass every check in both CUDA runs on the L4.
- **Reported per set and per arm:** pass/partial/fail, geometric-mean speed vs
  CUDA over passing ports, agent wall time, tokens and compiler calls,
  cu2sycl's per-TU compile share, and transcript-audit flags (leaks or hints
  outside the allowed inputs). Per-project results may be disclosed after the
  run.

## Amendment 8 (MCP final evaluation 4: fresh sealed small and large sets; before any port of them was written)

Amendment 7's sets are now disclosed. This evaluation draws new ones with the
same method, to test the tools after the changes made since then.

**Tools under test.**
- cu2sycl-mcp `cb18f59`, frozen, pinned in its own checkout and environment.
  Changes since `677bb09`:
  - the build command it returns keeps the project's host flags and OpenMP;
  - it warns when library calls fall back to the host;
  - its guide and server instructions say to call `translate_project` first,
    for a port of any size.

  The tool set is the same.
- The translator it imports is cuda-to-sycl `main` = `0001ee6` (device
  cuSOLVER, host-flag preservation, harness fixes).
- `check_compile` stays blocked in the client. The `check` option of
  `translate_project` runs through `remote_cxx.py cxx`, as in Amendment 7.

**Arms.** Raw `agent`, optional `agentmcp` and translate-first `agentmcpt`.
Model, isolation rules and transcript audits are as before.
- At most 2 agents run at a time.
- Agents are told not to start sub-agents.
- The large set runs first.
- On each set the arms run one after another.
- Agent inputs are staged outside the system temp folder, after a temp
  cleanup in Amendment 7 deleted staged inputs mid-run.

### Selection (both sets)

The rules are Amendment 7's, unchanged except where stated:
- **Rule 1:** creation and first commit after 2026-06-15 are both
  verified. Every repository used in or examined for an earlier set was
  excluded beforehand.
- **Rule 2:** the probe was rerun with seed `20261119` (43 excerpts).
  Vendored third-party directories are now skipped when excerpts are drawn.
- **Rule 0, runtime floor (changed):** some small programs and two large
  projects take only about 1–5 s and have no input-size option. Every
  candidate pool at that size was exhausted, so the floor is lowered: four
  small programs and two large projects keep commands of 0.3–5 s. Speed ratios for these programs carry
  more noise; every arm runs the same programs.

**Candidates removed by each rule:**
- Sources: the unexamined clones from Amendment 7's search, plus a fresh
  search of GitHub (language CUDA, created after the cutoff, keyword
  variants for libraries and application domains).
- About 88 were examined in detail: about 50 for the large set and 38 small.
- **Rule 0** removed most of them. Reasons: no fixed self-check; PyTorch,
  Python, ROS or OpenGL drivers; dataset downloads; Windows-only builds;
  libraries built from source; random output; trivial demos; runtimes far
  outside the window.
- **Rule 1** removed:
  - 6 with a SYCL, HIP or OpenCL port, 5 of them inside the repository;
  - about 13 derived from older public code (engine or library forks,
    vendored libraries, an older public version of the same simulator, a
    tutorial lineage), or with a first commit before the cutoff;
  - 1 copy of another candidate.
- **Rule 2** removed none: no excerpt was recognised, and the highest ratio
  was 0.71.
- Two key-recovery tools aimed at hardware wallets were excluded as
  unsuitable content.
- **Weak programs:** three small programs were kept by the vetting but
  dropped before sealing:
  - one prints FAILED on its largest benchmark and overlaps another kept
    program;
  - one has no pass line;
  - one is a course assignment whose CPU part comes from the instructor.
- **Kept:** 20 public projects (11 small, 9 large).

**Synthetic projects (rule 3).** Five were written: one 9–12k-line project
for the band no public project filled, and four small programs to bring the
small set to 15. Two writer agents wrote them: one wrote the large project,
the other the four small programs.
- Each brief named an application domain only:
  - power-grid operations: power flow, state estimation, contingency
    screening, reliability;
  - pulsar search;
  - hyperspectral unmixing;
  - genomic k-mer spectra and read deduplication;
  - truss modal analysis.

  The briefs did not name libraries or API calls; the writers chose APIs by
  what the application needs.
- The writers could read only their own folder, a Modal script pattern and
  one output-format example. They could not read translator source, runtime
  headers, support tables, notes or results.
- Each project validates against CPU references in the project, with
  statistical tolerances for random-number results. Each passed twice on an
  L4. They are never published or shown to the porting prompts.

### The sets (anonymous ids until the run is done)

**Small set `s4-01` … `s4-15`** (275–1,568 non-blank lines; 11 public, 4 synthetic).
- Flows: CMake (ctest in 3), Makefile, build script, and single `nvcc` lines.
- Features (projects per feature): CUB 3, cuBLAS 2, cuSOLVER 2, cuSPARSE 2, Thrust 2, cuFFT 1, inline PTX (`mma.sync`) 1, host OpenMP 1, counter-based RNG 1; seven programs use none of these.

**Large set `l4-01` … `l4-10`:**

| band (non-blank CUDA/C++ lines) | projects | flows and features |
|---|---|---|
| ~1–1.2k | 4 public | Makefiles: a Python regression driver; cuBLAS and WMMA; elliptic-curve arithmetic checked against a Python reference; a single-thread emulator checked against the CPU build of the same file |
| 2.3k, 4.0k | 2 public | build script with host threads overlapping the GPU; CMake with ctest |
| 7.4k, 9.9k | 1 public, 1 synthetic | a 28-TU Makefile solver with fast-math, checked against its serial CPU solvers; CMake with 55 TUs and ctest: cuSPARSE (with ILU/IC), cuBLAS, cuRAND, Thrust, CUB |
| 14.1k, 21.6k | 2 public | CMake with cuBLAS, cuSPARSE, cuRAND and fixed public input files; CMake with 316 ctest tests, cuBLAS, cuSPARSE, CUB, C++20 |
| 50k+ | none | gap: no candidate passed rules 0 and 1 |

**Seal.** Names, repositories, commits (the synthetic projects' local commit
hashes), CUDA build commands, test commands, machine-readable checks,
environment, input generators and budgets are recorded in
`_private/large4/set.json`.
- `sha256` of the sorted `repo@commit` lines, each followed by a newline:
  `05ece9790148002d5e7be44c525558eddb79e6f133eefd8439d84d66dc14e09e`.
- `sha256(set.json)`: `42fc1ec74c078096997b308def90ab84bbb822d2ca876f3b81a36c41f76ce2f0`.

These projects are kept out of the bug-hunting tracks and out of everything
sent to the compiler work until the run is reported.

### Prompt and budgets

Both sets use `PROMPT_LARGE.md` as in Amendment 7. The host-library sentence
lists the libraries of this set's CUDA builds: GoogleTest, GMP, primesieve, OpenSSL, zlib, zstd, OpenMP, NumPy and the coincurve Python package.
- The agents' remote build helper is a separate deployment of
  `compile_modal.py` with those host libraries. It matches the scoring image
  apart from the CUDA toolkit.
- Budget formulas are unchanged, with L the project's non-blank CUDA/C++
  lines:
  - compiler/build calls `= min(25, 3 + ceil(L/2000))`;
  - wall time `= min(480, 60 + floor(L/100))` minutes;
  - tokens `= min(15M, 4M + 200·L)`.

### Scoring

Scoring is Amendment 7's harness (`large_score.py`, `large_modal.py`), with
the same stages, checks-as-data, the CUDA, port, CUDA order on one L4, and the
same pass/partial/fail definitions. The scoring image adds the host
libraries above.
- **CUDA-only validation before sealing:** all 25 CUDA builds succeed, and all
  25 projects pass every check in both CUDA runs on the L4. This took one full
  round and two partial rounds of 4 projects each: one check text, one input
  size, and the two harness fixes above.
- **Reported per set and per arm:**
  - pass/partial/fail;
  - the geometric-mean speed vs CUDA over each arm's passing ports;
  - the same geomean over the programs every arm passes;
  - agent wall time, tokens and compiler calls;
  - cu2sycl's per-TU compile share;
  - transcript-audit flags.

  Per-project results may be disclosed after the run.
