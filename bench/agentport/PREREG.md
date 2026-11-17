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
