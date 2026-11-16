# Benchmarks

`bench/kernels/` holds 12 CUDA programs (listed in `kernels/manifest.json`), each with an
expert hand-written SYCL reference (`<name>.sycl.cpp`). Every program self-checks and prints

```
RESULT <name> PASS            (or: RESULT <name> FAIL <detail>; exit code 0 iff PASS)
TIME_MS <name> <median_ms>    (median of 10 timed iterations after 2 warm-ups)
```

and takes an optional integer `[scale]` problem-size multiplier.

## Running

```bash
# Local: WSL Ubuntu-24.04 toolchain from tools/setup_wsl.sh, OpenCL CPU device (no `cuda` variant)
python bench/harness/bench.py --backend local

# NVIDIA GPU on Modal (default L4; CU2SYCL_MODAL_GPU=A10G etc. to change). Needs `pip install modal`
# and `modal token new` once.
python bench/harness/bench.py --backend modal

# Subsets / options
python bench/harness/bench.py --backend local --kernels vector_add,scan --variants cu2sycl,handwritten --repeats 5
python bench/harness/bench.py --backend local --report-only      # re-render the markdown from the JSON
```

Options: `--kernels a,b`, `--variants v1,v2`, `--repeats N` (process runs per job, default 3),
`--scale N` (override; local default is the manifest's `local_scale`, else 1), `--jobs N`
(parallel builds; local 4, modal 6), `--run-timeout S` (per program run, default 120),
`--json PATH`, `--markdown PATH`.

Outputs: `bench/results/<backend>.json` (every record: translation, build command / first error /
log tail, each run's output) and `bench/results/<backend>.md` (summary, TIME_MS matrix,
per-kernel details). Work dirs: `bench/out/<backend>/<variant>/<kernel>/` (git-ignored).

## Variants

| variant | source | build |
|---|---|---|
| `cuda` | original `.cu` (Modal only) | `nvcc -O3 -std=c++17 -arch=sm_$CU2SYCL_SM` |
| `cu2sycl` | `python -m cu2sycl <file.cu> -q --no-runtime --report` | `clang++ -fsycl -O3 -std=c++17 -I<runtime>` |
| `cu2sycl-fast` | as above + `--warp fast --index-type native` (ablation) | same |
| `syclomatic` | `c2s --cuda-include-path=<cuda>/include --out-root=c2s_out <file.cu>`, unmodified | `clang++ -fsycl -O3 -std=c++17 -I$DPCT_INC -Wno-deprecated-declarations` |
| `handwritten` | `<name>.sycl.cpp` | `clang++ -fsycl -O3 -std=c++17` |

On Modal every SYCL build adds `$SYCL_CUDA_FLAGS` (`-fsycl-targets=nvptx64-nvidia-cuda
--cuda-path=/usr/local/cuda -Xsycl-target-backend --offload-arch=sm_<cc>`); locally DPC++ builds the
default `spir64` image, JIT-compiled by the OpenCL CPU runtime at the first launch (covered by the
programs' warm-up iterations).

## Metrics

- **translate s**: wall time of the translator process. cu2sycl runs on the host (Python
  subprocess, so it includes interpreter start-up, ~0.2 s); c2s runs on the build machine (WSL or
  the Modal container). The cu2sycl report's internal time is also kept in the JSON (`internal_s`).
- **diags**: cu2sycl = number of entries in its `--report` JSON; c2s = number of `DPCT1xxx`
  warnings in the migrated file.
- **compiles**: out of the box, no edits; the first `error` line of the build log is recorded.
- **PASS**: every repeat exited 0 and printed `RESULT ... PASS` (a failing run stops the repeats).
- **TIME_MS**: median over `--repeats` separate process runs of the program's own in-program median.
  Runs are sequential (builds are parallel), ordered kernel by kernel.
- **speedup vs X** = `t(X) / t(variant)`; summary geomeans are over kernels where both pass.
- **LOC** (non-blank, non-comment lines of the generated source file; helper headers not counted),
  **helper refs** (`dpct::` / `cu2sycl::` tokens) and **helper #includes** (`#include <dpct/...>` /
  `"cu2sycl/..."`).

## Harness layout

- `harness/bench.py` — driver: stages job dirs, translates with cu2sycl, dispatches the batch, writes reports.
- `harness/run_all.sh` — builds all jobs in parallel (`xargs -P`), then runs them sequentially, then collects.
- `harness/runner.sh` — one job: c2s migration (syclomatic), compile, `REPEATS` runs with a timeout.
- `harness/collect.py` — turns the per-job files into JSON (also computes code metrics).
- `harness/modal_app.py` — Modal image (CUDA 12.9 + DPC++ 7.2 with the CUDA adapter + SYCLomatic) and
  `run_job`; the modal backend ships every job (sources, cu2sycl output, runtime header snapshot) in a
  single `run_job` call, so one container builds and runs everything.

The runtime header (`src/cu2sycl/runtime`) is snapshotted into `bench/out/<backend>/_runtime` at the
start of a run, so a run is consistent even if the translator changes meanwhile.
