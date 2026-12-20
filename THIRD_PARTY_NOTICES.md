# Third-party notices

cu2sycl itself (`src/`, `tests/`, `tools/`, `docs/`) is under the [Apache-2.0 license](LICENSE). It contains no NVIDIA
or Intel source code.

The benchmarks mostly download other projects' code when they run. The parts kept in this repository are below, under
their own licenses.

## `bench/agentport/ports/`

SYCL ports, written by AI agents for a benchmark, of programs from [HeCBench](https://github.com/zjin-lcf/HeCBench),
which is under the BSD 3-Clause license ([text](bench/agentport/ports/LICENSE)). Some programs come from other projects:

| Port | Origin | License |
|---|---|---|
| `atomicReduction`, `shuffle` | Advanced Micro Devices | MIT, in the source files |
| `bh` | ECL-BH, Texas State University | BSD 3-Clause, in the source file |
| `bincount` | PyTorch | [BSD 3-Clause](bench/agentport/ports/bincount/LICENSE) |
| `bn` | see its license file | [Apache-2.0](bench/agentport/ports/bn/LICENSE) |
| `concurrentKernels`, `overlap` | NVIDIA CUDA samples | BSD 3-Clause, as in the source files |
| `histogram` | NVIDIA, Duane Merrill, and the Mersenne Twister by Makoto Matsumoto and Takuji Nishimura | BSD 3-Clause, in the source files |
| `is` | GMAP, NAS Parallel Benchmarks | [MIT](bench/agentport/ports/is/LICENSE) |
| `jacobi` | NVIDIA | Apache-2.0, in the source file |
| `keccaktreehash` | Guillaume Sevestre | Public domain |
| `marchingCubes` | LRLVEC | [MIT](bench/agentport/ports/marchingCubes/LICENSE) |
| `nbnxm` | [GROMACS](https://www.gromacs.org) | [LGPL 2.1 or later](bench/agentport/ports/nbnxm/COPYING), see [COPYRIGHT](bench/agentport/ports/nbnxm/COPYRIGHT) |
| `qem` | Zawar Qureshi | [MIT](bench/agentport/ports/qem/LICENSE) |
| `quicksort` | Intel | BSD 3-Clause, in the source files |
| `stencil3d` | Lawrence Livermore National Security | [MIT](bench/agentport/ports/stencil3d/LICENSE) |
| `wedford` | NVIDIA Apex | [BSD 3-Clause](bench/agentport/ports/wedford/LICENSE) |

## `bench/llmk/`

The drivers reproduce the launch settings of the LLM projects they test, and a few short host functions from them, such
as FlashAttention's split heuristic and Apex's layer-norm definition. The projects, their pinned commits and their
licenses are listed in [sources.json](bench/llmk/sources.json).
