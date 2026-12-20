# cu2sycl

Translates CUDA C++ into SYCL 2020, so the same code runs on Intel, NVIDIA and other SYCL devices.

On fresh GitHub CUDA programs it was never tuned on, its output matches CUDA's on **77 to 81 of every 100**.
Intel's SYCLomatic gets 49 to 61 of the same programs right.

![The same 3D chip drawn twice, by the CUDA build on the left and by cu2sycl's SYCL build on the right](docs/images/chip.webp)

*Left: a CUDA renderer, built with nvcc. Right: the same file through cu2sycl, with no edits. Both ran on one NVIDIA L4, and
97.8% of the pixels are identical, 99.9% within 8 of 255 levels ([source](examples/chip)).*

It is pure Python with no dependencies, and it needs no CUDA headers and no Clang to translate. Formatting and
comments survive, and the output is plain SYCL plus a small header-only runtime.

```cpp
// CUDA
__global__ void saxpy(int n, float a, const float *x, float *y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a * x[i] + y[i];
}

saxpy<<<(n + 255) / 256, 256>>>(n, 2.0f, x, y);
```

```cpp
// cu2sycl output
__attribute__((always_inline)) void saxpy(int n, float a, const float *x, float *y, const sycl::nd_item<1>& item) {
  int i = unsigned(item.get_global_id(0));
  if (i < n) y[i] = a * x[i] + y[i];
}

cu2sycl::launch(q,
    sycl::nd_range<1>(sycl::range<1>((n + 255) / 256) * 256, sycl::range<1>(256)),
    [=](sycl::nd_item<1> item) {
        [[clang::always_inline]] saxpy(n, 2.0f, x, y, item);
    });
```

It comes with an [MCP server](#port-with-an-ai-agent), so an AI coding agent can do the port and fix what is left.

## Results

Three batches of 100 public GitHub CUDA programs, sealed before translation. Both tools' output is built unedited with
the same DPC++ and run next to CUDA on one NVIDIA L4. A program counts only if every stable result line matches CUDA's.

| Batch 1 / 2 / 3 | cu2sycl | SYCLomatic |
|---|---:|---:|
| Output matches CUDA, of 100 | **77 / 81 / 80** | 59 / 49 / 61 |
| Builds at all, of 100 | **86 / 91 / 92** | 71 / 63 / 77 |
| Only this tool gets it right | **18 / 32 / 24** | 0 / 0 / 5 |
| Speed against CUDA on its own matches, geomean | **0.87x / 0.91x / 0.84x** | 0.71x / 0.77x / 0.82x |

The median speed is 0.96x to 1.00x of CUDA for cu2sycl and 0.98x to 0.99x for SYCLomatic. Each batch is shown at its
first score, before any development that could have seen it
([batch 1](bench/results/holdout_audit.md), [batches 2 and 3](bench/results/holdout_rolling.md)).

Code it was developed against, so read these as its best case:

| On one NVIDIA L4 | Correct | Speed against CUDA, geomean |
|---|---:|---:|
| LLM inference kernels from vLLM, FlashInfer, FlashAttention and others, in 23 test programs ([llmk](bench/results/llmk.md)) | 185 of 185 cases | 0.99x device time |
| HeCBench ([hecbench](bench/results/hecbench.md)) | 169 of 183 programs, the same count as CUDA | 1.00x on the 158 that every version passes |
| llama.cpp's CUDA backend ([ggml](bench/results/ggml_gap.md)) | 20,539 of 20,539 backend op tests | 0.95x prompt processing |

On those 158 HeCBench programs, HeCBench's own hand-written SYCL runs at 0.90x.

## Where it falls short

- **Whole projects are hit and miss.** In a pre-registered test on 8 open-source CUDA repositories, none built. After
  we tuned on those same 8, 3 build and run their tests: libSGM and mcx pass all of them, and GPUJPEG passes 3 of 4
  ([real projects](bench/results/real_projects.md)).
- **Held-out programs are mostly small,** about 150 lines at the median. Their speed is mostly wall time, which includes
  SYCL start-up, and that pulls the geomean down.
- **It is not tuned for Intel GPUs.** On an Intel Arc B390, llama.cpp's hand-written SYCL backend is faster than our
  translation of its CUDA backend, which reaches 0.79x to 0.90x of it ([Intel Arc](bench/results/intel_arc.md)).
- **Not supported:** launching kernels from device code, recursion in device code, grid-wide cooperative-group sync,
  the CUDA driver API, surfaces, CUDA graphs that edit nodes, and cuDNN, NCCL, cuTENSOR, NVRTC, NPP, nvJPEG, cuFile,
  NVML and sparse cuSOLVER.
- **CUDA libraries are covered in part.** A missing function shows up as a compile error.
- **Inline PTX builds only for NVIDIA.**

## Install

Needs Python 3.10 or newer.

```bash
pip install git+https://github.com/magni-hq/cuda-to-sycl
```

To build the output you also need a SYCL compiler: Intel oneAPI DPC++ (`icpx`) for Intel GPUs and CPUs, or open-source
[DPC++](https://github.com/intel/llvm) with its CUDA backend, plus a CUDA toolkit, for NVIDIA GPUs.

## Translate and build

```bash
cu2sycl my_cuda_project/ -o sycl_out --report report.json
```

Give it the whole project in one call, so it can follow code across files. Anything it can't translate is printed, left
as a comment in the code and written to `report.json`. Then build:

```bash
# Intel GPU or CPU
icpx -fsycl -O3 -I sycl_out/include sycl_out/*.cpp -o app

# NVIDIA GPU (open-source DPC++)
clang++ -fsycl -fsycl-targets=nvptx64-nvidia-cuda \
        -Xsycl-target-backend=nvptx64-nvidia-cuda --offload-arch=sm_89 \
        -O3 -I sycl_out/include sycl_out/*.cpp -o app
```

### Projects with CMake or Make

Leave the build files alone and swap the compilers. `cu2sycl-cc` takes nvcc command lines and `cu2sycl-cxx` takes g++
command lines. They translate the project once, cache it, and compile with the SYCL compiler. Tested on Linux.

```bash
cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=$(cu2sycl-cc --cmake-toolchain) \
      -DCU2SYCL_TARGET=nvptx64-nvidia-cuda -DCU2SYCL_OFFLOAD_ARCH=sm_89   # leave both out for Intel
cmake --build build

make NVCC=cu2sycl-cc CXX=cu2sycl-cxx CUDA_PATH=$(cu2sycl-cc --print-toolkit)
```

All flags, environment variables and notes per target are in [docs/usage.md](docs/usage.md).

## Port with an AI agent

[cu2sycl-mcp](https://github.com/magni-hq/cu2sycl-mcp) gives an AI coding agent cu2sycl as a tool. For Claude Code:

```bash
pip install git+https://github.com/magni-hq/cuda-to-sycl git+https://github.com/magni-hq/cu2sycl-mcp
claude mcp add cu2sycl -- cu2sycl-mcp
```

We had agents (Claude Code with Opus 5.5) port 10 sealed projects of 1,000 to 22,000 lines, then built every port and
ran it next to CUDA:

| 10 large projects | Agent alone | With cu2sycl-mcp | Told to translate first |
|---|---:|---:|---:|
| Ports that match CUDA | 8 | **10** | 9 |
| Speed against CUDA, geomean of its passes | 0.89x | **1.13x** | 1.10x |
| Agent time, median | 7.3 min | 7.2 min | **4.8 min** |
| Tokens, median | 176k | 129k | **127k** |

On 15 smaller programs all three got everything right. Ten projects is a small set, so take this as a sign, not proof
([agent porting](bench/results/agentport.md), "Final evaluation 4").

## What it covers

- **Kernels:** thread indexing with CUDA's 32-bit wraparound, static and dynamic `__shared__` memory, `__constant__` and
  `__device__` globals, templates and helpers across files, atomics, warp shuffles and votes, cooperative groups,
  `__launch_bounds__` and inline PTX.
- **Host:** streams, events, device, host and managed memory, 2-D copies, symbols, device queries and captured CUDA
  graphs.
- **Libraries,** as header-only replacements in plain SYCL: cuBLAS and cuBLASLt, cuFFT, cuRAND, cuSPARSE, dense
  cuSOLVER, Thrust, CUB, libcu++, texture objects, fp16, bf16 and fp8 types, WMMA, cuComplex and NVTX.

By default it keeps CUDA's exact behaviour in corner cases, and flags switch to faster raw SYCL. The design and the full
library table are in [docs/DESIGN.md](docs/DESIGN.md).

## Tests and benchmarks

```bash
pip install -e .[test]
CU2SYCL_SKIP_WSL=1 python -m pytest -q tests -k "not wsl"
```

That runs the pure-Python tests. The full suite also compiles and runs the CUDA programs in `tests/programs/`. Run it on
[Modal](https://modal.com) with `python -m modal run tools/modal_tests.py` for CPU and
`python -m modal run tools/modal_gpu_programs.py` for an NVIDIA GPU.

Every result, with a glossary, is indexed in [bench/results](bench/results/README.md), and
[bench/README.md](bench/README.md) shows how to rerun the benchmarks.

## License

[Apache-2.0](LICENSE). Some benchmark ports derive from other projects and keep their licenses, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Not affiliated with NVIDIA or Intel.
