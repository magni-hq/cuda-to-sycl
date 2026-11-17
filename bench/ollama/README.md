# Ollama on cu2sycl's translated ggml-cuda

Ollama `v0.40.16` (`d63b702609`) no longer vendors ggml: it builds llama.cpp at
its pin `LLAMA_CPP_VERSION` = `b12177` (`6c01da6278`) as `llama-server`, with a
compat patch that touches only `src/llama-model-loader.cpp` and
`tools/mtmd/clip.cpp`. The CUDA backend is therefore upstream `ggml-cuda` at
`b12177` (about ten days older than the `c7518dbec5` tree in `bench/ggml`),
built with `GGML_BACKEND_DL=ON` into `lib/ollama/cuda_v12/libggml-cuda.so`. The
Go server passes that file to `llama-server` through `GGML_BACKEND_PATH`.

This benchmark translates `ggml/src/ggml-cuda` at `b12177` with cu2sycl and
builds it with DPC++ (`bench/ggml/backend/CMakeLists.txt`) against Ollama's own
`libggml-base.so`. The result replaces `cuda_v12/libggml-cuda.so` in an
otherwise stock Ollama install. `ollama serve` then runs on an L4 with each
backend in the same container.

## Commands

```bash
git clone --depth 1 --branch b12177 https://github.com/ggml-org/llama.cpp ../llamacpp-src/llama.cpp-b12177
python bench/ggml/ggml.py coverage --llama ../llamacpp-src/llama.cpp-b12177 --work bench/ollama/_work
python -m modal run bench/ollama/ollama_modal.py::build_ollama    # CPU: Ollama + nvcc backends + model pull
python -m modal run bench/ollama/ollama_modal.py::build_cu2sycl   # CPU: translated ggml-cuda (DPC++)
python -m modal run bench/ollama/ollama_modal.py::run             # L4: ollama serve per backend
```

`build_ollama` clones the tag inside the container, checks the commit, and runs
Ollama's superbuild (`-DOLLAMA_LLAMA_BACKENDS=cuda_v12
-DCMAKE_CUDA_ARCHITECTURES=89-real`). That builds the Go binary, the CPU
`llama-server` with all CPU variants, and the nvcc CUDA backend. It also builds
a second nvcc `ggml-cuda` with the translation's options (`GGML_CUDA_GRAPHS=OFF`,
`GGML_CUDA_NO_VMM=ON`) from the same patched tree; the translated build takes
its compile definitions. Last, it pulls `qwen2.5:0.5b` (Q4_K_M, 494M
parameters).

Build outputs live on the Modal Volume `cu2sycl-ollama-build`. Remove it with
`modal volume delete cu2sycl-ollama-build`.

`run` starts `ollama serve` once per backend and uses the HTTP API on each:

* A warm-up request (model load).
* Three greedy `/api/generate` calls, 128 tokens each, on "Why is the sky
  blue? Answer in two sentences." This gives the eval rate.
* Three ~800-token prompts with distinct first tokens, so there is no
  prompt-cache reuse. This gives the prompt eval rate.
* One `/api/chat` call and one `ollama run --verbose` call.
* `/api/ps` (VRAM share).

The rates are `eval_count / eval_duration` and `prompt_eval_count /
prompt_eval_duration` from the API responses. Full output goes to
`_work/run.json`, the summary to `bench/results/ollama.json`.

## GPU discovery

Ollama spawns `llama-server` to list devices, probes the CUDA driver
directly, and merges the two by PCI id. It drops a CUDA device whose
driver-reported compute capability is not in the backend's `system_info`
`ARCHS` list.

The translation is made at `__CUDA_ARCH__` level 720 (no tensor-core paths) and
compiled to sm_89 code. Its runtime reports compute capability 7.2, so ggml's
host dispatch matches the device code. With the translator's default
`__CUDA_ARCH_LIST__` (720), Ollama would skip the L4 (8.9) and fall back to
the CPU. The build therefore defines `__CUDA_ARCH_LIST__=720,890`:

* ggml still picks the 7.2 paths, because `ggml_cuda_highest_compiled_arch(720)`
  is 720.
* `ARCHS = 720,890` names the sm_89 code the module really contains.

Device name, total and free memory, and the PCI bus id come from the SYCL
device (`cu2sycl::device_properties`, `mem_get_info`,
`device_pci_bus_id`). They match the driver probe, so the two device records
merge into one.

## Results (NVIDIA L4)

One L4 container (driver 610.57) runs all three backends one after another,
with the same Ollama binary, `llama-server`, CPU backends and model. All
layers are offloaded in each case (`size_vram` = `size`, 483.6 MB), and Ollama
lists the device as `library=CUDA compute=8.9 pci_id=0000:00:07.0` for every
backend. The rates are medians of three requests:

* eval: 256 greedy tokens of "Write a detailed, multi-paragraph essay on the
  history of the printing press."
* prompt eval: 871-token prompts.

| backend | `libggml-cuda.so` | eval t/s | prompt eval t/s |
|---|---|---|---|
| `cuda` | stock Ollama build (nvcc, CUDA graphs, VMM) | 296.4 | 25,637 |
| `cuda-matched` | nvcc, `GGML_CUDA_GRAPHS=OFF`, `GGML_CUDA_NO_VMM=ON` | 250.1 | 29,879 |
| `cu2sycl` | cu2sycl translation, DPC++ 7.2, sm_89 | 228.0 | 3,350 |

So the translated backend's generation speed is 0.91x nvcc with the same
options and 0.77x stock Ollama (which uses CUDA graphs). Prompt processing is
0.11x, because the translation has no tensor-core paths yet (`__CUDA_ARCH__`
720: dp4a MMQ, and the cuBLAS shim's portable GEMM).

Answers, greedy (`temperature 0`, `seed 42`):

* "Why is the sky blue? Answer in two sentences." gives the same text on all
  three backends: "The sky appears blue because it is composed of various
  colors of light that scatter and reflect off the Earth's surface."
* `/api/chat` "What is the capital of France?" gives "The capital of France is
  Paris." on all three.
* The 256-token essay is identical between the two nvcc builds. The
  translation matches them for the first 388 characters, then diverges into
  different but coherent text (different kernels, different float rounding).

`ollama run --verbose` works with each backend. No errors or crashes appear in
the server logs, including model unload and server shutdown (with the cuBLAS
teardown fix `a3d6080`).

Throughput differs between Modal L4 hosts: the same three builds measured
310–341 (stock) / 248–303 (matched) / 251–284 (cu2sycl) eval t/s on two
earlier containers, with the 24-token sky answer. Compare backends only within
one run.

## Remaining gaps

* Prompt processing: tensor-core MMA paths (mma.sync / ldmatrix PTX) and a fast
  GEMM in place of the portable cuBLAS shim.
* CUDA graphs and VMM are not translated. Graphs are worth about 15% of
  generation speed on this model: stock vs matched nvcc.
* The arch list is a build-time choice (`ARCH_LIST` in `ollama_modal.py`). The
  translator cannot know the `--offload-arch` the module is compiled for.
