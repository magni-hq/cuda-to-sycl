"""Build glue must not pass clang's -fgpu-flush-denormals-to-zero.

It is not nvcc's --ftz=true: nvcc flushes only float denormals, while on NVPTX
the clang flag also puts .ftz on f16 arithmetic and f16->f32 conversions
(mul.ftz.f16x2, cvt.ftz.f32.f16).  Real quantized LLM weights store subnormal
fp16 block scales, so it silently breaks them: Llama-3.1-8B Q4_K_M had a
perplexity of 1.2e6 instead of 7.3 (bench/results/ggml_gap.md).  Random test
data never has subnormal scales, so this check guards the flag itself.
"""
from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
FLAG = "-fgpu-flush-denormals-to-zero"
GLUE = ("*.py", "*.sh", "*.json", "*.cmake", "CMakeLists.txt", "Makefile", "*.mk", "*.toml", "*.yaml", "*.yml")
SKIP_DIRS = {".git", "_work", "_build", "__pycache__", "results", "node_modules"}


def _code_lines(path: pathlib.Path):
    for n, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        s = line.strip()
        if s.startswith(("#", "//", "*", '"""')):
            continue                                  # comments explaining why the flag is gone
        yield n, line


def test_no_fp16_flushing_flag_in_build_glue():
    hits = []
    for pat in GLUE:
        for p in ROOT.rglob(pat):
            if any(part in SKIP_DIRS or part.startswith("_work") for part in p.relative_to(ROOT).parts):
                continue
            if p.name == "test_build_flags.py":
                continue
            for n, line in _code_lines(p):
                if FLAG in line and not re.search(r"\bNo -fgpu-flush|[Dd]o not add -fgpu-flush|not nvcc|zeroed|left out", line):
                    hits.append(f"{p.relative_to(ROOT)}:{n}: {line.strip()[:120]}")
    assert not hits, "build glue passes " + FLAG + " (flushes fp16 subnormals on NVPTX):\n" + "\n".join(hits)
