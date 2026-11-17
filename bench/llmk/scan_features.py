"""Count CUDA features per pinned source tree (input for bench/llmk/catalog.md).

    python bench/llmk/scan_features.py [repo ...]   # clones under $LLMK_SRC

Counts files that use each feature, over .cu/.cuh/.h/.hpp/.inl files.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llmk import SRC  # noqa: E402

FEATURES = {
    "mma.sync": r"mma\.sync",
    "ldmatrix": r"ldmatrix",
    "cp.async": r"cp\.async(?!\.bulk)|__pipeline_memcpy_async|cuda::memcpy_async",
    "wmma": r"nvcuda::wmma|wmma::",
    "inline asm": r"\basm\s*(volatile\s*)?\(",
    "cutlass": r"#include\s*[<\"]cutlass/",
    "cute": r"#include\s*[<\"]cute/",
    "cub": r"#include\s*[<\"](cub/|hipcub)",
    "coop groups": r"cooperative_groups",
    "wgmma (sm90)": r"wgmma",
    "TMA (sm90)": r"cp\.async\.bulk|cuTensorMap|CUtensorMap",
    "tcgen05 (sm100)": r"tcgen05",
    "fp8": r"__nv_fp8|e4m3",
    "bf16": r"__nv_bfloat16|bfloat16",
    "torch ext": r"#include\s*[<\"](torch/|ATen/|c10/)",
}
EXTS = {".cu", ".cuh", ".h", ".hpp", ".inl"}


def scan(root: Path) -> tuple[int, dict[str, int]]:
    files = [p for p in root.rglob("*") if p.suffix in EXTS and p.is_file() and ".git" not in p.parts]
    cnt = dict.fromkeys(FEATURES, 0)
    for p in files:
        try:
            t = p.read_text(errors="replace")
        except OSError:
            continue
        for k, rx in FEATURES.items():
            if re.search(rx, t):
                cnt[k] += 1
    return len(files), cnt


def main():
    repos = sys.argv[1:] or sorted(p.name for p in SRC.iterdir() if (p / ".git").exists())
    print("| repo | files | " + " | ".join(FEATURES) + " |")
    print("|---|---:|" + "---:|" * len(FEATURES))
    for r in repos:
        n, c = scan(SRC / r)
        print(f"| {r} | {n} | " + " | ".join(str(c[k]) for k in FEATURES) + " |")


if __name__ == "__main__":
    main()
