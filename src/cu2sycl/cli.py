"""Command-line driver:  cu2sycl [options] <files or dirs> -o <outdir>"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from . import __version__
from .analysis import Options
from .translate import translate_sources

CUDA_EXTS = {".cu", ".cuh"}
CXX_EXTS = {".h", ".hpp", ".hh", ".cpp", ".cc", ".cxx", ".inl"}
RUNTIME_DIR = Path(__file__).parent / "runtime"


def _c_uses_cuda(p: Path) -> bool:
    """A C source that calls the CUDA runtime (Rodinia, Parboil): translated, as C++."""
    try:
        t = p.read_text(encoding="utf-8-sig", errors="surrogateescape")
    except OSError:
        return False
    return __import__("re").search(r"\bcuda[A-Z]\w*\s*\(|cuda_runtime|<cuda\.h>", t) is not None


def _collect(inputs: list[str]) -> tuple[Path, list[Path]]:
    files: list[Path] = []
    roots: list[Path] = []
    for s in inputs:
        p = Path(s)
        if p.is_dir():
            roots.append(p)
            files += sorted(x for x in p.rglob("*") if x.suffix.lower() in CUDA_EXTS | CXX_EXTS
                            or (x.suffix.lower() == ".c" and _c_uses_cuda(x)))
        elif p.is_file():
            roots.append(p.parent)
            files.append(p)
        else:
            raise SystemExit(f"cu2sycl: no such file or directory: {s}")
    import os
    root = Path(os.path.commonpath([str(r.resolve()) for r in roots])) if roots else Path.cwd()
    return root, files


_INCLUDE = __import__("re").compile(r'^[ \t]*#[ \t]*include[ \t]*"([^"]+)"', __import__("re").M)


def _with_include_dirs(files: list[Path], dirs: list[Path]) -> list[Path]:
    """Add the headers that the files include (transitively) from the -I
    directories: they are part of the program and get translated too."""
    seen = {f.resolve() for f in files}
    out = list(files)
    todo = list(files)
    while todo:
        f = todo.pop()
        try:
            text = f.read_text(encoding="utf-8-sig", errors="surrogateescape")
        except OSError:
            continue
        for inc in _INCLUDE.findall(text):
            if (f.parent / inc).is_file():
                continue
            for d in dirs:
                c = (d / inc)
                if c.is_file() and c.suffix.lower() in CUDA_EXTS | CXX_EXTS and c.resolve() not in seen:
                    seen.add(c.resolve())
                    out.append(c)
                    todo.append(c)
                    break
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cu2sycl", description="Translate CUDA sources to SYCL 2020.")
    ap.add_argument("inputs", nargs="+", help=".cu/.cuh files or directories")
    ap.add_argument("-o", "--out", default="sycl_out", help="output directory (default: sycl_out)")
    ap.add_argument("-I", "--include-dir", action="append", default=[], metavar="DIR",
                    help="include directory of the CUDA build: headers the inputs include from it are "
                         "translated too and written next to the output (repeatable)")
    ap.add_argument("--stdout", action="store_true", help="print the translation of a single file")
    ap.add_argument("--index-type", choices=["faithful", "native"], default="faithful",
                    help="faithful: thread indices are 32-bit unsigned like CUDA; native: size_t")
    ap.add_argument("--warp", choices=["faithful", "fast"], default="faithful",
                    help="faithful: CUDA-exact out-of-range shuffle semantics; fast: raw SYCL group ops")
    ap.add_argument("--shared", choices=["accessor", "group-local"], default="group-local",
                    help="__shared__ arrays: group_local_memory (static work-group memory, DPC++; default) "
                         "or local_accessor hoisted to the launch (portable SYCL 2020)")
    ap.add_argument("--no-peephole", action="store_true", help="disable global-id idiom recognition")
    ap.add_argument("--no-nd-inference", action="store_true", help="always use 3-D nd_items")
    ap.add_argument("--no-comments", action="store_true", help="do not emit diagnostic comments")
    ap.add_argument("--no-unroll", action="store_true",
                    help="do not add nvcc-like '#pragma unroll' hints (constant loops over per-thread arrays, small run-time loops)")
    ap.add_argument("--no-fmad", action="store_true",
                    help="no FMA contraction across statements (nvcc --fmad=false)")
    ap.add_argument("--no-inline", action="store_true",
                    help="leave inlining of __device__ functions to the SYCL compiler")
    ap.add_argument("--no-ldg", action="store_true",
                    help="do not read kernel 'const T* __restrict__' parameters through the read-only cache")
    ap.add_argument("--plain-launch", action="store_true",
                    help="emit q.parallel_for/q.submit/q.memcpy instead of the event-free cu2sycl::launch wrappers")
    ap.add_argument("--cuda-arch", type=int, default=800, metavar="N",
                    help="CUDA arch (e.g. 800 = sm_80) that __CUDA_ARCH__ resolves to in device code; "
                         "it stays undefined on the host (default: 800)")
    ap.add_argument("--use-fast-math", action="store_true",
                    help="like nvcc -use_fast_math: expf, logf, powf, sinf, ... and sqrtf become their fast "
                         "intrinsic versions (sycl::native::*); build with -ffp-contract=fast and flush-to-zero "
                         "to match the rest of nvcc's fast-math settings")
    ap.add_argument("--report", help="write a JSON migration report to this file")
    ap.add_argument("--no-runtime", action="store_true", help="do not copy cu2sycl/runtime.hpp to the output")
    ap.add_argument("-q", "--quiet", action="store_true")
    ap.add_argument("--version", action="version", version=f"cu2sycl {__version__}")
    a = ap.parse_args(argv)

    opts = Options(index_type=a.index_type, warp=a.warp, shared=a.shared,
                   peephole=not a.no_peephole, nd1=not a.no_nd_inference, comments=not a.no_comments,
                   eventless=not a.plain_launch, unroll=not a.no_unroll, ldg=not a.no_ldg, inline=not a.no_inline, fmad=not a.no_fmad,
                   cuda_arch=a.cuda_arch, fast_math=a.use_fast_math)
    root, files = _collect(a.inputs)
    if a.include_dir:
        files = _with_include_dirs(files, [Path(d) for d in a.include_dir])
    t0 = time.perf_counter()
    sources = {str(p): p.read_text(encoding="utf-8-sig", errors="surrogateescape") for p in files}
    results, diags = translate_sources(sources, opts)
    dt = time.perf_counter() - t0

    if a.stdout:
        for r in results:
            sys.stdout.write(r.text)
    else:
        out = Path(a.out)
        for r in results:
            rel = r.out_path.resolve().relative_to(root) if r.out_path.resolve().is_relative_to(root) else Path(r.out_path.name)
            dst = out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(r.text, encoding="utf-8", errors="surrogateescape", newline="")
        if not a.no_runtime:
            shutil.copytree(RUNTIME_DIR, out / "include", dirs_exist_ok=True)
    if not a.quiet:
        for d in diags.items:
            if d.level != "note":
                print(d, file=sys.stderr)
        print(f"cu2sycl: {len(results)} file(s) in {dt * 1000:.1f} ms, "
              f"{diags.count('error')} error(s), {diags.count('warning')} warning(s), "
              f"{diags.count('note')} note(s)", file=sys.stderr)
    if a.report:
        Path(a.report).write_text(json.dumps({
            "files": [str(r.path) for r in results],
            "seconds": dt,
            "diagnostics": [d.__dict__ for d in diags.items],
        }, indent=2))
    return 1 if diags.count("error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
