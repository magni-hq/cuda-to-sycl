"""Command-line driver:  cu2sycl [options] <files or dirs> -o <outdir>"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from . import __version__
from .analysis import Options
from .translate import translate_sources

CUDA_EXTS = {".cu", ".cuh"}
CXX_EXTS = {".h", ".hpp", ".hh", ".hxx", ".h++", ".ipp", ".tpp", ".tcc", ".cpp", ".cc", ".cxx", ".inl"}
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
_INCLUDE_ANY = __import__("re").compile(r'^[ \t]*#[ \t]*include[ \t]*(?:"([^"]+)"|<([^>]+)>)', __import__("re").M)


EXT_DIR = "_cu2sycl_ext"
_HDR_EXTS = {".h", ".hpp", ".hh", ".hxx", ".h++", ".ipp", ".tpp", ".tcc", ".cuh", ".inl"}


def _outside_headers(files: list[Path], root: Path) -> list[Path]:
    """Headers the files include by a quoted relative path that leads outside the
    translation root ('#include "../include/SDKBitMap.h"', a sibling program's
    'utils.h'), transitively: they are part of the program and get translated
    too, into <out>/_cu2sycl_ext/."""
    root = root.resolve()
    seen = {f.resolve() for f in files}
    out: list[Path] = []
    todo = list(files)
    while todo:
        f = todo.pop()
        try:
            text = f.read_text(encoding="utf-8-sig", errors="surrogateescape")
        except OSError:
            continue
        for inc in _INCLUDE.findall(text):
            c = (f.parent / inc)
            if not c.is_file() or c.suffix.lower() not in _HDR_EXTS:
                continue
            r = c.resolve()
            if r in seen or r.is_relative_to(root):
                continue
            seen.add(r)
            out.append(r)
            todo.append(r)
    return out


def _unlisted_headers(files: list[Path], root: Path) -> list[Path]:
    """Add the headers inside the translation root that the files include by a
    quoted relative path ('#include "../libgpujpeg/gpujpeg_encoder.h"' from
    src/) but that lie outside the listed inputs, transitively: they are part
    of the project and are translated in place."""
    root = root.resolve()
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
            c = f.parent / inc
            if not c.is_file() or c.suffix.lower() not in _HDR_EXTS:
                continue
            r = c.resolve()
            if r in seen or not r.is_relative_to(root):
                continue
            seen.add(r)
            out.append(r)
            todo.append(r)
    return out


def _ext_rel(p: Path, base: Path) -> Path:
    from .translate import out_name
    return Path(EXT_DIR) / out_name(p.resolve().relative_to(base))


def _rewrite_ext_includes(text: str, src: Path, dst_rel: Path, ext: dict[Path, Path]) -> str:
    """Point quoted includes of outside headers at their translations."""
    import os
    import re

    def sub(m):
        inc = m.group(2)
        cands = [inc]
        if inc.endswith(".hpp"):
            cands.append(inc[:-4] + ".cuh")
        for c in cands:
            r = (src.parent / c).resolve()
            if r in ext:
                new = os.path.relpath(ext[r], dst_rel.parent if str(dst_rel.parent) else ".").replace("\\", "/")
                return m.group(1) + new + m.group(3)
        return m.group(0)
    return re.sub(r'^([ \t]*#[ \t]*include[ \t]*")([^"]+)(")', sub, text, flags=re.M)


def _with_include_dirs(files: list[Path], dirs: list[Path]) -> list[Path]:
    """Add the headers that the files include (transitively) from the -I
    directories, by quoted or angle-bracket paths ('#include <helper_cuda.h>'
    with -I Common): they are part of the program and get translated too, as
    are the headers those include next to themselves."""
    first = {f.resolve() for f in files}
    seen = set(first)
    out = list(files)
    todo = list(files)
    exts = CUDA_EXTS | CXX_EXTS
    while todo:
        f = todo.pop()
        try:
            text = f.read_text(encoding="utf-8-sig", errors="surrogateescape")
        except OSError:
            continue
        for m in _INCLUDE_ANY.finditer(text):
            quoted, inc = m.group(1) is not None, m.group(1) or m.group(2)
            c = None
            if quoted and (f.parent / inc).is_file():
                if f.resolve() in first:
                    continue                  # the inputs' own relative includes are handled elsewhere
                c = f.parent / inc            # next to an -I header
            else:
                for d in dirs:
                    if (d / inc).is_file():
                        c = d / inc
                        break
            if c is not None and c.suffix.lower() in exts and c.resolve() not in seen:
                seen.add(c.resolve())
                out.append(c)
                todo.append(c)
    return out


def _c_visible_headers(inputs: list[str], files: list[Path], inc_dirs: list[Path]) -> set[Path]:
    """Headers that C sources of the project include (transitively, by quoted
    paths): the .c files under the input directories that cu2sycl leaves to
    the C compiler.  Their translations must still compile as C."""
    translated = {f.resolve() for f in files}
    c_files = []
    for s in inputs:
        p = Path(s)
        if p.is_dir():
            c_files += [x for x in p.rglob("*.c") if x.resolve() not in translated]
    seen: set[Path] = set()
    todo = list(c_files)
    while todo:
        f = todo.pop()
        try:
            text = f.read_text(encoding="utf-8-sig", errors="surrogateescape")
        except OSError:
            continue
        for inc in _INCLUDE.findall(text):
            for d in [f.parent, *inc_dirs]:
                c = d / inc
                if c.is_file():
                    r = c.resolve()
                    if r not in seen:
                        seen.add(r)
                        todo.append(r)
                    break
    return {r for r in seen if r in translated}


# the return type may be on the line before the name ('int\nf(void)\n{', GNU style)
_C_DEF = __import__("re").compile(r"^(?:[A-Za-z_][\w \t*]*?[ \t*])?([A-Za-z_]\w*)\s*\([^;{}()]*\)\s*\{",
                                  __import__("re").M)


def _c_defined_functions(inputs: list[str], files: list[Path]) -> set[str]:
    """Functions defined in the project's C sources that stay C (compiled by the
    C compiler, so with C linkage)."""
    translated = {f.resolve() for f in files}
    out: set[str] = set()
    for s in inputs:
        p = Path(s)
        if p.is_dir():
            for x in p.rglob("*.c"):
                if x.resolve() in translated:
                    continue
                try:
                    out.update(_C_DEF.findall(x.read_text(encoding="utf-8-sig", errors="surrogateescape")))
                except OSError:
                    pass
    return out - {"if", "while", "for", "switch", "return", "sizeof"}


def _c_linkage(text: str, names: set[str]) -> str:
    """Prototypes of functions defined in C sources get 'extern "C"' in a C++
    translation: a C source that calls CUDA is translated as C++, and its calls
    into the project's C files must keep C linkage."""
    import re
    if not names:
        return text
    alt = "|".join(sorted(map(re.escape, names), key=len, reverse=True))
    rx = re.compile(r"^([ \t]*)(?!extern\b|return\b|typedef\b)((?:[A-Za-z_][\w]*[ \t*&]+)+?)(" + alt
                    + r")(\s*\([^;{}]*\)\s*;)", re.M)
    text = rx.sub(lambda m: f'{m.group(1)}extern "C" {m.group(2)}{m.group(3)}{m.group(4)}', text)
    # GNU style: the return type alone on the line before, the name at column 0
    rx2 = re.compile(r"^([ \t]*)(?!extern\b|return\b|typedef\b|else\b|do\b|case\b|goto\b)"
                     r"((?:[A-Za-z_]\w*[ \t*&]+)*[A-Za-z_]\w*[ \t*&]*\n)(" + alt + r")(\s*\([^;{}]*\)\s*;)", re.M)
    return rx2.sub(lambda m: f'{m.group(1)}extern "C" {m.group(2)}{m.group(3)}{m.group(4)}', text)


_CUDA_MARK = __import__("re").compile(
    r"__global__|__device__|__host__|__constant__|__shared__|__managed__|__forceinline__|__launch_bounds__|<<<"
    r"|\bcuda[A-Z_]\w*|\bcu[A-Z]\w*\s*\(|__CUDA|__NVCC__|\b(?:threadIdx|blockIdx|blockDim|gridDim|warpSize)\b"
    r"|__syncthreads|__syncwarp|__shfl|__ballot|__any_sync|__all_sync|__ldg|\batomic[A-Z]\w*\s*\("
    r"|\b__half2?\b|\b__nv_bfloat|\bhalf2\b|\bdim3\b|\b(?:u?char|u?short|u?int|u?long|longlong|ulonglong|float|double)[1-4]\b"
    r"|\bmake_(?:u?char|u?short|u?int|u?long|float|double)[1-4]\b|\b(?:nvcuda|cooperative_groups|thrust|cub)::"
    r"|#\s*include\s*[<\"](?:cuda|cub/|thrust/|cublas|cufft|curand|cusparse|cusolver|cooperative_groups|mma\.h|nvtx"
    r"|nvrtc|cuComplex|vector_types|vector_functions|device_functions|device_launch|math_constants|helper_cuda"
    r"|sm_\d\d_|crt/|omp\.h)")


_DEFINE = __import__("re").compile(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)(.*(?:\\\n.*)*)", __import__("re").M)


def _cuda_macros(sources: dict[str, str]) -> "__import__('re').Pattern | None":
    """The project's macros that stand for CUDA constructs ('#define CPU_GPU
    __host__ __device__'), also through other such macros: a file that uses
    one uses CUDA."""
    import re
    defs: dict[str, list[str]] = {}
    for t in sources.values():
        if "#" in t and "define" in t:
            for m in _DEFINE.finditer(t):
                defs.setdefault(m.group(1), []).append(m.group(2))
    names = {n for n, bodies in defs.items() if any(_CUDA_MARK.search(b) for b in bodies)}
    while names:
        rx = re.compile(r"\b(?:" + "|".join(sorted(map(re.escape, names))) + r")\b")
        more = {n for n, bodies in defs.items() if n not in names and any(rx.search(b) for b in bodies)}
        if not more:
            return rx
        names |= more
    return None


def _uses_cuda(text: str, macros=None) -> bool:
    """Does a source use any CUDA construct (directly, or through one of the
    project's macros for one)?  A header or C++ file without any (a vendored
    library, a plain C/C++ utility) is left exactly as written.  One that
    includes a .cu / .cuh file is translated: that include is renamed."""
    return _CUDA_MARK.search(text) is not None or _CUDA_INCLUDE.search(text) is not None or \
        (macros is not None and macros.search(text) is not None)


_CUDA_INCLUDE = __import__("re").compile(r'#\s*include\s*["<][^"<>\n]*\.cuh?[">]', __import__("re").IGNORECASE)


def _c_compatible(translated: str, original: str) -> str:
    """A header both C++ (the translation) and C sources include: the
    translation for C++, the original text for C (what the C compiler saw in
    the CUDA build), so the C sources keep compiling."""
    if translated == original:
        return translated
    nl = "\n"
    t = translated if translated.endswith(nl) else translated + nl
    o = original if original.endswith(nl) else original + nl
    return ("/* cu2sycl: C sources include this header too: C++ gets the translation, C the original */" + nl +
            "#ifdef __cplusplus" + nl + t + "#else /* C */" + nl + o + "#endif /* __cplusplus */" + nl)


def build_parser() -> argparse.ArgumentParser:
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
                         "intrinsic versions (sycl::native::*); build with -ffp-contract=fast to match nvcc's "
                         "fast-math contraction. Do not add -fgpu-flush-denormals-to-zero: unlike nvcc's "
                         "--ftz (f32 only) it also flushes fp16 subnormals on NVPTX")
    ap.add_argument("--sub-group-size", type=int, choices=[8, 16], metavar="N",
                    help="run kernels written generically in the warp size (they use warpSize or a "
                         "--warp-size-symbol for every lane-width-dependent construct) with N-lane "
                         "sub-groups instead of 32; other kernels keep 32 (a note says why)")
    ap.add_argument("--warp-size-symbol", action="append", default=[], metavar="NAME",
                    help="a macro or constexpr function of the project that names the warp size "
                         "(repeatable); with --sub-group-size it becomes N in the kernels that switch")
    ap.add_argument("--report", help="write a JSON migration report to this file")
    ap.add_argument("--no-runtime", action="store_true", help="do not copy cu2sycl/runtime.hpp to the output")
    ap.add_argument("-q", "--quiet", action="store_true")
    ap.add_argument("--version", action="version", version=f"cu2sycl {__version__}")
    return ap


def options_from_args(a: argparse.Namespace) -> Options:
    return Options(index_type=a.index_type, warp=a.warp, shared=a.shared,
                   peephole=not a.no_peephole, nd1=not a.no_nd_inference, comments=not a.no_comments,
                   eventless=not a.plain_launch, unroll=not a.no_unroll, ldg=not a.no_ldg, inline=not a.no_inline, fmad=not a.no_fmad,
                   cuda_arch=a.cuda_arch, fast_math=a.use_fast_math,
                   narrow_width=a.sub_group_size, warp_size_symbols=tuple(a.warp_size_symbol))


@dataclass
class Written:
    """One translated file: its source, its path relative to the output
    directory, and whether translation changed its text."""
    src: Path
    rel: Path
    changed: bool


def translate_files(files: list[Path], root: Path, opts: Options, include_dirs: list[Path] | None = None,
                    c_scan: list[str] | None = None):
    """Translate 'files' (plus the headers they include from 'include_dirs' and
    the headers outside 'root' they include by a relative path).
    -> (list of (Written, text), Diagnostics, seconds)"""
    import os
    if include_dirs:
        files = _with_include_dirs(files, include_dirs)
    files = _unlisted_headers(files, root)
    outside = _outside_headers(files, root)
    ext_base = Path(os.path.commonpath([str(root.resolve())] + [str(p) for p in outside])) if outside else None
    ext = {p: _ext_rel(p, ext_base) for p in outside}
    files = files + outside
    t0 = time.perf_counter()
    sources = {str(p): p.read_text(encoding="utf-8-sig", errors="surrogateescape") for p in files}
    results, diags = translate_sources(sources, opts)
    dt = time.perf_counter() - t0
    # c_scan: the project's directories, whose C sources may include translated headers
    c_visible = _c_visible_headers(c_scan, files, include_dirs or []) if c_scan else set()
    c_funcs = _c_defined_functions(c_scan, files) if c_scan else set()
    cmac = _cuda_macros(sources)
    out = []
    for r in results:
        src = Path(r.path).resolve()
        if src in ext:
            rel = ext[src]
        else:
            rel = r.out_path.resolve().relative_to(root) if r.out_path.resolve().is_relative_to(root) else Path(r.out_path.name)
        text = _rewrite_ext_includes(r.text, src, rel, ext) if ext and src not in ext else r.text
        orig = sources.get(str(r.path))
        if orig is not None and src.suffix.lower() not in CUDA_EXTS and not _uses_cuda(orig, cmac):
            text = orig   # no CUDA in it: the project's own text, untouched
            if src in c_visible and src.suffix.lower() != ".c":
                linked = _c_linkage(orig, c_funcs)
                if linked != orig:                # C++ includers need the C functions' C linkage
                    text = _c_compatible(linked, orig)
        elif src in c_visible:
            text = _c_compatible(_c_linkage(text, c_funcs), orig if orig is not None else src.read_text(
                encoding="utf-8-sig", errors="surrogateescape"))
        elif src.suffix.lower() == ".c":
            text = _c_linkage(text, c_funcs)   # a C source translated as C++: its own prototypes
        out.append((Written(src, rel, orig is None or orig != text or Path(r.path).name != rel.name), text))
    return out, diags, dt


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)

    opts = options_from_args(a)
    root, files = _collect(a.inputs)
    written, diags, dt = translate_files(files, root, opts, [Path(d) for d in a.include_dir], c_scan=a.inputs)

    if a.stdout:
        for _, text in written:
            sys.stdout.write(text)
    else:
        out = Path(a.out)
        for w, text in written:
            dst = out / w.rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(text, encoding="utf-8", errors="surrogateescape", newline="")
        if not a.no_runtime:
            shutil.copytree(RUNTIME_DIR, out / "include", dirs_exist_ok=True)
    if not a.quiet:
        for d in diags.items:
            if d.level != "note":
                print(d, file=sys.stderr)
        print(f"cu2sycl: {len(written)} file(s) in {dt * 1000:.1f} ms, "
              f"{diags.count('error')} error(s), {diags.count('warning')} warning(s), "
              f"{diags.count('note')} note(s)", file=sys.stderr)
    if a.report:
        Path(a.report).write_text(json.dumps({
            "files": [str(w.src) for w, _ in written],
            "seconds": dt,
            "diagnostics": [d.__dict__ for d in diags.items],
        }, indent=2))
    return 1 if diags.count("error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
