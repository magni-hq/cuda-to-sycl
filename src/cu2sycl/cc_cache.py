"""Translations for the compiler drivers (cu2sycl-cc / cu2sycl-cxx), cached.

Project mode: a source inside the project root is compiled from a translation
of the whole project, made once and shared by every compile (cross-file facts
such as SYCL_EXTERNAL device functions and extern __constant__ symbols need the
whole program).  The root is $CU2SYCL_ROOT, else the working directory when
the source is inside it and it holds a Makefile, CMakeLists.txt or .git (make
run in the project), else the topmost directory of the contiguous chain of
CMakeLists.txt directories above the source, else the nearest enclosing
directory with a .git, else the source's directory.  Build trees
(directories with a CMakeCache.txt or named CMakeFiles), hidden directories and
cache directories are not part of the project.

Unit mode: a source outside the root (a generated file, a configure check) is
translated together with the headers it includes (relative includes and the
-I directories), and the translation is laid out under its absolute path.

Both write a mirror tree under $CU2SYCL_CACHE (default ./.cu2sycl-cache):
the translated files at their places (foo.cu -> foo.cpp, foo.cuh -> foo.hpp)
plus copies of the other files those include, so a compile of the mirror source
with the mirrored -I directories first sees the translation and nothing else.
Entries are keyed on file contents, translator options and the translator's
own code; a changed file makes a new entry (older ones for the same root are
pruned).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from . import cli

SRC_EXTS = cli.CUDA_EXTS | cli.CXX_EXTS | {".cxx", ".c++", ".hxx", ".h++", ".cuinc"}
MARK = ".cu2sycl-cache"
_INC = re.compile(r'^[ \t]*#[ \t]*include[ \t]*([<"])([^">]+)[">]', re.M)
_CUDA_RE = re.compile(
    r'#[ \t]*include[ \t]*[<"](?:cuda[\w.]*|cublas\w*\.h|cufft\w*\.h|curand\w*\.h|cusparse\w*\.h|cusolver\w*\.h|'
    r'thrust/[^">]*|cub/[^">]*|cooperative_groups[^">]*|nvrtc\.h|device_launch_parameters\.h|nvToolsExt\.h|'
    r'nvtx3/[^">]*|mma\.h|sm_\d+_intrinsics\.h|[^">]*\.cuh)[">]'
    r'|\bcuda[A-Z]\w*\s*\(|\b__(?:global|device|constant|shared|host)__\b|<<<')
MAX_FILES = int(os.environ.get("CU2SYCL_MAX_FILES", "20000"))


@dataclass
class Prepared:
    """What to compile for one source."""
    src: Path                    # file handed to the compiler
    translated: bool             # True: a SYCL translation (compile with -fsycl)
    inc_dirs: list = field(default_factory=list)   # mirror dirs, aligned with the input -I dirs (None = no mirror)
    tree: Path | None = None     # mirror root (for the dependency-file rewrite)
    back: dict = field(default_factory=dict)       # mirror-relative path -> original file
    diags: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# helpers

def _translator_hash() -> str:
    h = hashlib.sha256()
    for p in sorted(Path(__file__).resolve().parent.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


_THASH: str | None = None


def translator_hash() -> str:
    global _THASH
    if _THASH is None:
        _THASH = _translator_hash()
    return _THASH


def _under(p: Path, root: Path) -> bool:
    try:
        p.relative_to(root)
        return True
    except ValueError:
        return False


def _excluded_dir(d: Path) -> bool:
    n = d.name
    return (n.startswith(".") or n in ("CMakeFiles", "__pycache__", "node_modules")
            or (d / "CMakeCache.txt").exists() or (d / MARK).exists())


def in_build_tree(p: Path, root: Path) -> bool:
    for a in p.parents:
        if a == root or not _under(a, root):
            break
        if _excluded_dir(a):
            return True
    return False


def find_root(src: Path) -> Path:
    env = os.environ.get("CU2SYCL_ROOT")
    if env:
        return Path(env).resolve()
    d = src.parent
    cwd = Path.cwd().resolve()
    if (_under(src, cwd) and cwd != Path.home().resolve() and cwd != Path(cwd.anchor)
            and not (cwd / "CMakeCache.txt").exists()
            and any((cwd / m).exists() for m in ("Makefile", "makefile", "GNUmakefile", "CMakeLists.txt", ".git"))):
        return cwd                              # make, run in the project directory
    top = None
    for a in [d, *d.parents]:
        if (a / "CMakeLists.txt").exists():
            top = a
        elif top is not None:
            break
    if top is not None:
        return top
    for a in [d, *d.parents]:
        if (a / ".git").exists() and a != Path.home().resolve():
            return a
    return d


def uses_cuda_text(text: str) -> bool:
    return _CUDA_RE.search(text) is not None


def _read(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8-sig", errors="surrogateescape")
    except OSError:
        return ""


def closure(start: Path, dirs: list[Path], skip=lambda p: False) -> list[Path]:
    """The files 'start' includes, transitively: quoted includes next to the
    includer first, then the directories 'dirs' (in order)."""
    seen = {start.resolve()}
    out = [start]
    todo = [start]
    while todo:
        f = todo.pop()
        for kind, name in _INC.findall(_read(f)):
            cands = ([f.parent] if kind == '"' else []) + list(dirs)
            for d in cands:
                c = d / name
                if c.is_file():
                    r = c.resolve()
                    if r not in seen and not skip(r):
                        seen.add(r)
                        out.append(r)
                        todo.append(r)
                    break
    return out


@contextmanager
def _lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+b")
    try:
        if sys.platform == "win32":
            import msvcrt
            import time
            while True:
                try:
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
                    break
                except OSError:
                    time.sleep(0.05)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        try:
            if sys.platform == "win32":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        finally:
            f.close()


def cache_dir() -> Path:
    d = Path(os.environ.get("CU2SYCL_CACHE") or ".cu2sycl-cache").resolve()
    d.mkdir(parents=True, exist_ok=True)
    m = d / MARK
    if not m.exists():
        m.write_text("cu2sycl translation cache (safe to delete)\n", encoding="utf-8")
    return d


def _options(opt_args: list[str]):
    a = cli.build_parser().parse_args([*opt_args, "_"])
    return cli.options_from_args(a)


# ---------------------------------------------------------------------------
# writing a translation

def _write_tree(written, tree: Path, root: Path) -> dict:
    """Write the translated files under 'tree' (paths relative to 'root') and
    copy the untranslated files they include by a relative path.
    -> meta: {"files": {original: {"rel": ..., "changed": bool}}, "back": {rel: original}}"""
    files, back = {}, {}
    for w, text in written:
        dst = tree / w.rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text, encoding="utf-8", errors="surrogateescape", newline="")
        files[str(w.src)] = {"rel": w.rel.as_posix(), "changed": w.changed}
        back[w.rel.as_posix()] = str(w.src)
    # relative includes of files that were not translated (tables, .inc, plain headers)
    todo = [(tree / w.rel, Path(w.src)) for w, _ in written]
    while todo:
        dst, src = todo.pop()
        for kind, name in _INC.findall(_read(dst)):
            if kind != '"':
                continue
            m = dst.parent / name
            if m.exists():
                continue
            o = src.parent / name
            if not o.is_file():
                continue
            o = o.resolve()
            if not _under(o, root):
                continue
            rel = o.relative_to(root)
            t = tree / rel
            if t.exists():
                continue
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(o, t)
            back[rel.as_posix()] = str(o)
            todo.append((t, o))
    return {"files": files, "back": back}


def _finish(tmp: Path, final: Path) -> None:
    try:
        os.replace(tmp, final)
    except OSError:              # made meanwhile by another compile
        shutil.rmtree(tmp, ignore_errors=True)


def _diag_list(diags) -> list:
    return [{"file": d.file, "level": d.level, "text": str(d)} for d in diags.items if d.level != "note"]


# ---------------------------------------------------------------------------
# project mode

def project_files(root: Path) -> list[Path] | None:
    out = []
    seen = 0
    for dp, dns, fns in os.walk(root):
        d = Path(dp)
        dns[:] = sorted(n for n in dns if not _excluded_dir(d / n))
        seen += len(fns)
        if seen > 50 * MAX_FILES:
            return None
        for n in sorted(fns):
            suf = os.path.splitext(n)[1].lower()
            p = d / n
            if suf in SRC_EXTS or (suf == ".c" and cli._c_uses_cuda(p)):
                out.append(p)
                if len(out) > MAX_FILES:
                    return None
    return out


def project_translation(root: Path, opt_args: list[str]) -> tuple[Path, dict] | None:
    files = project_files(root)
    if files is None:
        _warn_once(f"cu2sycl-cc: {root} holds more than {MAX_FILES} sources; translating per unit "
                   f"(set CU2SYCL_ROOT to the project directory)")
        return None
    h = hashlib.sha256()
    h.update(translator_hash().encode())
    h.update(json.dumps(opt_args).encode())
    h.update(str(root).encode())
    for p in files:
        h.update(p.relative_to(root).as_posix().encode())
        h.update(hashlib.sha1(p.read_bytes()).digest())
    key = h.hexdigest()[:24]
    cache = cache_dir()
    final = cache / f"p-{key}"
    meta_p = final / "meta.json"
    if not meta_p.exists():
        with _lock(cache / f".lock-p-{key}"):
            if not meta_p.exists():
                tmp = cache / f".tmp-p-{key}-{os.getpid()}"
                shutil.rmtree(tmp, ignore_errors=True)
                written, diags, _ = cli.translate_files(files, root, _options(opt_args), c_scan=[str(root)])
                meta = _write_tree(written, tmp / "tree", root)
                meta.update(root=str(root), diags=_diag_list(diags))
                (tmp / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
                _finish(tmp, final)
                _prune(cache, str(root), keep=final)
    return final / "tree", json.loads(meta_p.read_text(encoding="utf-8"))


def _prune(cache: Path, root: str, keep: Path, n: int = 2) -> None:
    """Keep the newest 'n' project translations of this root."""
    mine = []
    for d in cache.glob("p-*"):
        try:
            if json.loads((d / "meta.json").read_text(encoding="utf-8")).get("root") == root:
                mine.append((d.stat().st_mtime, d))
        except (OSError, ValueError):
            continue
    mine.sort(reverse=True)
    for _, d in mine[n:]:
        if d != keep:
            shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------------------
# unit mode

def _toolkit_dir(d: Path) -> bool:
    from .cc_toolkit import is_stub_path
    return (d / "cuda_runtime_api.h").exists() or is_stub_path(str(d)) or d.resolve() == cli.RUNTIME_DIR.resolve()


def unit_translation(src: Path, dirs: list[Path], opt_args: list[str]) -> tuple[Path, dict]:
    anchor = Path(src.anchor)
    dirs = [d for d in dirs if d.is_dir() and not _toolkit_dir(d)]
    files = [f for f in closure(src, dirs) if f.suffix.lower() in SRC_EXTS | {".cu", ".c"}]
    h = hashlib.sha256()
    h.update(translator_hash().encode())
    h.update(json.dumps(opt_args).encode())
    for p in files:
        h.update(str(p.resolve()).encode())
        h.update(hashlib.sha1(p.read_bytes()).digest())
    key = h.hexdigest()[:24]
    cache = cache_dir()
    final = cache / f"u-{key}"
    meta_p = final / "meta.json"
    if not meta_p.exists():
        tmp = cache / f".tmp-u-{key}-{os.getpid()}"
        shutil.rmtree(tmp, ignore_errors=True)
        written, diags, _ = cli.translate_files([f.resolve() for f in files], anchor, _options(opt_args))
        meta = _write_tree(written, tmp / "tree", anchor)
        meta.update(root=str(anchor), diags=_diag_list(diags))
        (tmp / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        _finish(tmp, final)
    return final / "tree", json.loads(meta_p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------

_WARNED: set = set()


def _warn_once(msg: str) -> None:
    if msg not in _WARNED:
        _WARNED.add(msg)
        print(msg, file=sys.stderr)


def prepare(src: str, lang: str, inc_dirs: list[str], opt_args: list[str]) -> Prepared:
    """lang 'cu': always translated; 'c++': translated only when it (or a header
    it includes) uses CUDA, else compiled as it is."""
    s = Path(src).resolve()
    dirs = [Path(d).resolve() for d in inc_dirs]
    root = find_root(s)
    tree = meta = base = None
    if _under(s, root) and not in_build_tree(s, root):
        r = project_translation(root, opt_args)
        if r is not None and str(s) in r[1]["files"]:
            (tree, meta), base = r, root
    if tree is None:
        if lang != "cu" and not any(uses_cuda_text(_read(f)) for f in closure(s, dirs, skip=_skip_sys)):
            return Prepared(s, False)
        tree, meta = unit_translation(s, dirs, opt_args)
        base = Path(s.anchor)
    rel = meta["files"][str(s)]["rel"]
    msrc = tree / rel
    mdirs = []
    for d in dirs:
        mdirs.append(tree / d.relative_to(base) if _under(d, base) and (tree / d.relative_to(base)).is_dir() else None)
    if lang != "cu":
        changed = {tree / v["rel"] for v in meta["files"].values() if v["changed"]}
        search = [m for m in mdirs if m is not None] + dirs
        if not any(f in changed for f in (Path(x) for x in closure(msrc, search, skip=_skip_sys))):
            return Prepared(s, False)
    diags = [d["text"] for d in meta.get("diags", []) if Path(d["file"]).resolve() == s]
    return Prepared(msrc, True, mdirs, tree, meta.get("back", {}), diags)


def _skip_sys(p: Path) -> bool:
    return str(p).startswith(("/usr/include", "/usr/lib", "/usr/local/include"))


def rewrite_depfile(path: Path, prep: Prepared) -> None:
    """Point a dependency file of a mirror compile back at the original files
    (so the build re-runs when a source or header changes)."""
    if prep.tree is None or not path.exists():
        return
    tree = os.path.normpath(str(prep.tree))
    text = path.read_text(encoding="utf-8", errors="surrogateescape")

    def fix(m):
        tok = m.group(0)
        colon = ":" if tok.endswith(":") and len(tok) > 2 else ""
        body = tok[:-1] if colon else tok
        n = os.path.normpath(body.replace("\\ ", " "))
        if not n.startswith(tree + os.sep):
            return tok
        rel = Path(n[len(tree) + 1:]).as_posix()
        orig = prep.back.get(rel)
        return orig.replace(" ", "\\ ") + colon if orig else tok
    new = re.sub(r"(?:\\ |\\(?![\r\n])|[^\s\\])+", fix, text)
    # a dependency may now appear twice (a header and its translation): harmless for make/ninja
    if new != text:
        path.write_text(new, encoding="utf-8", errors="surrogateescape")
