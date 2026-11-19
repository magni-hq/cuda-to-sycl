"""Client for the deployed compile app (compile_modal.py).

    python remote_cxx.py compile <out_dir> <clang++ args...>   # agent helper (CPU target)
    python remote_cxx.py build <out_dir> [--syntax-only]       # large projects: port.json build
    python remote_cxx.py buildscript <out_dir>                 # large projects: run out/build_sycl.sh
    python remote_cxx.py cxx <clang++ args...>                 # drop-in compiler run in the cwd (MCP check)

Only the given directory (or the cwd for `cxx`, plus any -I directory outside
it) is uploaded; build outputs are not sent back.
"""
from __future__ import annotations

import io
import os
import sys
import tarfile
from pathlib import Path

import modal

APP = os.environ.get("CU2SYCL_COMPILE_APP", "cu2sycl-agentport-broad")
SKIP = {".git", "__pycache__", "_obj"}


def _tar(root: Path, arc: str, extra: dict[str, Path] | None = None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        t.add(root, arcname=arc, filter=lambda ti: None if any(p in SKIP for p in Path(ti.name).parts)
              or ti.name.endswith((".o", ".exe")) else ti)
        for name, p in (extra or {}).items():
            t.add(p, arcname=f"{arc}/{name}")
    return buf.getvalue()


def main() -> int:
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    mode, rest = sys.argv[1], sys.argv[2:]
    if mode == "compile":
        out = Path(rest[0])
        print(modal.Function.from_name(APP, "compile_dir").remote(_tar(out, "out"), " ".join(rest[1:])))
        return 0
    if mode == "build":
        out = Path(rest[0])
        r = modal.Function.from_name(APP, "build_port").remote(_tar(out, "out"), "--syntax-only" in rest)
        print(r)
        return 0
    if mode == "buildscript":
        out = Path(rest[0])
        print(modal.Function.from_name(APP, "build_script").remote(_tar(out, "out")))
        return 0
    if mode == "cxx":
        # paths in the argv are relative to the cwd (cu2sycl-mcp passes relative paths)
        argv = [a.replace("\\", "/") for a in rest]
        r = modal.Function.from_name(APP, "cxx").remote(_tar(Path.cwd(), "d"), argv)
        sys.stdout.write(r["out"])
        sys.stderr.write(r["err"])
        return r["rc"]
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
