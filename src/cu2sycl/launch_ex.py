"""Lower ``cudaLaunchKernelEx`` to an ordinary ``<<<...>>>`` launch.

``cudaLaunchKernelEx(&cfg, kernel, args...)`` launches ``kernel`` with the
grid, block, dynamic shared memory and stream stored in a
``cudaLaunchConfig_t`` plus a list of launch attributes.  cu2sycl ignores the
attributes (see ``cudaLaunchConfig_t`` in runtime.hpp: programmatic stream
serialization, the one ggml uses, is satisfied by in-order queues), so the call
is rewritten before anything else runs::

    {  // cu2sycl: cudaLaunchKernelEx
        const auto &cfg_ex_ = cfg;
        const dim3 grid_ex_ = cfg_ex_.gridDim;
        const dim3 block_ex_ = cfg_ex_.blockDim;
        kernel<<<grid_ex_, block_ex_, cfg_ex_.dynamicSmemBytes, cfg_ex_.stream>>>(args...);
    }

The rest of the pipeline then treats it like any launch: implicit item and
shared-memory arguments, launch-wrapper inlining when ``kernel`` is a wrapper
parameter, kernel-pointer dispatch, ...

The call must be a statement of its own, the only argument of a statement-level
call (``CUDA_CHECK(cudaLaunchKernelEx(...));``, whose status check is dropped:
a launch reports errors asynchronously), or the value of a ``return`` /
assignment / initialisation, which then receives ``cudaSuccess``.  Calls in
other expressions are left alone (and reported as an untranslated API).
"""
from __future__ import annotations

from .diagnostics import Diagnostics
from .source import SourceFile

NAME = "cudaLaunchKernelEx"
CONTROL = {"if", "for", "while", "switch", "do", "else", "case", "default"}


def _stmt_start(f: SourceFile, p: int) -> int:
    q = p - 1
    while q >= 0:
        s = f.t(q)
        if s in (")", "]") and q in f.match:
            o = f.match[q]
            if s == ")" and f.t(o - 1) in ("if", "for", "while", "switch"):
                return q + 1
            q = o - 1
            continue
        if s in (";", "{", "}", "else", "do", ":"):
            return q + 1
        q -= 1
    return 0


def _stmt_end(f: SourceFile, p: int) -> int | None:
    n = len(f.sig)
    while p < n:
        s = f.t(p)
        if s in ("(", "[", "{") and p in f.match:
            if s == "{":
                return None
            p = f.match[p] + 1
            continue
        if s in (")", "]", "}"):
            return None
        if s == ";":
            return p
        p += 1
    return None


def _cfg_ref(f: SourceFile, a: int, b: int) -> str:
    """Expression naming the cudaLaunchConfig_t that '[a, b)' points to."""
    if f.t(a) == "&" and b - a > 1:
        return f.text_of(a + 1, b).strip()
    return f"*({f.text_of(a, b).strip()})"


def _lower_file(path: str, text: str, diags: Diagnostics) -> str | None:
    f = SourceFile(path, text)
    edits: list[tuple[int, int, str]] = []
    for p in range(len(f.sig)):
        if f.t(p) != NAME or f.t(p + 1) != "(" or f.t(p - 1) in (".", "->"):
            continue
        a = p - 1 if f.t(p - 1) == "::" else p
        rp = f.close_of(p + 1)
        args = f.split_commas(p + 2, rp)
        if len(args) < 2 or rp >= len(f.sig):
            continue
        s0 = _stmt_start(f, a)
        e = _stmt_end(f, s0)
        if e is None or f.t(s0) in CONTROL or any(f.t(x) == NAME for x in range(rp + 1, e)):
            continue
        prefix = [f.t(x) for x in range(s0, a)]
        suffix = [f.t(x) for x in range(rp + 1, e)]
        whole = not prefix and not suffix
        checked = (len(prefix) >= 2 and prefix[-1] == "(" and f.is_ident(a - 2) and suffix == [")"]
                   and all(f.is_ident(x) or f.t(x) == "::" for x in range(s0, a - 1))) or \
            (prefix == ["(", "void", ")"] and not suffix)
        valued = not suffix and (prefix == ["return"] or (len(prefix) >= 2 and prefix[-1] == "="))
        if not (whole or checked or valued):
            continue
        ind = f.line_indent(s0)
        kern = f.text_of(*args[1]).strip()
        if kern.startswith("&"):
            kern = kern[1:].strip()
        if kern.endswith(">"):
            kern += " "
        kargs = ", ".join(f.text_of(x, y).strip() for x, y in args[2:])
        block = "\n".join([
            "{  // cu2sycl: cudaLaunchKernelEx",
            f"{ind}    const auto &cfg_ex_ = {_cfg_ref(f, *args[0])};",
            f"{ind}    const dim3 grid_ex_ = cfg_ex_.gridDim;",
            f"{ind}    const dim3 block_ex_ = cfg_ex_.blockDim;",
            f"{ind}    {kern}<<<grid_ex_, block_ex_, cfg_ex_.dynamicSmemBytes, cfg_ex_.stream>>>({kargs});",
            f"{ind}}}",
        ])
        if whole or checked:
            edits.append((f.tok(s0).start, f.tok(e).end, block))
        else:
            # 'return cudaLaunchKernelEx(...);', 'err = ...', 'cudaError_t err = ...'
            rest = text[f.tok(s0).start:f.tok(a).start] + "cudaSuccess" + text[f.tok(rp).end:f.tok(e).end]
            out = f"{block}\n{ind}{rest}"
            if f.t(s0 - 1) in (")", "else", "do"):
                out = "{\n" + ind + "    " + out.replace("\n", "\n    ") + "\n" + ind + "}"
            edits.append((f.tok(s0).start, f.tok(e).end, out))
    if not edits:
        return None
    edits.sort()
    out, pos = [], 0
    for x, y, r in edits:
        if x < pos:
            continue
        out.append(text[pos:x])
        out.append(r)
        pos = y
    out.append(text[pos:])
    return "".join(out)


def lower_launch_ex(sources: dict[str, str], diags: Diagnostics) -> dict[str, str]:
    """Rewrite every statement-level cudaLaunchKernelEx call into a launch."""
    out = dict(sources)
    for path, text in sources.items():
        if NAME not in text:
            continue
        r = _lower_file(path, text, diags)
        if r is not None:
            out[path] = r
    return out
