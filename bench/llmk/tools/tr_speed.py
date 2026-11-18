"""Translator speed tools on Modal (CPU only): profile cu2sycl on staged llmk
kernels, and A/B a base commit against the working tree for speed and
byte-identical output.

    python -m modal run bench/llmk/tools/tr_speed.py::prof --kernel flash_attn2 [--out p.txt]
    python -m modal run bench/llmk/tools/tr_speed.py::sample --kernel flash_attn2   # stack sampling
    python -m modal run bench/llmk/tools/tr_speed.py::ab --base a13d535 \
        --kernels flash_attn2,vllm_moe --programs
    python -m modal run bench/llmk/tools/tr_speed.py::lexcheck --base a13d535 --kernels flash_attn2
    python -m modal run bench/llmk/tools/tr_speed.py::script --path s.py --kernel flash_attn2

ab compares every output file (sha256) and the --report JSON minus its
timing, and prints each side's time and peak RSS.  'programs' as a kernel
name means tests/programs.  prof --out also saves the raw .prof for pstats.

Kernels must be staged first (bench/llmk/llmk.py stage_one); only the
staged copies and src/ are shipped.  Each kernel runs in its own container;
base and new translate there one after the other.
"""
from __future__ import annotations

import io
import json
import pathlib
import subprocess
import sys
import tarfile

import modal

HERE = pathlib.Path(__file__).resolve().parent
LLMK = HERE.parent
ROOT = LLMK.parents[1] if len(LLMK.parents) > 1 else LLMK   # (inside the container: unused)
sys.path.insert(0, str(LLMK))

app = modal.App("cu2sycl-llmk-tr", image=modal.Image.debian_slim(python_version="3.12"))


def _add_dir(t: tarfile.TarFile, path: pathlib.Path, arc: str) -> None:
    t.add(path, arcname=arc, filter=lambda ti: None if "__pycache__" in ti.name else ti)


def _untar(blob: bytes, dest: pathlib.Path) -> None:
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as t:
        t.extractall(dest, filter="data")


def _argv(k: dict, src: pathlib.Path, out: pathlib.Path, report: pathlib.Path, prof: str = "") -> list[str]:
    pre = ["-m", "cProfile", "-o", prof] if prof else []
    return [sys.executable, *pre, "-m", "cu2sycl", str(src), "-o", str(out), "-q",
            "--cuda-arch", str(k.get("cuda_arch", 890)), "--report", str(report), *k.get("cu2sycl_args", [])]


def _run(argv: list[str], srcdir: pathlib.Path) -> tuple[int, float, str]:
    """(exit code, seconds, output tail + peak RSS line)."""
    import os
    import tempfile
    import time
    t0 = time.time()
    with tempfile.TemporaryFile() as log:
        pr = subprocess.Popen(argv, env=dict(os.environ, PYTHONPATH=str(srcdir)), stdout=log, stderr=log)
        _, status, ru = os.wait4(pr.pid, 0)
        secs = round(time.time() - t0, 1)
        log.seek(0)
        out = log.read().decode(errors="replace")[-2000:]
    return os.waitstatus_to_exitcode(status), secs, out + f"\nmaxrss_mb={ru.ru_maxrss // 1024}"


@app.function(cpu=2.0, memory=16384, timeout=4 * 3600)
def profile(blob: bytes, k: dict) -> dict:
    import pstats
    work = pathlib.Path("/work")
    _untar(blob, work)
    n = k["name"]
    rc, secs, log = _run(_argv(k, work / f"{n}-cuda", work / "out", work / "r.json", prof=str(work / "prof.out")),
                         work / "src")
    res = {"rc": rc, "secs": secs, "log": log}
    for key in ("cumulative", "tottime"):
        s = io.StringIO()
        pstats.Stats(str(work / "prof.out"), stream=s).sort_stats(key).print_stats(60)
        res[key] = s.getvalue()
    s = io.StringIO()
    st = pstats.Stats(str(work / "prof.out"), stream=s)
    st.sort_stats("tottime").print_callers(25)
    res["callers"] = s.getvalue()[-60000:]
    res["raw"] = (work / "prof.out").read_bytes()
    return res


def _diags(report: pathlib.Path) -> dict:
    if not report.exists():
        return {}
    from collections import Counter
    data = json.loads(report.read_text())
    c: Counter = Counter()

    def walk(x):
        if isinstance(x, dict):
            if "code" in x and isinstance(x["code"], str):
                c[x["code"]] += 1
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(data)
    return dict(sorted(c.items()))


def _tree(d: pathlib.Path) -> dict:
    import hashlib
    if not d.exists():
        return {}
    return {str(p.relative_to(d)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*")) if p.is_file()}


@app.function(cpu=2.0, memory=16384, timeout=4 * 3600)
def compare(blob: bytes, k: dict) -> dict:
    """Translate ./<name>-cuda with ./base-src then ./new-src; compare."""
    work = pathlib.Path("/work")
    _untar(blob, work)
    n = k["name"]
    res = {"name": n}
    for side in ("base", "new"):
        rc, secs, log = _run(_argv(k, work / f"{n}-cuda", work / f"out-{side}", work / f"{side}.json"),
                             work / f"{side}-src")
        res[side] = {"rc": rc, "secs": secs, "log": log[-800:]}
    tb, tn = _tree(work / "out-base"), _tree(work / "out-new")
    diff = sorted(p for p in set(tb) | set(tn) if tb.get(p) != tn.get(p))
    db, dn = _diags(work / "base.json"), _diags(work / "new.json")
    def rep(p):   # the whole report but its timing: input files and every diagnostic, in order
        d = json.loads(p.read_text()) if p.exists() else {}
        d.pop("seconds", None)
        return d
    rb, rn = rep(work / "base.json"), rep(work / "new.json")
    res.update(files=len(tb), differing=diff[:50], n_differing=len(diff), diags_base=db, diags_new=dn,
               diags_equal=db == dn, report_equal=rb == rn)
    if diff:
        p = diff[0]
        a, b = work / "out-base" / p, work / "out-new" / p
        r = subprocess.run(["diff", "-u", str(a), str(b)], capture_output=True, text=True)
        res["first_diff"] = r.stdout[:6000]
    return res


_SAMPLER = r"""
import collections, sys, threading, time, traceback
sys.argv = ["cu2sycl"] + sys.argv[1:]
from cu2sycl.cli import main
th = threading.Thread(target=main, daemon=True)
t0 = time.time(); th.start()
incl, self_, n = collections.Counter(), collections.Counter(), 0
while th.is_alive():
    time.sleep(0.2)
    f = sys._current_frames().get(th.ident)
    if f is None:
        continue
    n += 1
    stack = traceback.extract_stack(f)
    seen = set()
    for fr in stack:
        key = f"{fr.filename.rsplit('/', 1)[-1]}:{fr.name}"
        if key not in seen:
            incl[key] += 1; seen.add(key)
    fr = stack[-1]
    self_[f"{fr.filename.rsplit('/', 1)[-1]}:{fr.lineno}:{fr.name}"] += 1
    if n % 50 == 0:
        lines = [f"{fr.filename.rsplit('/', 1)[-1]}:{fr.lineno}:{fr.name}" for fr in stack[-12:]]
        incl["@STACK " + " > ".join(lines)] += 0
print(f"secs={time.time() - t0:.1f} samples={n}")
print("== inclusive")
for k, v in incl.most_common(70):
    if not k.startswith("@"):
        print(f"{100 * v / max(n, 1):5.1f}% {k}")
print("== self (line)")
for k, v in self_.most_common(40):
    print(f"{100 * v / max(n, 1):5.1f}% {k}")
"""


@app.function(cpu=2.0, memory=16384, timeout=4 * 3600)
def sample_remote(blob: bytes, k: dict) -> str:
    """Low-overhead sampling profile (stack every 0.2 s) of one translation."""
    import os
    work = pathlib.Path("/work")
    _untar(blob, work)
    n = k["name"]
    argv = _argv(k, work / f"{n}-cuda", work / "out", work / "r.json")[3:]
    r = subprocess.run([sys.executable, "-c", _SAMPLER, *argv], env=dict(os.environ, PYTHONPATH=str(work / "src")),
                       capture_output=True, text=True)
    return r.stdout[-20000:] + r.stderr[-3000:]


@app.local_entrypoint()
def sample(kernel: str = "flash_attn2", out: str = ""):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        _add_dir(t, _stage_dir(kernel), f"{kernel}-cuda")
        _add_dir(t, ROOT / "src", "src")
    text = sample_remote.remote(buf.getvalue(), _kernel(kernel))
    if out:
        pathlib.Path(out).write_text(text, encoding="utf-8")
    print(text)


@app.function(cpu=2.0, memory=16384, timeout=3600)
def script_remote(blob: bytes, k: dict, script: str) -> str:
    """Run a Python script with cu2sycl's translate arguments for one kernel."""
    import os
    work = pathlib.Path("/work")
    _untar(blob, work)
    (work / "script.py").write_text(script)
    n = k["name"]
    argv = _argv(k, work / f"{n}-cuda", work / "out", work / "r.json")[3:]
    r = subprocess.run([sys.executable, str(work / "script.py"), *argv],
                       env=dict(os.environ, PYTHONPATH=str(work / "src")), capture_output=True, text=True)
    return r.stdout[-20000:] + r.stderr[-3000:]


@app.local_entrypoint()
def script(path: str, kernel: str = "flash_attn2"):
    """Run a local script (gets the translate arguments) on a staged kernel."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        _add_dir(t, _stage_dir(kernel), f"{kernel}-cuda")
        _add_dir(t, ROOT / "src", "src")
    print(script_remote.remote(buf.getvalue(), _kernel(kernel), pathlib.Path(path).read_text()))


_LEXCHECK = r"""
import importlib.util, pathlib, sys, time
def load(tag, path):
    spec = importlib.util.spec_from_file_location(tag, path)
    m = importlib.util.module_from_spec(spec); sys.modules[tag] = m; spec.loader.exec_module(m); return m
a, b = load("lexa", "/work/base-src/cu2sycl/lexer.py"), load("lexb", "/work/new-src/cu2sycl/lexer.py")
ta = tb = 0.0; files = bad = 0
for p in sorted(pathlib.Path("/work").glob("*-cuda/**/*")):
    if not p.is_file() or p.suffix not in (".cu", ".cuh", ".h", ".hpp", ".c", ".cpp", ".cc", ".cxx", ".inl"):
        continue
    s = p.read_text(encoding="utf-8-sig", errors="surrogateescape")
    def run(m):
        try:
            return [(t.kind.name, t.text, t.start, t.end, t.in_pp) for t in m.tokenize(s)]
        except Exception as e:
            return ("exc", type(e).__name__, str(e))
    t0 = time.time(); ra = run(a); t1 = time.time(); rb = run(b); t2 = time.time()
    ta += t1 - t0; tb += t2 - t1; files += 1
    if ra != rb:
        bad += 1; print("DIFF", p)
    del ra, rb
print(f"files={files} differing={bad} base={ta:.1f}s new={tb:.1f}s")
"""


@app.function(cpu=2.0, memory=16384, timeout=3600)
def lexcheck_remote(blob: bytes) -> str:
    work = pathlib.Path("/work")
    _untar(blob, work)
    r = subprocess.run([sys.executable, "-c", _LEXCHECK], capture_output=True, text=True)
    return r.stdout[-5000:] + r.stderr[-3000:]


@app.local_entrypoint()
def lexcheck(base: str, kernels: str = "flash_attn2"):
    """Tokenize every staged source with the base and the working-tree lexer; compare."""
    arch = subprocess.run(["git", "archive", "--format=tar", base, "src"], cwd=ROOT, capture_output=True,
                          check=True).stdout
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for n in [n for n in kernels.split(",") if n] + ["programs"]:
            _add_dir(t, _stage_dir(n), f"{n}-cuda")
        _add_dir(t, ROOT / "src", "new-src")
        with tarfile.open(fileobj=io.BytesIO(arch)) as a:
            for m in a.getmembers():
                f = a.extractfile(m) if m.isfile() else None
                m.name = "base-" + m.name
                t.addfile(m, f)
    print(lexcheck_remote.remote(buf.getvalue()))


def _kernel(name: str) -> dict:
    import llmk
    if name == "programs":
        return {"name": "programs"}
    k = [k for k in llmk.kernels() if k["name"] == name][0]
    return json.loads(json.dumps(k, default=str))


def _stage_dir(name: str) -> pathlib.Path:
    import llmk
    return ROOT / "tests" / "programs" if name == "programs" else llmk.STAGE / f"{name}-cuda"


@app.local_entrypoint()
def prof(kernel: str = "flash_attn2", out: str = ""):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        _add_dir(t, _stage_dir(kernel), f"{kernel}-cuda")
        _add_dir(t, ROOT / "src", "src")
    r = profile.remote(buf.getvalue(), _kernel(kernel))
    text = (f"rc={r['rc']} secs={r['secs']}\n{r['log']}\n=== cumulative\n{r['cumulative']}\n"
            f"=== tottime\n{r['tottime']}\n=== callers\n{r['callers']}")
    if out:
        pathlib.Path(out).write_text(text, encoding="utf-8")
        pathlib.Path(out).with_suffix(".prof").write_bytes(r["raw"])   # for local pstats
    print(text[:20000])


@app.local_entrypoint()
def ab(base: str, kernels: str = "flash_attn2", programs: bool = False, out: str = ""):
    arch = subprocess.run(["git", "archive", "--format=tar", base, "src"], cwd=ROOT, capture_output=True,
                          check=True).stdout
    names = [n for n in kernels.split(",") if n] + (["programs"] if programs else [])
    blobs = []
    for n in names:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as t:
            _add_dir(t, _stage_dir(n), f"{n}-cuda")
            _add_dir(t, ROOT / "src", "new-src")
            with tarfile.open(fileobj=io.BytesIO(arch)) as a:
                for m in a.getmembers():
                    m2 = m
                    m2.name = "base-" + m.name
                    t.addfile(m2, a.extractfile(m) if m.isfile() else None)
        blobs.append(buf.getvalue())
    results = list(compare.starmap(zip(blobs, [_kernel(n) for n in names])))
    for r in results:
        print(f"{r['name']:22s} base {r['base']['secs']:7.1f}s rc={r['base']['rc']}  new {r['new']['secs']:7.1f}s "
              f"rc={r['new']['rc']}  files={r['files']} differing={r['n_differing']} "
              f"diags_equal={r['diags_equal']} report_equal={r['report_equal']}  "
              f"rss {r['base']['log'].rsplit('maxrss_mb=', 1)[-1]} -> {r['new']['log'].rsplit('maxrss_mb=', 1)[-1]} MB "
              f"ndiag={sum(r['diags_new'].values())}")
        if r["n_differing"] or not r["diags_equal"]:
            print(json.dumps({k: r[k] for k in ("differing", "diags_base", "diags_new")}, indent=1))
            print(r.get("first_diff", ""))
    if out:
        pathlib.Path(out).write_text(json.dumps(results, indent=1), encoding="utf-8")
