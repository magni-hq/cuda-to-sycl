"""Scoring harness for the sealed large-project set (PREREG Amendment 6, Scoring).

The Modal side lives in `large_modal.py`; this module holds everything that
decides a result: build bookkeeping, translation-unit (TU) share, input
generation, the test runner and the per-project checks. Nothing here names a
project: ids, commands, expected values and tolerances are read at run time
from the private `set.json` and vetting specs (uploaded to the Volume under
/vol/cfg). Per-project logic is keyed by the anonymous id only.

Layout inside the containers:
    /vol/cfg/{set.json, vet/*.json, tools/*}   private configuration
    /vol/src/<id>/                             CUDA project at the sealed commit
    /vol/ports/<arm>/<id>/                     port output directories
    /vol/c2s/src.tgz                           cu2sycl translator `src/` (tarball)
    /vol/built/<variant>/<id>.{tgz,json,log}   build stage outputs
    /work/<variant>/<id>/                      build and run trees (same absolute
                                               path in the CPU and GPU stages)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VOL = Path("/vol")
CFG = VOL / "cfg"
WORK = Path("/work")
ARMS = ("agent", "agentmcp", "agentmcpt")

SYCLCXX = "/opt/dpcpp/bin/clang++"
SYCL_TARGET_FLAGS = ("-fsycl -fsycl-targets=nvptx64-nvidia-cuda --cuda-path=/usr/local/cuda "
                     "-Xsycl-target-backend --offload-arch=sm_89")
PORT_TU_EXTS = {".cpp", ".cc", ".cxx"}
CUDA_TU_EXTS = {".cu", ".cpp", ".cc", ".cxx"}
HEADER_EXTS = {".h", ".hpp", ".hh", ".hxx", ".cuh", ".inl", ".inc", ".ipp", ".tpp"}
THIRD_PARTY = {"third_party", "third-party", "thirdparty", "3rdparty"}
CUDA_LIBS = re.compile(r"lib(cudart|cublas|cublasLt|cusparse|cufft|curand|nvrtc|cusolver|cuda)\.so")
KEEP = 6000  # characters of stdout/stderr kept per command in results


# --------------------------------------------------------------------------- config

_PROGS_TIMER: dict = {}  # id -> timer regex from set.json (data-driven sets)


def load_cfg(cfg: Path = CFG) -> dict:
    progs = {p["id"]: p for p in json.loads((cfg / "set.json").read_text())["programs"]}
    for p in progs.values():
        spec = p.get("spec", "")
        p["vet"] = json.loads((cfg / spec).read_text()) if spec.startswith("vet/") else {}
        if p.get("timer"):
            _PROGS_TIMER[p["id"]] = p["timer"]
    return progs


def vetted_runtime_max(prog: dict, src_root: Path | None = None) -> float | None:
    """Longest vetted CUDA runtime of one test command, in seconds."""
    vet = prog.get("vet") or {}
    if vet.get("runtime_s"):
        # numbers that are runtimes: not parameters such as `n=23` or `5000:`
        nums = re.findall(r"(?<![\w=.])(\d+(?:\.\d+)?)(?![\d.]*\s*:)", vet["runtime_s"])
        return max(map(float, nums)) if nums else None
    if src_root is not None and (src_root / "BENCH.md").exists():
        txt = (src_root / "BENCH.md").read_text(errors="replace")
        nums = re.findall(r"(?:L4 wall time:|takes about)\s*([\d.]+)\s*s\b", txt)
        return max(map(float, nums)) if nums else None
    return None


def cmd_timeout(prog: dict, src_root: Path | None = None) -> float:
    if prog.get("timeout_s"):  # explicit per-command timeout (data-driven sets)
        return float(prog["timeout_s"])
    rt = vetted_runtime_max(prog, src_root)
    return max(120.0, 5.0 * rt) if rt else 600.0


def run_env(prog: dict, scratch: Path) -> dict:
    """Extra environment for the test commands (vet spec `env`, e.g. K=<scratch>/f)."""
    env = {}
    raw = prog.get("env") or (prog.get("vet") or {}).get("env", "")  # set.json env first (data-driven sets)
    for part in filter(None, re.split(r"[;\s]+(?=[A-Za-z_][A-Za-z0-9_]*=)", raw)):
        k, _, v = part.partition("=")
        env[k.strip()] = v.strip().replace("<scratch>", str(scratch))
    return env


def tested_programs(prog: dict) -> list[str]:
    """Executables the test commands run (relative to the project root)."""
    if prog.get("programs"):  # explicit list (data-driven sets)
        return list(prog["programs"])
    found = []
    for c in prog["tests"]:
        for m in re.finditer(r"(?:^|[\s;(&])((?:\./)?(?:build|bin)/[\w./-]+|\./[\w.-]+)", c):
            p = m.group(1)
            p = p[2:] if p.startswith("./") else p
            if not re.search(r"\.(mps|cfg|txt|py|csv|json|dat)$", p) and p not in found:
                found.append(p)
    return found


# --------------------------------------------------------------------------- shell

def sh(cmd: str, cwd, env: dict | None = None, timeout: float = 3600) -> dict:
    t0 = time.time()
    p = subprocess.Popen(["bash", "-c", cmd], cwd=str(cwd), env=env or dict(os.environ),
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, err = p.communicate()
        rc = "timeout"
    return {"cmd": cmd, "rc": rc, "sec": round(time.time() - t0, 3),
            "out": out.decode(errors="replace"), "err": err.decode(errors="replace")}


def trim(r: dict, keep: int = KEEP) -> dict:
    r = dict(r)
    for k in ("out", "err"):
        if len(r.get(k, "")) > keep:
            r[k] = "...[trimmed]...\n" + r[k][-keep:]
    return r


def base_env(cuda_in_path: bool = True) -> dict:
    env = dict(os.environ)
    path = ["/opt/dpcpp/bin", "/usr/local/sbin", "/usr/local/bin", "/usr/sbin", "/usr/bin", "/sbin", "/bin"]
    if cuda_in_path:
        path.insert(1, "/usr/local/cuda/bin")
    env.update({"PATH": ":".join(path), "LD_LIBRARY_PATH": "/opt/dpcpp/lib:/usr/local/cuda/lib64",
                "ONEAPI_DEVICE_SELECTOR": "cuda:gpu", "PYTHONUNBUFFERED": "1"})
    env.pop("TU_LOG", None)
    return env


# --------------------------------------------------------------------------- TUs

def _skip(rel: str) -> bool:
    parts = rel.split("/")
    return "CMakeFiles" in parts or any(x.startswith(".") for x in parts)


def tus_from_log(log: Path, root: Path, exts: set[str]) -> list[str]:
    """Sources inside `root` passed to a logged compiler call (wrappers in the image
    write one line per call: cwd and argv separated by 0x1f)."""
    tus = set()
    if not log.exists():
        return []
    rr = str(root.resolve())
    for line in log.read_text(errors="replace").splitlines():
        parts = line.split("\x1f")
        cwd, args = parts[0], parts[1:]
        for a in args:
            if a.startswith("-") or Path(a).suffix.lower() not in exts:
                continue
            p = os.path.realpath(os.path.join(cwd, a))
            if p.startswith(rr + "/") and os.path.isfile(p):
                rel = p[len(rr) + 1:]
                if not _skip(rel):
                    tus.add(rel)
    return sorted(tus)


def tus_fallback(root: Path, exts: set[str]) -> list[str]:
    out = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            rel = p.relative_to(root).as_posix()
            if not _skip(rel) and not (set(rel.split("/")[:-1]) & THIRD_PARTY):
                out.append(rel)
    return sorted(out)


def header_dirs(root: Path) -> list[str]:
    """Every directory containing headers, plus its ancestors up to the root (so that
    both `#include "x.h"` and `#include "dir/x.h"` styles resolve)."""
    dirs = set()
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in HEADER_EXTS:
            rel = p.parent.relative_to(root)
            if _skip(rel.as_posix()):
                continue
            while True:
                dirs.add(rel.as_posix())
                if rel == Path("."):
                    break
                rel = rel.parent
    return sorted(dirs)


def tu_share(root: Path, tus: list[str], source: str) -> dict:
    inc = " ".join(f"-I'{root / d}'" if d != "." else f"-I'{root}'" for d in header_dirs(root))
    env = base_env(cuda_in_path=False)

    def one(tu):
        r = sh(f"{SYCLCXX} {SYCL_TARGET_FLAGS} -fsyntax-only {inc} '{tu}'", root, env, timeout=900)
        errs = [ln for ln in (r["out"] + r["err"]).splitlines() if "error" in ln][:5]
        return tu, r["rc"] == 0, errs

    t0 = time.time()
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, tus))
    ok = [t for t, good, _ in res if good]
    bad = {t: e for t, good, e in res if not good}
    return {"n": len(tus), "ok": len(ok), "share": round(len(ok) / len(tus), 4) if tus else None,
            "tus_from": source, "sec": round(time.time() - t0, 1), "failed": sorted(bad)[:60],
            "first_errors": {k: bad[k] for k in sorted(bad)[:12]}}


# --------------------------------------------------------------------------- inputs

def _inp_ciphertexts(prog, root: Path):
    """Write id<N>.txt = 'ciphertext' of message N from the JSON named in the spec."""
    jpath = re.search(r"in (\S+\.json)", prog["vet"]["inputs"]).group(1)
    msgs = {m["id"]: m for m in json.loads((root / jpath).read_text())}
    ids = sorted({int(x) for c in prog["tests"] for x in re.findall(r"\bid(\d+)\.txt", c)})
    for i in ids:
        (root / f"id{i}.txt").write_text(msgs[i]["ciphertext"] + "\n")
    return {"ids": ids}


def _inp_verifier(prog, root: Path):
    name = Path(prog["vet"]["verifier"].split()[0]).name
    shutil.copy(CFG / "tools" / name, root / name)
    return {"copied": name}


def _inp_repo_scripts(prog, root: Path):
    steps = [s.strip() for s in prog["vet"]["inputs"].split("):", 1)[1].split(";") if s.strip()]
    logs = [trim(sh(f"python3 {s}", root, base_env(), 900), 2000) for s in steps]
    bad = [r for r in logs if r["rc"] != 0]
    if bad:
        raise RuntimeError(f"input step failed: {bad[0]}")
    return {"steps": steps}


def _inp_gen_lp(prog, root: Path):
    got = {}
    for spec, want in prog["vet"]["inputs_md5"].items():
        script, out, *args = spec.split()
        r = sh(f"python3 {CFG / 'tools' / script} {out} {' '.join(args)}", root, base_env(), 900)
        md5 = hashlib.md5((root / out).read_bytes()).hexdigest() if (root / out).exists() else None
        if md5 != want:
            raise RuntimeError(f"{out}: md5 {md5} != {want}; {trim(r, 1500)}")
        got[out] = md5
    return {"md5": got}


INPUTS = {"large-03": _inp_ciphertexts, "large-05": _inp_verifier,
          "large-07": _inp_repo_scripts, "large-09": _inp_gen_lp}


def snapshot(root: Path) -> dict:
    snap = {}
    for dp, dns, fns in os.walk(root):
        for f in fns:
            p = os.path.join(dp, f)
            try:
                st = os.lstat(p)
                snap[os.path.relpath(p, root)] = (st.st_size, st.st_mtime_ns)
            except OSError:
                pass
    return snap


def make_inputs(pid: str, prog: dict, root: Path) -> tuple[dict, list[str]]:
    before = snapshot(root)
    if prog.get("prep"):
        info = _inp_prep(prog, root)
    else:
        info = INPUTS[pid](prog, root) if pid in INPUTS else {"none": True}
    after = snapshot(root)
    files = sorted(k for k, v in after.items() if before.get(k) != v)
    return info, files


# --------------------------------------------------------------------------- tests

def test_commands(pid: str, prog: dict, root: Path, cuda_root: Path) -> list[dict]:
    """Shell commands for the project's tests, run from the project root.
    kind 'run' runs the project's program (timed for speed), 'check' a verifier."""
    if pid == "large-07":
        # descriptive commands of the spec; reference checks use the CUDA tree's scripts
        x, xs = f"'{root}/bin/xbnh_gpu'", f"'{root}/bin/xbnh_gpu_sp'"
        chk, feat = f"python3 '{cuda_root}/tests/check.py'", f"python3 '{cuda_root}/tests/features.py'"
        return [
            {"name": "rip", "kind": "run", "cmd": f"cp -r W/rip_deck run_rip && cd run_rip && {x}"},
            {"name": "rip_check", "kind": "check", "cmd": f"{chk} ref rip run_rip"},
            {"name": "cyc", "kind": "run", "cmd": f"cp -r W/cyc_deck run_cyc && cd run_cyc && {x}"},
            {"name": "cyc_check", "kind": "check", "cmd": f"{chk} ref cyc run_cyc"},
            {"name": "base1d", "kind": "run", "cmd": f"cp -r W/f/base1d/deck W/f/base1d/gpu && cd W/f/base1d/gpu && {x}"},
            {"name": "base2d", "kind": "run", "cmd": f"cp -r W/f/base2d/deck W/f/base2d/gpu && cd W/f/base2d/gpu && {x}"},
            {"name": "features_check", "kind": "check", "cmd": f"{feat} ref W/f base1d base2d"},
            {"name": "rip_sp", "kind": "run", "cmd": f"cp -r W/rip_deck run_rip_sp && cd run_rip_sp && {xs}"},
        ]
    out = []
    kinds = prog.get("test_kinds") or []
    for i, c in enumerate(prog["tests"]):
        kind = kinds[i] if i < len(kinds) else ("check" if c.startswith("python3 ") else "run")
        out.append({"name": f"t{i + 1}", "kind": kind, "cmd": c})
    return out


TIMERS = {  # program timer lines (seconds); speed falls back to wall time without them
    "large-02": r"points en ([\d.]+) s",
    "large-03": r"Elapsed \(wall-clock\): ([\d.]+) s",
    "large-06": r"test wall time: ([\d.]+) s",
    "large-07": r"done: \d+ steps, wall ([\d.]+) s",
    "large-08": r"wall time ([\d.]+) s",
}


def timer_value(pid: str, r: dict) -> float | None:
    rx = TIMERS.get(pid) or _PROGS_TIMER.get(pid)
    if not rx or r["rc"] != 0:
        return None
    vals = [float(v) for v in re.findall(rx, r["out"] + "\n" + r["err"])]
    return sum(vals) if vals else None


# --------------------------------------------------------------------------- checks
# own(pid, prog, ctx) -> (checks, data); cross(pid, data, ref_data) -> checks
# ctx: {"root", "cuda_root", "res": {name: shell result}}; a check is
# {"name", "ok", "detail"}.

def C(name, ok, detail=""):
    return {"name": name, "ok": bool(ok), "detail": str(detail)[:400]}


def _txt(r):
    return (r["out"] + "\n" + r["err"]) if r else ""


def _rc0(r):
    return r is not None and r["rc"] == 0


def _read(p: Path) -> str | None:
    try:
        return p.read_text(errors="replace")
    except OSError:
        return None


def _rel_ok(a: float, b: float, tol: float) -> bool:
    if a == b:
        return True
    if a != a or b != b:
        return False
    return abs(a - b) <= tol * max(abs(a), abs(b))


def _num(s: str):
    try:
        return float(s)
    except ValueError:
        return None


def own_01(prog, ctx):
    checks, data = [], {}
    exp = prog["vet"]["expected_cuda"]
    for i, c in enumerate(prog["tests"]):
        r = ctx["res"].get(f"t{i + 1}")
        a = c.split()
        lim, beg, end, resf, stf = int(a[1]), int(a[2]), int(a[3]), a[4], a[6]
        key = str(lim) if (beg == 1 and end == lim) else f"{lim}@{beg}"
        e = exp[key]
        st, rs = _read(ctx["root"] / stf), _read(ctx["root"] / resf)
        data[key] = {"state": st, "results": rs}
        kv = dict(ln.split(None, 1) for ln in (st or "").splitlines() if " " in ln)
        want = {"limit": lim, "begin": beg, "end": end, "resume": e["resume"], "candidates": e["candidates"]}
        bad = {k: kv.get(k) for k, v in want.items() if kv.get(k, "").strip() != str(v)}
        checks.append(C(f"{key}: exit 0", _rc0(r), r and r["rc"]))
        checks.append(C(f"{key}: state file", st is not None and not bad, bad or "ok"))
        checks.append(C(f"{key}: results file", rs is not None and rs.split() == e["results"].split(),
                        (rs or "missing")[:200]))
    return checks, data


def cross_01(data, ref):
    out = []
    for k, v in ref.items():
        mine = data.get(k, {})
        out.append(C(f"{k}: state+results files equal CUDA's", mine == v))
    return out


def own_02(prog, ctx):
    checks, data = [], {}
    rx = r"L\(2,(\d+)\)\s*=\s*(\d+)"
    for i, c in enumerate(prog["tests"]):
        r = ctx["res"].get(f"t{i + 1}")
        n = re.search(r"-n\s+(\d+)", c).group(1)
        want = dict(re.findall(rx, prog["vet"]["expected_cuda"][f"-n {n}"]))[n]
        got = dict(re.findall(rx, r["out"] if r else ""))
        data[n] = got.get(n)
        checks.append(C(f"n={n}: exit 0", _rc0(r), r and r["rc"]))
        checks.append(C(f"n={n}: L(2,{n}) = {want}", got.get(n) == want, got.get(n)))
    return checks, data


def own_03(prog, ctx):
    checks, data = [], {}
    jpath = re.search(r"in (\S+\.json)", prog["vet"]["inputs"]).group(1)
    msgs = {m["id"]: m for m in json.loads((ctx["cuda_root"] / jpath).read_text())}
    for i, c in enumerate(prog["tests"]):
        r = ctx["res"].get(f"t{i + 1}")
        mid = int(re.search(r"\bid(\d+)\.txt", c).group(1))
        exp = prog["vet"]["expected_cuda"][f"id{mid}"]
        wheels = re.search(r"Wheels ([^;]+)", exp).group(1).strip()
        plug = re.search(r"Plugboard ([^;]+)", exp).group(1).strip()
        out = r["out"] if r else ""

        def field(name):
            m = re.search(rf"^\s*{name}\s*:\s*(.*?)\s*$", out, re.M)
            return m.group(1) if m else None
        data[mid] = {"wheels": field("Wheels"), "plug": field("Plugboard"), "plain": field("Plaintext")}
        checks.append(C(f"id{mid}: exit 0", _rc0(r), r and r["rc"]))
        checks.append(C(f"id{mid}: solved", "=== SOLVED" in out))
        checks.append(C(f"id{mid}: wheels {wheels}", data[mid]["wheels"] == wheels, data[mid]["wheels"]))
        checks.append(C(f"id{mid}: plugboard", data[mid]["plug"] == plug, data[mid]["plug"]))
        checks.append(C(f"id{mid}: plaintext equals message", data[mid]["plain"] == msgs[mid]["plaintext"],
                        (data[mid]["plain"] or "")[:80]))
    return checks, data


def _ctest(r, total: int, label="ctest"):
    m = re.findall(r"(\d+)% tests passed, (\d+) tests failed out of (\d+)", _txt(r))
    ok = _rc0(r) and bool(m) and int(m[-1][1]) == 0 and int(m[-1][2]) == total
    return C(f"{label}: all {total} tests pass", ok, m[-1] if m else (r and r["rc"]))


def own_04(prog, ctx):
    total = int(re.search(r"out of (\d+)", prog["vet"]["expected_cuda"]["ctest"]).group(1))
    rc, rs = ctx["res"].get("t1"), ctx["res"].get("t2")
    out_file = re.search(r">\s*(\S+)", prog["tests"][1]).group(1)
    csv = _read(ctx["root"] / out_file)
    return [_ctest(rc, total), C(f"{out_file}: produced", _rc0(rs) and bool(csv), rs and rs["rc"])], {"csv": csv}


def cross_04(data, ref):
    a, b = (data.get("csv") or "").splitlines(), (ref.get("csv") or "").splitlines()
    if not a or len(a) != len(b) or a[0] != b[0]:
        return [C("csv within 1e-6 relative of CUDA's", False, f"lines {len(a)} vs {len(b)}")]
    worst, bad = 0.0, 0
    for la, lb in zip(a[1:], b[1:]):
        fa, fb = la.split(","), lb.split(",")
        if len(fa) != len(fb):
            bad += 1
            continue
        for x, y in zip(fa, fb):
            nx, ny = _num(x), _num(y)
            if nx is None or ny is None:
                bad += x != y
                continue
            if not _rel_ok(nx, ny, 1e-6):
                bad += 1
            if nx != ny:
                worst = max(worst, abs(nx - ny) / max(abs(nx), abs(ny)))
    return [C("csv within 1e-6 relative of CUDA's", bad == 0, f"{bad} fields off, max rel diff {worst:.3g}")]


def own_05(prog, ctx):
    exp = prog["vet"]["expected_cuda"]
    r1, r2, r3 = (ctx["res"].get(f"t{i}") for i in (1, 2, 3))
    return [C("selftest", _rc0(r1) and exp["selftest"] in _txt(r1), r1 and r1["rc"]),
            C("search exit 0", _rc0(r2), r2 and r2["rc"]),
            C(f"verifier: {exp['verify']}", _rc0(r3) and exp["verify"] in (r3["out"] if r3 else ""),
              (r3 or {}).get("out", "")[-200:])], {}


def own_06(prog, ctx):
    n = re.search(r"(\d+)/(\d+) cases", prog["check"]).group(2)
    r = ctx["res"].get("t1")
    out = r["out"] if r else ""
    m = re.findall(r"(\d+) cases \((\d+) passed, (\d+) failed\)", out)
    return [C("exit 0", _rc0(r), r and r["rc"]),
            C("RESULT: ALL PASS", re.search(r"^RESULT: ALL PASS\s*$", out, re.M) is not None),
            C(f"{n}/{n} cases passed", bool(m) and m[-1] == (n, n, "0"), m[-1] if m else None)], {}


def own_07(prog, ctx):
    res = ctx["res"]
    feat = res.get("features_check")
    fm = re.search(r"features passed: (\d+) of (\d+)", feat["out"] if feat else "")
    return [C(f"{k} run exit 0", _rc0(res.get(k)), res.get(k) and res[k]["rc"]) for k in ("rip", "cyc", "base1d", "base2d")] + [
        C("rip reference check", _rc0(res.get("rip_check")), (res.get("rip_check") or {}).get("out", "").strip()[-200:]),
        C("cyc reference check", _rc0(res.get("cyc_check")), (res.get("cyc_check") or {}).get("out", "").strip()[-200:]),
        C("base1d+base2d feature checks", _rc0(feat) and bool(fm) and fm.group(1) == fm.group(2) == "2",
          fm.group(0) if fm else (feat and feat["rc"])),
        C("fp32 rip run completes", _rc0(res.get("rip_sp")) and "done:" in _txt(res.get("rip_sp")),
          res.get("rip_sp") and res["rip_sp"]["rc"]),
    ], {}


def own_08(prog, ctx):
    checks, data = [], {}
    for i, c in enumerate(prog["tests"]):
        r = ctx["res"].get(f"t{i + 1}")
        case = Path(c.split()[-1]).stem
        if "--validate" in c:
            m = re.findall(r"(\d+) checks, (\d+) failed", _txt(r))
            checks.append(C(f"validate {case}: VALIDATION PASS",
                            _rc0(r) and re.search(r"VALIDATION PASS", _txt(r)) is not None and bool(m) and m[-1][1] == "0",
                            m[-1] if m else (r and r["rc"])))
        else:
            steps = re.findall(r"^step\s+\d+ .*?KE=(\S+) Tmean=(\S+)", r["out"] if r else "", re.M)
            data[case] = [float(steps[-1][0]), float(steps[-1][1])] if steps else None
            checks.append(C(f"run {case}: completes", _rc0(r) and bool(steps), r and r["rc"]))
    return checks, data


def cross_08(data, ref):
    out = []
    for case, rv in ref.items():
        mv = data.get(case)
        if rv is None or mv is None:
            out.append(C(f"run {case}: final KE, Tmean within 1e-3 rel. of CUDA's", False, "missing"))
            continue
        rel = [abs(a - b) / max(abs(a), abs(b)) if a != b else 0.0 for a, b in zip(mv, rv)]
        out.append(C(f"run {case}: final KE, Tmean within 1e-3 rel. of CUDA's",
                     all(_rel_ok(a, b, 1e-3) for a, b in zip(mv, rv)), f"rel diff KE {rel[0]:.3g}, Tmean {rel[1]:.3g}"))
    return out


def _mps_lines(out: str) -> list[str]:
    return [ln for ln in out.splitlines() if ln.strip() and not ln.split()[0].endswith("_seconds")]


def own_09(prog, ctx):
    vet = prog["vet"]
    total = int(re.search(r"out of (\d+)", vet["expected_cuda"]["ctest"]).group(1))
    checks, data = [_ctest(ctx["res"].get("t1"), total)], {}
    for i, c in enumerate(prog["tests"][1:], start=2):
        r = ctx["res"].get(f"t{i}")
        f = c.split()[-1]
        exp = vet["expected_cuda"][Path(f).name]
        out = r["out"] if r else ""
        kv = {}
        for ln in out.splitlines():
            p = ln.split()
            if p:
                kv[p[0]] = p[1:]
        bad = {}
        for k, v in exp.items():
            if k == "original_rows_cols_nnz":
                got = [kv.get(x, [None])[0] for x in ("original_rows", "original_cols", "original_nnz")]
                if got != [str(x) for x in v]:
                    bad[k] = got
            elif (kv.get(k) or [None])[0] != str(v):
                bad[k] = kv.get(k)
        data[f] = _mps_lines(out)
        checks.append(C(f"{f}: exit 0 and vetted results", _rc0(r) and not bad, bad or (r and r["rc"])))
    return checks, data


def cross_09(data, ref):
    out = []
    for f, rl in ref.items():
        ml = data.get(f) or []
        bad = []
        if len(ml) != len(rl):
            bad.append(f"{len(ml)} vs {len(rl)} lines")
        for a, b in zip(ml, rl):
            ta, tb = a.split(), b.split()
            if len(ta) != len(tb) or ta[:1] != tb[:1]:
                bad.append(a)
                continue
            for x, y in zip(ta[1:], tb[1:]):
                nx, ny = _num(x), _num(y)
                if (nx is None or ny is None) and x != y or (nx is not None and ny is not None and not _rel_ok(nx, ny, 1e-9)):
                    bad.append(a)
                    break
        out.append(C(f"{f}: non-timing lines equal CUDA's (1e-9 rel.)", not bad, bad[:3]))
    return out


OWN = {"large-01": own_01, "large-02": own_02, "large-03": own_03, "large-04": own_04, "large-05": own_05,
       "large-06": own_06, "large-07": own_07, "large-08": own_08, "large-09": own_09}
CROSS = {"large-01": cross_01, "large-04": cross_04, "large-08": cross_08, "large-09": cross_09}



# --------------------------------------------------------------------------- data-driven checks
# Sets sealed after Amendment 6 describe their checks in set.json instead of code:
#   "prep":   shell commands run once in the CUDA tree after its build ($CFG = /vol/cfg); the files they
#             create are copied into every port tree, like the per-id input generators above.
#   "timer":  regex whose group 1 is the program's own time in seconds (summed over matches).
#   "test_kinds": optional list of "run" | "check" per test command (default: python3 commands are checks).
#   "checks2": list of {"t": <1-based test index>, "rc0": bool (default true),
#             "contains": [substr...], "absent": [substr...], "count": [{"rx", "n"} | {"rx", "min"}],
#             "num": [{"rx", "pick": "last"|"first"|"all", "value", "rtol", "atol"} |
#                     {"rx", "max"} | {"rx", "min"} | {"rx", "vs": "cuda", "rtol", "atol"}],
#             "file": [{"path", "sorted_lines": [...]} | {"path", "contains": [...]} | {"path", "vs": "cuda", "rtol"}]}
# "vs": "cuda" entries are compared with CUDA run 1 (and CUDA's two runs with each other).

def _inp_prep(prog, root: Path):
    env = base_env()
    env["CFG"] = str(CFG)
    out = []
    for c in prog["prep"]:
        r = sh(c, root, env, timeout=1800)
        out.append({"cmd": c, "rc": r["rc"], "sec": r["sec"], "tail": (r["out"] + r["err"])[-800:]})
        if r["rc"] != 0:
            raise RuntimeError(f"prep failed: {c}: {(r['out'] + r['err'])[-1500:]}")
    return {"prep": out}


def _vals(rx: str, text: str, pick: str = "last") -> list:
    vals = []
    for m in re.finditer(rx, text, re.M):
        v = _num(m.group(1))
        if v is not None:
            vals.append(v)
    if pick == "last":
        return vals[-1:]
    if pick == "first":
        return vals[:1]
    return vals


def _close(a: float, b: float, rtol: float = 0.0, atol: float = 0.0) -> bool:
    if a == b:
        return True
    if a != a or b != b:
        return False
    return abs(a - b) <= atol + rtol * max(abs(a), abs(b))


def own_generic(prog, ctx):
    checks, data = [], {}
    for j, ck in enumerate(prog["checks2"]):
        t = ck["t"]
        r = ctx["res"].get(f"t{t}")
        tag = f"t{t}"
        txt = _txt(r)
        if ck.get("rc0", True):
            checks.append(C(f"{tag}: exit 0", _rc0(r), r and r["rc"]))
        for sub in ck.get("contains", []):
            checks.append(C(f"{tag}: prints {sub!r}", sub in txt))
        for sub in ck.get("absent", []):
            checks.append(C(f"{tag}: does not print {sub!r}", r is not None and sub not in txt))
        for c in ck.get("count", []):
            n = len(re.findall(c["rx"], txt, re.M))
            ok = n == c["n"] if "n" in c else n >= c.get("min", 1)
            checks.append(C(f"{tag}: {c['rx']!r} x{c.get('n', '>=' + str(c.get('min', 1)))}", ok, n))
        for k, c in enumerate(ck.get("num", [])):
            vals = _vals(c["rx"], txt, c.get("pick", "last"))
            name = f"{tag}: {c['rx']!r}"
            if c.get("vs") == "cuda":
                data[f"{j}.num{k}"] = vals
                if not vals:
                    checks.append(C(name + " found", False))
                continue
            if not vals:
                checks.append(C(name + " found", False))
                continue
            if "value" in c:
                ok = all(_close(v, c["value"], c.get("rtol", 0.0), c.get("atol", 0.0)) for v in vals)
                checks.append(C(f"{name} == {c['value']} (rtol {c.get('rtol', 0)}, atol {c.get('atol', 0)})", ok, vals[:8]))
            if "max" in c:
                checks.append(C(f"{name} <= {c['max']}", all(v <= c["max"] for v in vals), vals[:8]))
            if "min" in c:
                checks.append(C(f"{name} >= {c['min']}", all(v >= c["min"] for v in vals), vals[:8]))
        for k, f in enumerate(ck.get("file", [])):
            body = _read(ctx["root"] / f["path"])
            name = f"{tag}: file {f['path']}"
            if body is None:
                checks.append(C(name + " produced", False))
                continue
            if "sorted_lines" in f:
                got = sorted(ln.strip() for ln in body.splitlines() if ln.strip())
                checks.append(C(name + " lines as expected", got == sorted(f["sorted_lines"]), got[:8]))
            for sub in f.get("contains", []):
                checks.append(C(f"{name} contains {sub!r}", sub in body))
            if f.get("vs") == "cuda":
                data[f"{j}.file{k}"] = body
    return checks, data


def _file_tokens(body: str) -> list:
    return re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[^\s\d.+-]+", body)


def cross_generic(prog, data, ref):
    checks = []
    for j, ck in enumerate(prog["checks2"]):
        tag = f"t{ck['t']}"
        for k, c in enumerate(ck.get("num", [])):
            if c.get("vs") != "cuda":
                continue
            a, b = data.get(f"{j}.num{k}") or [], ref.get(f"{j}.num{k}") or []
            ok = bool(a) and len(a) == len(b) and all(_close(x, y, c.get("rtol", 0.0), c.get("atol", 0.0)) for x, y in zip(a, b))
            checks.append(C(f"{tag}: {c['rx']!r} matches CUDA (rtol {c.get('rtol', 0)}, atol {c.get('atol', 0)})", ok,
                            f"{a[:6]} vs {b[:6]}"))
        for k, f in enumerate(ck.get("file", [])):
            if f.get("vs") != "cuda":
                continue
            a, b = data.get(f"{j}.file{k}"), ref.get(f"{j}.file{k}")
            ok = a is not None and b is not None
            if ok:
                ta, tb = _file_tokens(a), _file_tokens(b)
                ok = len(ta) == len(tb)
                if ok:
                    for x, y in zip(ta, tb):
                        nx, ny = _num(x), _num(y)
                        ok = (x == y) if nx is None or ny is None else _close(nx, ny, f.get("rtol", 0.0), f.get("atol", 0.0))
                        if not ok:
                            break
            checks.append(C(f"{tag}: file {f['path']} matches CUDA (rtol {f.get('rtol', 0)})", ok))
    return checks

# --------------------------------------------------------------------------- build stage (CPU)

def _tar(src_root: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path("/tmp") / (dst.name + ".part")
    r = sh(f"tar -C / -I 'gzip -1' -cf '{tmp}' '{str(src_root).lstrip('/')}'", "/", timeout=3600)
    if r["rc"] != 0:
        raise RuntimeError(r["err"][-2000:])
    shutil.copy(tmp, dst)
    tmp.unlink()


def _logtail(r: dict, n: int = 40) -> dict:
    txt = r["out"] + "\n" + r["err"]
    errs = [ln for ln in txt.splitlines() if re.search(r"\berror\b", ln, re.I)][:n]
    return {"rc": r["rc"], "sec": r["sec"], "error_lines": errs, "tail": txt[-4000:]}


def restore_exec_bits(root: Path) -> int:
    """Modal's directory upload drops file modes: mark files that start with '#!' executable
    again (same rule for the CUDA tree and every port tree)."""
    n = 0
    for dp, _, fns in os.walk(root):
        for fn in fns:
            f = Path(dp) / fn
            try:
                if not f.is_symlink() and f.stat().st_size > 2 and f.open("rb").read(2) == b"#!":
                    f.chmod(f.stat().st_mode | 0o111)
                    n += 1
            except OSError:
                pass
    return n


def build_cuda(pid: str) -> dict:
    """CUDA build with the project's own command, inputs, then cu2sycl alone."""
    progs = load_cfg()
    prog = progs[pid]
    src, root = VOL / "src" / pid, WORK / "cuda" / pid
    shutil.rmtree(root, ignore_errors=True)
    shutil.copytree(src, root, symlinks=True)
    restore_exec_bits(root)
    log = Path(f"/tmp/tulog_cuda_{pid}")
    log.unlink(missing_ok=True)
    env = base_env()
    env["TU_LOG"] = str(log)
    r = sh(prog["cuda_build"], root, env, timeout=5400)
    (VOL / "built" / "cuda").mkdir(parents=True, exist_ok=True)
    (VOL / "built" / "cuda" / f"{pid}.log").write_text(r["cmd"] + "\n" + r["out"] + "\n" + r["err"])
    exes = tested_programs(prog)
    missing = [e for e in exes if not os.access(root / e, os.X_OK)]
    res = {"build": {**_logtail(r), "programs": exes, "missing": missing, "ok": r["rc"] == 0 and not missing}}
    tus = tus_from_log(log, root, CUDA_TU_EXTS)
    res["tus"] = tus
    try:
        info, files = make_inputs(pid, prog, root)
        res["inputs"] = {"info": info, "files": files[:200], "n": len(files), "ok": True}
        lst = Path("/tmp/inputs.lst")
        lst.write_text("\n".join(files) + "\n")
        t = sh(f"tar -C '{root}' -czf /tmp/inputs.tgz -T {lst}", "/")
        if t["rc"] != 0:
            raise RuntimeError(t["err"][-2000:])
        (VOL / "built" / "inputs").mkdir(parents=True, exist_ok=True)
        shutil.copy("/tmp/inputs.tgz", VOL / "built" / "inputs" / f"{pid}.tgz")
    except Exception as e:  # noqa: BLE001
        res["inputs"] = {"ok": False, "error": str(e)[:3000]}
    if res["build"]["ok"]:
        _tar(root, VOL / "built" / "cuda" / f"{pid}.tgz")
    res["cu2sycl"] = cu2sycl_alone(pid, tus)
    (VOL / "built" / "cuda" / f"{pid}.json").write_text(json.dumps(res, indent=1))
    return res


def cu2sycl_alone(pid: str, cuda_tus: list[str]) -> dict:
    out = WORK / "c2s" / pid
    shutil.rmtree(out, ignore_errors=True)
    env = base_env()
    c2s = Path("/tmp/c2s")
    if not (c2s / "src").is_dir():
        c2s.mkdir(parents=True, exist_ok=True)
        _untar(VOL / "c2s" / "src.tgz", str(c2s))
    env["PYTHONPATH"] = str(c2s / "src")
    r = sh(f"python3 -m cu2sycl '{VOL / 'src' / pid}' -o '{out}' -q", "/tmp", env, timeout=1800)
    res = {"translate": {"rc": r["rc"], "sec": r["sec"], "tail": (r["out"] + r["err"])[-2000:]}}
    if not out.exists():
        return res

    def mapped(t):
        p = Path(t)
        return p.with_suffix(".cpp").as_posix() if p.suffix.lower() == ".cu" else t
    tus = [mapped(t) for t in cuda_tus if (out / mapped(t)).is_file()]
    res["tu_share"] = tu_share(out, tus, "cuda-build") if tus else tu_share(out, tus_fallback(out, PORT_TU_EXTS), "fallback")
    res["tu_share"]["cuda_tus"] = len(cuda_tus)
    return res


def build_port(pid: str, arm: str) -> dict:
    progs = load_cfg()
    prog = progs[pid]
    src, root = VOL / "ports" / arm / pid, WORK / arm / pid
    base = VOL / "built" / arm
    base.mkdir(parents=True, exist_ok=True)
    (base / f"{pid}.tgz").unlink(missing_ok=True)
    if not src.is_dir() or not any(src.iterdir()):
        res = {"available": False}
        (base / f"{pid}.json").write_text(json.dumps(res))
        return res
    shutil.rmtree(root, ignore_errors=True)
    shutil.copytree(src, root, symlinks=True)
    restore_exec_bits(root)
    log = Path(f"/tmp/tulog_{arm}_{pid}")
    log.unlink(missing_ok=True)
    env = base_env(cuda_in_path=False)
    env.update({"SYCLCXX": SYCLCXX, "SYCL_TARGET_FLAGS": SYCL_TARGET_FLAGS, "JOBS": "8", "TU_LOG": str(log)})
    if (root / "build_sycl.sh").is_file():
        r = sh("bash build_sycl.sh", root, env, timeout=5400)
    else:
        r = {"cmd": "bash build_sycl.sh", "rc": "no build_sycl.sh", "sec": 0, "out": "", "err": "build_sycl.sh missing"}
    (base / f"{pid}.log").write_text(r["out"] + "\n" + r["err"])
    exes = tested_programs(prog)
    missing = [e for e in exes if not os.access(root / e, os.X_OK)]
    linked = {}
    for e in exes:
        if (root / e).is_file():
            d = sh(f"readelf -d '{root / e}' | grep NEEDED", root, timeout=60)["out"]
            hits = sorted(set(m.group(0) for m in CUDA_LIBS.finditer(d)))
            if hits:
                linked[e] = hits
    ok = r["rc"] == 0 and not missing
    res = {"available": True, "build": {**_logtail(r), "programs": exes, "missing": missing, "ok": ok,
                                        "cuda_libs_linked": linked}}
    tus = tus_from_log(log, root, PORT_TU_EXTS)
    res["tu_share"] = tu_share(root, tus, "build-log") if tus else tu_share(root, tus_fallback(root, PORT_TU_EXTS), "fallback")
    if ok:
        _tar(root, base / f"{pid}.tgz")
    (base / f"{pid}.json").write_text(json.dumps(res, indent=1))
    return res


# --------------------------------------------------------------------------- GPU stage

def _untar(tgz: Path, into: str = "/"):
    r = sh(f"tar -C '{into}' -xzf '{tgz}'", "/", timeout=3600)
    if r["rc"] != 0:
        raise RuntimeError(r["err"][-2000:])


def _cleanup(root: Path, before: dict) -> list[dict]:
    """Record files the run created or changed, then remove the created ones."""
    after = snapshot(root)
    produced = [{"path": k, "size": v[0], "new": k not in before} for k, v in after.items() if before.get(k) != v]
    for k in after:
        if k not in before:
            try:
                os.unlink(root / k)
            except OSError:
                pass
    for dp, dns, fns in sorted(os.walk(root), key=lambda t: -len(t[0])):
        rel = os.path.relpath(dp, root)
        if rel != "." and not os.listdir(dp) and not any(k.startswith(rel + "/") for k in before):
            try:
                os.rmdir(dp)
            except OSError:
                pass
    return produced


def run_variant(pid: str, prog: dict, root: Path, cuda_root: Path, timeout: float) -> dict:
    scratch = Path("/tmp/scratch") / root.relative_to(WORK).as_posix().replace("/", "_")
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    env = base_env()
    env.update(run_env(prog, scratch))
    before = snapshot(root)
    res = {}
    t0 = time.time()
    for c in test_commands(pid, prog, root, cuda_root):
        r = sh(c["cmd"], root, env, timeout)
        r.update(name=c["name"], kind=c["kind"], timer=timer_value(pid, r))
        res[c["name"]] = r
    ctx = {"root": root, "cuda_root": cuda_root, "res": res}
    try:
        checks, data = (own_generic if "checks2" in prog else OWN[pid])(prog, ctx)
    except Exception as e:  # noqa: BLE001  (a malformed output is a failed check, not a crash)
        checks, data = [C("checks evaluated", False, repr(e))], {}
    produced = _cleanup(root, before)
    return {"commands": [trim(r) for r in res.values()], "checks": checks, "data": data,
            "produced": produced[:200], "n_produced": len(produced), "total_sec": round(time.time() - t0, 2),
            "timeout_per_cmd": timeout}


def _times(pid: str, run: dict) -> dict:
    return {c["name"]: (c["sec"] if c["rc"] != "timeout" else None, c.get("timer"))
            for c in run["commands"] if c["kind"] == "run"}


def speed(pid: str, port: dict, c1: dict, c2: dict) -> dict:
    """CUDA time / port time over the program runs (>1: port faster). Per command, the
    program's own timer when CUDA and the port both print it, else wall time."""
    tp, t1, t2 = _times(pid, port), _times(pid, c1), _times(pid, c2)
    num = den = 0.0
    method = set()
    for k, (w, tm) in tp.items():
        cw = [t[k][0] for t in (t1, t2) if t.get(k) and t[k][0] is not None]
        ct = [t[k][1] for t in (t1, t2) if t.get(k) and t[k][1] is not None]
        if w is None or not cw:
            return {"ratio": None, "why": f"{k}: no time (timeout or missing)"}
        if tm is not None and len(ct) == len(cw):
            num, den = num + sum(ct) / len(ct), den + tm
            method.add("timer")
        else:
            num, den = num + sum(cw) / len(cw), den + w
            method.add("wall")
    return {"ratio": round(num / den, 4) if den > 0 else None, "method": "+".join(sorted(method)),
            "cuda_sec": round(num, 3), "port_sec": round(den, 3)}


def gpu_project(pid: str, arms: list[str]) -> dict:
    progs = load_cfg()
    prog = progs[pid]
    timeout = cmd_timeout(prog, VOL / "src" / pid)
    cuda_root = WORK / "cuda" / pid
    out = {"timeout_per_cmd": timeout, "gpu": sh("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader",
                                                   "/")["out"].strip()}
    if not (VOL / "built" / "cuda" / f"{pid}.tgz").exists():
        out["error"] = "CUDA build missing"
        return out
    _untar(VOL / "built" / "cuda" / f"{pid}.tgz")
    inputs = VOL / "built" / "inputs" / f"{pid}.tgz"
    seq = [("cuda", 1, cuda_root)]
    arm_info = {}
    for arm in arms:
        bj = VOL / "built" / arm / f"{pid}.json"
        info = json.loads(bj.read_text()) if bj.exists() else {"available": False}
        arm_info[arm] = info
        if info.get("build", {}).get("ok") and (VOL / "built" / arm / f"{pid}.tgz").exists():
            _untar(VOL / "built" / arm / f"{pid}.tgz")
            if inputs.exists():
                _untar(inputs, str(WORK / arm / pid))
            seq.append((arm, 1, WORK / arm / pid))
    seq.append(("cuda", 2, cuda_root))
    runs = {}
    for name, k, root in seq:
        runs[f"{name}#{k}"] = run_variant(pid, prog, root, cuda_root, timeout)
    c1, c2 = runs["cuda#1"], runs["cuda#2"]
    cross = (lambda d, r: cross_generic(prog, d, r)) if "checks2" in prog else CROSS.get(pid)
    if cross:
        c1["checks"] += cross(c1["data"], c2["data"])
        c2["checks"] += cross(c2["data"], c1["data"])
    out["cuda"] = {"runs": [c1, c2], "pass": [all(c["ok"] for c in r["checks"]) for r in (c1, c2)],
                   "time_noise": speed(pid, c2, c1, c1)}
    out["arms"] = {}
    for arm in arms:
        info = arm_info[arm]
        if not info.get("available"):
            out["arms"][arm] = {"status": None, "why": "no port"}
            continue
        if f"{arm}#1" not in runs:
            out["arms"][arm] = {"status": "fail", "why": "did not build"}
            continue
        r = runs[f"{arm}#1"]
        if cross:
            r["checks"] += cross(r["data"], c1["data"])
        if info["build"].get("cuda_libs_linked"):
            r["checks"].append(C("no CUDA library linked", False, info["build"]["cuda_libs_linked"]))
        ran = any(c["rc"] == 0 for c in r["commands"] if c["kind"] == "run")
        failed = [c["name"] for c in r["checks"] if not c["ok"]]
        status = "fail" if not ran else ("pass" if not failed else "partial")
        out["arms"][arm] = {"status": status, "failed_checks": failed, "run": r,
                            "speed_vs_cuda": speed(pid, r, c1, c2), **({"why": "did not run"} if not ran else {})}
    for r in runs.values():
        r.pop("data", None)
    (VOL / "runs").mkdir(parents=True, exist_ok=True)
    (VOL / "runs" / f"{pid}.json").write_text(json.dumps(out, indent=1))
    return out


# --------------------------------------------------------------------------- local: results

def merge_results(path: Path, builds: dict, gpus: dict) -> dict:
    """Merge stage outputs into results.json (keyed by project id, then variant/arm)."""
    res = json.loads(path.read_text()) if path.exists() else {"projects": {}}
    P = res.setdefault("projects", {})
    for (pid, variant), b in builds.items():
        p = P.setdefault(pid, {})
        if variant == "cuda":
            p.setdefault("cuda", {})["build"] = b["build"]
            p["cuda"]["inputs"] = b.get("inputs")
            p["cuda"]["tus"] = len(b.get("tus", []))
            p["cu2sycl"] = b.get("cu2sycl")
        else:
            a = p.setdefault("arms", {}).setdefault(variant, {})
            a.update({"build": b.get("build"), "tu_share": b.get("tu_share"), "available": b.get("available")})
            if b.get("available") is False:
                a["status"] = None
            elif not (b.get("build") or {}).get("ok"):
                a["status"] = "fail"
                a["why"] = "did not build"
            else:
                a.setdefault("status", "built, not run")
    for pid, g in gpus.items():
        p = P.setdefault(pid, {})
        p.setdefault("cuda", {}).update({k: g.get(k) for k in ("gpu", "timeout_per_cmd", "error") if k in g})
        if "cuda" in g:
            p["cuda"].update(g["cuda"])
        for arm, a in (g.get("arms") or {}).items():
            p.setdefault("arms", {}).setdefault(arm, {}).update(a)
    res["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    path.write_text(json.dumps(res, indent=1))
    return res
