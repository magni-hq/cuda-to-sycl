#!/usr/bin/env python3
"""Collect the per-job result files written by runner.sh into one JSON document.

    python3 collect.py <jobs_root> [--embed-c2s-output]

Runs both on the Windows host and inside WSL / the Modal container (stdlib only,
Python >= 3.8). Prints a JSON list of records, one per job directory listed in
<jobs_root>/jobs.txt.
"""

from __future__ import annotations

import json
import os
import re
import statistics
import sys

HELPER_REF = re.compile(r"\b(?:dpct|cu2sycl)::")
HELPER_INC = re.compile(r'^\s*#\s*include\s*[<"](?:dpct|cu2sycl)/', re.M)
DPCT_WARN = re.compile(r"\bDPCT1\d{3}\b")


def _read(path: str, default: str | None = None) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return default


def _num(path: str):
    s = _read(path)
    if s is None:
        return None
    try:
        return float(s.strip().split()[0])
    except (ValueError, IndexError):
        return None


def strip_comments(src: str) -> str:
    """Remove // and /* */ comments, respecting string and char literals."""
    out = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            j = src.find("\n", i)
            i = n if j < 0 else j
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            j = src.find("*/", i + 2)
            seg = src[i : (n if j < 0 else j + 2)]
            out.append("\n" * seg.count("\n"))  # keep line structure
            i = n if j < 0 else j + 2
        elif c in "\"'":
            j = i + 1
            while j < n and src[j] != c and src[j] != "\n":
                j += 2 if src[j] == "\\" else 1
            out.append(src[i : j + 1])
            i = j + 1
        else:
            out.append(c)
            i += 1
    return "".join(out)


def code_metrics(text: str | None) -> dict:
    if text is None:
        return {"loc": None, "helper_refs": None, "helper_includes": None}
    code = strip_comments(text)
    loc = sum(1 for line in code.splitlines() if line.strip())
    return {
        "loc": loc,
        "helper_refs": len(HELPER_REF.findall(code)),
        "helper_includes": len(HELPER_INC.findall(code)),
    }


def first_error(log: str | None) -> str | None:
    if not log:
        return None
    lines = [l.rstrip() for l in log.splitlines() if l.strip()]
    for l in lines:
        if re.search(r"\b(error|fatal error)\b", l, re.I):
            return l[:400]
    return lines[-1][:400] if lines else None


def tail(text: str | None, n: int = 2000) -> str | None:
    if text is None:
        return None
    return text[-n:]


def collect_job(root: str, rel: str, embed_c2s: bool) -> dict:
    d = os.path.join(root, rel)
    env = {}
    for line in (_read(os.path.join(d, "job.env"), "") or "").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip("'\"")
    variant, kernel = env.get("VARIANT"), env.get("KERNEL")
    rec: dict = {"kernel": kernel, "variant": variant, "job": rel}

    # Translation (cu2sycl: done by bench.py on the host; syclomatic: c2s here).
    tr = _read(os.path.join(d, "translate.json"))
    if tr:
        rec["translate"] = json.loads(tr)
    if variant == "syclomatic":
        c2s_rc = _num(os.path.join(d, "c2s.rc"))
        c2s_log = _read(os.path.join(d, "c2s.log"))
        gen_path = os.path.join(d, "c2s_out", f"{kernel}.dp.cpp")
        gen = _read(gen_path)
        rec["translate"] = {
            "ok": c2s_rc == 0 and gen is not None,
            "returncode": None if c2s_rc is None else int(c2s_rc),
            "wall_s": _num(os.path.join(d, "c2s.time")),
            "diagnostics": len(DPCT_WARN.findall(gen)) if gen else None,
            "error": None if c2s_rc == 0 else first_error(c2s_log),
            "log_tail": tail(c2s_log, 1500),
        }
        if embed_c2s and gen is not None:
            rec["generated_source"] = gen
    else:
        gen_path = os.path.join(d, env.get("SRC", ""))
        gen = _read(gen_path) if env.get("SRC") else None
    rec["generated_file"] = os.path.relpath(gen_path, root).replace(os.sep, "/")
    rec["code"] = code_metrics(gen)

    # Build.
    b_rc = _num(os.path.join(d, "build.rc"))
    b_log = _read(os.path.join(d, "build.log"))
    rec["build"] = {
        "attempted": b_rc is not None,
        "ok": b_rc == 0,
        "returncode": None if b_rc is None else int(b_rc),
        "wall_s": _num(os.path.join(d, "build.time")),
        "cmd": (_read(os.path.join(d, "build.cmd")) or "").strip() or None,
        "error": None if b_rc == 0 else first_error(b_log),
        "log_tail": None if b_rc == 0 else tail(b_log, 3000),
    }

    # Runs.
    runs = []
    i = 1
    while os.path.exists(os.path.join(d, f"run{i}.rc")):
        out = _read(os.path.join(d, f"run{i}.out"), "") or ""
        rc = _num(os.path.join(d, f"run{i}.rc"))
        m_t = re.search(r"^TIME_MS\s+\S+\s+([0-9.eE+-]+)", out, re.M)
        m_r = re.search(r"^RESULT\s+\S+\s+(PASS|FAIL)(.*)$", out, re.M)
        runs.append(
            {
                "returncode": None if rc is None else int(rc),
                "timed_out": rc in (124.0, 137.0),
                "wall_s": _num(os.path.join(d, f"run{i}.time")),
                "result": m_r.group(1) if m_r else None,
                "detail": m_r.group(2).strip() if m_r else None,
                "time_ms": float(m_t.group(1)) if m_t else None,
                "output_tail": None if (m_r and m_r.group(1) == "PASS" and rc == 0) else tail(out, 1500),
            }
        )
        i += 1
    passed = bool(runs) and all(r["returncode"] == 0 and r["result"] == "PASS" for r in runs)
    times = [r["time_ms"] for r in runs if r["time_ms"] is not None]
    err = None
    if runs and not passed:
        bad = next(r for r in runs if not (r["returncode"] == 0 and r["result"] == "PASS"))
        if bad["timed_out"]:
            err = f"timeout (rc={bad['returncode']})"
        elif bad["result"] == "FAIL":
            err = f"RESULT FAIL {bad['detail']}"
        else:
            err = first_error(bad["output_tail"]) or f"rc={bad['returncode']}, no RESULT line"
    rec["run"] = {
        "attempted": bool(runs),
        "pass": passed,
        "repeats": len(runs),
        "time_ms_all": times,
        "time_ms": statistics.median(times) if (passed and times) else None,
        "error": err,
        "runs": runs,
    }
    return rec


def main(argv: list[str]) -> int:
    root = argv[1]
    embed = "--embed-c2s-output" in argv
    jobs = [l.strip() for l in (_read(os.path.join(root, "jobs.txt"), "") or "").splitlines() if l.strip()]
    recs = [collect_job(root, j, embed) for j in jobs]
    json.dump(recs, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
