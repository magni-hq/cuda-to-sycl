"""Summarise the output of `llmk_modal.py::check --variants cuda,cu2sycl --run`:
per case, device and stream time of both builds and the ratio CUDA/cu2sycl.

    python bench/llmk/tools/check_summary.py OUTPUT.txt
"""
import re
import sys


def main():
    res, kern, errs = {}, None, []
    for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
        m = re.match(r"##### (\S+)-(cuda|cu2sycl)", line)
        if m:
            kern, var = m.group(1), m.group(2)
            continue
        m = re.match(r"LLMK case=(\S+) us=(\S+) err=(\S+) ok=(\d)(?: stream_us=(\S+))?", line.strip())
        if m:
            res.setdefault((kern, m.group(1)), {})[var] = (float(m.group(2)), float(m.group(5) or 0), m.group(4))
        elif "BUILD FAILED" in line or "error" in line:
            errs.append(f"{kern}-{var}: {line.strip()[:160]}")
    for e in errs[:40]:
        print(e)
    print(f"{'kernel/case':60s} {'cuda':>9s} {'cu2sycl':>9s} {'ratio':>6s} | {'stream':>8s} {'stream':>8s} {'ratio':>6s} ok")
    for (k, c), v in res.items():
        a, b = v.get("cuda"), v.get("cu2sycl")
        if not (a and b):
            continue
        r = a[0] / b[0] if b[0] else float("nan")
        rs = a[1] / b[1] if b[1] else float("nan")
        ok = b[2] + ("" if a[2] == "1" else " (cuda fail)")
        print(f"{(k + '/' + c)[:60]:60s} {a[0]:9.2f} {b[0]:9.2f} {r:6.3f} | {a[1]:8.2f} {b[1]:8.2f} {rs:6.3f} {ok}")


if __name__ == "__main__":
    main()
