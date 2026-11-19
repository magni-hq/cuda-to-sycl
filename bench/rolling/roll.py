"""Shared settings of the rolling held-out pipeline (see README.md).

The batch is chosen with the ROLL_BATCH environment variable. Batch 1 is the holdout audit set
(bench/holdout2). Every later batch lives under bench/rolling/_private/batch<N>/ (git-ignored), with its
pre-registration at bench/rolling/batch<N>/PREREG.md.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BATCH = int(os.environ.get("ROLL_BATCH", "0") or 0)
PRIV_ROOT = HERE / "_private"
PRIV = PRIV_ROOT / f"batch{BATCH}"
PUB = HERE / f"batch{BATCH}"
LEDGER = HERE / "batches.json"
SEED = 20261118 + 100 * (BATCH - 1)  # batch 1 (holdout2) used 20261118; batch N uses +100*(N-1)
POOL_REPOS = 900
TARGET = 100
GH_RE = re.compile(r"github\.com[/:]([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?(?=[/\s\"'#?)\]>,]|$)")


def need_batch() -> None:
    if BATCH < 2:
        raise SystemExit("set ROLL_BATCH=<n> (n >= 2; batch 1 is bench/holdout2)")
    PRIV.mkdir(parents=True, exist_ok=True)


def ledger() -> dict:
    return json.loads(LEDGER.read_text()) if LEDGER.exists() else {"batches": {}}


def prior_pools() -> set[str]:
    """Every repository that entered the pool of an earlier batch (analysed, so treated as seen)."""
    seen: set[str] = set()
    h2 = ROOT / "bench" / "holdout2" / "_private" / "pool.json"
    pools = [h2] + [PRIV_ROOT / f"batch{b}" / "pool.json" for b in range(2, BATCH)]
    for p in pools:
        if not p.exists():
            raise SystemExit(f"missing prior pool {p}: the exclusion list would be incomplete")
        seen |= {r["full_name"].lower() for r in json.loads(p.read_text())}
    return seen


def corpus_repos() -> set[str]:
    """Repositories named in any corpus or suite of this project: the batch-1 list plus a fresh scan of the
    repository and the sibling worktrees' private benchmark folders for github.com/<owner>/<repo>."""
    names = {l.strip().lower() for l in (ROOT / "bench" / "holdout2" / "_private" / "exclude_repos.txt")
             .read_text().splitlines() if l.strip()}
    roots = [ROOT / d for d in ("bench", "docs", "tests", "tools")]
    roots += [p / "bench" for p in ROOT.parent.glob("*") if p.is_dir() and p != ROOT]
    for r in roots:
        if not r.exists():
            continue
        for f in r.rglob("*"):
            if not f.is_file() or f.suffix.lower() not in {".json", ".md", ".txt", ".py", ".sh", ".yaml", ".yml",
                                                             ".toml", ".cfg", ".cmake", ""} or f.stat().st_size > 5e6:
                continue
            if PRIV_ROOT in f.parents and f"batch{BATCH}" in f.parts:
                continue  # this batch's own files
            try:
                txt = f.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for o, n in GH_RE.findall(txt):
                names.add(f"{o}/{n}".lower())
    rp = ROOT / "bench" / "realproj" / "projects.json"  # the real-project suite names repos without a URL
    if rp.exists():
        names |= {p["repo"].lower() for p in json.loads(rp.read_text())["projects"] if "/" in p["repo"]
                  and not p["repo"].startswith("local:")}
    return names
