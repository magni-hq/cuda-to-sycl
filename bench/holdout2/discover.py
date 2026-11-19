"""Step 1 of the fresh held-out wild set (PREREG.md): find candidate repositories.

GitHub repository search, language:Cuda, created 2025-06-01 .. 2026-10-31, in
half-month windows (up to 300 results per window, best match order). Drops forks,
archived repos, repos over 200 MB, and every repo named anywhere in an existing
corpus here (exclude_repos.txt, built from bench/, the agentport private sets and
the eval-4 prompts). Nothing here looks at cu2sycl.

    python bench/holdout2/discover.py      # -> _private/repos.json
"""
from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIV = HERE / "_private"


def gh(path: str) -> dict:
    for attempt in range(6):
        r = subprocess.run(["gh", "api", "-H", "Accept: application/vnd.github+json", path],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode == 0:
            return json.loads(r.stdout)
        if "rate limit" in (r.stderr + r.stdout).lower() or "403" in r.stderr:
            time.sleep(30 * (attempt + 1))
            continue
        if "422" in r.stderr:  # beyond the 1000-result window
            return {"items": []}
        time.sleep(5)
    raise SystemExit(f"gh api failed: {path}: {r.stderr[-300:]}")


def windows():
    d = dt.date(2025, 6, 1)
    end = dt.date(2026, 10, 31)
    while d <= end:
        e = min(d + dt.timedelta(days=14), end)
        yield d, e
        d = e + dt.timedelta(days=1)


def main() -> None:
    excl = {l.strip().lower() for l in (PRIV / "exclude_repos.txt").read_text().splitlines() if l.strip()}
    repos: dict[str, dict] = {}
    for a, b in windows():
        for page in (1, 2, 3):
            q = f"language:Cuda+created:{a}..{b}+fork:false+archived:false"
            res = gh(f"search/repositories?q={q}&per_page=100&page={page}")
            items = res.get("items", [])
            for it in items:
                fn = it["full_name"].lower()
                if fn in excl or it.get("fork") or it.get("archived") or it.get("size", 0) > 200_000:
                    continue
                repos[fn] = {"full_name": it["full_name"], "created": it["created_at"][:10],
                             "pushed": it["pushed_at"][:10], "size_kb": it["size"], "stars": it["stargazers_count"],
                             "default_branch": it["default_branch"], "description": (it.get("description") or "")[:200],
                             "topics": it.get("topics", [])}
            print(f"{a}..{b} p{page}: {len(items)} items, pool {len(repos)}", flush=True)
            time.sleep(2.2)
            if len(items) < 100:
                break
    (PRIV / "repos.json").write_text(json.dumps(sorted(repos.values(), key=lambda r: r["full_name"].lower()),
                                                indent=1), encoding="utf-8")
    print(f"{len(repos)} repos -> {PRIV / 'repos.json'}")


if __name__ == "__main__":
    sys.exit(main())
