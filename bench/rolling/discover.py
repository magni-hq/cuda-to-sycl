"""Rolling held-out pipeline, step 1: find candidate repositories for batch ROLL_BATCH.

GitHub repository search, language:Cuda, fork:false, archived:false, in 7-day windows walking back
from the day before the run, newest first, up to 300 results per window. A repository is dropped if it
is over 200 MB, named in any corpus of this project (roll.corpus_repos) or was in an earlier batch's
pool (roll.prior_pools). The walk uses the creation date and stops once 2 x POOL_REPOS candidates are
found; if creation windows back to FLOOR do not reach that, it continues with last-push windows (newest
first) over repositories created before FLOOR. Nothing here looks at cu2sycl.

    ROLL_BATCH=2 python bench/rolling/discover.py    # -> _private/batch2/{repos,exclude}.json
"""
from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import roll  # noqa: E402

WANT = 2 * roll.POOL_REPOS
FLOOR_DAYS = 365  # creation windows reach back at most this far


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


def search(field: str, a: dt.date, b: dt.date, extra: str, excl: set[str], repos: dict) -> int:
    n = 0
    for page in (1, 2, 3):
        q = f"language:Cuda+{field}:{a}..{b}+fork:false+archived:false{extra}"
        items = gh(f"search/repositories?q={q}&per_page=100&page={page}").get("items", [])
        for it in items:
            fn = it["full_name"].lower()
            if fn in excl or fn in repos or it.get("fork") or it.get("archived") or it.get("size", 0) > 200_000:
                continue
            repos[fn] = {"full_name": it["full_name"], "created": it["created_at"][:10],
                         "pushed": it["pushed_at"][:10], "size_kb": it["size"], "stars": it["stargazers_count"],
                         "default_branch": it["default_branch"], "description": (it.get("description") or "")[:200],
                         "topics": it.get("topics", []), "found_by": field}
            n += 1
        time.sleep(2.2)
        if len(items) < 100:
            break
    return n


def main() -> None:
    roll.need_batch()
    today = dt.date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else dt.date.today()
    corpus, pools = roll.corpus_repos(), roll.prior_pools()
    excl = corpus | pools
    print(f"excluded: corpus {len(corpus)}, earlier pools {len(pools)}, union {len(excl)}", flush=True)
    repos: dict[str, dict] = {}
    end = today - dt.timedelta(days=1)
    floor = today - dt.timedelta(days=FLOOR_DAYS)
    b = end
    windows = []
    while len(repos) < WANT and b > floor:
        a = b - dt.timedelta(days=6)
        n = search("created", a, b, "", excl, repos)
        windows.append(["created", str(a), str(b), n])
        print(f"created {a}..{b}: +{n}, pool {len(repos)}", flush=True)
        b = a - dt.timedelta(days=1)
    b = end
    while len(repos) < WANT and b > floor:  # creation too thin: last-push windows, older repos
        a = b - dt.timedelta(days=6)
        n = search("pushed", a, b, f"+created:<{floor}", excl, repos)
        windows.append(["pushed", str(a), str(b), n])
        print(f"pushed {a}..{b}: +{n}, pool {len(repos)}", flush=True)
        b = a - dt.timedelta(days=1)
    (roll.PRIV / "repos.json").write_text(json.dumps(sorted(repos.values(), key=lambda r: r["full_name"].lower()),
                                                     indent=1), encoding="utf-8")
    (roll.PRIV / "exclude.json").write_text(json.dumps({"corpus": sorted(corpus), "earlier_pools": sorted(pools)},
                                                       indent=0), encoding="utf-8")
    meta = {"run_date": str(today), "windows": windows, "candidates": len(repos), "excluded_corpus": len(corpus),
            "excluded_earlier_pools": len(pools)}
    (roll.PRIV / "discover_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{len(repos)} candidates -> {roll.PRIV / 'repos.json'}")


if __name__ == "__main__":
    sys.exit(main())
