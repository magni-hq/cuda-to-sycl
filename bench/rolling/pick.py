"""Rolling held-out pipeline: selection of batch ROLL_BATCH (same method as bench/holdout2/PREREG.md).
CUDA-only: nothing here runs or reads cu2sycl / SYCLomatic output.

    ROLL_BATCH=2 python bench/rolling/pick.py pool    # repos.json -> pool.json (seeded sample of repos)
    ROLL_BATCH=2 python bench/rolling/pick.py units   # vet_analyze.json -> vet_units.json (<= 3 units per repo)
    ROLL_BATCH=2 python bench/rolling/pick.py final   # vet_{build,run}.json -> list.json (100 programs) + sha256
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import roll  # noqa: E402

ROOT = roll.ROOT
PRIV = roll.PRIV
HARNESS = HERE / "_work" / "harness"
HARNESS_REF = "4e93c99"  # test/corpus-sweep: wild.py + hec.py with deviations D1-D8 (the current scoring rules)
SEED = roll.SEED
POOL_REPOS = roll.POOL_REPOS
TARGET = roll.TARGET


def harness():
    """wild + hec from the pinned scoring-rules commit, extracted with git show (no checkout)."""
    for f in ("bench/wild/wild.py", "bench/hecbench/hec.py", "bench/hecbench/suite.json"):
        p = HARNESS / f
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(subprocess.run(["git", "-C", str(ROOT), "show", f"{HARNESS_REF}:{f}"],
                                         capture_output=True, check=True).stdout)
    sys.path.insert(0, str(HARNESS / "bench" / "hecbench"))
    sys.path.insert(0, str(HARNESS / "bench" / "wild"))
    import hec  # noqa: E402
    import wild  # noqa: E402
    return hec, wild


DOMAINS = [  # first match wins; matched on repo name + description + topics + unit path + main-file name
    ("crypto/hash", r"sha-?\d|sha256|md5|aes|keccak|blake|hash|bitcoin|crypt|cipher|rsa|ecdsa|secp|elliptic|vanity|"
                    r"mining|miner|brute|password|ntt|zk|merkle|kangaroo|chacha"),
    ("ml/nn", r"neural|mlp|nn\b|cnn|conv(?:olution)?\b|relu|softmax|attention|transformer|llm|gpt|mnist|layer.?norm|"
              r"rms.?norm|gelu|backprop|perceptron|tensor|inference|train|flash|kv.?cache|rope|quant|moe|embedding|"
              r"activation|dropout|autograd|deep.?learn|machine.?learn|\bml\b|kmeans|k-means|knn|svm|regression|pca"),
    ("linear algebra", r"mat(?:rix)?.?mul|gemm|gemv|matrix|cholesky|\blu\b|qr\b|solver|sparse|spmv|csr|jacobi|"
                       r"conjugate|cg\b|eigen|svd|blas|linear|transpose|dot.?product|tiled"),
    ("image/signal", r"image|img|blur|sobel|gauss|filter|edge|canny|histogram|fft|dft|signal|audio|convolve|"
                     r"pixel|rgb|gray|grey|mandelbrot|julia|fractal|ray.?trac|render|raster|denois|stereo|video"),
    ("physics/simulation", r"n.?body|particle|fluid|lbm|lattice|heat|wave|diffusion|stencil|pde|cfd|navier|"
                           r"molecular|md\b|ising|spin|plasma|sph\b|simulat|physics|gravity|cloth|advection|"
                           r"poisson|laplace|finite|fdtd|mesh|electro|quantum|schrodinger|game.?of.?life|life\b|"
                           r"cellular|automat|boids|orbit|climate|weather"),
    ("finance/monte carlo", r"monte.?carlo|option|black.?scholes|pricing|finance|stock|portfolio|risk|\bpi\b|"
                            r"random|stochastic|brownian"),
    ("graph", r"graph|bfs|dfs|dijkstra|shortest|pagerank|page.?rank|sssp|apsp|floyd|tsp|spanning|mst|"
              r"connected|triangle|coloring|maxflow|routing"),
    ("bio/string/search", r"dna|genom|sequence|align|smith|needleman|protein|bio|string|regex|pattern|search|"
                          r"match|substr|levenshtein|edit.?distance|bloom|sudoku|n.?queens|knapsack|sat\b|"
                          r"optimi[sz]|genetic|annealing|swarm|evolution"),
    ("primitives", r"reduc|scan|prefix|sort|radix|bitonic|merge|histo|vector.?add|vec.?add|saxpy|axpy|sum|"
                   r"atomic|shuffle|warp|stream|memcpy|bandwidth|occupancy|hello|add\b|copy|compact|count"),
]
CAP = {"primitives": 22, "ml/nn": 22, "linear algebra": 18}  # others: 15


def domain(u: dict, meta: dict) -> str:
    txt = " ".join([u["repo"].replace("-", " ").replace("_", " "), meta.get("description", ""),
                    " ".join(meta.get("topics", [])), u["dir"], u["main"]]).lower()
    for d, rx in DOMAINS:
        if re.search(rx, txt):
            return d
    return "other"


def cmd_pool() -> None:
    repos = json.loads((PRIV / "repos.json").read_text())
    rng = random.Random(SEED)
    pool = rng.sample(repos, min(POOL_REPOS, len(repos)))
    (PRIV / "pool.json").write_text(json.dumps(pool, indent=1), encoding="utf-8")
    print(f"{len(repos)} repos found; pool {len(pool)} (seed {SEED})")


def cmd_units() -> None:
    res = json.loads((PRIV / "vet_analyze.json").read_text())
    drops = Counter(r["drop"] for r in res if r["drop"])
    rng = random.Random(SEED + 1)
    units = []
    udrop = Counter()
    for r in sorted(res, key=lambda r: r["repo"].lower()):
        if r["drop"]:
            continue
        ok = []
        for u in r["units"]:
            if u.get("drop"):
                udrop[u["drop"].split()[0] + " " + re.sub(r"[<\">].*", "", u["drop"].split(None, 1)[-1])] += 1
            else:
                ok.append(u)
        rng.shuffle(ok)
        units += ok[:3]
    (PRIV / "vet_units.json").write_text(json.dumps(units, indent=1), encoding="utf-8")
    print(f"repos {len(res)}; dropped repos {sum(drops.values())}: {dict(drops)}")
    print(f"unit drops (top): {udrop.most_common(12)}")
    print(f"units to build: {len(units)} from {len({u['repo'] for u in units})} repos")


def cmd_final() -> None:
    hec, wild = harness()
    units = {u["id"]: u for u in json.loads((PRIV / "vet_units.json").read_text())}
    built = json.loads((PRIV / "vet_build.json").read_text())
    runs = json.loads((PRIV / "vet_run.json").read_text())["runs"]
    meta = {r["full_name"]: r for r in json.loads((PRIV / "repos.json").read_text())}
    commits = {r["repo"]: r.get("commit") for r in json.loads((PRIV / "vet_analyze.json").read_text())}
    why = Counter()
    ok = []
    for uid, u in units.items():
        b = built.get(uid, {})
        if b.get("rc") != 0:
            why["cuda build fails"] += 1
            continue
        rr = runs.get(uid, [])
        if len(rr) < 2 or not wild.cuda_ok(rr):
            why["cuda run not clean twice (rc/timeout/failure text)"] += 1
            continue
        if max(r["wall"] for r in rr) > 30:
            why["run over 30 s"] += 1
            continue
        ref = [l for l in wild.stable_lines([r["out"] for r in rr]) if not wild.INFO_RE.search(l)]
        if not ref:
            why["no stable result line"] += 1
            continue
        if re.search(r"(?i)usage:|invalid argument|not enough arguments", rr[0]["out"]) and len(ref) <= 2:
            why["prints usage only"] += 1
            continue
        u = dict(u, ref_lines=len(ref), recipe=b.get("recipe"), sources=b.get("sources_b", u["sources"]),
                 commit=commits.get(u["repo"]), domain=domain(u, meta.get(u["repo"], {})),
                 created=meta.get(u["repo"], {}).get("created"))
        u["multi_file"] = len(u["sources"]) > 1 or u["files"] > 1
        ok.append(u)
    # identical programs across repos (copied tutorials): keep one, by sorted id
    seen, uniq = {}, []
    for u in sorted(ok, key=lambda u: u["id"]):
        h = (u["main"], u["lines"], u["files"])
        if h in seen:
            why["duplicate of another candidate (same main name, lines, files)"] += 1
            continue
        seen[h] = u["id"]
        uniq.append(u)
    print(f"eligible after CUDA vetting: {len(uniq)}; excluded: {dict(why)}")
    rng = random.Random(SEED + 2)
    by_repo = defaultdict(list)
    for u in uniq:
        by_repo[u["repo"]].append(u)
    cand = []
    for r in sorted(by_repo):
        us = by_repo[r]
        rng.shuffle(us)
        cand += us[:2]
    rng.shuffle(cand)
    # multi-file programs first so the draw reaches a size spread, then the domain caps
    cand.sort(key=lambda u: not u["multi_file"])
    multi_quota = 35
    picked, per = [], Counter()
    for u in cand:
        if len(picked) >= TARGET:
            break
        if u["multi_file"] and sum(x["multi_file"] for x in picked) >= multi_quota:
            continue
        if per[u["domain"]] >= CAP.get(u["domain"], 15):
            continue
        picked.append(u)
        per[u["domain"]] += 1
    if len(picked) < TARGET:  # fill from the rest under the caps
        for u in cand:
            if len(picked) >= TARGET:
                break
            if u not in picked and per[u["domain"]] < CAP.get(u["domain"], 15):
                picked.append(u)
                per[u["domain"]] += 1
    picked.sort(key=lambda u: u["id"])
    for i, u in enumerate(picked):
        u["name"] = f"b{roll.BATCH}_{i + 1:03d}"
    blob = json.dumps(picked, indent=1, sort_keys=True).encode()
    (PRIV / "list.json").write_bytes(blob)
    print(f"picked {len(picked)}; domains {dict(per)}; multi-file {sum(u['multi_file'] for u in picked)}; "
          f"repos {len({u['repo'] for u in picked})}")
    print("sha256(list.json) =", hashlib.sha256(blob).hexdigest())
    agg = {"eligible": len(uniq), "excluded": dict(why), "domains": dict(per),
           "multi_file": sum(u["multi_file"] for u in picked), "repos": len({u["repo"] for u in picked}),
           "created_from": min(u["created"] or "" for u in picked), "created_to": max(u["created"] or "" for u in picked),
           "lines_median": sorted(u["lines"] for u in picked)[len(picked) // 2],
           "lines_max": max(u["lines"] for u in picked), "features": Counter(f for u in picked for f in u["features"]),
           "args_from": Counter(u["args_from"] for u in picked), "fast_math": sum(u["fast_math"] for u in picked)}
    (PRIV / "list_aggregates.json").write_text(json.dumps(agg, indent=1), encoding="utf-8")
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    if sys.argv[1] != "harness":
        roll.need_batch()
    {"pool": cmd_pool, "units": cmd_units, "final": cmd_final}[sys.argv[1]]()
