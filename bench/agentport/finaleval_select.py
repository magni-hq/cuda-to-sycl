"""Draw the final-evaluation program set (PREREG Amendment 3).

    python bench/agentport/finaleval_select.py      # writes _private/finaleval_programs.json, prints the hash

Eligible: sealed hold-out programs (bench/holdout/manifest.json) that
  - need no sibling directories (`deps`, or `../<other>/` paths in the arguments) and no
    extracted archives (`extract`), as in the first draw (holdout_programs.json),
  - pass under CUDA in bench/results/holdout.json (only the `cuda` verdict is read),
  - are not burned (bench/holdout/burned.json),
  - are not among the 16 agent-port programs (holdout_programs.json), which are
    now the MCP's known benchmark.
Draw: random.Random(SEED).sample(sorted(eligible), min(16, len(eligible))); at least 12 are required.
The names stay in the git-ignored _private/ directory; the committed record is
sha256("\\n".join(sorted(names)) + "\\n").
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "bench" / "hecbench"))
import hec  # noqa: E402

SEED = 20261117
K_MAX, K_MIN = 16, 12
BURNED_REF = "origin/fix/holdout-bug-classes"
OUT = HERE / "_private" / "finaleval_programs.json"


def names_hash(names: list[str]) -> str:
    return hashlib.sha256(("\n".join(sorted(names)) + "\n").encode()).hexdigest()


def main() -> None:
    man = json.loads((ROOT / "bench/holdout/manifest.json").read_text())["benchmarks"]
    rows = {r["name"]: r for r in json.loads((ROOT / "bench/results/holdout.json").read_text())["benchmarks"]}
    bj = ROOT / "bench/holdout/burned.json"  # on this branch, else from the branch that burned them
    text = bj.read_text() if bj.exists() else subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{BURNED_REF}:bench/holdout/burned.json"],
        capture_output=True, text=True, check=True).stdout
    burned = {b["name"] for b in json.loads(text)["burned"]}
    used = set(json.loads((HERE / "holdout_programs.json").read_text())["names"])
    eligible = sorted(b["name"] for b in man
                      if not b["deps"] and not b["extract"] and b["name"] not in burned | used
                      and not re.search(r"\.\./(?!%s-cuda/)" % re.escape(b["name"]), b["args"] or "")
                      and b["name"] in rows and hec.verdict({"cuda": rows[b["name"]]["cuda"]}, "cuda"))
    k = min(K_MAX, len(eligible))
    if k < K_MIN:
        sys.exit(f"only {len(eligible)} eligible programs; need {K_MIN}")
    names = sorted(random.Random(SEED).sample(eligible, k))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"seed": SEED, "eligible": len(eligible), "names": names,
                               "sha256": names_hash(names)}, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"eligible {len(eligible)}, drew {k}, sha256 {names_hash(names)}")


if __name__ == "__main__":
    main()
