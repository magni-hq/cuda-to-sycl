"""Print one .entry function of a PTX file (without .loc debug lines).

    python3 ptx_fn.py FILE.ptx SUBSTRING [--list] [--index N]

Lists the matching entry names when several match (or with --list).
"""
import re
import sys


def main():
    path, pat = sys.argv[1], sys.argv[2]
    idx = int(sys.argv[sys.argv.index("--index") + 1]) if "--index" in sys.argv else 0
    t = open(path, errors="replace").read()
    names = re.findall(r"\.entry\s+(\S+?)\s*\(", t)
    hits = [n for n in names if pat in n]
    if "--list" in sys.argv or not hits:
        print("entries:", *names, sep="\n  ")
        if not hits:
            return
    name = hits[min(idx, len(hits) - 1)]
    i = t.find(".entry " + name)
    j = t.find("\n}", t.find("{", i))
    body = [ln for ln in t[i:j + 2].splitlines() if not ln.lstrip().startswith(".loc")]
    print(f"===== {name} ({len(body)} lines)")
    print("\n".join(body))


if __name__ == "__main__":
    main()
