#!/usr/bin/env bash
# Run a command inside WSL (Ubuntu-24.04) in the repo dir with tools/env.sh sourced.
# Usage (from Windows git-bash):  tools/wsl_run.sh <command...>
#   tools/wsl_run.sh clang++ --version
#   tools/wsl_run.sh 'clang++ -fsycl x.cpp -o x && ./x'     # single string = shell snippet
# Env: CU2SYCL_WSL_DISTRO (default Ubuntu-24.04), CU2SYCL_WSL_REPO (repo path inside WSL).
set -euo pipefail
DISTRO="${CU2SYCL_WSL_DISTRO:-Ubuntu-24.04}"
# the checkout this script is in, as WSL sees it (/c/x or /mnt/c/x -> /mnt/c/x)
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd | sed -E 's#^/([a-zA-Z])/#/mnt/\1/#')"
REPO="${CU2SYCL_WSL_REPO:-$HERE}"

if [[ "${CU2SYCL_LOCAL_BUILD:-}" != "1" ]]; then
  echo "wsl_run.sh: local WSL builds are opt-in (set CU2SYCL_LOCAL_BUILD=1, then use at most -j2)." >&2
  echo "  NVIDIA/CPU: python -m modal run tools/modal_tests.py   Intel GPU: a Linux machine with an Intel GPU" >&2
  exit 3
fi

if [[ $# -eq 0 ]]; then
  echo "usage: $0 <command...>" >&2
  exit 2
fi

if [[ $# -eq 1 ]]; then
  cmd="$1"                       # treat as a shell snippet
else
  cmd="$(printf '%q ' "$@")"     # quote each argument
fi

# --exec avoids wsl.exe's outer shell expanding $vars a second time;
# MSYS_NO_PATHCONV stops git-bash from rewriting /mnt/... style arguments.
MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' exec wsl.exe -d "$DISTRO" --cd "$REPO" --exec \
  bash -lc "source '$REPO/tools/env.sh' && $cmd"
