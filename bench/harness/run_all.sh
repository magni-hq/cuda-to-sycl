#!/usr/bin/env bash
# Build every job in parallel, then run them one at a time (so timings do not
# interfere), then print/emit the collected JSON.
#   run_all.sh <jobs_root> <parallel> <runtime_include_dir> <sycl_flags> [results.json]
# <jobs_root>/jobs.txt lists job dirs (relative to <jobs_root>) in build order;
# <jobs_root>/runs.txt lists them in run order.
# If results.json is omitted, the JSON is printed between BENCH_JSON_BEGIN/END markers.
set -u
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$1" && pwd)"
par="${2:-4}"
export BENCH_RUNTIME_INC="$(cd "$3" && pwd)"
export BENCH_SYCL_FLAGS="$4"
out="${5:-}"

echo "== build phase (parallel x$par): $(wc -l <"$root/jobs.txt") jobs"
t0=$(date +%s)
sed "s|^|$root/|" "$root/jobs.txt" | xargs -P "$par" -I{} bash "$here/runner.sh" build {}
echo "== build phase done in $(($(date +%s) - t0))s"

echo "== run phase (sequential)"
t0=$(date +%s)
while IFS= read -r j; do
  [[ -n "$j" ]] && bash "$here/runner.sh" run "$root/$j"
done <"$root/runs.txt"
echo "== run phase done in $(($(date +%s) - t0))s"

if [[ -n "$out" ]]; then
  python3 "$here/collect.py" "$root" >"$out"
else
  echo "BENCH_JSON_BEGIN"
  python3 "$here/collect.py" "$root" --embed-c2s-output
  echo "BENCH_JSON_END"
fi
exit 0
