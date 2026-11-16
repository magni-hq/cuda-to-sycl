#!/usr/bin/env bash
# Build or run one benchmark job directory (created by bench/harness/bench.py).
#   runner.sh build <jobdir>    # (c2s migrate if syclomatic) + compile -> prog
#   runner.sh run   <jobdir>    # run prog $REPEATS times with a per-run timeout
# Every outcome is recorded in small files inside <jobdir> (*.rc, *.time, *.log,
# run<i>.out) which bench/harness/collect.py turns into JSON. Never exits non-zero
# for a benchmark failure, so one broken job cannot stop the batch.
# Env (from run_all.sh): BENCH_SYCL_FLAGS, BENCH_RUNTIME_INC, plus tools/env.sh or
# the Modal image env (CU2SYCL_SYCLCXX, CU2SYCL_C2S, CU2SYCL_CUDA_INC, DPCT_INC, CU2SYCL_SM).
set -u
phase="$1"
dir="$2"
cd "$dir" || exit 0
# shellcheck disable=SC1091
source ./job.env
tag="$VARIANT/$KERNEL"
now() { date +%s.%N; }
elapsed() { awk -v a="$1" -v b="$2" 'BEGIN { printf "%.3f\n", b - a }'; }

if [[ "$phase" == build ]]; then
  rm -rf c2s.rc c2s.time c2s.log c2s_out build.rc build.time build.log prog run*.out run*.rc run*.time
  src="$SRC"
  if [[ "$VARIANT" == syclomatic ]]; then
    t0=$(now)
    # shellcheck disable=SC2086
    timeout -k 10 "${C2S_TIMEOUT:-900}" "$CU2SYCL_C2S" --cuda-include-path="$CU2SYCL_CUDA_INC" \
      --out-root=c2s_out ${C2S_FLAGS:-} "$SRC" >c2s.log 2>&1
    echo $? >c2s.rc
    elapsed "$t0" "$(now)" >c2s.time
    src="c2s_out/${KERNEL}.dp.cpp"
    if [[ ! -f "$src" ]]; then
      echo 1 >build.rc
      echo "error: c2s produced no $src (c2s rc=$(cat c2s.rc))" >build.log
      echo 0 >build.time
      echo "C2S_FAIL   $tag"
      exit 0
    fi
  fi
  case "$VARIANT" in
    cuda)
      cmd=(nvcc -O3 -std=c++17 "-arch=sm_${CU2SYCL_SM:-89}" "$src" -o prog) ;;
    syclomatic)
      # shellcheck disable=SC2206
      cmd=("$CU2SYCL_SYCLCXX" $BENCH_SYCL_FLAGS -O3 -std=c++17 "-I$DPCT_INC" -Wno-deprecated-declarations "$src" -o prog) ;;
    *)
      # shellcheck disable=SC2206
      cmd=("$CU2SYCL_SYCLCXX" $BENCH_SYCL_FLAGS -O3 -std=c++17 "-I$BENCH_RUNTIME_INC" "$src" -o prog) ;;
  esac
  printf '%q ' "${cmd[@]}" >build.cmd
  t0=$(now)
  timeout -k 10 "${BUILD_TIMEOUT:-900}" "${cmd[@]}" >build.log 2>&1
  rc=$?
  echo $rc >build.rc
  bt=$(elapsed "$t0" "$(now)")
  echo "$bt" >build.time
  if [[ $rc == 0 ]]; then echo "BUILD_OK   $tag (${bt}s)"; else echo "BUILD_FAIL $tag (rc=$rc, ${bt}s)"; fi
  exit 0
fi

if [[ "$phase" == run ]]; then
  rm -f run*.out run*.rc run*.time
  [[ -x prog ]] || exit 0
  for ((i = 1; i <= REPEATS; i++)); do
    t0=$(now)
    # shellcheck disable=SC2086
    timeout -k 5 "${RUN_TIMEOUT:-120}" ./prog $SCALE >"run$i.out" 2>&1
    rc=$?
    echo $rc >"run$i.rc"
    elapsed "$t0" "$(now)" >"run$i.time"
    line=$(grep -m1 '^TIME_MS' "run$i.out" | awk '{print $3}')
    if [[ $rc != 0 ]] || ! grep -q '^RESULT .* PASS' "run$i.out"; then
      echo "RUN_FAIL   $tag (run $i rc=$rc)"
      break # no point repeating a failing run
    fi
    echo "RUN_OK     $tag (run $i: ${line:-?} ms)"
  done
  exit 0
fi
echo "unknown phase $phase" >&2
exit 2
