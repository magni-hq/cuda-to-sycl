#!/usr/bin/env bash
# Smoke-test the local WSL toolchain installed by tools/setup_wsl.sh.
#   bash tools/verify_wsl.sh             (inside WSL)
#   tools/wsl_run.sh bash tools/verify_wsl.sh   (from Windows git-bash)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$HERE/env.sh"
W="$(mktemp -d /tmp/cu2sycl_verify.XXXXXX)"
trap 'rm -rf "$W"' EXIT
cd "$W"

echo "== versions"
"$CU2SYCL_SYCLCXX" --version | head -1
"$CU2SYCL_C2S" --version | grep -m1 version
sycl-ls

echo "== SYCL feature probe on opencl:cpu"
"$CU2SYCL_SYCLCXX" -fsycl -O2 "$HERE/selftest/sycl_features.cpp" -o feat
ONEAPI_DEVICE_SELECTOR=opencl:cpu ./feat

echo "== SYCL nvptx64 compile-only check (no GPU locally)"
"$CU2SYCL_SYCLCXX" -fsycl -fsycl-targets=nvptx64-nvidia-cuda --cuda-path="$CU2SYCL_CUDA_PATH" \
  -Xsycl-target-backend --offload-arch=sm_89 -O2 "$HERE/selftest/sycl_features.cpp" -o feat_cuda
echo "nvptx64 build OK"

echo "== SYCLomatic migrate + build + run"
cp "$HERE/selftest/vadd.cu" .
"$CU2SYCL_C2S" --cuda-include-path="$CU2SYCL_CUDA_INC" --out-root=out vadd.cu >c2s.log 2>&1 || { cat c2s.log; exit 1; }
"$CU2SYCL_SYCLCXX" -fsycl -O2 -I"$DPCT_INC" -Wno-deprecated-declarations out/vadd.dp.cpp -o vadd_sycl
ONEAPI_DEVICE_SELECTOR=opencl:cpu ./vadd_sycl

echo "== ALL OK"
