#!/usr/bin/env bash
# Reproducibly install the local (no-GPU) toolchain inside WSL Ubuntu-24.04.
# Idempotent: re-running skips components that are already installed.
# No root required. Everything goes under $CU2SYCL_TC (default ~/toolchains).
#
#   bash tools/setup_wsl.sh            # install everything
#   bash tools/setup_wsl.sh --verify   # install + run the feature/c2s smoke tests
#
# Components (pinned):
#   * Intel open-source DPC++ (intel/llvm) v7.2.0  -> clang++ -fsycl
#   * Intel OpenCL CPU runtime (oclcpuexp) 2026-WW42 + oneTBB 2023.2.0 -> CPU SYCL device
#   * SYCLomatic 20260928 (c2s/dpct + dpct helper headers)
#   * NVIDIA CUDA 12.9 redistributable headers (cudart, nvcc/crt, cccl, nvtx, profiler_api)
set -euo pipefail

TC="${CU2SYCL_TC:-$HOME/toolchains}"
DL="$TC/downloads"
mkdir -p "$DL"

DPCPP_VER=v7.2.0
DPCPP_URL="https://github.com/intel/llvm/releases/download/${DPCPP_VER}/sycl_linux.tar.gz"
OCL_TAG=2026-WW42
OCL_FILE=oclcpuexp-2026.23.10.0.02_160000_rel.tar.gz
OCL_URL="https://github.com/intel/llvm/releases/download/${OCL_TAG}/${OCL_FILE}"
TBB_VER=2023.2.0
TBB_URL="https://github.com/uxlfoundation/oneTBB/releases/download/v${TBB_VER}/oneapi-tbb-${TBB_VER}-lin.tgz"
C2S_VER=20260928
C2S_URL="https://github.com/oneapi-src/SYCLomatic/releases/download/${C2S_VER}/linux_release.tgz"
CUDA_REDIST=https://developer.download.nvidia.com/compute/cuda/redist
CUDA_VER=12.9
CUDA_PKGS=(
  "cuda_cudart/linux-x86_64/cuda_cudart-linux-x86_64-12.9.79-archive.tar.xz"
  "cuda_nvcc/linux-x86_64/cuda_nvcc-linux-x86_64-12.9.86-archive.tar.xz"
  "cuda_cccl/linux-x86_64/cuda_cccl-linux-x86_64-12.9.27-archive.tar.xz"
  "cuda_nvtx/linux-x86_64/cuda_nvtx-linux-x86_64-12.9.79-archive.tar.xz"
  "cuda_profiler_api/linux-x86_64/cuda_profiler_api-linux-x86_64-12.9.79-archive.tar.xz"
  # clang's __clang_cuda_runtime_wrapper.h includes curand_mtgp32_kernel.h
  "libcurand/linux-x86_64/libcurand-linux-x86_64-10.3.10.19-archive.tar.xz"
)

fetch() { # url dest
  if [[ ! -s "$2" ]]; then
    echo "[setup] downloading $1"
    curl -fSL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
  fi
}

# ---- DPC++ -----------------------------------------------------------------
DPCPP_DIR="$TC/dpcpp-$DPCPP_VER"
if [[ ! -x "$DPCPP_DIR/bin/clang++" ]]; then
  fetch "$DPCPP_URL" "$DL/dpcpp-$DPCPP_VER-sycl_linux.tar.gz"
  rm -rf "$DPCPP_DIR.tmp" && mkdir -p "$DPCPP_DIR.tmp"
  tar -xzf "$DL/dpcpp-$DPCPP_VER-sycl_linux.tar.gz" -C "$DPCPP_DIR.tmp"
  rm -rf "$DPCPP_DIR" && mv "$DPCPP_DIR.tmp" "$DPCPP_DIR"
fi
ln -sfn "$DPCPP_DIR" "$TC/dpcpp"

# ---- oneTBB (dependency of the OpenCL CPU RT) ------------------------------
TBB_DIR="$TC/oneapi-tbb-$TBB_VER"
if [[ ! -d "$TBB_DIR/lib/intel64/gcc4.8" ]]; then
  fetch "$TBB_URL" "$DL/oneapi-tbb-$TBB_VER-lin.tgz"
  tar -xzf "$DL/oneapi-tbb-$TBB_VER-lin.tgz" -C "$TC"
fi

# ---- Intel OpenCL CPU runtime ----------------------------------------------
OCL_DIR="$TC/oclcpuexp-$OCL_TAG"
if [[ ! -f "$OCL_DIR/x64/libintelocl.so" ]]; then
  fetch "$OCL_URL" "$DL/$OCL_FILE"
  rm -rf "$OCL_DIR" && mkdir -p "$OCL_DIR"
  tar -xzf "$DL/$OCL_FILE" -C "$OCL_DIR"
fi
chmod u+w "$OCL_DIR/x64"
for f in libtbb.so libtbb.so.12 libtbbmalloc.so libtbbmalloc.so.2; do
  ln -sfn "$TBB_DIR/lib/intel64/gcc4.8/$f" "$OCL_DIR/x64/$f"
done
# Private ICD vendor dir (selected via OCL_ICD_VENDORS in env.sh; no /etc writes)
mkdir -p "$TC/OpenCL/vendors"
echo "$OCL_DIR/x64/libintelocl.so" > "$TC/OpenCL/vendors/intel_expcpu.icd"
ln -sfn "$OCL_DIR" "$TC/oclcpu"

# ---- SYCLomatic --------------------------------------------------------------
C2S_DIR="$TC/syclomatic-$C2S_VER"
if [[ ! -x "$C2S_DIR/bin/c2s" ]]; then
  fetch "$C2S_URL" "$DL/syclomatic-$C2S_VER-linux_release.tgz"
  rm -rf "$C2S_DIR" && mkdir -p "$C2S_DIR"
  tar -xzf "$DL/syclomatic-$C2S_VER-linux_release.tgz" -C "$C2S_DIR"
fi
ln -sfn "$C2S_DIR" "$TC/syclomatic"

# ---- CUDA headers (redistributable tarballs, headers only are needed) -------
CUDA_DIR="$TC/cuda-$CUDA_VER"
mkdir -p "$CUDA_DIR/.pkgs"
for p in "${CUDA_PKGS[@]}"; do
  b="$(basename "$p")"
  [[ -f "$CUDA_DIR/.pkgs/$b" ]] && continue
  fetch "$CUDA_REDIST/$p" "$DL/$b"
  case "$b" in
    libcurand*) tar -xJf "$DL/$b" -C "$CUDA_DIR" --strip-components=1 --wildcards '*/include/*' ;;  # headers only
    *)          tar -xJf "$DL/$b" -C "$CUDA_DIR" --strip-components=1 ;;
  esac
  touch "$CUDA_DIR/.pkgs/$b"
done
# SYCLomatic/clang identify the CUDA version from version.json / cuda.h
[[ -f "$CUDA_DIR/version.json" ]] || curl -fsSL "$CUDA_REDIST/redistrib_12.9.1.json" -o "$CUDA_DIR/version.json"
ln -sfn "$CUDA_DIR" "$TC/cuda"

echo "[setup] done. Toolchains in $TC:"
ls -1 "$TC"

if [[ "${1:-}" == "--verify" ]]; then
  HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  bash "$HERE/verify_wsl.sh"
fi
