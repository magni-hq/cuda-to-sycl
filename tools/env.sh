# Source inside WSL:  source tools/env.sh
# Sets up DPC++, the Intel OpenCL CPU runtime, SYCLomatic and CUDA headers
# installed by tools/setup_wsl.sh (default prefix ~/toolchains).

export CU2SYCL_TC="${CU2SYCL_TC:-$HOME/toolchains}"
_tc="$CU2SYCL_TC"

_prepend() { # var dir
  case ":${!1:-}:" in *":$2:"*) ;; *) export "$1=$2${!1:+:${!1}}" ;; esac
}

_prepend PATH "$_tc/dpcpp/bin"
_prepend PATH "$_tc/syclomatic/bin"
# oclcpu/x64 also ships a libOpenCL.so.1; keep DPC++'s loader first.
_prepend LD_LIBRARY_PATH "$_tc/oclcpu/x64"
_prepend LD_LIBRARY_PATH "$_tc/dpcpp/lib"

# OpenCL ICD: use our private vendor dir (no /etc/OpenCL needed).
export OCL_ICD_VENDORS="$_tc/OpenCL/vendors"
# The CPU device ignores sub-group sizes other than those it supports;
# 8/16/32/64 are all supported by the Intel OpenCL CPU RT.

export CU2SYCL_SYCLCXX="$_tc/dpcpp/bin/clang++"
export CU2SYCL_C2S="$_tc/syclomatic/bin/c2s"
export CU2SYCL_CUDA_INC="$_tc/cuda/include"
export CU2SYCL_CUDA_PATH="$_tc/cuda"
export DPCT_INC="$_tc/syclomatic/include"

# Default device: Intel OpenCL CPU runtime.
export ONEAPI_DEVICE_SELECTOR="${ONEAPI_DEVICE_SELECTOR:-opencl:cpu}"

unset -f _prepend
unset _tc
