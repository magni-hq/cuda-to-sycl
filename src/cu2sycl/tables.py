"""Mapping tables: CUDA spellings -> SYCL spellings."""
from __future__ import annotations

# threadIdx.x etc.  -> (nd_item method)
INDEX_BUILTINS = {
    "threadIdx": "get_local_id",
    "blockIdx": "get_group",
    "blockDim": "get_local_range",
    "gridDim": "get_group_range",
}
COMPONENT = {"x": 0, "y": 1, "z": 2}

# Types / constants renamed everywhere (host and device code).
TYPE_MAP = {
    "cudaStream_t": "cu2sycl::stream_t",  # a typedef keeps `const cudaStream_t` a const pointer
    "cudaEvent_t": "cu2sycl::event_t",
    "cudaGraph_t": "cu2sycl::graph_t",
    "cudaGraphExec_t": "cu2sycl::graph_exec_t",
    "cudaGraphNode_t": "cu2sycl::graph_node_t",
    "cudaKernelNodeParams": "cu2sycl::kernel_node_params",
    "cudaStreamCaptureModeGlobal": "0", "cudaStreamCaptureModeThreadLocal": "1", "cudaStreamCaptureModeRelaxed": "2",
    "cudaStreamCaptureStatusNone": "0", "cudaStreamCaptureStatusActive": "1", "cudaStreamCaptureStatusInvalidated": "2",
    "cudaStreamCaptureStatus": "int", "cudaStreamCaptureMode": "int",
    "cudaError_t": "int",
    "cudaError": "int",
    "cudaSuccess": "0",
    **{f"cudaError{k}": str(v) for k, v in {   # the codes cu2sycl's runtime returns, and peers
        "InvalidValue": 1, "MemoryAllocation": 2, "InitializationError": 3, "CudartUnloading": 4,
        "InvalidConfiguration": 9, "InvalidSymbol": 13, "InvalidDevicePointer": 17,
        "InvalidMemcpyDirection": 21, "InsufficientDriver": 35, "InvalidDeviceFunction": 98, "NoDevice": 100, "InvalidDevice": 101,
        "InvalidResourceHandle": 400, "NotReady": 600, "IllegalAddress": 700, "LaunchOutOfResources": 701,
        "LaunchTimeout": 702, "PeerAccessAlreadyEnabled": 704, "PeerAccessNotEnabled": 705, "Assert": 710,
        "MisalignedAddress": 716, "InvalidPc": 718, "IllegalInstruction": 715, "HardwareStackError": 714,
        "HostMemoryAlreadyRegistered": 712, "HostMemoryNotRegistered": 713, "LaunchFailure": 719,
        "CooperativeLaunchTooLarge": 720, "NotSupported": 801, "StreamCaptureUnsupported": 900,
        "Unknown": 999}.items()},
    "cudaComputeModeDefault": "0", "cudaComputeModeExclusive": "1",
    "cudaComputeModeProhibited": "2", "cudaComputeModeExclusiveProcess": "3",
    "cudaStreamPerThread": "nullptr",   # the current device's default queue (in-order)
    "cudaStreamLegacy": "nullptr",
    "cudaFuncAttributes": "cu2sycl::func_attributes",
    "cudaHostRegisterDefault": "0u",
    "cudaHostRegisterPortable": "1u",
    "cudaHostRegisterMapped": "2u",
    "cudaHostRegisterIoMemory": "4u",
    "cudaHostRegisterReadOnly": "8u",
    "cudaDeviceScheduleAuto": "0u",
    "cudaDeviceScheduleSpin": "1u",
    "cudaDeviceScheduleYield": "2u",
    "cudaDeviceScheduleBlockingSync": "4u",
    "cudaDeviceMapHost": "8u",
    "cudaDeviceProp": "cu2sycl::device_prop",
    "cudaMemcpyKind": "cu2sycl::memcpy_kind",
    "cudaMemcpyHostToHost": "cu2sycl::memcpy_host_to_host",
    "cudaMemcpyHostToDevice": "cu2sycl::memcpy_host_to_device",
    "cudaMemcpyDeviceToHost": "cu2sycl::memcpy_device_to_host",
    "cudaMemcpyDeviceToDevice": "cu2sycl::memcpy_device_to_device",
    "cudaMemcpyDefault": "cu2sycl::memcpy_default",
    "cudaStreamDefault": "0",
    "cudaStreamNonBlocking": "1",
    "cudaEventDefault": "0",
    "cudaEventDisableTiming": "0",
    "cudaEventBlockingSync": "0",
    "cudaHostAllocDefault": "0",
    "cudaHostAllocPortable": "0",
    "cudaHostAllocMapped": "0",
    "cudaMemAttachGlobal": "0",
    # driver API basics (status type and success code)
    "CUresult": "int",
    "CUDA_SUCCESS": "0",
    "CUdevice": "int",
    "CUDA_ERROR_NOT_SUPPORTED": "801",
    "CUDA_ERROR_UNKNOWN": "999",
    # driver entry points (cu2sycl::get_driver_entry_point reports none)
    "cudaDriverEntryPointQueryResult": "int",
    "cudaDriverEntryPointSuccess": "0",
    "cudaDriverEntryPointSymbolNotFound": "1",
    "cudaDriverEntryPointVersionNotSufficent": "2",
    "cudaEnableDefault": "0ull",
    "cudaEnableLegacyStream": "1ull",
    "cudaEnablePerThreadDefaultStream": "2ull",
    # TMA descriptors (driver API types; opaque, nothing encodes them)
    "CUtensorMap": "cu2sycl::tensor_map",
    "CUtensorMap_st": "cu2sycl::tensor_map",
    **{t: "int" for t in ("CUtensorMapDataType", "CUtensorMapInterleave", "CUtensorMapSwizzle",
                          "CUtensorMapL2promotion", "CUtensorMapFloatOOBfill", "CUtensorMapIm2ColWideMode")},
    **{f"CU_TENSOR_MAP_DATA_TYPE_{k}": str(v) for v, k in enumerate((
        "UINT8", "UINT16", "UINT32", "INT32", "UINT64", "INT64", "FLOAT16", "FLOAT32", "FLOAT64", "BFLOAT16",
        "FLOAT32_FTZ", "TFLOAT32", "TFLOAT32_FTZ", "16U4_ALIGN8B", "16U4_ALIGN16B", "16U6_ALIGN16B"))},
    **{f"CU_TENSOR_MAP_INTERLEAVE_{k}": str(v) for v, k in enumerate(("NONE", "16B", "32B"))},
    **{f"CU_TENSOR_MAP_SWIZZLE_{k}": str(v) for v, k in enumerate((
        "NONE", "32B", "64B", "128B", "128B_ATOM_32B", "128B_ATOM_32B_FLIP_8B", "128B_ATOM_64B"))},
    **{f"CU_TENSOR_MAP_L2_PROMOTION_{k}": str(v) for v, k in enumerate(("NONE", "L2_64B", "L2_128B", "L2_256B"))},
    **{f"CU_TENSOR_MAP_FLOAT_OOB_FILL_{k}": str(v) for v, k in enumerate(("NONE", "NAN_REQUEST_ZERO_FMA"))},
    **{f"CU_TENSOR_MAP_IM2COL_WIDE_MODE_{k}": str(v) for v, k in enumerate(("W", "W128"))},
    # stream capture (graphs are not translated, so nothing is ever capturing)
    "cudaStreamCaptureStatus": "int",
    "cudaStreamCaptureStatusNone": "0",
    "cudaStreamCaptureStatusActive": "1",
    "cudaStreamCaptureStatusInvalidated": "2",
    "cudaStreamCaptureMode": "int",
    "cudaStreamCaptureModeGlobal": "0",
    "cudaStreamCaptureModeThreadLocal": "1",
    "cudaStreamCaptureModeRelaxed": "2",
    "cudaMemAttachHost": "0",
    "cudaMemLocation": "cu2sycl::mem_location",
    "cudaMemLocationType": "cu2sycl::mem_location_type",
    "cudaMemLocationTypeDevice": "cu2sycl::mem_location_device",
    "cudaMemLocationTypeHost": "cu2sycl::mem_location_host",
    "cudaMemLocationTypeInvalid": "cu2sycl::mem_location_invalid",
    "cudaCpuDeviceId": "(-1)",
}

DEFAULT_STREAMS = {"0", "0u", "NULL", "nullptr", "cudaStreamDefault", "cudaStreamLegacy",
                   "cudaStreamPerThread", "(cudaStream_t)0", "cudaStream_t(0)", "{}"}

# CUDA headers replaced by a cu2sycl shim header of the same purpose.  Keys
# are matched against the full include path first, then (for keys without a
# '/') against its last component.
SHIM_HEADERS = {
    "cuComplex.h": "cucomplex.hpp",
    "cuda_fp8.h": "fp8.hpp",
    "cuda_fp16.h": "fp16.hpp",
    "cuda_bf16.h": "fp16.hpp",
    "cublas.h": "cublas_legacy.hpp",
    "mma.h": "wmma.hpp",
    "cusparse.h": "cusparse.hpp",
    "cusparse_v2.h": "cusparse.hpp",
    "curand.h": "curand.hpp",
    "curand_kernel.h": "curand.hpp",
    "cublas_v2.h": "cublas.hpp",
    "cublas_api.h": "cublas.hpp",
    "cublasLt.h": "cublas.hpp",
    "cub/cub.cuh": "cub.hpp",
    "cuda/iterator": "cub.hpp",
    "cuda/functional": "cccl.hpp",
    "cuda/cmath": "cccl.hpp",
    "cuda/type_traits": "cccl.hpp",
    # cuRAND's per-generator device headers
    "curand_philox4x32_x.h": "curand.hpp",
    "curand_uniform.h": "curand.hpp",
    "curand_normal.h": "curand.hpp",
    "nvToolsExt.h": "nvtx.hpp",
    "nvToolsExtCuda.h": "nvtx.hpp",
    "nvToolsExtCudaRt.h": "nvtx.hpp",
    "cufft.h": "cufft.hpp",
    "cufftXt.h": "cufft.hpp",
    "cuda/barrier": "cuda_barrier.hpp", "cuda/pipeline": "cuda_pipeline_lib.hpp",
    "cuda/atomic": "cuda_atomic.hpp", "cuda/std/atomic": "cuda_atomic.hpp",
    "cusolverDn.h": "cusolver.hpp",
    "cusolver_common.h": "cusolver.hpp",
    # the inline-definition halves of the fp16 / bf16 / fp8 headers
    "cuda_fp16.hpp": "fp16.hpp", "cuda_bf16.hpp": "fp16.hpp", "cuda_fp8.hpp": "fp8.hpp",
    # CUDA's math constants (CUDART_PI_F, CUDART_INF, ...)
    "math_constants.h": "math_constants.hpp",
    # the CUDA samples' vector operators (not part of the toolkit)
    "helper_math.h": "helper_math.hpp",
    # the remaining cuRAND device headers
    "curand_discrete.h": "curand.hpp", "curand_discrete2.h": "curand.hpp", "curand_globals.h": "curand.hpp",
    "curand_lognormal.h": "curand.hpp", "curand_mrg32k3a.h": "curand.hpp", "curand_poisson.h": "curand.hpp",
    "curand_normal_static.h": "curand.hpp", "curand_precalc.h": "curand.hpp", "curand_mtgp32.h": "curand.hpp",
    "curand_mtgp32_kernel.h": "curand.hpp", "curand_mtgp32_host.h": "curand.hpp",
    "curand_mtgp32dc_p_11213.h": "curand.hpp",
    "nvtx3/nvToolsExtSync.h": "nvtx.hpp", "nvtx3/nvtx3.hpp": "nvtx.hpp",
    "library_types.h": "cublas.hpp",
}
# CUB block-level collectives (cu2sycl/cub.hpp).  They need the work-group, so
# the translator passes the item as an extra trailing constructor argument.
CUB_BLOCK_CLASSES = {"BlockScan", "BlockReduce", "BlockLoad", "BlockStore", "WarpReduce",
                     "BlockRadixSort", "BlockAdjacentDifference", "BlockDiscontinuity"}

# Include-path prefixes whose headers all map to one shim ('<cub/block/block_scan.cuh>').
SHIM_PREFIXES = {
    "cub/": "cub.hpp",
    "thrust/": "thrust.hpp",
    # libcu++ / CCCL: cuda::std::* (cuda_std.hpp) plus cuda::maximum etc.
    "cuda/std/": "cccl.hpp",
}


# CUDA libraries with no SYCL mapping in cu2sycl (include-path prefixes): the
# include stays, and the translation reports it instead of leaving calls into
# the library silently untranslated
UNSUPPORTED_LIBS = {
    "cusolverSp": "cuSOLVER sparse", "cusolverRf": "cuSOLVER refactorization",
    "cuda/annotated_ptr": "libcu++ annotated_ptr",
    "cudnn": "cuDNN", "nccl": "NCCL", "cutensor": "cuTENSOR", "nvrtc": "NVRTC", "npp": "NPP",
    "nvjpeg": "nvJPEG", "cub/device/": "CUB device-wide algorithms", "cub/agent/": "CUB device-wide algorithms",
    "cufile": "cuFile", "cudla": "cuDLA", "nvml": "NVML",
}


def unsupported_lib(path: str) -> str | None:
    if shim_header(path):
        return None                   # mapped by a runtime shim (e.g. cuRAND's device API)
    base = path.split("/")[-1]
    for pre, name in UNSUPPORTED_LIBS.items():
        if path.startswith(pre) or ("/" not in pre and base.startswith(pre)):
            return name
    return None


def shim_header(path: str) -> str | None:
    """The cu2sycl shim replacing CUDA header *path* (as written in the #include), if any."""
    if path in SHIM_HEADERS:
        return SHIM_HEADERS[path]
    base = path.split("/")[-1]
    if base in SHIM_HEADERS:          # keys containing '/' never equal a last component
        return SHIM_HEADERS[base]
    for pre, shim in SHIM_PREFIXES.items():
        if path.startswith(pre):
            return shim
    return None

CUDA_INCLUDES = {
    "cuda_runtime.h", "cuda.h", "cuda_runtime_api.h", "device_launch_parameters.h",
    "device_functions.h", "cuda_device_runtime_api.h", "vector_types.h", "vector_functions.h",
    "math_functions.h", "sm_20_atomic_functions.h", "sm_60_atomic_functions.h",
    "driver_types.h", "cooperative_groups.h", "cuda_profiler_api.h",
    # inline-PTX support and its companions live in the runtime (cu2sycl/ptx.hpp)
    "cuda_pipeline.h", "cuda_pipeline_primitives.h", "sm_32_intrinsics.h", "sm_61_intrinsics.h",
    # toolkit headers whose declarations the runtime provides (included directly by
    # some programs; they need CUDA's include path otherwise)
    "builtin_types.h", "channel_descriptor.h", "common_functions.h", "device_atomic_functions.h",
    "device_atomic_functions.hpp", "device_double_functions.h", "device_types.h", "driver_functions.h",
    "host_config.h", "host_defines.h", "cuda_stdint.h", "cudart_platform.h", "vector_functions.hpp",
    "sm_20_atomic_functions.hpp", "sm_20_intrinsics.h", "sm_20_intrinsics.hpp", "sm_30_intrinsics.h",
    "sm_30_intrinsics.hpp", "sm_32_atomic_functions.h", "sm_32_atomic_functions.hpp", "sm_32_intrinsics.hpp",
    "sm_35_atomic_functions.h", "sm_35_intrinsics.h", "sm_60_atomic_functions.hpp", "sm_61_intrinsics.hpp",
    "surface_types.h", "texture_types.h", "cuda_surface_types.h", "cuda_texture_types.h",
    "texture_fetch_functions.h", "texture_indirect_functions.h", "surface_functions.h",
    "surface_indirect_functions.h", "cuda_pipeline_helpers.h", "cudaProfiler.h",
}

# warp-level primitives (need the sub-group).  value: (fast spelling, faithful helper,
# index of the value argument, index of the lane/delta argument)
SHUFFLES = {
    "__shfl_sync": ("sycl::select_from_group", "cu2sycl::shfl"),
    "__shfl_down_sync": ("sycl::shift_group_left", "cu2sycl::shfl_down"),
    "__shfl_up_sync": ("sycl::shift_group_right", "cu2sycl::shfl_up"),
    "__shfl_xor_sync": ("sycl::permute_group_by_xor", "cu2sycl::shfl_xor"),
}
LEGACY_SHUFFLES = {"__shfl": "__shfl_sync", "__shfl_down": "__shfl_down_sync",
                   "__shfl_up": "__shfl_up_sync", "__shfl_xor": "__shfl_xor_sync"}

ATOMICS = {
    "atomicAdd": "atomic_add", "atomicSub": "atomic_sub", "atomicMin": "atomic_min",
    "atomicMax": "atomic_max", "atomicAnd": "atomic_and", "atomicOr": "atomic_or",
    "atomicXor": "atomic_xor", "atomicExch": "atomic_exch", "atomicCAS": "atomic_cas",
    "atomicInc": "atomic_inc", "atomicDec": "atomic_dec",
}
# CUDA 12 '__nv_atomic_<op>' builtins implemented by the runtime as cu2sycl::nv_atomic_<op>
NV_ATOMICS = {"load", "load_n", "store", "store_n", "exchange", "exchange_n", "compare_exchange",
              "compare_exchange_n", "fetch_add", "fetch_sub", "fetch_and", "fetch_or", "fetch_xor",
              "fetch_min", "fetch_max", "thread_fence", "add", "sub", "and", "or", "xor", "min", "max"}
ATOMIC_SCOPES = {"": None, "_block": "sycl::memory_scope::work_group",
                 "_system": "sycl::memory_scope::system"}

# Device math / intrinsics.  'fn(args)' templates; {0},{1}.. are argument texts.
# Standard C math (expf, sqrtf, ...) is valid SYCL device code and is kept.
INTRINSICS = {
    "rsqrtf": "sycl::rsqrt({0})",
    "rsqrt": "sycl::rsqrt({0})",
    "__expf": "sycl::native::exp({0})",
    "__exp10f": "sycl::native::exp10({0})",
    "__logf": "sycl::native::log({0})",
    "__log2f": "sycl::native::log2({0})",
    "__log10f": "sycl::native::log10({0})",
    "__sinf": "sycl::native::sin({0})",
    "__cosf": "sycl::native::cos({0})",
    "__tanf": "sycl::native::tan({0})",
    "__powf": "sycl::native::powr({0}, {1})",
    "__fdividef": "sycl::native::divide({0}, {1})",
    "fdividef": "(({0}) / ({1}))",
    # glibc/CUDA classification spellings ggml uses in device code; bitwise so they
    # stay correct when the SYCL compiler assumes no NaNs/Infs (fast fp model)
    "__isnanf": "cu2sycl::bits_isnan((float)({0}))",
    "__isnan": "cu2sycl::bits_isnan((double)({0}))",
    "__isinff": "cu2sycl::bits_isinf((float)({0}))",
    "__isinf": "cu2sycl::bits_isinf((double)({0}))",
    "__finitef": "cu2sycl::bits_isfinite((float)({0}))",
    "__finite": "cu2sycl::bits_isfinite((double)({0}))",
    "__frcp_rn": "(1.0f / ({0}))",
    "__fsqrt_rn": "cu2sycl::sqrt_rn(static_cast<float>({0}))",
    "__fsqrt_approx": "sycl::native::sqrt({0})",
    "__fadd_rn": "(({0}) + ({1}))",
    "__fsub_rn": "(({0}) - ({1}))",
    "__fmul_rn": "(({0}) * ({1}))",
    "__fdiv_rn": "(({0}) / ({1}))",
    "__fmaf_rn": "sycl::fma({0}, {1}, {2})",
    "__dadd_rn": "(({0}) + ({1}))",
    "__dmul_rn": "(({0}) * ({1}))",
    "__saturatef": "sycl::clamp({0}, 0.0f, 1.0f)",
    "__float2int_rn": "cu2sycl::float2int_rn({0})",
    "__float2int_rz": "static_cast<int>({0})",
    "__float2uint_rz": "static_cast<unsigned int>({0})",
    "__int2float_rn": "static_cast<float>({0})",
    "__float_as_int": "sycl::bit_cast<int>(static_cast<float>({0}))",
    "__float_as_uint": "sycl::bit_cast<unsigned int>(static_cast<float>({0}))",
    "__int_as_float": "sycl::bit_cast<float>(static_cast<int>({0}))",
    "__uint_as_float": "sycl::bit_cast<float>(static_cast<unsigned int>({0}))",
    "__double_as_longlong": "sycl::bit_cast<long long>(static_cast<double>({0}))",
    "__longlong_as_double": "sycl::bit_cast<double>(static_cast<long long>({0}))",
    "__double2hiint": "static_cast<int>(sycl::bit_cast<unsigned long long>(static_cast<double>({0})) >> 32)",
    "__double2loint": "static_cast<int>(sycl::bit_cast<unsigned long long>(static_cast<double>({0})))",
    "__hiloint2double": "sycl::bit_cast<double>((static_cast<unsigned long long>(static_cast<unsigned int>({0})) << 32) | static_cast<unsigned int>({1}))",
    "__popc": "sycl::popcount({0})",
    "__popcll": "sycl::popcount({0})",
    "__clz": "sycl::clz({0})",
    "__clzll": "sycl::clz({0})",
    "__ffs": "cu2sycl::ffs({0})",
    "__ffsll": "cu2sycl::ffsll({0})",
    "__brev": "cu2sycl::brev({0})",
    "__byte_perm": "cu2sycl::byte_perm({0}, {1}, {2})",
    "__umulhi": "sycl::mul_hi((unsigned)({0}), (unsigned)({1}))",
    "__mulhi": "sycl::mul_hi((int)({0}), (int)({1}))",
    "__umul24": "cu2sycl::umul24({0}, {1})",
    "__mul24": "cu2sycl::mul24({0}, {1})",
    "__brevll": "cu2sycl::brevll({0})",
    "__frsqrt_rn": "cu2sycl::frsqrt_rn(static_cast<float>({0}))",
    "__fsqrt_rn": "cu2sycl::sqrt_rn(static_cast<float>({0}))",
    "__dsqrt_rn": "sycl::sqrt({0})",
    "__frcp_rn": "(1.0f / ({0}))",
    "__drcp_rn": "(1.0 / ({0}))",
    "__fdiv_rn": "(({0}) / ({1}))",
    "__ddiv_rn": "(({0}) / ({1}))",
    "__fsub_rn": "(({0}) - ({1}))",
    "__dsub_rn": "(({0}) - ({1}))",
    "__uhadd": "sycl::hadd({0}, {1})",
    "__hadd": "cu2sycl::hadd({0}, {1})",  # int, or __half/__nv_bfloat16 (fp16.hpp)
    "__urhadd": "sycl::rhadd({0}, {1})",
    "__rhadd": "sycl::rhadd({0}, {1})",
    "__sad": "sycl::abs_diff({0}, {1}) + ({2})",
    "__umul64hi": "sycl::mul_hi((unsigned long long)({0}), (unsigned long long)({1}))",
    "__mul64hi": "sycl::mul_hi((long long)({0}), (long long)({1}))",
    "__usad": "sycl::abs_diff({0}, {1}) + ({2})",
    "__ldg": "cu2sycl::ldg({0})",
    "__ldcg": "*({0})",
    "__ldca": "*({0})",
    "__ldcs": "*({0})",
    "sincosf": "cu2sycl::sincos({0}, {1}, {2})",
    "__sincosf": "cu2sycl::fast_sincos({0}, {1}, {2})",
    "sincos": "cu2sycl::sincos({0}, {1}, {2})",
}

# nvcc -use_fast_math (cu2sycl --use-fast-math): single-precision math
# functions compile to their intrinsic versions, and -prec-sqrt=false makes
# sqrtf approximate.  The intrinsics map to sycl::native::* below.
FAST_MATH = {
    "expf": "__expf", "exp10f": "__exp10f", "logf": "__logf", "log2f": "__log2f", "log10f": "__log10f",
    "sinf": "__sinf", "cosf": "__cosf", "tanf": "__tanf", "sincosf": "__sincosf", "powf": "__powf",
    "sqrtf": "__fsqrt_approx",
}

# SIMD-in-a-word intrinsics (__vsub4, __vcmpne4, ...): cu2sycl::<name without __>
_SIMD_BINARY = ("vadd", "vsub", "vaddss", "vaddus", "vsubss", "vsubus", "vabsdiffs", "vabsdiffu",
                "vavgu", "vavgs", "vhaddu", "vmaxs", "vmaxu", "vmins", "vminu", "vsads", "vsadu",
                "vcmpeq", "vcmpne", "vcmpges", "vcmpgeu", "vcmpgts", "vcmpgtu", "vcmples", "vcmpleu",
                "vcmplts", "vcmpltu", "vseteq", "vsetne", "vsetges", "vsetgeu", "vsetgts", "vsetgtu",
                "vsetles", "vsetleu", "vsetlts", "vsetltu")
_SIMD_UNARY = ("vabs", "vabsss", "vneg", "vnegss")
for _n in ("2", "4"):
    INTRINSICS.update({f"__{op}{_n}": f"cu2sycl::{op}{_n}({{0}}, {{1}})" for op in _SIMD_BINARY})
    INTRINSICS.update({f"__{op}{_n}": f"cu2sycl::{op}{_n}({{0}})" for op in _SIMD_UNARY})
# CUDA 12 DPX intrinsics: cu2sycl::<name without __>
INTRINSICS.update({f"__{n}": f"cu2sycl::{n}({{0}}, {{1}}, {{2}})" for n in ('vimax3_s32', 'vimax3_u32', 'vimin3_s32', 'vimin3_u32', 'vimax3_s32_relu', 'vimin3_s32_relu', 'viaddmax_s32', 'viaddmax_u32', 'viaddmin_s32', 'viaddmin_u32', 'viaddmax_s32_relu', 'viaddmin_s32_relu', 'vimax3_s16x2', 'vimax3_u16x2', 'vimin3_s16x2', 'vimin3_u16x2', 'vimax3_s16x2_relu', 'vimin3_s16x2_relu', 'viaddmax_s16x2', 'viaddmax_u16x2', 'viaddmin_s16x2', 'viaddmin_u16x2', 'viaddmax_s16x2_relu', 'viaddmin_s16x2_relu', 'vibmax_s32', 'vibmax_u32', 'vibmin_s32', 'vibmin_u32')})
INTRINSICS.update({f"__{n}": f"cu2sycl::{n}({{0}}, {{1}})" for n in ('vimax_s32_relu', 'vimin_s32_relu', 'vimax_s16x2_relu', 'vimin_s16x2_relu')})
INTRINSICS.update({f"__{n}": f"cu2sycl::{n}({{0}}, {{1}}, {{2}}, {{3}})" for n in ('vibmax_s16x2', 'vibmax_u16x2', 'vibmin_s16x2', 'vibmin_u16x2')})
INTRINSICS.update({
    "__dp4a": "cu2sycl::dp4a({0}, {1}, {2})",
    "__dp2a_lo": "cu2sycl::dp2a_lo({0}, {1}, {2})",
    "__dp2a_hi": "cu2sycl::dp2a_hi({0}, {1}, {2})",
    "__trap": "cu2sycl::trap()",
    "__brkpt": "cu2sycl::trap()",
    "__nanosleep": "cu2sycl::nanosleep({0})",
    "__cvta_generic_to_shared": "cu2sycl::cvta_generic_to_shared({0})",
})

# Device-only CUDA functions with plain names (the program may define its own:
# then they are left alone).  Same template format as INTRINSICS.
DEVICE_FUNCS = {
    "umin": "sycl::min(static_cast<unsigned>({0}), static_cast<unsigned>({1}))",
    "umax": "sycl::max(static_cast<unsigned>({0}), static_cast<unsigned>({1}))",
    "llmin": "sycl::min(static_cast<long long>({0}), static_cast<long long>({1}))",
    "llmax": "sycl::max(static_cast<long long>({0}), static_cast<long long>({1}))",
    "ullmin": "sycl::min(static_cast<unsigned long long>({0}), static_cast<unsigned long long>({1}))",
    "ullmax": "sycl::max(static_cast<unsigned long long>({0}), static_cast<unsigned long long>({1}))",
    "clock64": "cu2sycl::clock64()",
    "clock": "static_cast<clock_t>(cu2sycl::clock32())",
    # C library rounding conversions and nan(): DPC++'s device front end or ptxas
    # rejects the library forms
    "lrintf": "static_cast<long>(sycl::rint(static_cast<float>({0})))",
    "llrintf": "static_cast<long long>(sycl::rint(static_cast<float>({0})))",
    "lroundf": "static_cast<long>(sycl::round(static_cast<float>({0})))",
    "llroundf": "static_cast<long long>(sycl::round(static_cast<float>({0})))",
    "lrint": "static_cast<long>(sycl::rint(static_cast<double>({0})))",
    "llrint": "static_cast<long long>(sycl::rint(static_cast<double>({0})))",
    "lround": "static_cast<long>(sycl::round(static_cast<double>({0})))",
    "llround": "static_cast<long long>(sycl::round(static_cast<double>({0})))",
    "nanf": "((void)({0}), std::numeric_limits<float>::quiet_NaN())",
    "nan": "((void)({0}), std::numeric_limits<double>::quiet_NaN())",
}

FENCES = {
    "__threadfence": "sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::device)",
    "__threadfence_block": "sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::work_group)",
    "__threadfence_system": "sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system)",
}

# Host functions that are no-ops in SYCL (returning success).
NOOP_APIS = {
    "cudaDeviceReset", "cudaDeviceSetCacheConfig", "cudaFuncSetCacheConfig",
    "cudaDeviceSetSharedMemConfig", "cudaSetDeviceFlags", "cudaStreamAttachMemAsync", "cudaThreadExit",
    "cudaProfilerStart", "cudaProfilerStop", "cudaMemAdvise",
    "cudaDeviceSetLimit", "cudaFuncSetSharedMemConfig",
    "cudaThreadSetCacheConfig", "cudaCtxResetPersistingL2Cache",
}
# Device-side programmatic-dependent-launch calls: no-ops (in-order queues
# already order a kernel after its predecessor).
PDL_DEVICE_NOOPS = {"cudaGridDependencySynchronize", "cudaTriggerProgrammaticLaunchCompletion"}
# CUDA runtime APIs the runtime defines under their CUDA names (texture.hpp):
# calls to them stay as written
RUNTIME_NAMED_APIS = {"cudaMallocArray", "cudaMalloc3DArray", "cudaFreeArray", "cudaMemcpyToArray",
                      "cudaMemcpyFromArray", "cudaMemcpy2DToArray", "cudaMemcpy2DFromArray",
                      "cudaCreateTextureObject", "cudaDestroyTextureObject", "cudaCreateChannelDesc",
                      "cudaPointerGetAttributes", "cudaDeviceGetByPCIBusId"}
STATUS_APIS = {"cudaGetLastError": "cu2sycl::get_last_error()", "cudaPeekAtLastError": "cu2sycl::peek_at_last_error()"}

INTRINSICS.update({
    # cache-hinted loads and stores: the hint has no SYCL spelling, the access does
    "__ldcg": "(*({0}))", "__ldca": "(*({0}))", "__ldcs": "(*({0}))", "__ldlu": "(*({0}))", "__ldcv": "(*({0}))",
    "__stcg": "(*({0}) = ({1}))", "__stcs": "(*({0}) = ({1}))", "__stwb": "(*({0}) = ({1}))",
    "__stwt": "(*({0}) = ({1}))",
    "__funnelshift_l": "cu2sycl::funnelshift_l({0}, {1}, {2})", "__funnelshift_lc": "cu2sycl::funnelshift_lc({0}, {1}, {2})",
    "__funnelshift_r": "cu2sycl::funnelshift_r({0}, {1}, {2})", "__funnelshift_rc": "cu2sycl::funnelshift_rc({0}, {1}, {2})",
    "__fns": "cu2sycl::fns({0}, {1}, {2})",
    "__signbitf": "int(sycl::signbit(static_cast<float>({0})))",
    "__tanhf": "sycl::tanh(static_cast<float>({0}))",
})
