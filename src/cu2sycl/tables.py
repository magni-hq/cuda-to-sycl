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
    "cudaStream_t": "sycl::queue*",
    "cudaEvent_t": "cu2sycl::event_t",
    "cudaError_t": "int",
    "cudaError": "int",
    "cudaSuccess": "0",
    "cudaDeviceProp": "cu2sycl::device_prop",
    "cudaMemcpyKind": "cu2sycl::memcpy_kind",
    "cudaMemcpyHostToHost": "cu2sycl::memcpy_host_to_host",
    "cudaMemcpyHostToDevice": "cu2sycl::memcpy_host_to_device",
    "cudaMemcpyDeviceToHost": "cu2sycl::memcpy_device_to_host",
    "cudaMemcpyDeviceToDevice": "cu2sycl::memcpy_device_to_device",
    "cudaMemcpyDefault": "cu2sycl::memcpy_default",
    "cudaStreamDefault": "0",
    "cudaStreamNonBlocking": "0",
    "cudaEventDefault": "0",
    "cudaEventDisableTiming": "0",
    "cudaEventBlockingSync": "0",
    "cudaHostAllocDefault": "0",
    "cudaHostAllocPortable": "0",
    "cudaHostAllocMapped": "0",
    "cudaMemAttachGlobal": "0",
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

CUDA_INCLUDES = {
    "cuda_runtime.h", "cuda.h", "cuda_runtime_api.h", "device_launch_parameters.h",
    "device_functions.h", "cuda_device_runtime_api.h", "vector_types.h", "vector_functions.h",
    "math_functions.h", "sm_20_atomic_functions.h", "sm_60_atomic_functions.h",
    "driver_types.h", "cooperative_groups.h", "cuda_profiler_api.h", "helper_math.h",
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
    "__frcp_rn": "(1.0f / ({0}))",
    "__fsqrt_rn": "sycl::sqrt({0})",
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
    "__float_as_int": "sycl::bit_cast<int>({0})",
    "__float_as_uint": "sycl::bit_cast<unsigned int>({0})",
    "__int_as_float": "sycl::bit_cast<float>({0})",
    "__uint_as_float": "sycl::bit_cast<float>({0})",
    "__double_as_longlong": "sycl::bit_cast<long long>({0})",
    "__longlong_as_double": "sycl::bit_cast<double>({0})",
    "__popc": "sycl::popcount({0})",
    "__popcll": "sycl::popcount({0})",
    "__clz": "sycl::clz({0})",
    "__clzll": "sycl::clz({0})",
    "__ffs": "cu2sycl::ffs({0})",
    "__ffsll": "cu2sycl::ffsll({0})",
    "__brev": "cu2sycl::brev({0})",
    "__byte_perm": "cu2sycl::byte_perm({0}, {1}, {2})",
    "__umulhi": "sycl::mul_hi({0}, {1})",
    "__mulhi": "sycl::mul_hi({0}, {1})",
    "__umul24": "cu2sycl::umul24({0}, {1})",
    "__mul24": "cu2sycl::mul24({0}, {1})",
    "__brevll": "cu2sycl::brevll({0})",
    "__frsqrt_rn": "sycl::rsqrt({0})",
    "__fsqrt_rn": "sycl::sqrt({0})",
    "__dsqrt_rn": "sycl::sqrt({0})",
    "__frcp_rn": "(1.0f / ({0}))",
    "__drcp_rn": "(1.0 / ({0}))",
    "__fdiv_rn": "(({0}) / ({1}))",
    "__ddiv_rn": "(({0}) / ({1}))",
    "__fsub_rn": "(({0}) - ({1}))",
    "__dsub_rn": "(({0}) - ({1}))",
    "__uhadd": "sycl::hadd({0}, {1})",
    "__hadd": "sycl::hadd({0}, {1})",
    "__urhadd": "sycl::rhadd({0}, {1})",
    "__rhadd": "sycl::rhadd({0}, {1})",
    "__sad": "sycl::abs_diff({0}, {1}) + ({2})",
    "__umul64hi": "sycl::mul_hi({0}, {1})",
    "__mul64hi": "sycl::mul_hi({0}, {1})",
    "__usad": "sycl::abs_diff({0}, {1}) + ({2})",
    "__ldg": "cu2sycl::ldg({0})",
    "__ldcg": "*({0})",
    "__ldca": "*({0})",
    "__ldcs": "*({0})",
    "sincosf": "cu2sycl::sincos({0}, {1}, {2})",
    "__sincosf": "cu2sycl::fast_sincos({0}, {1}, {2})",
    "sincos": "cu2sycl::sincos({0}, {1}, {2})",
}

FENCES = {
    "__threadfence": "sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::device)",
    "__threadfence_block": "sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::work_group)",
    "__threadfence_system": "sycl::atomic_fence(sycl::memory_order::seq_cst, sycl::memory_scope::system)",
}

# Host functions that are no-ops in SYCL (returning success).
NOOP_APIS = {
    "cudaDeviceReset", "cudaDeviceSetCacheConfig", "cudaFuncSetCacheConfig",
    "cudaDeviceSetSharedMemConfig", "cudaFuncSetAttribute", "cudaSetDeviceFlags",
    "cudaProfilerStart", "cudaProfilerStop", "cudaMemAdvise", "cudaHostRegister",
    "cudaHostUnregister", "cudaDeviceSetLimit", "cudaFuncSetSharedMemConfig",
    "cudaThreadSetCacheConfig", "cudaDeviceEnablePeerAccess", "cudaCtxResetPersistingL2Cache",
}
STATUS_APIS = {"cudaGetLastError": "0", "cudaPeekAtLastError": "0"}
