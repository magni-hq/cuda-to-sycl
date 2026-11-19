// cu2sycl/cuda_enums.hpp — CUDA runtime enumerations the rest of the runtime
// does not define, with CUDA 12.9's values (driver_types.h, surface_types.h,
// texture_types.h), and the runtime's flag macros: programs keep these in
// variables, compare against them and pass them to calls the translator
// maps.  Generated from the CUDA headers; included at the end of runtime.hpp.
#pragma once

inline constexpr int cudaErrorProfilerDisabled = (int)(5);
inline constexpr int cudaErrorProfilerNotInitialized = (int)(6);
inline constexpr int cudaErrorProfilerAlreadyStarted = (int)(7);
inline constexpr int cudaErrorProfilerAlreadyStopped = (int)(8);
inline constexpr int cudaErrorInvalidPitchValue = (int)(12);
inline constexpr int cudaErrorInvalidHostPointer = (int)(16);
inline constexpr int cudaErrorInvalidTexture = (int)(18);
inline constexpr int cudaErrorInvalidTextureBinding = (int)(19);
inline constexpr int cudaErrorInvalidChannelDescriptor = (int)(20);
inline constexpr int cudaErrorAddressOfConstant = (int)(22);
inline constexpr int cudaErrorTextureFetchFailed = (int)(23);
inline constexpr int cudaErrorTextureNotBound = (int)(24);
inline constexpr int cudaErrorSynchronizationError = (int)(25);
inline constexpr int cudaErrorInvalidFilterSetting = (int)(26);
inline constexpr int cudaErrorInvalidNormSetting = (int)(27);
inline constexpr int cudaErrorMixedDeviceExecution = (int)(28);
inline constexpr int cudaErrorNotYetImplemented = (int)(31);
inline constexpr int cudaErrorMemoryValueTooLarge = (int)(32);
inline constexpr int cudaErrorStubLibrary = (int)(34);
inline constexpr int cudaErrorCallRequiresNewerDriver = (int)(36);
inline constexpr int cudaErrorInvalidSurface = (int)(37);
inline constexpr int cudaErrorDuplicateVariableName = (int)(43);
inline constexpr int cudaErrorDuplicateTextureName = (int)(44);
inline constexpr int cudaErrorDuplicateSurfaceName = (int)(45);
inline constexpr int cudaErrorDevicesUnavailable = (int)(46);
inline constexpr int cudaErrorIncompatibleDriverContext = (int)(49);
inline constexpr int cudaErrorMissingConfiguration = (int)(52);
inline constexpr int cudaErrorPriorLaunchFailure = (int)(53);
inline constexpr int cudaErrorLaunchMaxDepthExceeded = (int)(65);
inline constexpr int cudaErrorLaunchFileScopedTex = (int)(66);
inline constexpr int cudaErrorLaunchFileScopedSurf = (int)(67);
inline constexpr int cudaErrorSyncDepthExceeded = (int)(68);
inline constexpr int cudaErrorLaunchPendingCountExceeded = (int)(69);
inline constexpr int cudaErrorDeviceNotLicensed = (int)(102);
inline constexpr int cudaErrorSoftwareValidityNotEstablished = (int)(103);
inline constexpr int cudaErrorStartupFailure = (int)(127);
inline constexpr int cudaErrorInvalidKernelImage = (int)(200);
inline constexpr int cudaErrorDeviceUninitialized = (int)(201);
inline constexpr int cudaErrorMapBufferObjectFailed = (int)(205);
inline constexpr int cudaErrorUnmapBufferObjectFailed = (int)(206);
inline constexpr int cudaErrorArrayIsMapped = (int)(207);
inline constexpr int cudaErrorAlreadyMapped = (int)(208);
inline constexpr int cudaErrorNoKernelImageForDevice = (int)(209);
inline constexpr int cudaErrorAlreadyAcquired = (int)(210);
inline constexpr int cudaErrorNotMapped = (int)(211);
inline constexpr int cudaErrorNotMappedAsArray = (int)(212);
inline constexpr int cudaErrorNotMappedAsPointer = (int)(213);
inline constexpr int cudaErrorECCUncorrectable = (int)(214);
inline constexpr int cudaErrorUnsupportedLimit = (int)(215);
inline constexpr int cudaErrorDeviceAlreadyInUse = (int)(216);
inline constexpr int cudaErrorPeerAccessUnsupported = (int)(217);
inline constexpr int cudaErrorInvalidPtx = (int)(218);
inline constexpr int cudaErrorInvalidGraphicsContext = (int)(219);
inline constexpr int cudaErrorNvlinkUncorrectable = (int)(220);
inline constexpr int cudaErrorJitCompilerNotFound = (int)(221);
inline constexpr int cudaErrorUnsupportedPtxVersion = (int)(222);
inline constexpr int cudaErrorJitCompilationDisabled = (int)(223);
inline constexpr int cudaErrorUnsupportedExecAffinity = (int)(224);
inline constexpr int cudaErrorUnsupportedDevSideSync = (int)(225);
inline constexpr int cudaErrorContained = (int)(226);
inline constexpr int cudaErrorInvalidSource = (int)(300);
inline constexpr int cudaErrorFileNotFound = (int)(301);
inline constexpr int cudaErrorSharedObjectSymbolNotFound = (int)(302);
inline constexpr int cudaErrorSharedObjectInitFailed = (int)(303);
inline constexpr int cudaErrorOperatingSystem = (int)(304);
inline constexpr int cudaErrorIllegalState = (int)(401);
inline constexpr int cudaErrorLossyQuery = (int)(402);
inline constexpr int cudaErrorSymbolNotFound = (int)(500);
inline constexpr int cudaErrorLaunchIncompatibleTexturing = (int)(703);
inline constexpr int cudaErrorSetOnActiveProcess = (int)(708);
inline constexpr int cudaErrorContextIsDestroyed = (int)(709);
inline constexpr int cudaErrorTooManyPeers = (int)(711);
inline constexpr int cudaErrorInvalidAddressSpace = (int)(717);
inline constexpr int cudaErrorTensorMemoryLeak = (int)(721);
inline constexpr int cudaErrorNotPermitted = (int)(800);
inline constexpr int cudaErrorSystemNotReady = (int)(802);
inline constexpr int cudaErrorSystemDriverMismatch = (int)(803);
inline constexpr int cudaErrorCompatNotSupportedOnDevice = (int)(804);
inline constexpr int cudaErrorMpsConnectionFailed = (int)(805);
inline constexpr int cudaErrorMpsRpcFailure = (int)(806);
inline constexpr int cudaErrorMpsServerNotReady = (int)(807);
inline constexpr int cudaErrorMpsMaxClientsReached = (int)(808);
inline constexpr int cudaErrorMpsMaxConnectionsReached = (int)(809);
inline constexpr int cudaErrorMpsClientTerminated = (int)(810);
inline constexpr int cudaErrorCdpNotSupported = (int)(811);
inline constexpr int cudaErrorCdpVersionMismatch = (int)(812);
inline constexpr int cudaErrorStreamCaptureInvalidated = (int)(901);
inline constexpr int cudaErrorStreamCaptureMerge = (int)(902);
inline constexpr int cudaErrorStreamCaptureUnmatched = (int)(903);
inline constexpr int cudaErrorStreamCaptureUnjoined = (int)(904);
inline constexpr int cudaErrorStreamCaptureIsolation = (int)(905);
inline constexpr int cudaErrorStreamCaptureImplicit = (int)(906);
inline constexpr int cudaErrorCapturedEvent = (int)(907);
inline constexpr int cudaErrorStreamCaptureWrongThread = (int)(908);
inline constexpr int cudaErrorTimeout = (int)(909);
inline constexpr int cudaErrorGraphExecUpdateFailure = (int)(910);
inline constexpr int cudaErrorExternalDevice = (int)(911);
inline constexpr int cudaErrorInvalidClusterSize = (int)(912);
inline constexpr int cudaErrorFunctionNotLoaded = (int)(913);
inline constexpr int cudaErrorInvalidResourceType = (int)(914);
inline constexpr int cudaErrorInvalidResourceConfiguration = (int)(915);
inline constexpr int cudaErrorApiFailureBase = (int)(10000);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindNV12 = (cudaChannelFormatKind)(4);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindUnsignedNormalized8X1 = (cudaChannelFormatKind)(5);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindUnsignedNormalized8X2 = (cudaChannelFormatKind)(6);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindUnsignedNormalized8X4 = (cudaChannelFormatKind)(7);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindUnsignedNormalized16X1 = (cudaChannelFormatKind)(8);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindUnsignedNormalized16X2 = (cudaChannelFormatKind)(9);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindUnsignedNormalized16X4 = (cudaChannelFormatKind)(10);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindSignedNormalized8X1 = (cudaChannelFormatKind)(11);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindSignedNormalized8X2 = (cudaChannelFormatKind)(12);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindSignedNormalized8X4 = (cudaChannelFormatKind)(13);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindSignedNormalized16X1 = (cudaChannelFormatKind)(14);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindSignedNormalized16X2 = (cudaChannelFormatKind)(15);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindSignedNormalized16X4 = (cudaChannelFormatKind)(16);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindUnsignedBlockCompressed1 = (cudaChannelFormatKind)(17);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindUnsignedBlockCompressed1SRGB = (cudaChannelFormatKind)(18);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindUnsignedBlockCompressed2 = (cudaChannelFormatKind)(19);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindUnsignedBlockCompressed2SRGB = (cudaChannelFormatKind)(20);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindUnsignedBlockCompressed3 = (cudaChannelFormatKind)(21);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindUnsignedBlockCompressed3SRGB = (cudaChannelFormatKind)(22);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindUnsignedBlockCompressed4 = (cudaChannelFormatKind)(23);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindSignedBlockCompressed4 = (cudaChannelFormatKind)(24);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindUnsignedBlockCompressed5 = (cudaChannelFormatKind)(25);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindSignedBlockCompressed5 = (cudaChannelFormatKind)(26);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindUnsignedBlockCompressed6H = (cudaChannelFormatKind)(27);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindSignedBlockCompressed6H = (cudaChannelFormatKind)(28);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindUnsignedBlockCompressed7 = (cudaChannelFormatKind)(29);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindUnsignedBlockCompressed7SRGB = (cudaChannelFormatKind)(30);
inline constexpr cudaChannelFormatKind cudaChannelFormatKindUnsignedNormalized1010102 = (cudaChannelFormatKind)(31);
enum cudaAccessProperty {
  cudaAccessPropertyNormal = 0,
  cudaAccessPropertyStreaming = 1,
  cudaAccessPropertyPersisting = 2,
};
enum cudaSynchronizationPolicy {
  cudaSyncPolicyAuto = 1,
  cudaSyncPolicySpin = 2,
  cudaSyncPolicyYield = 3,
  cudaSyncPolicyBlockingSync = 4,
};
enum cudaClusterSchedulingPolicy {
  cudaClusterSchedulingPolicyDefault = 0,
  cudaClusterSchedulingPolicySpread = 1,
  cudaClusterSchedulingPolicyLoadBalancing = 2,
};
enum cudaStreamUpdateCaptureDependenciesFlags {
  cudaStreamAddCaptureDependencies = 0x0,
  cudaStreamSetCaptureDependencies = 0x1,
};
enum cudaUserObjectFlags {
  cudaUserObjectNoDestructorSync = 0x1,
};
enum cudaUserObjectRetainFlags {
  cudaGraphUserObjectMove = 0x1,
};
enum cudaGraphicsRegisterFlags {
  cudaGraphicsRegisterFlagsNone = 0,
  cudaGraphicsRegisterFlagsReadOnly = 1,
  cudaGraphicsRegisterFlagsWriteDiscard = 2,
  cudaGraphicsRegisterFlagsSurfaceLoadStore = 4,
  cudaGraphicsRegisterFlagsTextureGather = 8,
};
enum cudaGraphicsMapFlags {
  cudaGraphicsMapFlagsNone = 0,
  cudaGraphicsMapFlagsReadOnly = 1,
  cudaGraphicsMapFlagsWriteDiscard = 2,
};
enum cudaGraphicsCubeFace {
  cudaGraphicsCubeFacePositiveX = 0x00,
  cudaGraphicsCubeFaceNegativeX = 0x01,
  cudaGraphicsCubeFacePositiveY = 0x02,
  cudaGraphicsCubeFaceNegativeY = 0x03,
  cudaGraphicsCubeFacePositiveZ = 0x04,
  cudaGraphicsCubeFaceNegativeZ = 0x05,
};
enum cudaResourceViewFormat {
  cudaResViewFormatNone = 0x00,
  cudaResViewFormatUnsignedChar1 = 0x01,
  cudaResViewFormatUnsignedChar2 = 0x02,
  cudaResViewFormatUnsignedChar4 = 0x03,
  cudaResViewFormatSignedChar1 = 0x04,
  cudaResViewFormatSignedChar2 = 0x05,
  cudaResViewFormatSignedChar4 = 0x06,
  cudaResViewFormatUnsignedShort1 = 0x07,
  cudaResViewFormatUnsignedShort2 = 0x08,
  cudaResViewFormatUnsignedShort4 = 0x09,
  cudaResViewFormatSignedShort1 = 0x0a,
  cudaResViewFormatSignedShort2 = 0x0b,
  cudaResViewFormatSignedShort4 = 0x0c,
  cudaResViewFormatUnsignedInt1 = 0x0d,
  cudaResViewFormatUnsignedInt2 = 0x0e,
  cudaResViewFormatUnsignedInt4 = 0x0f,
  cudaResViewFormatSignedInt1 = 0x10,
  cudaResViewFormatSignedInt2 = 0x11,
  cudaResViewFormatSignedInt4 = 0x12,
  cudaResViewFormatHalf1 = 0x13,
  cudaResViewFormatHalf2 = 0x14,
  cudaResViewFormatHalf4 = 0x15,
  cudaResViewFormatFloat1 = 0x16,
  cudaResViewFormatFloat2 = 0x17,
  cudaResViewFormatFloat4 = 0x18,
  cudaResViewFormatUnsignedBlockCompressed1 = 0x19,
  cudaResViewFormatUnsignedBlockCompressed2 = 0x1a,
  cudaResViewFormatUnsignedBlockCompressed3 = 0x1b,
  cudaResViewFormatUnsignedBlockCompressed4 = 0x1c,
  cudaResViewFormatSignedBlockCompressed4 = 0x1d,
  cudaResViewFormatUnsignedBlockCompressed5 = 0x1e,
  cudaResViewFormatSignedBlockCompressed5 = 0x1f,
  cudaResViewFormatUnsignedBlockCompressed6H = 0x20,
  cudaResViewFormatSignedBlockCompressed6H = 0x21,
  cudaResViewFormatUnsignedBlockCompressed7 = 0x22,
};
inline constexpr int cudaFuncAttributePreferredSharedMemoryCarveout = (int)(9);
inline constexpr int cudaFuncAttributeClusterDimMustBeSet = (int)(10);
inline constexpr int cudaFuncAttributeRequiredClusterWidth = (int)(11);
inline constexpr int cudaFuncAttributeRequiredClusterHeight = (int)(12);
inline constexpr int cudaFuncAttributeRequiredClusterDepth = (int)(13);
inline constexpr int cudaFuncAttributeNonPortableClusterSizeAllowed = (int)(14);
inline constexpr int cudaFuncAttributeClusterSchedulingPolicyPreference = (int)(15);
enum cudaSharedCarveout {
  cudaSharedmemCarveoutDefault = -1,
  cudaSharedmemCarveoutMaxShared = 100,
  cudaSharedmemCarveoutMaxL1 = 0,
};
enum cudaMemoryAdvise {
  cudaMemAdviseSetReadMostly = 1,
  cudaMemAdviseUnsetReadMostly = 2,
  cudaMemAdviseSetPreferredLocation = 3,
  cudaMemAdviseUnsetPreferredLocation = 4,
  cudaMemAdviseSetAccessedBy = 5,
  cudaMemAdviseUnsetAccessedBy = 6,
};
enum cudaMemRangeAttribute {
  cudaMemRangeAttributeReadMostly = 1,
  cudaMemRangeAttributePreferredLocation = 2,
  cudaMemRangeAttributeAccessedBy = 3,
  cudaMemRangeAttributeLastPrefetchLocation = 4,
  cudaMemRangeAttributePreferredLocationType = 5,
  cudaMemRangeAttributePreferredLocationId = 6,
  cudaMemRangeAttributeLastPrefetchLocationType = 7,
  cudaMemRangeAttributeLastPrefetchLocationId = 8,
};
enum cudaFlushGPUDirectRDMAWritesOptions {
  cudaFlushGPUDirectRDMAWritesOptionHost = 1<<0,
  cudaFlushGPUDirectRDMAWritesOptionMemOps = 1<<1,
};
enum cudaGPUDirectRDMAWritesOrdering {
  cudaGPUDirectRDMAWritesOrderingNone = 0,
  cudaGPUDirectRDMAWritesOrderingOwner = 100,
  cudaGPUDirectRDMAWritesOrderingAllDevices = 200,
};
enum cudaFlushGPUDirectRDMAWritesScope {
  cudaFlushGPUDirectRDMAWritesToOwner = 100,
  cudaFlushGPUDirectRDMAWritesToAllDevices = 200,
};
enum cudaFlushGPUDirectRDMAWritesTarget {
  cudaFlushGPUDirectRDMAWritesTargetCurrentDevice,
};
inline constexpr int cudaMemLocationTypeHostNuma = (int)(3);
inline constexpr int cudaMemLocationTypeHostNumaCurrent = (int)(4);
enum cudaMemAccessFlags {
  cudaMemAccessFlagsProtNone = 0,
  cudaMemAccessFlagsProtRead = 1,
  cudaMemAccessFlagsProtReadWrite = 3,
};
enum cudaMemAllocationType {
  cudaMemAllocationTypeInvalid = 0x0,
  cudaMemAllocationTypePinned = 0x1,
  cudaMemAllocationTypeMax = 0x7FFFFFFF,
};
enum cudaMemAllocationHandleType {
  cudaMemHandleTypeNone = 0x0,
  cudaMemHandleTypePosixFileDescriptor = 0x1,
  cudaMemHandleTypeWin32 = 0x2,
  cudaMemHandleTypeWin32Kmt = 0x4,
  cudaMemHandleTypeFabric = 0x8,
};
enum cudaGraphMemAttributeType {
  cudaGraphMemAttrUsedMemCurrent = 0x0,
  cudaGraphMemAttrUsedMemHigh = 0x1,
  cudaGraphMemAttrReservedMemCurrent = 0x2,
  cudaGraphMemAttrReservedMemHigh = 0x3,
};
enum cudaMemcpyFlags {
  cudaMemcpyFlagDefault = 0x0,
  cudaMemcpyFlagPreferOverlapWithCompute = 0x1,
};
enum cudaMemcpySrcAccessOrder {
  cudaMemcpySrcAccessOrderInvalid = 0x0,
  cudaMemcpySrcAccessOrderStream = 0x1,
  cudaMemcpySrcAccessOrderDuringApiCall = 0x2,
  cudaMemcpySrcAccessOrderAny = 0x3,
  cudaMemcpySrcAccessOrderMax = 0x7FFFFFFF,
};
enum cudaMemcpy3DOperandType {
  cudaMemcpyOperandTypePointer = 0x1,
  cudaMemcpyOperandTypeArray = 0x2,
  cudaMemcpyOperandTypeMax = 0x7FFFFFFF,
};
enum cudaDeviceP2PAttr {
  cudaDevP2PAttrPerformanceRank = 1,
  cudaDevP2PAttrAccessSupported = 2,
  cudaDevP2PAttrNativeAtomicSupported = 3,
  cudaDevP2PAttrCudaArrayAccessSupported = 4,
};
enum cudaExternalMemoryHandleType {
  cudaExternalMemoryHandleTypeOpaqueFd = 1,
  cudaExternalMemoryHandleTypeOpaqueWin32 = 2,
  cudaExternalMemoryHandleTypeOpaqueWin32Kmt = 3,
  cudaExternalMemoryHandleTypeD3D12Heap = 4,
  cudaExternalMemoryHandleTypeD3D12Resource = 5,
  cudaExternalMemoryHandleTypeD3D11Resource = 6,
  cudaExternalMemoryHandleTypeD3D11ResourceKmt = 7,
  cudaExternalMemoryHandleTypeNvSciBuf = 8,
};
enum cudaExternalSemaphoreHandleType {
  cudaExternalSemaphoreHandleTypeOpaqueFd = 1,
  cudaExternalSemaphoreHandleTypeOpaqueWin32 = 2,
  cudaExternalSemaphoreHandleTypeOpaqueWin32Kmt = 3,
  cudaExternalSemaphoreHandleTypeD3D12Fence = 4,
  cudaExternalSemaphoreHandleTypeD3D11Fence = 5,
  cudaExternalSemaphoreHandleTypeNvSciSync = 6,
  cudaExternalSemaphoreHandleTypeKeyedMutex = 7,
  cudaExternalSemaphoreHandleTypeKeyedMutexKmt = 8,
  cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd = 9,
  cudaExternalSemaphoreHandleTypeTimelineSemaphoreWin32 = 10,
};
enum cudaJitOption {
  cudaJitMaxRegisters = 0,
  cudaJitThreadsPerBlock = 1,
  cudaJitWallTime = 2,
  cudaJitInfoLogBuffer = 3,
  cudaJitInfoLogBufferSizeBytes = 4,
  cudaJitErrorLogBuffer = 5,
  cudaJitErrorLogBufferSizeBytes = 6,
  cudaJitOptimizationLevel = 7,
  cudaJitFallbackStrategy = 10,
  cudaJitGenerateDebugInfo = 11,
  cudaJitLogVerbose = 12,
  cudaJitGenerateLineInfo = 13,
  cudaJitCacheMode = 14,
  cudaJitPositionIndependentCode = 30,
  cudaJitMinCtaPerSm = 31,
  cudaJitMaxThreadsPerBlock = 32,
  cudaJitOverrideDirectiveValues = 33,
};
enum cudaLibraryOption {
  cudaLibraryHostUniversalFunctionAndDataTable = 0,
  cudaLibraryBinaryIsPreserved = 1,
};
enum cudaJit_CacheMode {
  cudaJitCacheOptionNone = 0,
  cudaJitCacheOptionCG,
  cudaJitCacheOptionCA,
};
enum cudaJit_Fallback {
  cudaPreferPtx = 0,
  cudaPreferBinary,
};
enum cudaCGScope {
  cudaCGScopeInvalid = 0,
  cudaCGScopeGrid = 1,
  cudaCGScopeMultiGrid = 2,
};
enum cudaGraphConditionalHandleFlags {
  cudaGraphCondAssignDefault = 1,
};
enum cudaGraphConditionalNodeType {
  cudaGraphCondTypeIf = 0,
  cudaGraphCondTypeWhile = 1,
  cudaGraphCondTypeSwitch = 2,
};
enum cudaGraphNodeType {
  cudaGraphNodeTypeKernel = 0x00,
  cudaGraphNodeTypeMemcpy = 0x01,
  cudaGraphNodeTypeMemset = 0x02,
  cudaGraphNodeTypeHost = 0x03,
  cudaGraphNodeTypeGraph = 0x04,
  cudaGraphNodeTypeEmpty = 0x05,
  cudaGraphNodeTypeWaitEvent = 0x06,
  cudaGraphNodeTypeEventRecord = 0x07,
  cudaGraphNodeTypeExtSemaphoreSignal = 0x08,
  cudaGraphNodeTypeExtSemaphoreWait = 0x09,
  cudaGraphNodeTypeMemAlloc = 0x0a,
  cudaGraphNodeTypeMemFree = 0x0b,
  cudaGraphNodeTypeConditional = 0x0d,
  cudaGraphNodeTypeCount,
};
enum cudaGraphChildGraphNodeOwnership {
  cudaGraphChildGraphOwnershipClone = 0,
  cudaGraphChildGraphOwnershipMove = 1,
};
enum cudaGraphDependencyType_enum {
  cudaGraphDependencyTypeDefault = 0,
  cudaGraphDependencyTypeProgrammatic = 1 } cudaGraphDependencyType; typedef __device_builtin__ struct cudaGraphEdgeData_st { unsigned char from_port; unsigned char to_port; unsigned char type; unsigned char reserved[5]; } cudaGraphEdgeData; #define cudaGraphKernelNodePortDefault 0 #define cudaGraphKernelNodePortProgrammatic 1 #define cudaGraphKernelNodePortLaunchCompletion 2 typedef struct CUgraphExec_st* cudaGraphExec_t; enum __device_builtin__ cudaGraphExecUpdateResult { cudaGraphExecUpdateSuccess = 0x0,
  cudaGraphExecUpdateError = 0x1,
  cudaGraphExecUpdateErrorTopologyChanged = 0x2,
  cudaGraphExecUpdateErrorNodeTypeChanged = 0x3,
  cudaGraphExecUpdateErrorFunctionChanged = 0x4,
  cudaGraphExecUpdateErrorParametersChanged = 0x5,
  cudaGraphExecUpdateErrorNotSupported = 0x6,
  cudaGraphExecUpdateErrorUnsupportedFunctionChange = 0x7,
  cudaGraphExecUpdateErrorAttributesChanged = 0x8,
};
enum cudaGraphInstantiateResult {
  cudaGraphInstantiateSuccess = 0,
  cudaGraphInstantiateError = 1,
  cudaGraphInstantiateInvalidStructure = 2,
  cudaGraphInstantiateNodeOperationNotSupported = 3,
  cudaGraphInstantiateMultipleDevicesNotSupported = 4,
  cudaGraphInstantiateConditionalHandleUnused = 5 } cudaGraphInstantiateResult; typedef __device_builtin__ struct cudaGraphInstantiateParams_st { unsigned long long flags; cudaStream_t uploadStream; cudaGraphNode_t errNode_out; cudaGraphInstantiateResult result_out; } cudaGraphInstantiateParams; typedef __device_builtin__ struct cudaGraphExecUpdateResultInfo_st { enum cudaGraphExecUpdateResult result; cudaGraphNode_t errorNode; cudaGraphNode_t errorFromNode; } cudaGraphExecUpdateResultInfo; typedef struct CUgraphDeviceUpdatableNode_st* cudaGraphDeviceNode_t; enum __device_builtin__ cudaGraphKernelNodeField { cudaGraphKernelNodeFieldInvalid = 0,
  cudaGraphKernelNodeFieldGridDim,
  cudaGraphKernelNodeFieldParam,
  cudaGraphKernelNodeFieldEnabled,
};
enum cudaGraphDebugDotFlags {
  cudaGraphDebugDotFlagsVerbose = 1<<0,
  cudaGraphDebugDotFlagsKernelNodeParams = 1<<2,
  cudaGraphDebugDotFlagsMemcpyNodeParams = 1<<3,
  cudaGraphDebugDotFlagsMemsetNodeParams = 1<<4,
  cudaGraphDebugDotFlagsHostNodeParams = 1<<5,
  cudaGraphDebugDotFlagsEventNodeParams = 1<<6,
  cudaGraphDebugDotFlagsExtSemasSignalNodeParams = 1<<7,
  cudaGraphDebugDotFlagsExtSemasWaitNodeParams = 1<<8,
  cudaGraphDebugDotFlagsKernelNodeAttributes = 1<<9,
  cudaGraphDebugDotFlagsHandles = 1<<10,
  cudaGraphDebugDotFlagsConditionalNodeParams = 1<<15,
};
enum cudaGraphInstantiateFlags {
  cudaGraphInstantiateFlagAutoFreeOnLaunch = 1,
  cudaGraphInstantiateFlagUpload = 2,
  cudaGraphInstantiateFlagDeviceLaunch = 4,
  cudaGraphInstantiateFlagUseNodePriority = 8,
};
inline constexpr int cudaLaunchMemSyncDomainDefault = (int)(0);
inline constexpr int cudaLaunchMemSyncDomainRemote = (int)(1 } cudaLaunchMemSyncDomain; typedef __device_builtin__ struct cudaLaunchMemSyncDomainMap_st { unsigned char default_; unsigned char remote; } cudaLaunchMemSyncDomainMap; typedef __device_builtin__ enum cudaLaunchAttributeID { cudaLaunchAttributeIgnore = 0);
inline constexpr int cudaLaunchAttributePreferredClusterDimension = (int)(11);
inline constexpr int cudaLaunchAttributeDeviceUpdatableKernelNode = (int)(13);
inline constexpr int cudaLaunchAttributePreferredSharedMemoryCarveout = (int)(14 } cudaLaunchAttributeID; typedef __device_builtin__ union cudaLaunchAttributeValue { char pad[64]; struct cudaAccessPolicyWindow accessPolicyWindow; int cooperative; enum cudaSynchronizationPolicy syncPolicy; struct { unsigned int x; unsigned int y; unsigned int z; } clusterDim; enum cudaClusterSchedulingPolicy clusterSchedulingPolicyPreference; int programmaticStreamSerializationAllowed; struct { cudaEvent_t event; int flags; int triggerAtBlockStart; } programmaticEvent; int priority; cudaLaunchMemSyncDomainMap memSyncDomainMap; cudaLaunchMemSyncDomain memSyncDomain; struct { unsigned int x; unsigned int y; unsigned int z; } preferredClusterDim; struct { cudaEvent_t event; int flags; } launchCompletionEvent; struct { int deviceUpdatable; cudaGraphDeviceNode_t devNode; } deviceUpdatableKernelNode; unsigned int sharedMemCarveout; } cudaLaunchAttributeValue; typedef __device_builtin__ struct cudaLaunchAttribute_st { cudaLaunchAttributeID id; char pad[8 - sizeof(cudaLaunchAttributeID)]; cudaLaunchAttributeValue val; } cudaLaunchAttribute; typedef __device_builtin__ struct cudaLaunchConfig_st { dim3 gridDim; dim3 blockDim; size_t dynamicSmemBytes; cudaStream_t stream; cudaLaunchAttribute *attrs; unsigned int numAttrs; } cudaLaunchConfig_t; #define cudaStreamAttrID cudaLaunchAttributeID #define cudaStreamAttributeAccessPolicyWindow cudaLaunchAttributeAccessPolicyWindow #define cudaStreamAttributeSynchronizationPolicy cudaLaunchAttributeSynchronizationPolicy #define cudaStreamAttributeMemSyncDomainMap cudaLaunchAttributeMemSyncDomainMap #define cudaStreamAttributeMemSyncDomain cudaLaunchAttributeMemSyncDomain #define cudaStreamAttributePriority cudaLaunchAttributePriority #define cudaStreamAttrValue cudaLaunchAttributeValue #define cudaKernelNodeAttrID cudaLaunchAttributeID #define cudaKernelNodeAttributeAccessPolicyWindow cudaLaunchAttributeAccessPolicyWindow #define cudaKernelNodeAttributeCooperative cudaLaunchAttributeCooperative #define cudaKernelNodeAttributePriority cudaLaunchAttributePriority #define cudaKernelNodeAttributeClusterDimension cudaLaunchAttributeClusterDimension #define cudaKernelNodeAttributeClusterSchedulingPolicyPreference cudaLaunchAttributeClusterSchedulingPolicyPreference #define cudaKernelNodeAttributeMemSyncDomainMap cudaLaunchAttributeMemSyncDomainMap #define cudaKernelNodeAttributeMemSyncDomain cudaLaunchAttributeMemSyncDomain #define cudaKernelNodeAttributePreferredSharedMemoryCarveout cudaLaunchAttributePreferredSharedMemoryCarveout #define cudaKernelNodeAttributeDeviceUpdatableKernelNode cudaLaunchAttributeDeviceUpdatableKernelNode #define cudaKernelNodeAttrValue cudaLaunchAttributeValue enum __device_builtin__ cudaDeviceNumaConfig { cudaDeviceNumaConfigNone = 0);
enum cudaSurfaceBoundaryMode {
  cudaBoundaryModeZero = 0,
  cudaBoundaryModeClamp = 1,
  cudaBoundaryModeTrap = 2,
};
enum cudaSurfaceFormatMode {
  cudaFormatModeForced = 0,
  cudaFormatModeAuto = 1,
};

#ifndef cudaHostAllocWriteCombined
#define cudaHostAllocWriteCombined 0x04
#endif
#ifndef cudaPeerAccessDefault
#define cudaPeerAccessDefault 0x00
#endif
#ifndef cudaEventInterprocess
#define cudaEventInterprocess 0x04
#endif
#ifndef cudaEventRecordDefault
#define cudaEventRecordDefault 0x00
#endif
#ifndef cudaEventRecordExternal
#define cudaEventRecordExternal 0x01
#endif
#ifndef cudaEventWaitDefault
#define cudaEventWaitDefault 0x00
#endif
#ifndef cudaEventWaitExternal
#define cudaEventWaitExternal 0x01
#endif
#ifndef cudaDeviceBlockingSync
#define cudaDeviceBlockingSync 0x04
#endif
#ifndef cudaDeviceScheduleMask
#define cudaDeviceScheduleMask 0x07
#endif
#ifndef cudaDeviceLmemResizeToMax
#define cudaDeviceLmemResizeToMax 0x10
#endif
#ifndef cudaDeviceSyncMemops
#define cudaDeviceSyncMemops 0x80
#endif
#ifndef cudaDeviceMask
#define cudaDeviceMask 0xff
#endif
#ifndef cudaArrayDefault
#define cudaArrayDefault 0x00
#endif
#ifndef cudaArrayLayered
#define cudaArrayLayered 0x01
#endif
#ifndef cudaArraySurfaceLoadStore
#define cudaArraySurfaceLoadStore 0x02
#endif
#ifndef cudaArrayCubemap
#define cudaArrayCubemap 0x04
#endif
#ifndef cudaArrayTextureGather
#define cudaArrayTextureGather 0x08
#endif
#ifndef cudaArrayColorAttachment
#define cudaArrayColorAttachment 0x20
#endif
#ifndef cudaArraySparse
#define cudaArraySparse 0x40
#endif
#ifndef cudaArrayDeferredMapping
#define cudaArrayDeferredMapping 0x80
#endif
#ifndef cudaIpcMemLazyEnablePeerAccess
#define cudaIpcMemLazyEnablePeerAccess 0x01
#endif
#ifndef cudaMemAttachSingle
#define cudaMemAttachSingle 0x04
#endif
#ifndef cudaOccupancyDefault
#define cudaOccupancyDefault 0x00
#endif
#ifndef cudaOccupancyDisableCachingOverride
#define cudaOccupancyDisableCachingOverride 0x01
#endif
#ifndef cudaInvalidDeviceId
#define cudaInvalidDeviceId ((int)-2)
#endif
#ifndef cudaInitDeviceFlagsAreValid
#define cudaInitDeviceFlagsAreValid 0x01
#endif
#ifndef cudaCooperativeLaunchMultiDeviceNoPreSync
#define cudaCooperativeLaunchMultiDeviceNoPreSync 0x01
#endif
#ifndef cudaCooperativeLaunchMultiDeviceNoPostSync
#define cudaCooperativeLaunchMultiDeviceNoPostSync 0x02
#endif
#ifndef cudaArraySparsePropertiesSingleMipTail
#define cudaArraySparsePropertiesSingleMipTail 0x1
#endif
#ifndef cudaMemPoolCreateUsageHwDecompress
#define cudaMemPoolCreateUsageHwDecompress 0x2
#endif
#ifndef cudaExternalMemoryDedicated
#define cudaExternalMemoryDedicated 0x1
#endif
#ifndef cudaExternalSemaphoreSignalSkipNvSciBufMemSync
#define cudaExternalSemaphoreSignalSkipNvSciBufMemSync 0x01
#endif
#ifndef cudaExternalSemaphoreWaitSkipNvSciBufMemSync
#define cudaExternalSemaphoreWaitSkipNvSciBufMemSync 0x02
#endif
#ifndef cudaNvSciSyncAttrSignal
#define cudaNvSciSyncAttrSignal 0x1
#endif
#ifndef cudaNvSciSyncAttrWait
#define cudaNvSciSyncAttrWait 0x2
#endif
#ifndef cudaGraphKernelNodePortDefault
#define cudaGraphKernelNodePortDefault 0
#endif
#ifndef cudaGraphKernelNodePortProgrammatic
#define cudaGraphKernelNodePortProgrammatic 1
#endif
#ifndef cudaGraphKernelNodePortLaunchCompletion
#define cudaGraphKernelNodePortLaunchCompletion 2
#endif
