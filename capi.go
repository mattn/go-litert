package litert

// Mirrors of the LiteRT C API types. Their layout is ABI stable and pinned
// by static_asserts in the LiteRT headers; internal/abicheck verifies them
// against the headers.

const maxRank = 8 // LITERT_TENSOR_MAX_RANK

// cLayout is LiteRtLayout. The first word holds the bit fields
// rank:7 and has_strides:1.
type cLayout struct {
	bits       uint32
	dimensions [maxRank]int32
	strides    [maxRank]uint32
}

func (l *cLayout) rank() int { return int(l.bits & 0x7f) }

// cRankedTensorType is LiteRtRankedTensorType.
type cRankedTensorType struct {
	elementType int32
	layout      cLayout
}

// cUnrankedTensorType is LiteRtUnrankedTensorType.
type cUnrankedTensorType struct {
	elementType int32
}

// cAny is LiteRtAny.
type cAny struct {
	typ   int32
	_     int32
	value uint64 // union of bool, int64, double, const char*, const void*
}

// cEnvOption is LiteRtEnvOption.
type cEnvOption struct {
	tag   int32
	_     int32
	value cAny
}

// cQuantizationPerTensor is LiteRtQuantizationPerTensor.
type cQuantizationPerTensor struct {
	scale     float32
	_         int32
	zeroPoint int64
}

// Enum values used internally.
const (
	cRankedTensorTypeID     = 0 // kLiteRtRankedTensorType
	cQuantizationPerTensor_ = 1 // kLiteRtQuantizationPerTensor

	cAnyTypeInt    = 2 // kLiteRtAnyTypeInt
	cAnyTypeString = 8 // kLiteRtAnyTypeString

	cEnvOptionTagCompilerPluginLibraryDir = 0  // kLiteRtEnvOptionTagCompilerPluginLibraryDir
	cEnvOptionTagDispatchLibraryDir       = 1  // kLiteRtEnvOptionTagDispatchLibraryDir
	cEnvOptionTagCompilerCacheDir         = 18 // kLiteRtEnvOptionTagCompilerCacheDir
	cEnvOptionTagRuntimeLibraryDir        = 22 // kLiteRtEnvOptionTagRuntimeLibraryDir
	cEnvOptionTagMinLoggerSeverity        = 25 // kLiteRtEnvOptionTagMinLoggerSeverity
)

// C functions of libLiteRt.
var (
	fnGetRuntimeAbiVersion = cfn("LiteRtGetRuntimeAbiVersion")

	fnCreateEnvironment          = cfn("LiteRtCreateEnvironment")
	fnDestroyEnvironment         = cfn("LiteRtDestroyEnvironment")
	fnEnvironmentSupportsFP16    = cfn("LiteRtEnvironmentSupportsFP16")
	fnCreateModelFromFile        = cfn("LiteRtCreateModelFromFile")
	fnCreateModelFromBuffer      = cfn("LiteRtCreateModelFromBuffer")
	fnDestroyModel               = cfn("LiteRtDestroyModel")
	fnGetNumModelSignatures      = cfn("LiteRtGetNumModelSignatures")
	fnGetModelSignature          = cfn("LiteRtGetModelSignature")
	fnGetModelMetadata           = cfn("LiteRtGetModelMetadata")
	fnGetSignatureKey            = cfn("LiteRtGetSignatureKey")
	fnGetNumSignatureInputs      = cfn("LiteRtGetNumSignatureInputs")
	fnGetSignatureInputName      = cfn("LiteRtGetSignatureInputName")
	fnGetSignatureInputTensor    = cfn("LiteRtGetSignatureInputTensorByIndex")
	fnGetNumSignatureOutputs     = cfn("LiteRtGetNumSignatureOutputs")
	fnGetSignatureOutputName     = cfn("LiteRtGetSignatureOutputName")
	fnGetSignatureOutputTensor   = cfn("LiteRtGetSignatureOutputTensorByIndex")
	fnGetTensorTypeId            = cfn("LiteRtGetTensorTypeId")
	fnGetRankedTensorType        = cfn("LiteRtGetRankedTensorType")
	fnGetUnrankedTensorType      = cfn("LiteRtGetUnrankedTensorType")
	fnGetQuantizationTypeId      = cfn("LiteRtGetQuantizationTypeId")
	fnGetPerTensorQuantization   = cfn("LiteRtGetPerTensorQuantization")
	fnCreateOptions              = cfn("LiteRtCreateOptions")
	fnDestroyOptions             = cfn("LiteRtDestroyOptions")
	fnSetOptionsHWAccelerators   = cfn("LiteRtSetOptionsHardwareAccelerators")
	fnGetOptionsHWAccelerators   = cfn("LiteRtGetOptionsHardwareAccelerators")
	fnCreateOpaqueOptions        = cfn("LiteRtCreateOpaqueOptions")
	fnDestroyOpaqueOptions       = cfn("LiteRtDestroyOpaqueOptions")
	fnAddOpaqueOptions           = cfn("LiteRtAddOpaqueOptions")
	fnCreateCompiledModel        = cfn("LiteRtCreateCompiledModel")
	fnDestroyCompiledModel       = cfn("LiteRtDestroyCompiledModel")
	fnGetCMInputBufferReqs       = cfn("LiteRtGetCompiledModelInputBufferRequirements")
	fnGetCMOutputBufferReqs      = cfn("LiteRtGetCompiledModelOutputBufferRequirements")
	fnGetCMInputTensorLayout     = cfn("LiteRtGetCompiledModelInputTensorLayout")
	fnGetCMOutputTensorLayouts   = cfn("LiteRtGetCompiledModelOutputTensorLayouts")
	fnCMResizeInputTensor        = cfn("LiteRtCompiledModelResizeInputTensorNonStrict")
	fnRunCompiledModel           = cfn("LiteRtRunCompiledModel")
	fnCMIsFullyAccelerated       = cfn("LiteRtCompiledModelIsFullyAccelerated")
	fnGetCMLastInferenceDuration = cfn("LiteRtGetCompiledModelLastInferenceDuration")
	fnCreateManagedTensorBuffer  = cfn("LiteRtCreateManagedTensorBuffer")
	fnCreateManagedTBFromReqs    = cfn("LiteRtCreateManagedTensorBufferFromRequirements")
	fnDestroyTensorBuffer        = cfn("LiteRtDestroyTensorBuffer")
	fnGetTensorBufferType        = cfn("LiteRtGetTensorBufferType")
	fnGetTensorBufferTensorType  = cfn("LiteRtGetTensorBufferTensorType")
	fnGetTensorBufferSize        = cfn("LiteRtGetTensorBufferSize")
	fnGetTensorBufferPackedSize  = cfn("LiteRtGetTensorBufferPackedSize")
	fnLockTensorBuffer           = cfn("LiteRtLockTensorBuffer")
	fnUnlockTensorBuffer         = cfn("LiteRtUnlockTensorBuffer")
	fnClearTensorBuffer          = cfn("LiteRtClearTensorBuffer")
)
