//go:build litert_abicheck

package litert

import (
	"testing"
	"unsafe"

	"github.com/mattn/go-litert/internal/abicheck"
)

// TestABI compares the Go mirrors of the C API with the LiteRT headers.
// Run it with: CGO_CFLAGS=-I<prefix>/include go test -tags litert_abicheck -run ABI .
func TestABI(t *testing.T) {
	c := abicheck.Values()
	var l cLayout
	var rt cRankedTensorType
	var eo cEnvOption
	var qt cQuantizationPerTensor
	goValues := map[string]int64{
		"LITERT_TENSOR_MAX_RANK": maxRank,

		"sizeof(LiteRtLayout)":                              int64(unsafe.Sizeof(l)),
		"offsetof(LiteRtLayout, dimensions)":                int64(unsafe.Offsetof(l.dimensions)),
		"offsetof(LiteRtLayout, strides)":                   int64(unsafe.Offsetof(l.strides)),
		"sizeof(LiteRtRankedTensorType)":                    int64(unsafe.Sizeof(rt)),
		"offsetof(LiteRtRankedTensorType, layout)":          int64(unsafe.Offsetof(rt.layout)),
		"sizeof(LiteRtUnrankedTensorType)":                  int64(unsafe.Sizeof(cUnrankedTensorType{})),
		"sizeof(LiteRtAny)":                                 int64(unsafe.Sizeof(cAny{})),
		"sizeof(LiteRtEnvOption)":                           int64(unsafe.Sizeof(eo)),
		"offsetof(LiteRtEnvOption, value)":                  int64(unsafe.Offsetof(eo.value)),
		"sizeof(LiteRtQuantizationPerTensor)":               int64(unsafe.Sizeof(qt)),
		"offsetof(LiteRtQuantizationPerTensor, zero_point)": int64(unsafe.Offsetof(qt.zeroPoint)),
		"layout rank bits":                                  0x55 | 1<<7,

		"kLiteRtStatusOk":                             int64(StatusOk),
		"kLiteRtStatusErrorInvalidArgument":           int64(StatusErrorInvalidArgument),
		"kLiteRtStatusErrorMemoryAllocationFailure":   int64(StatusErrorMemoryAllocationFailure),
		"kLiteRtStatusErrorRuntimeFailure":            int64(StatusErrorRuntimeFailure),
		"kLiteRtStatusErrorMissingInputTensor":        int64(StatusErrorMissingInputTensor),
		"kLiteRtStatusErrorUnsupported":               int64(StatusErrorUnsupported),
		"kLiteRtStatusErrorNotFound":                  int64(StatusErrorNotFound),
		"kLiteRtStatusErrorTimeoutExpired":            int64(StatusErrorTimeoutExpired),
		"kLiteRtStatusErrorWrongVersion":              int64(StatusErrorWrongVersion),
		"kLiteRtStatusErrorUnknown":                   int64(StatusErrorUnknown),
		"kLiteRtStatusErrorAlreadyExists":             int64(StatusErrorAlreadyExists),
		"kLiteRtStatusErrorFailedPrecondition":        int64(StatusErrorFailedPrecondition),
		"kLiteRtStatusCancelled":                      int64(StatusCancelled),
		"kLiteRtStatusErrorFileIO":                    int64(StatusErrorFileIO),
		"kLiteRtStatusErrorInvalidFlatbuffer":         int64(StatusErrorInvalidFlatbuffer),
		"kLiteRtStatusErrorDynamicLoading":            int64(StatusErrorDynamicLoading),
		"kLiteRtStatusErrorSerialization":             int64(StatusErrorSerialization),
		"kLiteRtStatusErrorCompilation":               int64(StatusErrorCompilation),
		"kLiteRtStatusErrorIndexOOB":                  int64(StatusErrorIndexOOB),
		"kLiteRtStatusErrorUnsupportedRuntimeVersion": int64(StatusErrorUnsupportedRuntimeVersion),

		"kLiteRtElementTypeNone":       int64(ElementTypeNone),
		"kLiteRtElementTypeBool":       int64(ElementTypeBool),
		"kLiteRtElementTypeInt2":       int64(ElementTypeInt2),
		"kLiteRtElementTypeInt4":       int64(ElementTypeInt4),
		"kLiteRtElementTypeInt8":       int64(ElementTypeInt8),
		"kLiteRtElementTypeInt16":      int64(ElementTypeInt16),
		"kLiteRtElementTypeInt32":      int64(ElementTypeInt32),
		"kLiteRtElementTypeInt64":      int64(ElementTypeInt64),
		"kLiteRtElementTypeUInt4":      int64(ElementTypeUInt4),
		"kLiteRtElementTypeUInt8":      int64(ElementTypeUInt8),
		"kLiteRtElementTypeUInt16":     int64(ElementTypeUInt16),
		"kLiteRtElementTypeUInt32":     int64(ElementTypeUInt32),
		"kLiteRtElementTypeUInt64":     int64(ElementTypeUInt64),
		"kLiteRtElementTypeFloat16":    int64(ElementTypeFloat16),
		"kLiteRtElementTypeBFloat16":   int64(ElementTypeBFloat16),
		"kLiteRtElementTypeFloat32":    int64(ElementTypeFloat32),
		"kLiteRtElementTypeFloat64":    int64(ElementTypeFloat64),
		"kLiteRtElementTypeComplex64":  int64(ElementTypeComplex64),
		"kLiteRtElementTypeComplex128": int64(ElementTypeComplex128),
		"kLiteRtElementTypeTfString":   int64(ElementTypeString),

		"kLiteRtHwAcceleratorNone": int64(AcceleratorNone),
		"kLiteRtHwAcceleratorCpu":  int64(AcceleratorCPU),
		"kLiteRtHwAcceleratorGpu":  int64(AcceleratorGPU),
		"kLiteRtHwAcceleratorNpu":  int64(AcceleratorNPU),

		"kLiteRtTensorBufferTypeUnknown":          int64(BufferTypeUnknown),
		"kLiteRtTensorBufferTypeHostMemory":       int64(BufferTypeHostMemory),
		"kLiteRtTensorBufferTypeAhwb":             int64(BufferTypeAhwb),
		"kLiteRtTensorBufferTypeIon":              int64(BufferTypeIon),
		"kLiteRtTensorBufferTypeDmaBuf":           int64(BufferTypeDmaBuf),
		"kLiteRtTensorBufferTypeFastRpc":          int64(BufferTypeFastRpc),
		"kLiteRtTensorBufferTypeGlBuffer":         int64(BufferTypeGlBuffer),
		"kLiteRtTensorBufferTypeGlTexture":        int64(BufferTypeGlTexture),
		"kLiteRtTensorBufferTypeOpenClBuffer":     int64(BufferTypeOpenClBuffer),
		"kLiteRtTensorBufferTypeOpenClBufferFp16": int64(BufferTypeOpenClBufferFp16),
		"kLiteRtTensorBufferTypeWebGpuBuffer":     int64(BufferTypeWebGpuBuffer),
		"kLiteRtTensorBufferTypeWebGpuBufferFp16": int64(BufferTypeWebGpuBufferFp16),
		"kLiteRtTensorBufferTypeMetalBuffer":      int64(BufferTypeMetalBuffer),
		"kLiteRtTensorBufferTypeMetalBufferFp16":  int64(BufferTypeMetalBufferFp16),
		"kLiteRtTensorBufferTypeVulkanBuffer":     int64(BufferTypeVulkanBuffer),
		"kLiteRtTensorBufferTypeVulkanBufferFp16": int64(BufferTypeVulkanBufferFp16),

		"kLiteRtTensorBufferLockModeRead":      int64(LockRead),
		"kLiteRtTensorBufferLockModeWrite":     int64(LockWrite),
		"kLiteRtTensorBufferLockModeReadWrite": int64(LockReadWrite),

		"kLiteRtLogSeverityDebug":   int64(LogDebug),
		"kLiteRtLogSeverityVerbose": int64(LogVerbose),
		"kLiteRtLogSeverityInfo":    int64(LogInfo),
		"kLiteRtLogSeverityWarning": int64(LogWarning),
		"kLiteRtLogSeverityError":   int64(LogError),
		"kLiteRtLogSeveritySilent":  int64(LogSilent),

		"kLiteRtRankedTensorType":      cRankedTensorTypeID,
		"kLiteRtQuantizationPerTensor": cQuantizationPerTensor_,
		"kLiteRtAnyTypeInt":            cAnyTypeInt,
		"kLiteRtAnyTypeString":         cAnyTypeString,

		"kLiteRtEnvOptionTagCompilerPluginLibraryDir": cEnvOptionTagCompilerPluginLibraryDir,
		"kLiteRtEnvOptionTagDispatchLibraryDir":       cEnvOptionTagDispatchLibraryDir,
		"kLiteRtEnvOptionTagCompilerCacheDir":         cEnvOptionTagCompilerCacheDir,
		"kLiteRtEnvOptionTagRuntimeLibraryDir":        cEnvOptionTagRuntimeLibraryDir,
		"kLiteRtEnvOptionTagMinLoggerSeverity":        cEnvOptionTagMinLoggerSeverity,
	}
	for name, want := range c {
		got, ok := goValues[name]
		if !ok {
			t.Errorf("%s: not checked", name)
			continue
		}
		if got != want {
			t.Errorf("%s: Go has %d but the C headers have %d", name, got, want)
		}
	}
	if len(goValues) != len(c) {
		t.Errorf("checked %d values but the C side has %d", len(goValues), len(c))
	}
}
