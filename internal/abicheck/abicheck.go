//go:build litert_abicheck

// Package abicheck exposes sizes, offsets and enum values from the LiteRT C
// headers so that tests can compare them with the Go mirrors of package
// litert. It needs cgo and the headers, so it is only built with the
// litert_abicheck build tag:
//
//	CGO_CFLAGS=-I/usr/local/include go test -tags litert_abicheck .
package abicheck

/*
#include <stddef.h>
#include <string.h>
#include "litert/c/internal/litert_logging.h"
#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_tensor_buffer_types.h"

static size_t offsetof_LiteRtLayout_dimensions(void) { return offsetof(LiteRtLayout, dimensions); }
static size_t offsetof_LiteRtLayout_strides(void) { return offsetof(LiteRtLayout, strides); }
static size_t offsetof_LiteRtRankedTensorType_layout(void) { return offsetof(LiteRtRankedTensorType, layout); }
static size_t offsetof_LiteRtEnvOption_value(void) { return offsetof(LiteRtEnvOption, value); }
static size_t offsetof_LiteRtQuantizationPerTensor_zero_point(void) { return offsetof(LiteRtQuantizationPerTensor, zero_point); }

// Returns the first word of a layout with rank 0x55 and has_strides 1, to
// check the bit field placement.
static unsigned int layout_rank_bits(void) {
  LiteRtLayout l = {0};
  l.rank = 0x55;
  l.has_strides = 1;
  unsigned int w;
  memcpy(&w, &l, sizeof(w));
  return w;
}
*/
import "C"

// Values returns the C values keyed by name.
func Values() map[string]int64 {
	return map[string]int64{
		"LITERT_TENSOR_MAX_RANK": C.LITERT_TENSOR_MAX_RANK,

		"sizeof(LiteRtLayout)":                              C.sizeof_LiteRtLayout,
		"offsetof(LiteRtLayout, dimensions)":                int64(C.offsetof_LiteRtLayout_dimensions()),
		"offsetof(LiteRtLayout, strides)":                   int64(C.offsetof_LiteRtLayout_strides()),
		"sizeof(LiteRtRankedTensorType)":                    C.sizeof_LiteRtRankedTensorType,
		"offsetof(LiteRtRankedTensorType, layout)":          int64(C.offsetof_LiteRtRankedTensorType_layout()),
		"sizeof(LiteRtUnrankedTensorType)":                  C.sizeof_LiteRtUnrankedTensorType,
		"sizeof(LiteRtAny)":                                 C.sizeof_LiteRtAny,
		"sizeof(LiteRtEnvOption)":                           C.sizeof_LiteRtEnvOption,
		"offsetof(LiteRtEnvOption, value)":                  int64(C.offsetof_LiteRtEnvOption_value()),
		"sizeof(LiteRtQuantizationPerTensor)":               C.sizeof_LiteRtQuantizationPerTensor,
		"offsetof(LiteRtQuantizationPerTensor, zero_point)": int64(C.offsetof_LiteRtQuantizationPerTensor_zero_point()),
		"layout rank bits":                                  int64(C.layout_rank_bits()),

		"kLiteRtStatusOk":                             C.kLiteRtStatusOk,
		"kLiteRtStatusErrorInvalidArgument":           C.kLiteRtStatusErrorInvalidArgument,
		"kLiteRtStatusErrorMemoryAllocationFailure":   C.kLiteRtStatusErrorMemoryAllocationFailure,
		"kLiteRtStatusErrorRuntimeFailure":            C.kLiteRtStatusErrorRuntimeFailure,
		"kLiteRtStatusErrorMissingInputTensor":        C.kLiteRtStatusErrorMissingInputTensor,
		"kLiteRtStatusErrorUnsupported":               C.kLiteRtStatusErrorUnsupported,
		"kLiteRtStatusErrorNotFound":                  C.kLiteRtStatusErrorNotFound,
		"kLiteRtStatusErrorTimeoutExpired":            C.kLiteRtStatusErrorTimeoutExpired,
		"kLiteRtStatusErrorWrongVersion":              C.kLiteRtStatusErrorWrongVersion,
		"kLiteRtStatusErrorUnknown":                   C.kLiteRtStatusErrorUnknown,
		"kLiteRtStatusErrorAlreadyExists":             C.kLiteRtStatusErrorAlreadyExists,
		"kLiteRtStatusErrorFailedPrecondition":        C.kLiteRtStatusErrorFailedPrecondition,
		"kLiteRtStatusCancelled":                      C.kLiteRtStatusCancelled,
		"kLiteRtStatusErrorFileIO":                    C.kLiteRtStatusErrorFileIO,
		"kLiteRtStatusErrorInvalidFlatbuffer":         C.kLiteRtStatusErrorInvalidFlatbuffer,
		"kLiteRtStatusErrorDynamicLoading":            C.kLiteRtStatusErrorDynamicLoading,
		"kLiteRtStatusErrorSerialization":             C.kLiteRtStatusErrorSerialization,
		"kLiteRtStatusErrorCompilation":               C.kLiteRtStatusErrorCompilation,
		"kLiteRtStatusErrorIndexOOB":                  C.kLiteRtStatusErrorIndexOOB,
		"kLiteRtStatusErrorUnsupportedRuntimeVersion": C.kLiteRtStatusErrorUnsupportedRuntimeVersion,

		"kLiteRtElementTypeNone":       C.kLiteRtElementTypeNone,
		"kLiteRtElementTypeBool":       C.kLiteRtElementTypeBool,
		"kLiteRtElementTypeInt2":       C.kLiteRtElementTypeInt2,
		"kLiteRtElementTypeInt4":       C.kLiteRtElementTypeInt4,
		"kLiteRtElementTypeInt8":       C.kLiteRtElementTypeInt8,
		"kLiteRtElementTypeInt16":      C.kLiteRtElementTypeInt16,
		"kLiteRtElementTypeInt32":      C.kLiteRtElementTypeInt32,
		"kLiteRtElementTypeInt64":      C.kLiteRtElementTypeInt64,
		"kLiteRtElementTypeUInt4":      C.kLiteRtElementTypeUInt4,
		"kLiteRtElementTypeUInt8":      C.kLiteRtElementTypeUInt8,
		"kLiteRtElementTypeUInt16":     C.kLiteRtElementTypeUInt16,
		"kLiteRtElementTypeUInt32":     C.kLiteRtElementTypeUInt32,
		"kLiteRtElementTypeUInt64":     C.kLiteRtElementTypeUInt64,
		"kLiteRtElementTypeFloat16":    C.kLiteRtElementTypeFloat16,
		"kLiteRtElementTypeBFloat16":   C.kLiteRtElementTypeBFloat16,
		"kLiteRtElementTypeFloat32":    C.kLiteRtElementTypeFloat32,
		"kLiteRtElementTypeFloat64":    C.kLiteRtElementTypeFloat64,
		"kLiteRtElementTypeComplex64":  C.kLiteRtElementTypeComplex64,
		"kLiteRtElementTypeComplex128": C.kLiteRtElementTypeComplex128,
		"kLiteRtElementTypeTfString":   C.kLiteRtElementTypeTfString,

		"kLiteRtHwAcceleratorNone": C.kLiteRtHwAcceleratorNone,
		"kLiteRtHwAcceleratorCpu":  C.kLiteRtHwAcceleratorCpu,
		"kLiteRtHwAcceleratorGpu":  C.kLiteRtHwAcceleratorGpu,
		"kLiteRtHwAcceleratorNpu":  C.kLiteRtHwAcceleratorNpu,

		"kLiteRtTensorBufferTypeUnknown":          C.kLiteRtTensorBufferTypeUnknown,
		"kLiteRtTensorBufferTypeHostMemory":       C.kLiteRtTensorBufferTypeHostMemory,
		"kLiteRtTensorBufferTypeAhwb":             C.kLiteRtTensorBufferTypeAhwb,
		"kLiteRtTensorBufferTypeIon":              C.kLiteRtTensorBufferTypeIon,
		"kLiteRtTensorBufferTypeDmaBuf":           C.kLiteRtTensorBufferTypeDmaBuf,
		"kLiteRtTensorBufferTypeFastRpc":          C.kLiteRtTensorBufferTypeFastRpc,
		"kLiteRtTensorBufferTypeGlBuffer":         C.kLiteRtTensorBufferTypeGlBuffer,
		"kLiteRtTensorBufferTypeGlTexture":        C.kLiteRtTensorBufferTypeGlTexture,
		"kLiteRtTensorBufferTypeOpenClBuffer":     C.kLiteRtTensorBufferTypeOpenClBuffer,
		"kLiteRtTensorBufferTypeOpenClBufferFp16": C.kLiteRtTensorBufferTypeOpenClBufferFp16,
		"kLiteRtTensorBufferTypeWebGpuBuffer":     C.kLiteRtTensorBufferTypeWebGpuBuffer,
		"kLiteRtTensorBufferTypeWebGpuBufferFp16": C.kLiteRtTensorBufferTypeWebGpuBufferFp16,
		"kLiteRtTensorBufferTypeMetalBuffer":      C.kLiteRtTensorBufferTypeMetalBuffer,
		"kLiteRtTensorBufferTypeMetalBufferFp16":  C.kLiteRtTensorBufferTypeMetalBufferFp16,
		"kLiteRtTensorBufferTypeVulkanBuffer":     C.kLiteRtTensorBufferTypeVulkanBuffer,
		"kLiteRtTensorBufferTypeVulkanBufferFp16": C.kLiteRtTensorBufferTypeVulkanBufferFp16,

		"kLiteRtTensorBufferLockModeRead":      C.kLiteRtTensorBufferLockModeRead,
		"kLiteRtTensorBufferLockModeWrite":     C.kLiteRtTensorBufferLockModeWrite,
		"kLiteRtTensorBufferLockModeReadWrite": C.kLiteRtTensorBufferLockModeReadWrite,

		"kLiteRtLogSeverityDebug":   C.kLiteRtLogSeverityDebug,
		"kLiteRtLogSeverityVerbose": C.kLiteRtLogSeverityVerbose,
		"kLiteRtLogSeverityInfo":    C.kLiteRtLogSeverityInfo,
		"kLiteRtLogSeverityWarning": C.kLiteRtLogSeverityWarning,
		"kLiteRtLogSeverityError":   C.kLiteRtLogSeverityError,
		"kLiteRtLogSeveritySilent":  C.kLiteRtLogSeveritySilent,

		"kLiteRtRankedTensorType":      C.kLiteRtRankedTensorType,
		"kLiteRtQuantizationPerTensor": C.kLiteRtQuantizationPerTensor,
		"kLiteRtAnyTypeInt":            C.kLiteRtAnyTypeInt,
		"kLiteRtAnyTypeString":         C.kLiteRtAnyTypeString,

		"kLiteRtEnvOptionTagCompilerPluginLibraryDir": C.kLiteRtEnvOptionTagCompilerPluginLibraryDir,
		"kLiteRtEnvOptionTagDispatchLibraryDir":       C.kLiteRtEnvOptionTagDispatchLibraryDir,
		"kLiteRtEnvOptionTagCompilerCacheDir":         C.kLiteRtEnvOptionTagCompilerCacheDir,
		"kLiteRtEnvOptionTagRuntimeLibraryDir":        C.kLiteRtEnvOptionTagRuntimeLibraryDir,
		"kLiteRtEnvOptionTagMinLoggerSeverity":        C.kLiteRtEnvOptionTagMinLoggerSeverity,
	}
}
