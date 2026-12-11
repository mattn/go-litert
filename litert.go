// Package litert provides Go bindings for LiteRT, the successor of
// TensorFlow Lite, through its C API (libLiteRt).
package litert

/*
#cgo LDFLAGS: -lLiteRt
#include "litert.go.h"
*/
import "C"

import (
	"fmt"
	"runtime"
	"unsafe"
)

// Status is a LiteRtStatus returned by the C API.
type Status int

// Status codes.
const (
	StatusOk                             Status = C.kLiteRtStatusOk
	StatusErrorInvalidArgument           Status = C.kLiteRtStatusErrorInvalidArgument
	StatusErrorMemoryAllocationFailure   Status = C.kLiteRtStatusErrorMemoryAllocationFailure
	StatusErrorRuntimeFailure            Status = C.kLiteRtStatusErrorRuntimeFailure
	StatusErrorMissingInputTensor        Status = C.kLiteRtStatusErrorMissingInputTensor
	StatusErrorUnsupported               Status = C.kLiteRtStatusErrorUnsupported
	StatusErrorNotFound                  Status = C.kLiteRtStatusErrorNotFound
	StatusErrorTimeoutExpired            Status = C.kLiteRtStatusErrorTimeoutExpired
	StatusErrorWrongVersion              Status = C.kLiteRtStatusErrorWrongVersion
	StatusErrorUnknown                   Status = C.kLiteRtStatusErrorUnknown
	StatusErrorAlreadyExists             Status = C.kLiteRtStatusErrorAlreadyExists
	StatusErrorFailedPrecondition        Status = C.kLiteRtStatusErrorFailedPrecondition
	StatusCancelled                      Status = C.kLiteRtStatusCancelled
	StatusErrorFileIO                    Status = C.kLiteRtStatusErrorFileIO
	StatusErrorInvalidFlatbuffer         Status = C.kLiteRtStatusErrorInvalidFlatbuffer
	StatusErrorDynamicLoading            Status = C.kLiteRtStatusErrorDynamicLoading
	StatusErrorSerialization             Status = C.kLiteRtStatusErrorSerialization
	StatusErrorCompilation               Status = C.kLiteRtStatusErrorCompilation
	StatusErrorIndexOOB                  Status = C.kLiteRtStatusErrorIndexOOB
	StatusErrorUnsupportedRuntimeVersion Status = C.kLiteRtStatusErrorUnsupportedRuntimeVersion
)

var statusNames = map[Status]string{
	StatusOk:                             "ok",
	StatusErrorInvalidArgument:           "invalid argument",
	StatusErrorMemoryAllocationFailure:   "memory allocation failure",
	StatusErrorRuntimeFailure:            "runtime failure",
	StatusErrorMissingInputTensor:        "missing input tensor",
	StatusErrorUnsupported:               "unsupported",
	StatusErrorNotFound:                  "not found",
	StatusErrorTimeoutExpired:            "timeout expired",
	StatusErrorWrongVersion:              "wrong version",
	StatusErrorUnknown:                   "unknown error",
	StatusErrorAlreadyExists:             "already exists",
	StatusErrorFailedPrecondition:        "failed precondition",
	StatusCancelled:                      "cancelled",
	StatusErrorFileIO:                    "file I/O error",
	StatusErrorInvalidFlatbuffer:         "invalid flatbuffer",
	StatusErrorDynamicLoading:            "dynamic loading error",
	StatusErrorSerialization:             "serialization error",
	StatusErrorCompilation:               "compilation error",
	StatusErrorIndexOOB:                  "index out of bounds",
	StatusErrorUnsupportedRuntimeVersion: "unsupported runtime version",
}

// LiteRtGetStatusString is not exported by libLiteRt, so the names are
// kept here.
func (s Status) String() string {
	if n, ok := statusNames[s]; ok {
		return n
	}
	return fmt.Sprintf("status %d", int(s))
}

// Error is an error returned by a LiteRT C API call.
type Error struct {
	Op     string // name of the C function that failed
	Status Status
}

func (e *Error) Error() string {
	return fmt.Sprintf("litert: %s: %s", e.Op, e.Status)
}

// Is reports whether target is a Status equal to e.Status, so that
// errors.Is(err, litert.StatusErrorNotFound) works.
func (e *Error) Is(target error) bool {
	if s, ok := target.(Status); ok {
		return s == e.Status
	}
	return false
}

// Error implements error so that a Status can be used with errors.Is.
func (s Status) Error() string { return s.String() }

func check(op string, st C.LiteRtStatus) error {
	if st == C.kLiteRtStatusOk {
		return nil
	}
	return &Error{Op: op, Status: Status(st)}
}

// RuntimeAbiVersion returns the ABI version of the loaded LiteRT runtime.
func RuntimeAbiVersion() (string, error) {
	var v *C.char
	if err := check("LiteRtGetRuntimeAbiVersion", C.LiteRtGetRuntimeAbiVersion(&v)); err != nil {
		return "", err
	}
	return C.GoString(v), nil
}

// LogSeverity is the minimum severity of messages printed by the runtime.
type LogSeverity int

// Log severities.
const (
	LogVerbose LogSeverity = C.kLiteRtLogSeverityVerbose
	LogDebug   LogSeverity = C.kLiteRtLogSeverityDebug
	LogInfo    LogSeverity = C.kLiteRtLogSeverityInfo
	LogWarning LogSeverity = C.kLiteRtLogSeverityWarning
	LogError   LogSeverity = C.kLiteRtLogSeverityError
	LogSilent  LogSeverity = C.kLiteRtLogSeveritySilent
)

// EnvOption configures an Environment.
type EnvOption func(*envOptions)

type envOptions struct {
	strs []envStr
	ints []envInt
}

type envStr struct {
	tag C.LiteRtEnvOptionTag
	v   string
}

type envInt struct {
	tag C.LiteRtEnvOptionTag
	v   int64
}

// WithDispatchLibraryDir sets the directory that holds NPU dispatch
// libraries (libLiteRtDispatch_*.so).
func WithDispatchLibraryDir(dir string) EnvOption {
	return func(o *envOptions) {
		o.strs = append(o.strs, envStr{C.kLiteRtEnvOptionTagDispatchLibraryDir, dir})
	}
}

// WithCompilerPluginLibraryDir sets the directory that holds NPU compiler
// plugins (libLiteRtCompilerPlugin_*.so) for on-device compilation.
func WithCompilerPluginLibraryDir(dir string) EnvOption {
	return func(o *envOptions) {
		o.strs = append(o.strs, envStr{C.kLiteRtEnvOptionTagCompilerPluginLibraryDir, dir})
	}
}

// WithCompilerCacheDir sets the directory used to cache compiled models.
func WithCompilerCacheDir(dir string) EnvOption {
	return func(o *envOptions) {
		o.strs = append(o.strs, envStr{C.kLiteRtEnvOptionTagCompilerCacheDir, dir})
	}
}

// WithRuntimeLibraryDir sets the directory that holds accelerator libraries
// such as libLiteRtWebGpuAccelerator.so.
func WithRuntimeLibraryDir(dir string) EnvOption {
	return func(o *envOptions) {
		o.strs = append(o.strs, envStr{C.kLiteRtEnvOptionTagRuntimeLibraryDir, dir})
	}
}

// WithMinLogSeverity sets the minimum severity of runtime log messages.
func WithMinLogSeverity(s LogSeverity) EnvOption {
	return func(o *envOptions) {
		o.ints = append(o.ints, envInt{C.kLiteRtEnvOptionTagMinLoggerSeverity, int64(s)})
	}
}

// Environment is a LiteRtEnvironment. It holds the runtime state shared by
// models, compiled models and tensor buffers, and must outlive them.
type Environment struct {
	e C.LiteRtEnvironment
}

// NewEnvironment creates a new Environment.
func NewEnvironment(opts ...EnvOption) (*Environment, error) {
	var o envOptions
	for _, opt := range opts {
		opt(&o)
	}
	n := len(o.strs) + len(o.ints)
	var copts *C.LiteRtEnvOption
	if n > 0 {
		copts = (*C.LiteRtEnvOption)(C.calloc(C.size_t(n), C.size_t(unsafe.Sizeof(C.LiteRtEnvOption{}))))
		defer C.free(unsafe.Pointer(copts))
	}
	arr := unsafe.Slice(copts, n)
	var cstrs []*C.char
	defer func() {
		for _, s := range cstrs {
			C.free(unsafe.Pointer(s))
		}
	}()
	i := 0
	for _, s := range o.strs {
		cs := C.CString(s.v)
		cstrs = append(cstrs, cs)
		C.litert_env_option_string(&arr[i], s.tag, cs)
		i++
	}
	for _, v := range o.ints {
		C.litert_env_option_int(&arr[i], v.tag, C.int64_t(v.v))
		i++
	}
	var e C.LiteRtEnvironment
	if err := check("LiteRtCreateEnvironment", C.LiteRtCreateEnvironment(C.int(n), copts, &e)); err != nil {
		return nil, err
	}
	env := &Environment{e: e}
	runtime.SetFinalizer(env, (*Environment).Close)
	return env, nil
}

// Close destroys the Environment.
func (e *Environment) Close() {
	if e == nil || e.e == nil {
		return
	}
	C.LiteRtDestroyEnvironment(e.e)
	e.e = nil
	runtime.SetFinalizer(e, nil)
}

// SupportsFP16 reports whether the GPU environment supports FP16.
func (e *Environment) SupportsFP16() (bool, error) {
	var b C.bool
	if err := check("LiteRtEnvironmentSupportsFP16", C.LiteRtEnvironmentSupportsFP16(e.e, &b)); err != nil {
		return false, err
	}
	return bool(b), nil
}
