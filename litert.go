// Package litert provides Go bindings for LiteRT, the successor of
// TensorFlow Lite, through its C API (libLiteRt).
//
// The runtime library is loaded at run time with purego, so the package
// builds without cgo. See Load and LibraryEnv for how it is found.
package litert

import (
	"fmt"
	"runtime"
	"unsafe"
)

// Status is a LiteRtStatus returned by the C API.
type Status int

// Status codes.
const (
	StatusOk                             Status = 0
	StatusErrorInvalidArgument           Status = 1
	StatusErrorMemoryAllocationFailure   Status = 2
	StatusErrorRuntimeFailure            Status = 3
	StatusErrorMissingInputTensor        Status = 4
	StatusErrorUnsupported               Status = 5
	StatusErrorNotFound                  Status = 6
	StatusErrorTimeoutExpired            Status = 7
	StatusErrorWrongVersion              Status = 8
	StatusErrorUnknown                   Status = 9
	StatusErrorAlreadyExists             Status = 10
	StatusErrorFailedPrecondition        Status = 11
	StatusCancelled                      Status = 100
	StatusErrorFileIO                    Status = 500
	StatusErrorInvalidFlatbuffer         Status = 501
	StatusErrorDynamicLoading            Status = 502
	StatusErrorSerialization             Status = 503
	StatusErrorCompilation               Status = 504
	StatusErrorIndexOOB                  Status = 1000
	StatusErrorUnsupportedRuntimeVersion Status = 4000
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

func (s Status) String() string {
	if n, ok := statusNames[s]; ok {
		return n
	}
	return fmt.Sprintf("status %d", int(s))
}

// Error implements error so that a Status can be used with errors.Is.
func (s Status) Error() string { return s.String() }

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

// RuntimeAbiVersion returns the ABI version of the loaded LiteRT runtime.
func RuntimeAbiVersion() (string, error) {
	if err := ensureLoaded(); err != nil {
		return "", err
	}
	var v *byte
	if err := fnGetRuntimeAbiVersion.status(uintptr(unsafe.Pointer(&v))); err != nil {
		return "", err
	}
	return gostring(v), nil
}

// LogSeverity is the minimum severity of messages printed by the runtime.
type LogSeverity int

// Log severities.
const (
	LogDebug   LogSeverity = -1
	LogVerbose LogSeverity = 0
	LogInfo    LogSeverity = 1
	LogWarning LogSeverity = 2
	LogError   LogSeverity = 3
	LogSilent  LogSeverity = 4
)

// EnvOption configures an Environment.
type EnvOption func(*envOptions)

type envOptions struct {
	strs []envStr
	ints []envInt
}

type envStr struct {
	tag int32
	v   string
}

type envInt struct {
	tag int32
	v   int64
}

// WithDispatchLibraryDir sets the directory that holds NPU dispatch
// libraries (libLiteRtDispatch_*.so).
func WithDispatchLibraryDir(dir string) EnvOption {
	return func(o *envOptions) {
		o.strs = append(o.strs, envStr{cEnvOptionTagDispatchLibraryDir, dir})
	}
}

// WithCompilerPluginLibraryDir sets the directory that holds NPU compiler
// plugins (libLiteRtCompilerPlugin_*.so) for on-device compilation.
func WithCompilerPluginLibraryDir(dir string) EnvOption {
	return func(o *envOptions) {
		o.strs = append(o.strs, envStr{cEnvOptionTagCompilerPluginLibraryDir, dir})
	}
}

// WithCompilerCacheDir sets the directory used to cache compiled models.
func WithCompilerCacheDir(dir string) EnvOption {
	return func(o *envOptions) {
		o.strs = append(o.strs, envStr{cEnvOptionTagCompilerCacheDir, dir})
	}
}

// WithRuntimeLibraryDir sets the directory that holds accelerator libraries
// such as libLiteRtWebGpuAccelerator.so.
func WithRuntimeLibraryDir(dir string) EnvOption {
	return func(o *envOptions) {
		o.strs = append(o.strs, envStr{cEnvOptionTagRuntimeLibraryDir, dir})
	}
}

// WithMinLogSeverity sets the minimum severity of runtime log messages.
func WithMinLogSeverity(s LogSeverity) EnvOption {
	return func(o *envOptions) {
		o.ints = append(o.ints, envInt{cEnvOptionTagMinLoggerSeverity, int64(s)})
	}
}

// Environment is a LiteRtEnvironment. It holds the runtime state shared by
// models, compiled models and tensor buffers, and must outlive them.
type Environment struct {
	e uintptr
}

// NewEnvironment creates a new Environment. It loads the LiteRT runtime if
// it is not loaded yet.
func NewEnvironment(opts ...EnvOption) (*Environment, error) {
	if err := ensureLoaded(); err != nil {
		return nil, err
	}
	var o envOptions
	for _, opt := range opts {
		opt(&o)
	}
	n := len(o.strs) + len(o.ints)
	// The option array holds pointers to the strings as integers, so the
	// strings are kept alive explicitly. The runtime copies them.
	copts := make([]cEnvOption, n+1)
	strs := make([]*byte, 0, len(o.strs))
	i := 0
	for _, s := range o.strs {
		cs := cstring(s.v)
		strs = append(strs, cs)
		copts[i] = cEnvOption{tag: s.tag, value: cAny{typ: cAnyTypeString, value: uint64(uintptr(unsafe.Pointer(cs)))}}
		i++
	}
	for _, v := range o.ints {
		copts[i] = cEnvOption{tag: v.tag, value: cAny{typ: cAnyTypeInt, value: uint64(v.v)}}
		i++
	}
	var e uintptr
	err := fnCreateEnvironment.status(uintptr(n), uintptr(unsafe.Pointer(&copts[0])), uintptr(unsafe.Pointer(&e)))
	runtime.KeepAlive(strs)
	if err != nil {
		return nil, err
	}
	env := &Environment{e: e}
	runtime.SetFinalizer(env, (*Environment).Close)
	return env, nil
}

// Close destroys the Environment.
func (e *Environment) Close() {
	if e == nil || e.e == 0 {
		return
	}
	fnDestroyEnvironment.call(e.e)
	e.e = 0
	runtime.SetFinalizer(e, nil)
}

// SupportsFP16 reports whether the GPU environment supports FP16.
func (e *Environment) SupportsFP16() (bool, error) {
	var b bool
	if err := fnEnvironmentSupportsFP16.status(e.e, uintptr(unsafe.Pointer(&b))); err != nil {
		return false, err
	}
	return b, nil
}
