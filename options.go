package litert

/*
#include "litert.go.h"
*/
import "C"

import (
	"fmt"
	"runtime"
	"strconv"
	"strings"
	"unsafe"
)

// Options holds the compilation options of a CompiledModel.
type Options struct {
	o C.LiteRtOptions
}

// NewOptions creates new compilation options. By default the model runs on
// the CPU.
func NewOptions() (*Options, error) {
	var o C.LiteRtOptions
	if err := check("LiteRtCreateOptions", C.LiteRtCreateOptions(&o)); err != nil {
		return nil, err
	}
	opts := &Options{o: o}
	runtime.SetFinalizer(opts, (*Options).Close)
	return opts, nil
}

// Close destroys the Options.
func (o *Options) Close() {
	if o == nil || o.o == nil {
		return
	}
	C.LiteRtDestroyOptions(o.o)
	o.o = nil
	runtime.SetFinalizer(o, nil)
}

// SetHardwareAccelerators sets the accelerators the model may run on.
func (o *Options) SetHardwareAccelerators(a Accelerator) error {
	return check("LiteRtSetOptionsHardwareAccelerators",
		C.LiteRtSetOptionsHardwareAccelerators(o.o, C.LiteRtHwAcceleratorSet(a)))
}

// HardwareAccelerators returns the accelerators the model may run on.
func (o *Options) HardwareAccelerators() (Accelerator, error) {
	var a C.LiteRtHwAcceleratorSet
	if err := check("LiteRtGetOptionsHardwareAccelerators", C.LiteRtGetOptionsHardwareAccelerators(o.o, &a)); err != nil {
		return 0, err
	}
	return Accelerator(a), nil
}

// AddOpaqueOptions attaches accelerator specific options. identifier names
// the accelerator ("xnnpack" for the CPU, "gpu_options" for the GPU, ...),
// and payload is its TOML encoded configuration. Prefer the typed helpers
// such as SetCPUOptions when one exists.
func (o *Options) AddOpaqueOptions(identifier, payload string) error {
	cid := C.CString(identifier)
	defer C.free(unsafe.Pointer(cid))
	cpayload := C.CString(payload)
	defer C.free(unsafe.Pointer(cpayload))
	var oo C.LiteRtOpaqueOptions
	if err := check("LiteRtCreateOpaqueOptions", C.litert_create_string_opaque_options(cid, cpayload, &oo)); err != nil {
		return err
	}
	if err := check("LiteRtAddOpaqueOptions", C.LiteRtAddOpaqueOptions(o.o, oo)); err != nil {
		C.LiteRtDestroyOpaqueOptions(oo)
		return err
	}
	return nil
}

// CPUKernelMode selects the CPU kernels.
type CPUKernelMode string

// CPU kernel modes.
const (
	CPUKernelModeDelegate  CPUKernelMode = "delegate" // XNNPACK
	CPUKernelModeReference CPUKernelMode = "reference"
	CPUKernelModeBuiltin   CPUKernelMode = "builtin"
)

// CPUOptions configures the CPU (XNNPACK) accelerator. Zero values are left
// at the runtime defaults.
type CPUOptions struct {
	NumThreads          int
	KernelMode          CPUKernelMode
	XNNPackFlags        uint32
	WeightCacheFilePath string
	EnableYNNPack       bool
	HintFullyDelegated  bool
}

// SetCPUOptions attaches CPU accelerator options.
func (o *Options) SetCPUOptions(c CPUOptions) error {
	var e tomlEncoder
	if c.KernelMode != "" {
		e.str("kernel_mode", string(c.KernelMode))
	}
	if c.EnableYNNPack {
		e.bool("enable_ynnpack", true)
	}
	if c.NumThreads > 0 {
		e.int("num_threads", int64(c.NumThreads))
	}
	if c.XNNPackFlags != 0 {
		e.int("flags", int64(c.XNNPackFlags))
	}
	if c.HintFullyDelegated {
		e.bool("hint_fully_delegated_to_single_delegate", true)
	}
	if c.WeightCacheFilePath != "" {
		e.str("weight_cache_file_path", c.WeightCacheFilePath)
	}
	if e.err != nil {
		return e.err
	}
	return o.AddOpaqueOptions("xnnpack", e.String())
}

// tomlEncoder mirrors litert::internal::OptionsEncoder, which serializes
// accelerator options for the runtime.
type tomlEncoder struct {
	strings.Builder
	err error
}

func (e *tomlEncoder) bool(k string, v bool) {
	fmt.Fprintf(e, "%s = %t\n", k, v)
}

func (e *tomlEncoder) int(k string, v int64) {
	fmt.Fprintf(e, "%s = %s\n", k, strconv.FormatInt(v, 10))
}

func (e *tomlEncoder) str(k, v string) {
	if strings.ContainsAny(v, "\"\r\n") {
		e.err = fmt.Errorf("litert: value of option %q contains an unsupported character", k)
		return
	}
	fmt.Fprintf(e, "%s = \"%s\"\n", k, v)
}
