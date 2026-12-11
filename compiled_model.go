package litert

/*
#include "litert.go.h"
*/
import "C"

import (
	"fmt"
	"runtime"
	"time"
	"unsafe"
)

// CompiledModel is a LiteRtCompiledModel: a model compiled for the selected
// hardware accelerators and ready to run.
type CompiledModel struct {
	c     C.LiteRtCompiledModel
	env   *Environment
	model *Model
	sigs  []*Signature
}

// NewCompiledModel compiles model. If opts is nil the model runs on the CPU.
// The environment and the model must stay alive while the compiled model is
// used.
func NewCompiledModel(env *Environment, model *Model, opts *Options) (*CompiledModel, error) {
	sigs, err := model.Signatures()
	if err != nil {
		return nil, err
	}
	if opts == nil {
		opts, err = NewOptions()
		if err != nil {
			return nil, err
		}
		defer opts.Close()
		if err := opts.SetHardwareAccelerators(AcceleratorCPU); err != nil {
			return nil, err
		}
	}
	var c C.LiteRtCompiledModel
	if err := check("LiteRtCreateCompiledModel", C.LiteRtCreateCompiledModel(env.e, model.m, opts.o, &c)); err != nil {
		return nil, err
	}
	cm := &CompiledModel{c: c, env: env, model: model, sigs: sigs}
	runtime.SetFinalizer(cm, (*CompiledModel).Close)
	return cm, nil
}

// Close destroys the compiled model.
func (cm *CompiledModel) Close() {
	if cm == nil || cm.c == nil {
		return
	}
	C.LiteRtDestroyCompiledModel(cm.c)
	cm.c = nil
	runtime.SetFinalizer(cm, nil)
}

// Signatures returns the signatures of the compiled model.
func (cm *CompiledModel) Signatures() []*Signature {
	return cm.sigs
}

// Signature returns the i-th signature.
func (cm *CompiledModel) Signature(i int) (*Signature, error) {
	if i < 0 || i >= len(cm.sigs) {
		return nil, &Error{Op: "Signature", Status: StatusErrorIndexOOB}
	}
	return cm.sigs[i], nil
}

// SignatureIndex returns the index of the signature with the given key.
func (cm *CompiledModel) SignatureIndex(key string) (int, error) {
	for _, s := range cm.sigs {
		if s.Key == key {
			return s.Index, nil
		}
	}
	return -1, fmt.Errorf("litert: signature %q: %w", key, StatusErrorNotFound)
}

// InputTensorType returns the current type of the input'th input of the
// signature, reflecting ResizeInputTensor.
func (cm *CompiledModel) InputTensorType(signature, input int) (TensorType, error) {
	sig, err := cm.Signature(signature)
	if err != nil {
		return TensorType{}, err
	}
	if input < 0 || input >= len(sig.Inputs) {
		return TensorType{}, &Error{Op: "InputTensorType", Status: StatusErrorIndexOOB}
	}
	var l C.LiteRtLayout
	if err := check("LiteRtGetCompiledModelInputTensorLayout",
		C.LiteRtGetCompiledModelInputTensorLayout(cm.c, C.LiteRtParamIndex(signature), C.LiteRtParamIndex(input), &l)); err != nil {
		return TensorType{}, err
	}
	return TensorType{ElementType: sig.Inputs[input].Type.ElementType, Shape: layoutShape(&l)}, nil
}

// OutputTensorTypes returns the current types of the outputs of the
// signature. After resizing inputs, set update to true to propagate the new
// shapes to the outputs.
func (cm *CompiledModel) OutputTensorTypes(signature int, update bool) ([]TensorType, error) {
	sig, err := cm.Signature(signature)
	if err != nil {
		return nil, err
	}
	n := len(sig.Outputs)
	if n == 0 {
		return nil, nil
	}
	layouts := (*C.LiteRtLayout)(C.calloc(C.size_t(n), C.size_t(unsafe.Sizeof(C.LiteRtLayout{}))))
	defer C.free(unsafe.Pointer(layouts))
	if err := check("LiteRtGetCompiledModelOutputTensorLayouts",
		C.LiteRtGetCompiledModelOutputTensorLayouts(cm.c, C.LiteRtParamIndex(signature), C.size_t(n), layouts, C.bool(update))); err != nil {
		return nil, err
	}
	ls := unsafe.Slice(layouts, n)
	types := make([]TensorType, n)
	for i := range types {
		types[i] = TensorType{ElementType: sig.Outputs[i].Type.ElementType, Shape: layoutShape(&ls[i])}
	}
	return types, nil
}

// ResizeInputTensor changes the shape of the input'th input of the
// signature. Buffers created before the resize must be recreated.
func (cm *CompiledModel) ResizeInputTensor(signature, input int, shape []int) error {
	if len(shape) == 0 {
		return &Error{Op: "LiteRtCompiledModelResizeInputTensor", Status: StatusErrorInvalidArgument}
	}
	dims := make([]C.int, len(shape))
	for i, d := range shape {
		dims[i] = C.int(d)
	}
	return check("LiteRtCompiledModelResizeInputTensorNonStrict",
		C.LiteRtCompiledModelResizeInputTensorNonStrict(cm.c, C.LiteRtParamIndex(signature), C.LiteRtParamIndex(input), &dims[0], C.size_t(len(dims))))
}

// CreateInputBuffer creates a buffer suitable for the input'th input of the
// signature on the accelerator the model was compiled for.
func (cm *CompiledModel) CreateInputBuffer(signature, input int) (*TensorBuffer, error) {
	t, err := cm.InputTensorType(signature, input)
	if err != nil {
		return nil, err
	}
	var req C.LiteRtTensorBufferRequirements
	if err := check("LiteRtGetCompiledModelInputBufferRequirements",
		C.LiteRtGetCompiledModelInputBufferRequirements(cm.c, C.LiteRtParamIndex(signature), C.LiteRtParamIndex(input), &req)); err != nil {
		return nil, err
	}
	return cm.createBuffer(t, req)
}

// CreateOutputBuffer creates a buffer suitable for the output'th output of
// the signature on the accelerator the model was compiled for.
func (cm *CompiledModel) CreateOutputBuffer(signature, output int) (*TensorBuffer, error) {
	types, err := cm.OutputTensorTypes(signature, false)
	if err != nil {
		return nil, err
	}
	if output < 0 || output >= len(types) {
		return nil, &Error{Op: "CreateOutputBuffer", Status: StatusErrorIndexOOB}
	}
	var req C.LiteRtTensorBufferRequirements
	if err := check("LiteRtGetCompiledModelOutputBufferRequirements",
		C.LiteRtGetCompiledModelOutputBufferRequirements(cm.c, C.LiteRtParamIndex(signature), C.LiteRtParamIndex(output), &req)); err != nil {
		return nil, err
	}
	return cm.createBuffer(types[output], req)
}

// The requirements are owned by the compiled model, so they are not
// destroyed here.
func (cm *CompiledModel) createBuffer(t TensorType, req C.LiteRtTensorBufferRequirements) (*TensorBuffer, error) {
	ct, err := t.toC()
	if err != nil {
		return nil, err
	}
	var b C.LiteRtTensorBuffer
	if err := check("LiteRtCreateManagedTensorBufferFromRequirements",
		C.LiteRtCreateManagedTensorBufferFromRequirements(cm.env.e, &ct, req, &b)); err != nil {
		return nil, err
	}
	return newTensorBuffer(b, cm.env), nil
}

// CreateInputBuffers creates buffers for all inputs of the signature.
func (cm *CompiledModel) CreateInputBuffers(signature int) ([]*TensorBuffer, error) {
	sig, err := cm.Signature(signature)
	if err != nil {
		return nil, err
	}
	bufs := make([]*TensorBuffer, len(sig.Inputs))
	for i := range bufs {
		if bufs[i], err = cm.CreateInputBuffer(signature, i); err != nil {
			closeBuffers(bufs)
			return nil, err
		}
	}
	return bufs, nil
}

// CreateOutputBuffers creates buffers for all outputs of the signature.
func (cm *CompiledModel) CreateOutputBuffers(signature int) ([]*TensorBuffer, error) {
	sig, err := cm.Signature(signature)
	if err != nil {
		return nil, err
	}
	bufs := make([]*TensorBuffer, len(sig.Outputs))
	for i := range bufs {
		if bufs[i], err = cm.CreateOutputBuffer(signature, i); err != nil {
			closeBuffers(bufs)
			return nil, err
		}
	}
	return bufs, nil
}

func closeBuffers(bufs []*TensorBuffer) {
	for _, b := range bufs {
		b.Close()
	}
}

// Run runs the signature synchronously with the given buffers, in the order
// of Signature.Inputs and Signature.Outputs.
func (cm *CompiledModel) Run(signature int, inputs, outputs []*TensorBuffer) error {
	// The handles are C pointers, so Go memory holding them may be passed
	// to C. A fixed array avoids allocating for the common case.
	var arr [16]C.LiteRtTensorBuffer
	var handles []C.LiteRtTensorBuffer
	if n := len(inputs) + len(outputs); n <= len(arr) {
		handles = arr[:n]
	} else {
		handles = make([]C.LiteRtTensorBuffer, n)
	}
	for i, b := range inputs {
		handles[i] = b.b
	}
	for i, b := range outputs {
		handles[len(inputs)+i] = b.b
	}
	var in, out *C.LiteRtTensorBuffer
	if len(inputs) > 0 {
		in = &handles[0]
	}
	if len(outputs) > 0 {
		out = &handles[len(inputs)]
	}
	err := check("LiteRtRunCompiledModel",
		C.LiteRtRunCompiledModel(cm.c, C.LiteRtParamIndex(signature), C.size_t(len(inputs)), in, C.size_t(len(outputs)), out))
	runtime.KeepAlive(inputs)
	runtime.KeepAlive(outputs)
	return err
}

// RunByName runs the signature with buffers given by tensor name.
func (cm *CompiledModel) RunByName(signature int, inputs, outputs map[string]*TensorBuffer) error {
	sig, err := cm.Signature(signature)
	if err != nil {
		return err
	}
	in := make([]*TensorBuffer, len(sig.Inputs))
	for i, t := range sig.Inputs {
		if in[i] = inputs[t.Name]; in[i] == nil {
			return fmt.Errorf("litert: input %q: %w", t.Name, StatusErrorMissingInputTensor)
		}
	}
	out := make([]*TensorBuffer, len(sig.Outputs))
	for i, t := range sig.Outputs {
		if out[i] = outputs[t.Name]; out[i] == nil {
			return fmt.Errorf("litert: output %q: %w", t.Name, StatusErrorNotFound)
		}
	}
	return cm.Run(signature, in, out)
}

// IsFullyAccelerated reports whether every op of the model runs on the
// selected accelerators.
func (cm *CompiledModel) IsFullyAccelerated() (bool, error) {
	var b C.bool
	if err := check("LiteRtCompiledModelIsFullyAccelerated", C.LiteRtCompiledModelIsFullyAccelerated(cm.c, &b)); err != nil {
		return false, err
	}
	return bool(b), nil
}

// LastInferenceDuration returns the duration of the last Run.
func (cm *CompiledModel) LastInferenceDuration() (time.Duration, error) {
	var ns C.int64_t
	if err := check("LiteRtGetCompiledModelLastInferenceDuration",
		C.LiteRtGetCompiledModelLastInferenceDuration(C.LiteRtCompiledModelConst(cm.c), &ns)); err != nil {
		return 0, err
	}
	return time.Duration(ns), nil
}
