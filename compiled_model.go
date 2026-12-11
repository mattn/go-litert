package litert

import (
	"fmt"
	"runtime"
	"time"
	"unsafe"
)

// CompiledModel is a LiteRtCompiledModel: a model compiled for the selected
// hardware accelerators and ready to run.
type CompiledModel struct {
	c     uintptr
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
	var c uintptr
	if err := fnCreateCompiledModel.status(env.e, model.m, opts.o, uintptr(unsafe.Pointer(&c))); err != nil {
		return nil, err
	}
	cm := &CompiledModel{c: c, env: env, model: model, sigs: sigs}
	runtime.SetFinalizer(cm, (*CompiledModel).Close)
	return cm, nil
}

// Close destroys the compiled model.
func (cm *CompiledModel) Close() {
	if cm == nil || cm.c == 0 {
		return
	}
	fnDestroyCompiledModel.call(cm.c)
	cm.c = 0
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
	var l cLayout
	if err := fnGetCMInputTensorLayout.status(cm.c, uintptr(signature), uintptr(input), uintptr(unsafe.Pointer(&l))); err != nil {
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
	ls := make([]cLayout, n)
	if err := fnGetCMOutputTensorLayouts.status(cm.c, uintptr(signature), uintptr(n), uintptr(unsafe.Pointer(&ls[0])), cbool(update)); err != nil {
		return nil, err
	}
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
	dims := make([]int32, len(shape))
	for i, d := range shape {
		dims[i] = int32(d)
	}
	return fnCMResizeInputTensor.status(cm.c, uintptr(signature), uintptr(input), uintptr(unsafe.Pointer(&dims[0])), uintptr(len(dims)))
}

// CreateInputBuffer creates a buffer suitable for the input'th input of the
// signature on the accelerator the model was compiled for.
func (cm *CompiledModel) CreateInputBuffer(signature, input int) (*TensorBuffer, error) {
	t, err := cm.InputTensorType(signature, input)
	if err != nil {
		return nil, err
	}
	var req uintptr
	if err := fnGetCMInputBufferReqs.status(cm.c, uintptr(signature), uintptr(input), uintptr(unsafe.Pointer(&req))); err != nil {
		return nil, err
	}
	return cm.createBuffer(t, req)
}

// CreateOutputBuffer creates a buffer suitable for the output'th output of
// the signature on the accelerator the model was compiled for.
func (cm *CompiledModel) CreateOutputBuffer(signature, output int) (*TensorBuffer, error) {
	sig, err := cm.Signature(signature)
	if err != nil {
		return nil, err
	}
	if output < 0 || output >= len(sig.Outputs) {
		return nil, &Error{Op: "CreateOutputBuffer", Status: StatusErrorIndexOOB}
	}
	// Outputs without a static shape in the model, such as those of
	// TFLite_Detection_PostProcess, only get one once the runtime prepares
	// the ops, so ask it to update the allocation first. The requirements
	// must be read after that.
	types, err := cm.OutputTensorTypes(signature, needsShapeUpdate(sig.Outputs[output].Type.Shape))
	if err != nil {
		return nil, err
	}
	var req uintptr
	if err := fnGetCMOutputBufferReqs.status(cm.c, uintptr(signature), uintptr(output), uintptr(unsafe.Pointer(&req))); err != nil {
		return nil, err
	}
	return cm.createBuffer(types[output], req)
}

// needsShapeUpdate reports whether a shape from the model is not static:
// rank 0 (no shape recorded) or with dynamic dimensions.
func needsShapeUpdate(shape []int) bool {
	if len(shape) == 0 {
		return true
	}
	for _, d := range shape {
		if d < 0 {
			return true
		}
	}
	return false
}

// The requirements are owned by the compiled model, so they are not
// destroyed here.
func (cm *CompiledModel) createBuffer(t TensorType, req uintptr) (*TensorBuffer, error) {
	ct, err := t.toC()
	if err != nil {
		return nil, err
	}
	var b uintptr
	if err := fnCreateManagedTBFromReqs.status(cm.env.e, uintptr(unsafe.Pointer(&ct)), req, uintptr(unsafe.Pointer(&b))); err != nil {
		return nil, err
	}
	return newTensorBuffer(b, cm.env)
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
	// One spare slot keeps &handles[len(inputs)] valid when there are no
	// outputs; the runtime does not read it then.
	n := len(inputs) + len(outputs) + 1
	var arr [16]uintptr
	var handles []uintptr
	if n <= len(arr) {
		handles = arr[:n]
	} else {
		handles = make([]uintptr, n)
	}
	for i, b := range inputs {
		handles[i] = b.b
	}
	for i, b := range outputs {
		handles[len(inputs)+i] = b.b
	}
	err := fnRunCompiledModel.status(cm.c, uintptr(signature),
		uintptr(len(inputs)), uintptr(unsafe.Pointer(&handles[0])),
		uintptr(len(outputs)), uintptr(unsafe.Pointer(&handles[len(inputs)])))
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
	var b bool
	if err := fnCMIsFullyAccelerated.status(cm.c, uintptr(unsafe.Pointer(&b))); err != nil {
		return false, err
	}
	return b, nil
}

// LastInferenceDuration returns the duration of the last Run.
func (cm *CompiledModel) LastInferenceDuration() (time.Duration, error) {
	var ns int64
	if err := fnGetCMLastInferenceDuration.status(cm.c, uintptr(unsafe.Pointer(&ns))); err != nil {
		return 0, err
	}
	return time.Duration(ns), nil
}
