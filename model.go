package litert

import (
	"fmt"
	"runtime"
	"unsafe"
)

// Model is a LiteRtModel loaded from a .tflite flatbuffer.
type Model struct {
	m    uintptr
	data unsafe.Pointer // C copy of the model buffer, if any
	env  *Environment
}

// NewModelFromFile loads a model from a .tflite file.
func NewModelFromFile(env *Environment, path string) (*Model, error) {
	var m uintptr
	if err := fnCreateModelFromFile.status(env.e, uintptr(unsafe.Pointer(cstring(path))), uintptr(unsafe.Pointer(&m))); err != nil {
		return nil, err
	}
	return newModel(m, nil, env), nil
}

// NewModel loads a model from the content of a .tflite file. The data is
// copied, so it can be reused after the call.
func NewModel(env *Environment, data []byte) (*Model, error) {
	if len(data) == 0 {
		return nil, &Error{Op: "LiteRtCreateModelFromBuffer", Status: StatusErrorInvalidArgument}
	}
	// The runtime keeps referencing the buffer while the model is alive, so
	// it lives in C memory. malloc also aligns it suitably for flatbuffers.
	buf := cmalloc(len(data))
	if buf == nil {
		return nil, &Error{Op: "malloc", Status: StatusErrorMemoryAllocationFailure}
	}
	copy(unsafe.Slice((*byte)(buf), len(data)), data)
	var m uintptr
	if err := fnCreateModelFromBuffer.status(env.e, uintptr(buf), uintptr(len(data)), uintptr(unsafe.Pointer(&m))); err != nil {
		cfree(buf)
		return nil, err
	}
	return newModel(m, buf, env), nil
}

func newModel(m uintptr, data unsafe.Pointer, env *Environment) *Model {
	model := &Model{m: m, data: data, env: env}
	runtime.SetFinalizer(model, (*Model).Close)
	return model
}

// Close destroys the Model.
func (m *Model) Close() {
	if m == nil || m.m == 0 {
		return
	}
	fnDestroyModel.call(m.m)
	m.m = 0
	if m.data != nil {
		cfree(m.data)
		m.data = nil
	}
	runtime.SetFinalizer(m, nil)
}

// NumSignatures returns the number of signatures of the model.
func (m *Model) NumSignatures() (int, error) {
	var n uintptr
	if err := fnGetNumModelSignatures.status(m.m, uintptr(unsafe.Pointer(&n))); err != nil {
		return 0, err
	}
	return int(n), nil
}

// Signature returns the i-th signature of the model.
func (m *Model) Signature(i int) (*Signature, error) {
	var s uintptr
	if err := fnGetModelSignature.status(m.m, uintptr(i), uintptr(unsafe.Pointer(&s))); err != nil {
		return nil, err
	}
	sig, err := newSignature(i, s)
	runtime.KeepAlive(m)
	return sig, err
}

// Signatures returns all signatures of the model. LiteRT adds a default
// signature to models that have none, so this is never empty for a valid
// model.
func (m *Model) Signatures() ([]*Signature, error) {
	n, err := m.NumSignatures()
	if err != nil {
		return nil, err
	}
	sigs := make([]*Signature, n)
	for i := range sigs {
		if sigs[i], err = m.Signature(i); err != nil {
			return nil, err
		}
	}
	return sigs, nil
}

// SignatureIndex returns the index of the signature with the given key.
func (m *Model) SignatureIndex(key string) (int, error) {
	sigs, err := m.Signatures()
	if err != nil {
		return -1, err
	}
	for _, s := range sigs {
		if s.Key == key {
			return s.Index, nil
		}
	}
	return -1, fmt.Errorf("litert: signature %q: %w", key, StatusErrorNotFound)
}

// Metadata returns the model metadata stored under key.
func (m *Model) Metadata(key string) ([]byte, error) {
	var p *byte
	var n uintptr
	if err := fnGetModelMetadata.status(m.m, uintptr(unsafe.Pointer(cstring(key))), uintptr(unsafe.Pointer(&p)), uintptr(unsafe.Pointer(&n))); err != nil {
		return nil, err
	}
	b := append([]byte(nil), unsafe.Slice(p, n)...)
	runtime.KeepAlive(m)
	return b, nil
}

// Signature describes a model signature: an entry point with named inputs
// and outputs.
type Signature struct {
	Index   int
	Key     string
	Inputs  []TensorInfo
	Outputs []TensorInfo
}

// TensorInfo is a named tensor of a signature.
type TensorInfo struct {
	Name string
	Type TensorType
	// Quantization holds the per-tensor quantization parameters, or nil if
	// the tensor is not quantized per tensor.
	Quantization *Quantization
}

// Quantization holds per-tensor affine quantization parameters:
// real = Scale * (quantized - ZeroPoint).
type Quantization struct {
	Scale     float32
	ZeroPoint int64
}

func newSignature(index int, s uintptr) (*Signature, error) {
	var key *byte
	if err := fnGetSignatureKey.status(s, uintptr(unsafe.Pointer(&key))); err != nil {
		return nil, err
	}
	sig := &Signature{Index: index, Key: gostring(key)}

	var err error
	if sig.Inputs, err = signatureTensors(s, fnGetNumSignatureInputs, fnGetSignatureInputName, fnGetSignatureInputTensor); err != nil {
		return nil, err
	}
	if sig.Outputs, err = signatureTensors(s, fnGetNumSignatureOutputs, fnGetSignatureOutputName, fnGetSignatureOutputTensor); err != nil {
		return nil, err
	}
	return sig, nil
}

func signatureTensors(s uintptr, numFn, nameFn, tensorFn *cfunc) ([]TensorInfo, error) {
	var n uintptr
	if err := numFn.status(s, uintptr(unsafe.Pointer(&n))); err != nil {
		return nil, err
	}
	infos := make([]TensorInfo, n)
	for i := range infos {
		var name *byte
		if err := nameFn.status(s, uintptr(i), uintptr(unsafe.Pointer(&name))); err != nil {
			return nil, err
		}
		var t uintptr
		if err := tensorFn.status(s, uintptr(i), uintptr(unsafe.Pointer(&t))); err != nil {
			return nil, err
		}
		info, err := tensorInfo(gostring(name), t)
		if err != nil {
			return nil, err
		}
		infos[i] = info
	}
	return infos, nil
}

func tensorInfo(name string, t uintptr) (TensorInfo, error) {
	info := TensorInfo{Name: name}
	var id int32
	if err := fnGetTensorTypeId.status(t, uintptr(unsafe.Pointer(&id))); err != nil {
		return info, err
	}
	if id == cRankedTensorTypeID {
		var rt cRankedTensorType
		if err := fnGetRankedTensorType.status(t, uintptr(unsafe.Pointer(&rt))); err != nil {
			return info, err
		}
		info.Type = tensorTypeFromC(&rt)
	} else {
		var ut cUnrankedTensorType
		if err := fnGetUnrankedTensorType.status(t, uintptr(unsafe.Pointer(&ut))); err != nil {
			return info, err
		}
		info.Type = TensorType{ElementType: ElementType(ut.elementType)}
	}

	var q int32
	if fnGetQuantizationTypeId.status(t, uintptr(unsafe.Pointer(&q))) == nil && q == cQuantizationPerTensor_ {
		var pt cQuantizationPerTensor
		if fnGetPerTensorQuantization.status(t, uintptr(unsafe.Pointer(&pt))) == nil {
			info.Quantization = &Quantization{Scale: pt.scale, ZeroPoint: pt.zeroPoint}
		}
	}
	return info, nil
}
