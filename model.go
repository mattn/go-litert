package litert

/*
#include "litert.go.h"
*/
import "C"

import (
	"fmt"
	"runtime"
	"unsafe"
)

// Model is a LiteRtModel loaded from a .tflite flatbuffer.
type Model struct {
	m    C.LiteRtModel
	data unsafe.Pointer // C copy of the model buffer, if any
	env  *Environment
}

// NewModelFromFile loads a model from a .tflite file.
func NewModelFromFile(env *Environment, path string) (*Model, error) {
	cpath := C.CString(path)
	defer C.free(unsafe.Pointer(cpath))
	var m C.LiteRtModel
	if err := check("LiteRtCreateModelFromFile", C.LiteRtCreateModelFromFile(env.e, cpath, &m)); err != nil {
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
	// The runtime keeps referencing the buffer while the model is alive.
	// Flatbuffers need it suitably aligned, which malloc guarantees.
	buf := C.CBytes(data)
	var m C.LiteRtModel
	if err := check("LiteRtCreateModelFromBuffer", C.LiteRtCreateModelFromBuffer(env.e, buf, C.size_t(len(data)), &m)); err != nil {
		C.free(buf)
		return nil, err
	}
	return newModel(m, buf, env), nil
}

func newModel(m C.LiteRtModel, data unsafe.Pointer, env *Environment) *Model {
	model := &Model{m: m, data: data, env: env}
	runtime.SetFinalizer(model, (*Model).Close)
	return model
}

// Close destroys the Model.
func (m *Model) Close() {
	if m == nil || m.m == nil {
		return
	}
	C.LiteRtDestroyModel(m.m)
	m.m = nil
	if m.data != nil {
		C.free(m.data)
		m.data = nil
	}
	runtime.SetFinalizer(m, nil)
}

// NumSignatures returns the number of signatures of the model.
func (m *Model) NumSignatures() (int, error) {
	var n C.LiteRtParamIndex
	if err := check("LiteRtGetNumModelSignatures", C.LiteRtGetNumModelSignatures(m.m, &n)); err != nil {
		return 0, err
	}
	return int(n), nil
}

// Signature returns the i-th signature of the model.
func (m *Model) Signature(i int) (*Signature, error) {
	var s C.LiteRtSignature
	if err := check("LiteRtGetModelSignature", C.LiteRtGetModelSignature(m.m, C.LiteRtParamIndex(i), &s)); err != nil {
		return nil, err
	}
	return newSignature(m, i, s)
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
	ckey := C.CString(key)
	defer C.free(unsafe.Pointer(ckey))
	var p unsafe.Pointer
	var n C.size_t
	if err := check("LiteRtGetModelMetadata", C.LiteRtGetModelMetadata(m.m, ckey, &p, &n)); err != nil {
		return nil, err
	}
	return C.GoBytes(p, C.int(n)), nil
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

func newSignature(m *Model, index int, s C.LiteRtSignature) (*Signature, error) {
	var ckey *C.char
	if err := check("LiteRtGetSignatureKey", C.LiteRtGetSignatureKey(s, &ckey)); err != nil {
		return nil, err
	}
	sig := &Signature{Index: index, Key: C.GoString(ckey)}

	var nin, nout C.LiteRtParamIndex
	if err := check("LiteRtGetNumSignatureInputs", C.LiteRtGetNumSignatureInputs(s, &nin)); err != nil {
		return nil, err
	}
	for i := C.LiteRtParamIndex(0); i < nin; i++ {
		var name *C.char
		if err := check("LiteRtGetSignatureInputName", C.LiteRtGetSignatureInputName(s, i, &name)); err != nil {
			return nil, err
		}
		var t C.LiteRtTensor
		if err := check("LiteRtGetSignatureInputTensorByIndex", C.LiteRtGetSignatureInputTensorByIndex(s, i, &t)); err != nil {
			return nil, err
		}
		info, err := tensorInfo(C.GoString(name), t)
		if err != nil {
			return nil, err
		}
		sig.Inputs = append(sig.Inputs, info)
	}

	if err := check("LiteRtGetNumSignatureOutputs", C.LiteRtGetNumSignatureOutputs(s, &nout)); err != nil {
		return nil, err
	}
	for i := C.LiteRtParamIndex(0); i < nout; i++ {
		var name *C.char
		if err := check("LiteRtGetSignatureOutputName", C.LiteRtGetSignatureOutputName(s, i, &name)); err != nil {
			return nil, err
		}
		var t C.LiteRtTensor
		if err := check("LiteRtGetSignatureOutputTensorByIndex", C.LiteRtGetSignatureOutputTensorByIndex(s, i, &t)); err != nil {
			return nil, err
		}
		info, err := tensorInfo(C.GoString(name), t)
		if err != nil {
			return nil, err
		}
		sig.Outputs = append(sig.Outputs, info)
	}
	runtime.KeepAlive(m)
	return sig, nil
}

func tensorInfo(name string, t C.LiteRtTensor) (TensorInfo, error) {
	info := TensorInfo{Name: name}
	var id C.LiteRtTensorTypeId
	if err := check("LiteRtGetTensorTypeId", C.LiteRtGetTensorTypeId(t, &id)); err != nil {
		return info, err
	}
	switch id {
	case C.kLiteRtRankedTensorType:
		var rt C.LiteRtRankedTensorType
		if err := check("LiteRtGetRankedTensorType", C.LiteRtGetRankedTensorType(t, &rt)); err != nil {
			return info, err
		}
		info.Type = tensorTypeFromC(&rt)
	default:
		var ut C.LiteRtUnrankedTensorType
		if err := check("LiteRtGetUnrankedTensorType", C.LiteRtGetUnrankedTensorType(t, &ut)); err != nil {
			return info, err
		}
		info.Type = TensorType{ElementType: ElementType(ut.element_type)}
	}

	var q C.LiteRtQuantizationTypeId
	if C.LiteRtGetQuantizationTypeId(t, &q) == C.kLiteRtStatusOk && q == C.kLiteRtQuantizationPerTensor {
		var pt C.LiteRtQuantizationPerTensor
		if C.LiteRtGetPerTensorQuantization(t, &pt) == C.kLiteRtStatusOk {
			info.Quantization = &Quantization{Scale: float32(pt.scale), ZeroPoint: int64(pt.zero_point)}
		}
	}
	return info, nil
}
