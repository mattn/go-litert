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

// LockMode is the access mode of TensorBuffer.Lock.
type LockMode int

// Lock modes.
const (
	LockRead      LockMode = C.kLiteRtTensorBufferLockModeRead
	LockWrite     LockMode = C.kLiteRtTensorBufferLockModeWrite
	LockReadWrite LockMode = C.kLiteRtTensorBufferLockModeReadWrite
)

// TensorBuffer is a LiteRtTensorBuffer: the memory holding the data of an
// input or output tensor. Its memory may live on an accelerator, so access
// it through Lock/Unlock or the Read/Write helpers.
type TensorBuffer struct {
	b   C.LiteRtTensorBuffer
	env *Environment // keeps the environment alive for finalizers
}

func newTensorBuffer(b C.LiteRtTensorBuffer, env *Environment) *TensorBuffer {
	tb := &TensorBuffer{b: b, env: env}
	runtime.SetFinalizer(tb, (*TensorBuffer).Close)
	return tb
}

// NewTensorBuffer allocates a tensor buffer of the given type in memory
// managed by the runtime. Use BufferTypeHostMemory for CPU memory.
func NewTensorBuffer(env *Environment, bufferType BufferType, t TensorType) (*TensorBuffer, error) {
	ct, err := t.toC()
	if err != nil {
		return nil, err
	}
	size := t.ByteSize()
	if size == 0 {
		return nil, fmt.Errorf("litert: cannot compute the byte size of %v", t)
	}
	var b C.LiteRtTensorBuffer
	if err := check("LiteRtCreateManagedTensorBuffer",
		C.LiteRtCreateManagedTensorBuffer(env.e, C.LiteRtTensorBufferType(bufferType), &ct, C.size_t(size), &b)); err != nil {
		return nil, err
	}
	return newTensorBuffer(b, env), nil
}

// Close releases the tensor buffer.
func (tb *TensorBuffer) Close() {
	if tb == nil || tb.b == nil {
		return
	}
	C.LiteRtDestroyTensorBuffer(tb.b)
	tb.b = nil
	runtime.SetFinalizer(tb, nil)
}

// BufferType returns the kind of memory backing the buffer.
func (tb *TensorBuffer) BufferType() (BufferType, error) {
	var t C.LiteRtTensorBufferType
	if err := check("LiteRtGetTensorBufferType", C.LiteRtGetTensorBufferType(tb.b, &t)); err != nil {
		return 0, err
	}
	return BufferType(t), nil
}

// TensorType returns the element type and shape of the tensor.
func (tb *TensorBuffer) TensorType() (TensorType, error) {
	var t C.LiteRtRankedTensorType
	if err := check("LiteRtGetTensorBufferTensorType", C.LiteRtGetTensorBufferTensorType(tb.b, &t)); err != nil {
		return TensorType{}, err
	}
	return tensorTypeFromC(&t), nil
}

// Size returns the size in bytes of the buffer. It may be larger than the
// packed tensor data because of padding.
func (tb *TensorBuffer) Size() (int, error) {
	var n C.size_t
	if err := check("LiteRtGetTensorBufferSize", C.LiteRtGetTensorBufferSize(tb.b, &n)); err != nil {
		return 0, err
	}
	return int(n), nil
}

// PackedSize returns the size in bytes of the packed tensor data.
func (tb *TensorBuffer) PackedSize() (int, error) {
	var n C.size_t
	if err := check("LiteRtGetTensorBufferPackedSize", C.LiteRtGetTensorBufferPackedSize(tb.b, &n)); err != nil {
		return 0, err
	}
	return int(n), nil
}

// Lock maps the buffer into host memory and returns it. The slice is only
// valid until Unlock is called; do not keep it.
func (tb *TensorBuffer) Lock(mode LockMode) ([]byte, error) {
	n, err := tb.PackedSize()
	if err != nil {
		return nil, err
	}
	var p unsafe.Pointer
	if err := check("LiteRtLockTensorBuffer", C.LiteRtLockTensorBuffer(tb.b, &p, C.LiteRtTensorBufferLockMode(mode))); err != nil {
		return nil, err
	}
	return unsafe.Slice((*byte)(p), n), nil
}

// Unlock releases the host mapping obtained with Lock.
func (tb *TensorBuffer) Unlock() error {
	return check("LiteRtUnlockTensorBuffer", C.LiteRtUnlockTensorBuffer(tb.b))
}

// Bytes returns a copy of the packed tensor data.
func (tb *TensorBuffer) Bytes() ([]byte, error) {
	b, err := tb.Lock(LockRead)
	if err != nil {
		return nil, err
	}
	defer tb.Unlock()
	return append([]byte(nil), b...), nil
}

// SetBytes copies data into the tensor buffer. len(data) must be the packed
// size of the tensor.
func (tb *TensorBuffer) SetBytes(data []byte) error {
	b, err := tb.Lock(LockWrite)
	if err != nil {
		return err
	}
	defer tb.Unlock()
	if len(data) != len(b) {
		return fmt.Errorf("litert: data is %d bytes but the tensor buffer is %d bytes", len(data), len(b))
	}
	copy(b, data)
	return nil
}

// Clear fills the tensor buffer with zeros.
func (tb *TensorBuffer) Clear() error {
	return check("LiteRtClearTensorBuffer", C.LiteRtClearTensorBuffer(tb.b))
}

// Element is a Go type that maps to a tensor element type.
type Element interface {
	~int8 | ~uint8 | ~int16 | ~uint16 | ~int32 | ~uint32 | ~int64 | ~uint64 |
		~float32 | ~float64 | ~bool
}

// Write copies values into the tensor buffer. The size of T must match the
// element size of the tensor, and len(values) its number of elements.
func Write[T Element](tb *TensorBuffer, values []T) error {
	var zero T
	return tb.SetBytes(unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(values))), len(values)*int(unsafe.Sizeof(zero))))
}

// Read returns a copy of the tensor data as a slice of T.
func Read[T Element](tb *TensorBuffer) ([]T, error) {
	b, err := tb.Lock(LockRead)
	if err != nil {
		return nil, err
	}
	defer tb.Unlock()
	var zero T
	size := int(unsafe.Sizeof(zero))
	if len(b)%size != 0 {
		return nil, fmt.Errorf("litert: tensor buffer of %d bytes is not a multiple of %d", len(b), size)
	}
	out := make([]T, len(b)/size)
	copy(unsafe.Slice((*byte)(unsafe.Pointer(unsafe.SliceData(out))), len(b)), b)
	return out, nil
}
