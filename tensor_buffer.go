package litert

import (
	"fmt"
	"runtime"
	"unsafe"
)

// LockMode is the access mode of TensorBuffer.Lock.
type LockMode int

// Lock modes.
const (
	LockRead      LockMode = 0
	LockWrite     LockMode = 1
	LockReadWrite LockMode = 2
)

// TensorBuffer is a LiteRtTensorBuffer: the memory holding the data of an
// input or output tensor. Its memory may live on an accelerator, so access
// it through Lock/Unlock or the Read/Write helpers.
type TensorBuffer struct {
	b      uintptr
	env    *Environment // keeps the environment alive for finalizers
	packed int          // packed size, which is fixed for the buffer's life
}

func newTensorBuffer(b uintptr, env *Environment) (*TensorBuffer, error) {
	tb := &TensorBuffer{b: b, env: env}
	runtime.SetFinalizer(tb, (*TensorBuffer).Close)
	var n uintptr
	if err := fnGetTensorBufferPackedSize.status(b, uintptr(unsafe.Pointer(&n))); err != nil {
		tb.Close()
		return nil, err
	}
	tb.packed = int(n)
	return tb, nil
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
	var b uintptr
	if err := fnCreateManagedTensorBuffer.status(env.e, uintptr(bufferType), uintptr(unsafe.Pointer(&ct)), uintptr(size), uintptr(unsafe.Pointer(&b))); err != nil {
		return nil, err
	}
	return newTensorBuffer(b, env)
}

// Close releases the tensor buffer.
func (tb *TensorBuffer) Close() {
	if tb == nil || tb.b == 0 {
		return
	}
	fnDestroyTensorBuffer.call(tb.b)
	tb.b = 0
	runtime.SetFinalizer(tb, nil)
}

// BufferType returns the kind of memory backing the buffer.
func (tb *TensorBuffer) BufferType() (BufferType, error) {
	var t int32
	if err := fnGetTensorBufferType.status(tb.b, uintptr(unsafe.Pointer(&t))); err != nil {
		return 0, err
	}
	return BufferType(t), nil
}

// TensorType returns the element type and shape of the tensor.
func (tb *TensorBuffer) TensorType() (TensorType, error) {
	var t cRankedTensorType
	if err := fnGetTensorBufferTensorType.status(tb.b, uintptr(unsafe.Pointer(&t))); err != nil {
		return TensorType{}, err
	}
	return tensorTypeFromC(&t), nil
}

// Size returns the size in bytes of the buffer. It may be larger than the
// packed tensor data because of padding.
func (tb *TensorBuffer) Size() (int, error) {
	var n uintptr
	if err := fnGetTensorBufferSize.status(tb.b, uintptr(unsafe.Pointer(&n))); err != nil {
		return 0, err
	}
	return int(n), nil
}

// PackedSize returns the size in bytes of the packed tensor data.
func (tb *TensorBuffer) PackedSize() (int, error) {
	var n uintptr
	if err := fnGetTensorBufferPackedSize.status(tb.b, uintptr(unsafe.Pointer(&n))); err != nil {
		return 0, err
	}
	return int(n), nil
}

// Lock maps the buffer into host memory and returns it. The slice is only
// valid until Unlock is called; do not keep it.
func (tb *TensorBuffer) Lock(mode LockMode) ([]byte, error) {
	n := tb.packed
	var p unsafe.Pointer
	if err := fnLockTensorBuffer.status(tb.b, uintptr(unsafe.Pointer(&p)), uintptr(mode)); err != nil {
		return nil, err
	}
	return unsafe.Slice((*byte)(p), n), nil
}

// Unlock releases the host mapping obtained with Lock.
func (tb *TensorBuffer) Unlock() error {
	return fnUnlockTensorBuffer.status(tb.b)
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
	return fnClearTensorBuffer.status(tb.b)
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
