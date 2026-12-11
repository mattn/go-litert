package litert

/*
#include "litert.go.h"
*/
import "C"

import (
	"fmt"
	"unsafe"
)

// ElementType is the element type of a tensor.
type ElementType int

// Element types.
const (
	ElementTypeNone       ElementType = C.kLiteRtElementTypeNone
	ElementTypeBool       ElementType = C.kLiteRtElementTypeBool
	ElementTypeInt2       ElementType = C.kLiteRtElementTypeInt2
	ElementTypeInt4       ElementType = C.kLiteRtElementTypeInt4
	ElementTypeInt8       ElementType = C.kLiteRtElementTypeInt8
	ElementTypeInt16      ElementType = C.kLiteRtElementTypeInt16
	ElementTypeInt32      ElementType = C.kLiteRtElementTypeInt32
	ElementTypeInt64      ElementType = C.kLiteRtElementTypeInt64
	ElementTypeUInt4      ElementType = C.kLiteRtElementTypeUInt4
	ElementTypeUInt8      ElementType = C.kLiteRtElementTypeUInt8
	ElementTypeUInt16     ElementType = C.kLiteRtElementTypeUInt16
	ElementTypeUInt32     ElementType = C.kLiteRtElementTypeUInt32
	ElementTypeUInt64     ElementType = C.kLiteRtElementTypeUInt64
	ElementTypeFloat16    ElementType = C.kLiteRtElementTypeFloat16
	ElementTypeBFloat16   ElementType = C.kLiteRtElementTypeBFloat16
	ElementTypeFloat32    ElementType = C.kLiteRtElementTypeFloat32
	ElementTypeFloat64    ElementType = C.kLiteRtElementTypeFloat64
	ElementTypeComplex64  ElementType = C.kLiteRtElementTypeComplex64
	ElementTypeComplex128 ElementType = C.kLiteRtElementTypeComplex128
	ElementTypeString     ElementType = C.kLiteRtElementTypeTfString
)

var elementTypeNames = map[ElementType]string{
	ElementTypeNone:       "none",
	ElementTypeBool:       "bool",
	ElementTypeInt2:       "int2",
	ElementTypeInt4:       "int4",
	ElementTypeInt8:       "int8",
	ElementTypeInt16:      "int16",
	ElementTypeInt32:      "int32",
	ElementTypeInt64:      "int64",
	ElementTypeUInt4:      "uint4",
	ElementTypeUInt8:      "uint8",
	ElementTypeUInt16:     "uint16",
	ElementTypeUInt32:     "uint32",
	ElementTypeUInt64:     "uint64",
	ElementTypeFloat16:    "float16",
	ElementTypeBFloat16:   "bfloat16",
	ElementTypeFloat32:    "float32",
	ElementTypeFloat64:    "float64",
	ElementTypeComplex64:  "complex64",
	ElementTypeComplex128: "complex128",
	ElementTypeString:     "string",
}

func (t ElementType) String() string {
	if s, ok := elementTypeNames[t]; ok {
		return s
	}
	return fmt.Sprintf("ElementType(%d)", int(t))
}

// Size returns the size in bytes of one element, or 0 if the type has no
// fixed byte size (sub-byte and string types).
func (t ElementType) Size() int {
	switch t {
	case ElementTypeBool, ElementTypeInt8, ElementTypeUInt8:
		return 1
	case ElementTypeInt16, ElementTypeUInt16, ElementTypeFloat16, ElementTypeBFloat16:
		return 2
	case ElementTypeInt32, ElementTypeUInt32, ElementTypeFloat32:
		return 4
	case ElementTypeInt64, ElementTypeUInt64, ElementTypeFloat64, ElementTypeComplex64:
		return 8
	case ElementTypeComplex128:
		return 16
	}
	return 0
}

// TensorType is the element type and shape of a ranked tensor.
type TensorType struct {
	ElementType ElementType
	Shape       []int
}

func (t TensorType) String() string {
	return fmt.Sprintf("%v%v", t.ElementType, t.Shape)
}

// NumElements returns the number of elements of the tensor.
func (t TensorType) NumElements() int {
	n := 1
	for _, d := range t.Shape {
		n *= d
	}
	return n
}

// ByteSize returns the packed size in bytes of the tensor, or 0 if the
// element type has no fixed byte size.
func (t TensorType) ByteSize() int {
	return t.NumElements() * t.ElementType.Size()
}

func layoutShape(l *C.LiteRtLayout) []int {
	rank := int(C.litert_layout_rank(l))
	shape := make([]int, rank)
	for i := range shape {
		shape[i] = int(l.dimensions[i])
	}
	return shape
}

func tensorTypeFromC(t *C.LiteRtRankedTensorType) TensorType {
	return TensorType{
		ElementType: ElementType(t.element_type),
		Shape:       layoutShape(&t.layout),
	}
}

func (t TensorType) toC() (C.LiteRtRankedTensorType, error) {
	var ct C.LiteRtRankedTensorType
	if len(t.Shape) > C.LITERT_TENSOR_MAX_RANK {
		return ct, fmt.Errorf("litert: rank %d exceeds the maximum %d", len(t.Shape), C.LITERT_TENSOR_MAX_RANK)
	}
	dims := make([]C.int32_t, C.LITERT_TENSOR_MAX_RANK)
	for i, d := range t.Shape {
		dims[i] = C.int32_t(d)
	}
	ct.element_type = C.LiteRtElementType(t.ElementType)
	C.litert_layout_set(&ct.layout, C.int(len(t.Shape)), (*C.int32_t)(unsafe.Pointer(&dims[0])))
	return ct, nil
}

// Accelerator is a set of hardware accelerators.
type Accelerator int

// Hardware accelerators. They can be combined with |, e.g.
// AcceleratorGPU|AcceleratorCPU to fall back to the CPU.
const (
	AcceleratorNone Accelerator = C.kLiteRtHwAcceleratorNone
	AcceleratorCPU  Accelerator = C.kLiteRtHwAcceleratorCpu
	AcceleratorGPU  Accelerator = C.kLiteRtHwAcceleratorGpu
	AcceleratorNPU  Accelerator = C.kLiteRtHwAcceleratorNpu
)

func (a Accelerator) String() string {
	if a == AcceleratorNone {
		return "none"
	}
	s := ""
	for _, x := range []struct {
		a Accelerator
		n string
	}{{AcceleratorNPU, "npu"}, {AcceleratorGPU, "gpu"}, {AcceleratorCPU, "cpu"}} {
		if a&x.a != 0 {
			if s != "" {
				s += "|"
			}
			s += x.n
			a &^= x.a
		}
	}
	if a != 0 {
		if s != "" {
			s += "|"
		}
		s += fmt.Sprintf("%#x", int(a))
	}
	return s
}

// BufferType is the kind of memory backing a TensorBuffer.
type BufferType int

// Tensor buffer types.
const (
	BufferTypeUnknown          BufferType = C.kLiteRtTensorBufferTypeUnknown
	BufferTypeHostMemory       BufferType = C.kLiteRtTensorBufferTypeHostMemory
	BufferTypeAhwb             BufferType = C.kLiteRtTensorBufferTypeAhwb
	BufferTypeIon              BufferType = C.kLiteRtTensorBufferTypeIon
	BufferTypeDmaBuf           BufferType = C.kLiteRtTensorBufferTypeDmaBuf
	BufferTypeFastRpc          BufferType = C.kLiteRtTensorBufferTypeFastRpc
	BufferTypeGlBuffer         BufferType = C.kLiteRtTensorBufferTypeGlBuffer
	BufferTypeGlTexture        BufferType = C.kLiteRtTensorBufferTypeGlTexture
	BufferTypeOpenClBuffer     BufferType = C.kLiteRtTensorBufferTypeOpenClBuffer
	BufferTypeOpenClBufferFp16 BufferType = C.kLiteRtTensorBufferTypeOpenClBufferFp16
	BufferTypeWebGpuBuffer     BufferType = C.kLiteRtTensorBufferTypeWebGpuBuffer
	BufferTypeWebGpuBufferFp16 BufferType = C.kLiteRtTensorBufferTypeWebGpuBufferFp16
	BufferTypeMetalBuffer      BufferType = C.kLiteRtTensorBufferTypeMetalBuffer
	BufferTypeMetalBufferFp16  BufferType = C.kLiteRtTensorBufferTypeMetalBufferFp16
	BufferTypeVulkanBuffer     BufferType = C.kLiteRtTensorBufferTypeVulkanBuffer
	BufferTypeVulkanBufferFp16 BufferType = C.kLiteRtTensorBufferTypeVulkanBufferFp16
)
