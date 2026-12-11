package litert

import "fmt"

// ElementType is the element type of a tensor.
type ElementType int

// Element types.
const (
	ElementTypeNone       ElementType = 0
	ElementTypeBool       ElementType = 6
	ElementTypeInt2       ElementType = 20
	ElementTypeInt4       ElementType = 18
	ElementTypeInt8       ElementType = 9
	ElementTypeInt16      ElementType = 7
	ElementTypeInt32      ElementType = 2
	ElementTypeInt64      ElementType = 4
	ElementTypeUInt4      ElementType = 21
	ElementTypeUInt8      ElementType = 3
	ElementTypeUInt16     ElementType = 17
	ElementTypeUInt32     ElementType = 16
	ElementTypeUInt64     ElementType = 13
	ElementTypeFloat16    ElementType = 10
	ElementTypeBFloat16   ElementType = 19
	ElementTypeFloat32    ElementType = 1
	ElementTypeFloat64    ElementType = 11
	ElementTypeComplex64  ElementType = 8
	ElementTypeComplex128 ElementType = 12
	ElementTypeString     ElementType = 5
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

func layoutShape(l *cLayout) []int {
	shape := make([]int, l.rank())
	for i := range shape {
		shape[i] = int(l.dimensions[i])
	}
	return shape
}

func tensorTypeFromC(t *cRankedTensorType) TensorType {
	return TensorType{
		ElementType: ElementType(t.elementType),
		Shape:       layoutShape(&t.layout),
	}
}

func (t TensorType) toC() (cRankedTensorType, error) {
	var ct cRankedTensorType
	if len(t.Shape) > maxRank {
		return ct, fmt.Errorf("litert: rank %d exceeds the maximum %d", len(t.Shape), maxRank)
	}
	ct.elementType = int32(t.ElementType)
	ct.layout.bits = uint32(len(t.Shape)) // has_strides = 0
	for i, d := range t.Shape {
		ct.layout.dimensions[i] = int32(d)
	}
	return ct, nil
}

// Accelerator is a set of hardware accelerators.
type Accelerator int

// Hardware accelerators. They can be combined with |, e.g.
// AcceleratorGPU|AcceleratorCPU to fall back to the CPU.
const (
	AcceleratorNone Accelerator = 0
	AcceleratorCPU  Accelerator = 1
	AcceleratorGPU  Accelerator = 2
	AcceleratorNPU  Accelerator = 4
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
	BufferTypeUnknown          BufferType = 0
	BufferTypeHostMemory       BufferType = 1
	BufferTypeAhwb             BufferType = 2
	BufferTypeIon              BufferType = 3
	BufferTypeDmaBuf           BufferType = 4
	BufferTypeFastRpc          BufferType = 5
	BufferTypeGlBuffer         BufferType = 6
	BufferTypeGlTexture        BufferType = 7
	BufferTypeOpenClBuffer     BufferType = 10
	BufferTypeOpenClBufferFp16 BufferType = 11
	BufferTypeWebGpuBuffer     BufferType = 20
	BufferTypeWebGpuBufferFp16 BufferType = 21
	BufferTypeMetalBuffer      BufferType = 30
	BufferTypeMetalBufferFp16  BufferType = 31
	BufferTypeVulkanBuffer     BufferType = 40
	BufferTypeVulkanBufferFp16 BufferType = 41
)
