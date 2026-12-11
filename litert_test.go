package litert

import (
	"errors"
	"os"
	"testing"
)

func newEnv(t *testing.T) *Environment {
	t.Helper()
	env, err := NewEnvironment(WithMinLogSeverity(LogError))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(env.Close)
	return env
}

var xorTests = []struct {
	input []float32
	want  int
}{
	{input: []float32{0, 0}, want: 0},
	{input: []float32{0, 1}, want: 1},
	{input: []float32{1, 0}, want: 1},
	{input: []float32{1, 1}, want: 0},
}

func runXOR(t *testing.T, env *Environment, model *Model, opts *Options) {
	t.Helper()
	cm, err := NewCompiledModel(env, model, opts)
	if err != nil {
		t.Fatal(err)
	}
	defer cm.Close()

	inputs, err := cm.CreateInputBuffers(0)
	if err != nil {
		t.Fatal(err)
	}
	outputs, err := cm.CreateOutputBuffers(0)
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range xorTests {
		if err := Write(inputs[0], tt.input); err != nil {
			t.Fatal(err)
		}
		if err := cm.Run(0, inputs, outputs); err != nil {
			t.Fatal(err)
		}
		got, err := Read[float32](outputs[0])
		if err != nil {
			t.Fatal(err)
		}
		if int(got[0]+0.5) != tt.want {
			t.Fatalf("xor%v: want %v but got %v", tt.input, tt.want, got[0])
		}
	}
}

func TestXOR(t *testing.T) {
	env := newEnv(t)
	model, err := NewModelFromFile(env, "testdata/xor_model.tflite")
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()

	sigs, err := model.Signatures()
	if err != nil {
		t.Fatal(err)
	}
	if len(sigs) != 1 {
		t.Fatalf("want 1 signature but got %d", len(sigs))
	}
	in := sigs[0].Inputs
	if len(in) != 1 || in[0].Type.ElementType != ElementTypeFloat32 || in[0].Type.NumElements() != 2 {
		t.Fatalf("unexpected inputs: %+v", in)
	}
	runXOR(t, env, model, nil)
}

func TestModelFromBuffer(t *testing.T) {
	env := newEnv(t)
	b, err := os.ReadFile("testdata/xor_model.tflite")
	if err != nil {
		t.Fatal(err)
	}
	model, err := NewModel(env, b)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	runXOR(t, env, model, nil)
}

func TestCPUOptions(t *testing.T) {
	env := newEnv(t)
	model, err := NewModelFromFile(env, "testdata/xor_model.tflite")
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()

	opts, err := NewOptions()
	if err != nil {
		t.Fatal(err)
	}
	defer opts.Close()
	if err := opts.SetHardwareAccelerators(AcceleratorCPU); err != nil {
		t.Fatal(err)
	}
	if err := opts.SetCPUOptions(CPUOptions{NumThreads: 2}); err != nil {
		t.Fatal(err)
	}
	if a, err := opts.HardwareAccelerators(); err != nil || a != AcceleratorCPU {
		t.Fatalf("want cpu but got %v (%v)", a, err)
	}
	runXOR(t, env, model, opts)
}

func TestSignature(t *testing.T) {
	env := newEnv(t)
	model, err := NewModelFromFile(env, "testdata/xor_model_sig.tflite")
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()

	cm, err := NewCompiledModel(env, model, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer cm.Close()

	sigs := cm.Signatures()
	if len(sigs) != 1 {
		t.Fatalf("want 1 signature but got %d", len(sigs))
	}
	sig := sigs[0]
	t.Logf("signature %q inputs=%+v outputs=%+v", sig.Key, sig.Inputs, sig.Outputs)
	idx, err := cm.SignatureIndex(sig.Key)
	if err != nil || idx != 0 {
		t.Fatalf("SignatureIndex(%q) = %v, %v", sig.Key, idx, err)
	}
	if _, err := cm.SignatureIndex("no such signature"); !errors.Is(err, StatusErrorNotFound) {
		t.Fatalf("want not found but got %v", err)
	}

	in, err := cm.CreateInputBuffer(idx, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer in.Close()
	out, err := cm.CreateOutputBuffer(idx, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()

	for _, tt := range xorTests {
		if err := Write(in, tt.input); err != nil {
			t.Fatal(err)
		}
		err := cm.RunByName(idx,
			map[string]*TensorBuffer{sig.Inputs[0].Name: in},
			map[string]*TensorBuffer{sig.Outputs[0].Name: out})
		if err != nil {
			t.Fatal(err)
		}
		got, err := Read[float32](out)
		if err != nil {
			t.Fatal(err)
		}
		if int(got[0]+0.5) != tt.want {
			t.Fatalf("xor%v: want %v but got %v", tt.input, tt.want, got[0])
		}
	}
	if d, err := cm.LastInferenceDuration(); err != nil {
		t.Fatal(err)
	} else {
		t.Logf("last inference: %v", d)
	}
}

func TestTensorBuffer(t *testing.T) {
	env := newEnv(t)
	tt := TensorType{ElementType: ElementTypeInt32, Shape: []int{2, 3}}
	tb, err := NewTensorBuffer(env, BufferTypeHostMemory, tt)
	if err != nil {
		t.Fatal(err)
	}
	defer tb.Close()

	got, err := tb.TensorType()
	if err != nil {
		t.Fatal(err)
	}
	if got.String() != tt.String() {
		t.Fatalf("want %v but got %v", tt, got)
	}
	if bt, err := tb.BufferType(); err != nil || bt != BufferTypeHostMemory {
		t.Fatalf("want host memory but got %v (%v)", bt, err)
	}
	want := []int32{1, 2, 3, 4, 5, 6}
	if err := Write(tb, want); err != nil {
		t.Fatal(err)
	}
	vals, err := Read[int32](tb)
	if err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if vals[i] != want[i] {
			t.Fatalf("want %v but got %v", want, vals)
		}
	}
	if err := Write(tb, []int32{1}); err == nil {
		t.Fatal("want size mismatch error")
	}
	if err := tb.Clear(); err != nil {
		t.Fatal(err)
	}
	if vals, _ := Read[int32](tb); vals[0] != 0 {
		t.Fatalf("want zeros but got %v", vals)
	}
}

func TestErrors(t *testing.T) {
	env := newEnv(t)
	_, err := NewModelFromFile(env, "testdata/no_such_model.tflite")
	if err == nil {
		t.Fatal("want error")
	}
	var lerr *Error
	if !errors.As(err, &lerr) {
		t.Fatalf("want *Error but got %T", err)
	}
	t.Log(err)
}

func TestRuntimeAbiVersion(t *testing.T) {
	v, err := RuntimeAbiVersion()
	if err != nil {
		t.Fatal(err)
	}
	if v == "" {
		t.Fatal("empty version")
	}
	t.Logf("abi version: %s", v)
}

func TestResizeInput(t *testing.T) {
	env := newEnv(t)
	model, err := NewModelFromFile(env, "testdata/xor_model_sig.tflite")
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	cm, err := NewCompiledModel(env, model, nil)
	if err != nil {
		t.Fatal(err)
	}
	defer cm.Close()

	if err := cm.ResizeInputTensor(0, 0, []int{4, 2}); err != nil {
		t.Fatal(err)
	}
	it, err := cm.InputTensorType(0, 0)
	if err != nil {
		t.Fatal(err)
	}
	if it.String() != "float32[4 2]" {
		t.Fatalf("unexpected input type %v", it)
	}
	ots, err := cm.OutputTensorTypes(0, true)
	if err != nil {
		t.Fatal(err)
	}
	if ots[0].String() != "float32[4 1]" {
		t.Fatalf("unexpected output type %v", ots[0])
	}

	inputs, err := cm.CreateInputBuffers(0)
	if err != nil {
		t.Fatal(err)
	}
	outputs, err := cm.CreateOutputBuffers(0)
	if err != nil {
		t.Fatal(err)
	}
	var batch []float32
	for _, tt := range xorTests {
		batch = append(batch, tt.input...)
	}
	if err := Write(inputs[0], batch); err != nil {
		t.Fatal(err)
	}
	if err := cm.Run(0, inputs, outputs); err != nil {
		t.Fatal(err)
	}
	got, err := Read[float32](outputs[0])
	if err != nil {
		t.Fatal(err)
	}
	for i, tt := range xorTests {
		if int(got[i]+0.5) != tt.want {
			t.Fatalf("xor%v: want %v but got %v", tt.input, tt.want, got[i])
		}
	}
}
