package litert

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// benchModels returns the models to benchmark: the small XOR model in
// testdata, the MobileNet model of _example/label_image if it has been
// downloaded, and the models listed in LITERT_BENCH_MODELS (separated by
// the OS path list separator).
func benchModels() []string {
	models := []string{"testdata/xor_model.tflite"}
	if _, err := os.Stat("_example/label_image/mobilenet_quant_v1_224.tflite"); err == nil {
		models = append(models, "_example/label_image/mobilenet_quant_v1_224.tflite")
	}
	if env := os.Getenv("LITERT_BENCH_MODELS"); env != "" {
		models = append(models, filepath.SplitList(env)...)
	}
	return models
}

// BenchmarkRun measures CompiledModel.Run on the CPU. The "run" variants
// time Run alone; the "io" variants also copy the input in and the output
// out on each iteration.
//
//	go test -run '^$' -bench . -benchmem
//	LITERT_BENCH_MODELS=/path/to/model.tflite go test -run '^$' -bench .
func BenchmarkRun(b *testing.B) {
	for _, path := range benchModels() {
		name := strings.TrimSuffix(filepath.Base(path), ".tflite")
		for _, threads := range []int{1, 4} {
			for _, io := range []bool{false, true} {
				mode := "run"
				if io {
					mode = "io"
				}
				b.Run(fmt.Sprintf("%s/threads=%d/%s", name, threads, mode), func(b *testing.B) {
					benchRun(b, path, threads, io)
				})
			}
		}
	}
}

func benchRun(b *testing.B, path string, threads int, io bool) {
	env, err := NewEnvironment(WithMinLogSeverity(LogError))
	if err != nil {
		b.Fatal(err)
	}
	defer env.Close()
	model, err := NewModelFromFile(env, path)
	if err != nil {
		b.Fatal(err)
	}
	defer model.Close()
	opts, err := NewOptions()
	if err != nil {
		b.Fatal(err)
	}
	defer opts.Close()
	if err := opts.SetHardwareAccelerators(AcceleratorCPU); err != nil {
		b.Fatal(err)
	}
	if err := opts.SetCPUOptions(CPUOptions{NumThreads: threads}); err != nil {
		b.Fatal(err)
	}
	cm, err := NewCompiledModel(env, model, opts)
	if err != nil {
		b.Fatal(err)
	}
	defer cm.Close()

	inputs, err := cm.CreateInputBuffers(0)
	if err != nil {
		b.Fatal(err)
	}
	outputs, err := cm.CreateOutputBuffers(0)
	if err != nil {
		b.Fatal(err)
	}
	// Fill the inputs with deterministic data. Zero bytes are valid for
	// every element type, and a small repeating pattern keeps floats finite.
	data := make([][]byte, len(inputs))
	for i, in := range inputs {
		t, err := in.TensorType()
		if err != nil {
			b.Fatal(err)
		}
		n, err := in.PackedSize()
		if err != nil {
			b.Fatal(err)
		}
		data[i] = make([]byte, n)
		if t.ElementType == ElementTypeFloat32 {
			f := make([]float32, n/4)
			for j := range f {
				f[j] = float32(j%255)/127.5 - 1
			}
			if err := Write(in, f); err != nil {
				b.Fatal(err)
			}
			if data[i], err = in.Bytes(); err != nil {
				b.Fatal(err)
			}
		} else if t.ElementType == ElementTypeUInt8 || t.ElementType == ElementTypeInt8 {
			for j := range data[i] {
				data[i][j] = byte(j)
			}
		}
		if err := in.SetBytes(data[i]); err != nil {
			b.Fatal(err)
		}
	}
	// Warm up.
	if err := cm.Run(0, inputs, outputs); err != nil {
		b.Fatal(err)
	}

	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		if io {
			for i, in := range inputs {
				if err := in.SetBytes(data[i]); err != nil {
					b.Fatal(err)
				}
			}
		}
		if err := cm.Run(0, inputs, outputs); err != nil {
			b.Fatal(err)
		}
		if io {
			for _, out := range outputs {
				if _, err := out.Bytes(); err != nil {
					b.Fatal(err)
				}
			}
		}
	}
}
