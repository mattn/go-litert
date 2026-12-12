package main

import (
	"bufio"
	"flag"
	"fmt"
	"log"
	"os"
	"sort"

	"github.com/mattn/go-litert"
)

func loadLabels(filename string) ([]string, error) {
	labels := []string{}
	f, err := os.Open(filename)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		labels = append(labels, scanner.Text())
	}
	return labels, scanner.Err()
}

func main() {
	var model_path, label_path, wav_path string
	flag.StringVar(&model_path, "model", "conv_actions_frozen.tflite", "path to model file")
	flag.StringVar(&label_path, "label", "conv_actions_labels.txt", "path to label file")
	flag.StringVar(&wav_path, "wav", "yes_1000ms.wav", "path to 16kHz mono WAV file")
	flag.Parse()

	labels, err := loadLabels(label_path)
	if err != nil {
		log.Fatal(err)
	}

	samples, rate, err := readWAV(wav_path)
	if err != nil {
		log.Fatal(err)
	}
	if rate != 16000 {
		log.Fatalf("%s: sample rate must be 16kHz but %dHz", wav_path, rate)
	}

	env, err := litert.NewEnvironment()
	if err != nil {
		log.Fatal(err)
	}
	defer env.Close()

	model, err := litert.NewModelFromFile(env, model_path)
	if err != nil {
		log.Fatal(err)
	}
	defer model.Close()

	opts, err := litert.NewOptions()
	if err != nil {
		log.Fatal(err)
	}
	defer opts.Close()
	if err := opts.SetHardwareAccelerators(litert.AcceleratorCPU); err != nil {
		log.Fatal(err)
	}
	if err := opts.SetCPUOptions(litert.CPUOptions{NumThreads: 4}); err != nil {
		log.Fatal(err)
	}

	cm, err := litert.NewCompiledModel(env, model, opts)
	if err != nil {
		log.Fatal(err)
	}
	defer cm.Close()

	inputs, err := cm.CreateInputBuffers(0)
	if err != nil {
		log.Fatal(err)
	}
	outputs, err := cm.CreateOutputBuffers(0)
	if err != nil {
		log.Fatal(err)
	}

	// The model takes two inputs: the waveform as [16000,1] float32 and the
	// sample rate as a scalar int32.
	for _, input := range inputs {
		t, err := input.TensorType()
		if err != nil {
			log.Fatal(err)
		}
		switch t.ElementType {
		case litert.ElementTypeFloat32:
			buf := make([]float32, t.NumElements())
			copy(buf, samples)
			err = litert.Write(input, buf)
		case litert.ElementTypeInt32:
			buf := make([]int32, t.NumElements())
			buf[0] = int32(rate)
			err = litert.Write(input, buf)
		}
		if err != nil {
			log.Fatal(err)
		}
	}

	if err := cm.Run(0, inputs, outputs); err != nil {
		log.Fatal(err)
	}

	out, err := litert.Read[float32](outputs[0])
	if err != nil {
		log.Fatal(err)
	}

	type result struct {
		label string
		score float32
	}
	var results []result
	for i, v := range out {
		if i < len(labels) {
			results = append(results, result{label: labels[i], score: v})
		}
	}
	sort.Slice(results, func(i, j int) bool {
		return results[i].score > results[j].score
	})
	for _, r := range results[:3] {
		fmt.Printf("%-10s %.3f\n", r.label, r.score)
	}
}
