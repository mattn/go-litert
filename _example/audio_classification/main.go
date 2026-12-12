package main

import (
	"encoding/csv"
	"flag"
	"fmt"
	"log"
	"os"
	"sort"

	"github.com/mattn/go-litert"
)

func loadLabels(filename string) ([]string, error) {
	f, err := os.Open(filename)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	// yamnet_class_map.csv: index,mid,display_name
	records, err := csv.NewReader(f).ReadAll()
	if err != nil {
		return nil, err
	}
	labels := make([]string, 0, len(records))
	for i, record := range records {
		if i == 0 {
			continue // header
		}
		labels = append(labels, record[2])
	}
	return labels, nil
}

func main() {
	var model_path, label_path, wav_path string
	flag.StringVar(&model_path, "model", "yamnet.tflite", "path to model file")
	flag.StringVar(&label_path, "label", "yamnet_class_map.csv", "path to class map file")
	flag.StringVar(&wav_path, "wav", "miaow_16k.wav", "path to 16kHz mono WAV file")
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

	inType, err := cm.InputTensorType(0, 0)
	if err != nil {
		log.Fatal(err)
	}
	window := inType.NumElements()

	inputs, err := cm.CreateInputBuffers(0)
	if err != nil {
		log.Fatal(err)
	}
	outputs, err := cm.CreateOutputBuffers(0)
	if err != nil {
		log.Fatal(err)
	}

	// Slide the model window over the clip with 50% overlap and average the
	// scores, the way the YAMNet documentation suggests for longer clips.
	scores := make([]float64, len(labels))
	windows := 0
	buf := make([]float32, window)
	for off := 0; off == 0 || off+window <= len(samples); off += window / 2 {
		for i := range buf {
			buf[i] = 0
		}
		copy(buf, samples[off:min(off+window, len(samples))])
		if err := litert.Write(inputs[0], buf); err != nil {
			log.Fatal(err)
		}
		if err := cm.Run(0, inputs, outputs); err != nil {
			log.Fatal(err)
		}
		out, err := litert.Read[float32](outputs[0])
		if err != nil {
			log.Fatal(err)
		}
		for i, v := range out {
			if i < len(scores) {
				scores[i] += float64(v)
			}
		}
		windows++
	}

	type result struct {
		label string
		score float64
	}
	results := make([]result, len(labels))
	for i := range scores {
		results[i] = result{label: labels[i], score: scores[i] / float64(windows)}
	}
	sort.Slice(results, func(i, j int) bool {
		return results[i].score > results[j].score
	})
	fmt.Printf("%s (%.1fs, %d windows)\n", wav_path, float64(len(samples))/16000, windows)
	for _, r := range results[:5] {
		fmt.Printf("  %-20s %.3f\n", r.label, r.score)
	}
}
