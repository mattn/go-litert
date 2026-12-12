package main

import (
	"bufio"
	"flag"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"log"
	"os"
	"sort"

	"github.com/mattn/go-litert"
	"github.com/nfnt/resize"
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
	return labels, nil
}

func main() {
	var model_path, label_path, image_path string
	flag.StringVar(&model_path, "model", "model.tflite", "path to model file")
	flag.StringVar(&label_path, "label", "labels.txt", "path to label file")
	flag.StringVar(&image_path, "image", "", "path to image file of a hand gesture")
	flag.Parse()

	if image_path == "" {
		flag.Usage()
		os.Exit(1)
	}

	f, err := os.Open(image_path)
	if err != nil {
		log.Fatal(err)
	}
	img, _, err := image.Decode(f)
	f.Close()
	if err != nil {
		log.Fatal(err)
	}

	labels, err := loadLabels(label_path)
	if err != nil {
		log.Fatal(err)
	}

	env, err := litert.NewEnvironment()
	if err != nil {
		log.Fatal(err)
	}
	defer env.Close()

	model, err := litert.NewModelFromFile(env, model_path)
	if err != nil {
		log.Fatal("cannot load model: ", err)
	}
	defer model.Close()

	options, err := litert.NewOptions()
	if err != nil {
		log.Fatal(err)
	}
	defer options.Close()
	options.SetHardwareAccelerators(litert.AcceleratorCPU)
	options.SetCPUOptions(litert.CPUOptions{NumThreads: 4})

	cm, err := litert.NewCompiledModel(env, model, options)
	if err != nil {
		log.Fatal("cannot compile model: ", err)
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

	inType, err := cm.InputTensorType(0, 0)
	if err != nil {
		log.Fatal(err)
	}
	// NHWC
	wanted_height := inType.Shape[1]
	wanted_width := inType.Shape[2]

	// MobileNet-style preprocessing: RGB scaled to [-1, 1].
	resized := resize.Resize(uint(wanted_width), uint(wanted_height), img, resize.Bilinear)
	in := make([]float32, inType.NumElements())
	for y := 0; y < wanted_height; y++ {
		for x := 0; x < wanted_width; x++ {
			r, g, b, _ := resized.At(x, y).RGBA()
			in[(y*wanted_width+x)*3+0] = float32(r>>8)/127.5 - 1
			in[(y*wanted_width+x)*3+1] = float32(g>>8)/127.5 - 1
			in[(y*wanted_width+x)*3+2] = float32(b>>8)/127.5 - 1
		}
	}
	if err := litert.Write(inputs[0], in); err != nil {
		log.Fatal(err)
	}

	if err := cm.Run(0, inputs, outputs); err != nil {
		log.Fatal("run failed: ", err)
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
		fmt.Printf("%-12s %.3f\n", r.label, r.score)
	}
}
