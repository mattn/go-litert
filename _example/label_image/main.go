// Command label_image classifies an image with a MobileNet model.
//
// Download the model with:
//
//	curl -fSL -o m.zip https://storage.googleapis.com/download.tensorflow.org/models/mobilenet_v1_224_android_quant_2017_11_08.zip
//	unzip m.zip mobilenet_quant_v1_224.tflite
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
	"strings"

	"github.com/mattn/go-litert"
)

func loadLabels(filename string) ([]string, error) {
	f, err := os.Open(filename)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var labels []string
	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		labels = append(labels, scanner.Text())
	}
	return labels, scanner.Err()
}

// pixels resizes img to w x h with nearest neighbor sampling and returns the
// RGB values of the pixels.
func pixels(img image.Image, w, h int) []uint8 {
	b := img.Bounds()
	out := make([]uint8, 0, w*h*3)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			r, g, bl, _ := img.At(b.Min.X+x*b.Dx()/w, b.Min.Y+y*b.Dy()/h).RGBA()
			out = append(out, uint8(r>>8), uint8(g>>8), uint8(bl>>8))
		}
	}
	return out
}

func main() {
	modelPath := flag.String("model", "mobilenet_quant_v1_224.tflite", "path to model file")
	labelPath := flag.String("label", "labels.txt", "path to label file")
	imagePath := flag.String("image", "peacock.png", "path to image file")
	accel := flag.String("accelerator", "cpu", "accelerators to use: cpu, gpu, npu (comma separated)")
	threads := flag.Int("threads", 4, "number of CPU threads")
	flag.Parse()

	f, err := os.Open(*imagePath)
	if err != nil {
		log.Fatal(err)
	}
	img, _, err := image.Decode(f)
	f.Close()
	if err != nil {
		log.Fatal(err)
	}

	labels, err := loadLabels(*labelPath)
	if err != nil {
		log.Fatal(err)
	}

	env, err := litert.NewEnvironment()
	if err != nil {
		log.Fatal(err)
	}
	defer env.Close()

	model, err := litert.NewModelFromFile(env, *modelPath)
	if err != nil {
		log.Fatal(err)
	}
	defer model.Close()

	opts, err := litert.NewOptions()
	if err != nil {
		log.Fatal(err)
	}
	defer opts.Close()
	var a litert.Accelerator
	for _, s := range strings.Split(*accel, ",") {
		switch strings.TrimSpace(s) {
		case "cpu":
			a |= litert.AcceleratorCPU
		case "gpu":
			a |= litert.AcceleratorGPU
		case "npu":
			a |= litert.AcceleratorNPU
		default:
			log.Fatalf("unknown accelerator %q", s)
		}
	}
	if err := opts.SetHardwareAccelerators(a); err != nil {
		log.Fatal(err)
	}
	if err := opts.SetCPUOptions(litert.CPUOptions{NumThreads: *threads}); err != nil {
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
	// NHWC
	height, width := inType.Shape[1], inType.Shape[2]

	inputs, err := cm.CreateInputBuffers(0)
	if err != nil {
		log.Fatal(err)
	}
	outputs, err := cm.CreateOutputBuffers(0)
	if err != nil {
		log.Fatal(err)
	}

	px := pixels(img, width, height)
	switch inType.ElementType {
	case litert.ElementTypeUInt8:
		err = litert.Write(inputs[0], px)
	case litert.ElementTypeFloat32:
		ff := make([]float32, len(px))
		for i, v := range px {
			ff[i] = (float32(v) - 127.5) / 127.5
		}
		err = litert.Write(inputs[0], ff)
	default:
		log.Fatalf("unsupported input type %v", inType)
	}
	if err != nil {
		log.Fatal(err)
	}

	if err := cm.Run(0, inputs, outputs); err != nil {
		log.Fatal(err)
	}
	if d, err := cm.LastInferenceDuration(); err == nil {
		log.Printf("inference took %v", d)
	}

	outType, err := outputs[0].TensorType()
	if err != nil {
		log.Fatal(err)
	}
	var scores []float64
	switch outType.ElementType {
	case litert.ElementTypeUInt8:
		out, err := litert.Read[uint8](outputs[0])
		if err != nil {
			log.Fatal(err)
		}
		for _, v := range out {
			scores = append(scores, float64(v)/255.0)
		}
	case litert.ElementTypeFloat32:
		out, err := litert.Read[float32](outputs[0])
		if err != nil {
			log.Fatal(err)
		}
		for _, v := range out {
			scores = append(scores, float64(v))
		}
	default:
		log.Fatalf("unsupported output type %v", outType)
	}

	idx := make([]int, len(scores))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(i, j int) bool { return scores[idx[i]] > scores[idx[j]] })
	for _, i := range idx[:5] {
		label := fmt.Sprint(i)
		if i < len(labels) {
			label = labels[i]
		}
		fmt.Printf("%03d: %s: %f\n", i, label, scores[i])
	}
}
