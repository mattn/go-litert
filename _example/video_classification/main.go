package main

import (
	"bufio"
	"flag"
	"fmt"
	"image"
	"log"
	"math"
	"os"
	"sort"

	"github.com/mattn/go-litert"
	"gocv.io/x/gocv"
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

// MoViNet stream models carry their recurrent state in dozens of state
// tensors that must be fed back into the next invocation. The model's
// SignatureDef names each state output after the input it feeds (for example
// state_block1_layer0_stream_buffer), and LiteRT runs models through their
// signatures, so the feedback is found by matching names: after each run the
// buffers of a state input and its output are swapped, so that the output
// becomes the next input without copying.

const modelFPS = 5 // the official example feeds the model 5 frames per second

func softmax(logits []float32) []float64 {
	m := float64(logits[0])
	for _, v := range logits {
		if float64(v) > m {
			m = float64(v)
		}
	}
	sum := 0.0
	probs := make([]float64, len(logits))
	for i, v := range logits {
		probs[i] = math.Exp(float64(v) - m)
		sum += probs[i]
	}
	for i := range probs {
		probs[i] /= sum
	}
	return probs
}

func main() {
	var model_path, label_path, video_path string
	flag.StringVar(&model_path, "model", "movinet_a0_stream.tflite", "path to model file")
	flag.StringVar(&label_path, "label", "kinetics600_label_map.txt", "path to label file")
	flag.StringVar(&video_path, "video", "", "path to video file")
	flag.Parse()

	if video_path == "" {
		flag.Usage()
		os.Exit(1)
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

	sig, err := cm.Signature(0)
	if err != nil {
		log.Fatal(err)
	}
	inputs, err := cm.CreateInputBuffers(0)
	if err != nil {
		log.Fatal(err)
	}
	outputs, err := cm.CreateOutputBuffers(0)
	if err != nil {
		log.Fatal(err)
	}
	defer func() {
		for _, b := range inputs {
			b.Close()
		}
		for _, b := range outputs {
			b.Close()
		}
	}()

	inputByName := map[string]int{}
	imageInput := -1
	for i, t := range sig.Inputs {
		inputByName[t.Name] = i
		// The image input is the only float32 input with 3 channels; state
		// buffers are wider. Zero-init everything else.
		if err := inputs[i].Clear(); err != nil {
			log.Fatal(err)
		}
		if shape := t.Type.Shape; t.Type.ElementType == litert.ElementTypeFloat32 && len(shape) == 5 && shape[4] == 3 {
			imageInput = i
		}
	}
	if imageInput < 0 {
		log.Fatal("cannot find image input tensor: not a MoViNet stream model?")
	}
	wanted_height := sig.Inputs[imageInput].Type.Shape[2]
	wanted_width := sig.Inputs[imageInput].Type.Shape[3]

	logits := -1
	// state[i] is the input fed by the i-th output, or -1.
	state := make([]int, len(sig.Outputs))
	for i, t := range sig.Outputs {
		state[i] = -1
		if t.Name == "logits" {
			logits = i
		} else if in, ok := inputByName[t.Name]; ok && in != imageInput {
			state[i] = in
		}
	}
	if logits < 0 {
		log.Fatal("cannot find logits output tensor")
	}

	cam, err := gocv.OpenVideoCapture(video_path)
	if err != nil {
		log.Fatal(err)
	}
	defer cam.Close()

	fps := cam.Get(gocv.VideoCaptureFPS)
	if fps <= 0 {
		fps = 30
	}
	step := int(fps/modelFPS + 0.5)
	if step < 1 {
		step = 1
	}

	frame := gocv.NewMat()
	defer frame.Close()
	resized := gocv.NewMat()
	defer resized.Close()

	var probs []float64
	n := 0
	for ; cam.Read(&frame); n++ {
		if n%step != 0 {
			continue
		}

		// center-crop to square, resize, RGB in 0..1
		size := frame.Size()
		side := size[0]
		if size[1] < side {
			side = size[1]
		}
		crop := frame.Region(image.Rect(
			(size[1]-side)/2, (size[0]-side)/2,
			(size[1]-side)/2+side, (size[0]-side)/2+side))
		gocv.CvtColor(crop, &resized, gocv.ColorBGRToRGB)
		crop.Close()
		gocv.Resize(resized, &resized, image.Pt(wanted_width, wanted_height), 0, 0, gocv.InterpolationDefault)
		resized.ConvertToWithParams(&resized, gocv.MatTypeCV32F, 1.0/255, 0)
		ff, err := resized.DataPtrFloat32()
		if err != nil {
			log.Fatal(err)
		}
		if err := litert.Write(inputs[imageInput], ff); err != nil {
			log.Fatal(err)
		}

		if err := cm.Run(0, inputs, outputs); err != nil {
			log.Fatal("run failed: ", err)
		}

		v, err := litert.Read[float32](outputs[logits])
		if err != nil {
			log.Fatal(err)
		}
		probs = softmax(v)

		// feed the recurrent state back
		for i, in := range state {
			if in >= 0 {
				inputs[in], outputs[i] = outputs[i], inputs[in]
			}
		}
	}

	if probs == nil {
		log.Fatal("no frames read")
	}

	type result struct {
		label string
		prob  float64
	}
	results := make([]result, len(probs))
	for i := range probs {
		label := "unknown"
		if i < len(labels) {
			label = labels[i]
		}
		results[i] = result{label: label, prob: probs[i]}
	}
	sort.Slice(results, func(i, j int) bool {
		return results[i].prob > results[j].prob
	})
	fmt.Printf("%d frames fed (every %d frames)\n", (n+step-1)/step, step)
	for _, r := range results[:5] {
		fmt.Printf("  %-30s %.3f\n", r.label, r.prob)
	}
}
