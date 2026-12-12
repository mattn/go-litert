// Command label_image_xnnpack classifies an image on the CPU with XNNPACK.
//
// go-tflite added the XNNPACK delegate to the interpreter explicitly. In
// LiteRT, XNNPACK is the default CPU path, so this example selects the CPU
// accelerator and configures XNNPACK through litert.CPUOptions instead.
package main

import (
	"bufio"
	"flag"
	"fmt"
	"image"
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
	var model_path, label_path, image_path, weight_cache string
	var num_threads int
	var xnnpack_flags uint
	flag.StringVar(&model_path, "model", "v3-small_224_0.75_float.tflite", "path to model file")
	flag.StringVar(&label_path, "label", "labels.txt", "path to label file")
	flag.StringVar(&image_path, "image", "grace_hopper.png", "path to image file")
	flag.IntVar(&num_threads, "threads", 2, "number of XNNPACK threads")
	flag.UintVar(&xnnpack_flags, "xnnpack-flags", 0, "TFLITE_XNNPACK_DELEGATE_FLAG_* bits (e.g. 4 = FORCE_FP16), 0 for the defaults")
	flag.StringVar(&weight_cache, "weight-cache", "", "path to an XNNPACK weight cache file (created if missing)")
	flag.Parse()

	f, err := os.Open(image_path)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()

	img, _, err := image.Decode(f)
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
		log.Println("cannot load model:", err)
		return
	}
	defer model.Close()

	options, err := litert.NewOptions()
	if err != nil {
		log.Println(err)
		return
	}
	defer options.Close()
	if err := options.SetHardwareAccelerators(litert.AcceleratorCPU); err != nil {
		log.Println(err)
		return
	}
	// Equivalent of go-tflite's xnnpack.New(xnnpack.DelegateOptions{...}).
	err = options.SetCPUOptions(litert.CPUOptions{
		KernelMode:          litert.CPUKernelModeDelegate, // XNNPACK
		NumThreads:          num_threads,
		XNNPackFlags:        uint32(xnnpack_flags),
		WeightCacheFilePath: weight_cache,
	})
	if err != nil {
		log.Println(err)
		return
	}

	cm, err := litert.NewCompiledModel(env, model, options)
	if err != nil {
		log.Println("cannot compile model:", err)
		return
	}
	defer cm.Close()

	inputs, err := cm.CreateInputBuffers(0)
	if err != nil {
		log.Println(err)
		return
	}
	outputs, err := cm.CreateOutputBuffers(0)
	if err != nil {
		log.Println(err)
		return
	}

	inType, err := cm.InputTensorType(0, 0)
	if err != nil {
		log.Println(err)
		return
	}
	// NHWC
	wanted_height := inType.Shape[1]
	wanted_width := inType.Shape[2]
	wanted_channels := inType.Shape[3]
	wanted_type := inType.ElementType

	resized := resize.Resize(uint(wanted_width), uint(wanted_height), img, resize.NearestNeighbor)
	bounds := resized.Bounds()
	dx, dy := bounds.Dx(), bounds.Dy()

	if wanted_type == litert.ElementTypeUInt8 {
		bb := make([]byte, dx*dy*wanted_channels)
		for y := 0; y < dy; y++ {
			for x := 0; x < dx; x++ {
				col := resized.At(x, y)
				r, g, b, _ := col.RGBA()
				bb[(y*dx+x)*3+0] = byte(r >> 8)
				bb[(y*dx+x)*3+1] = byte(g >> 8)
				bb[(y*dx+x)*3+2] = byte(b >> 8)
			}
		}
		err = litert.Write(inputs[0], bb)
	} else if wanted_type == litert.ElementTypeFloat32 {
		ff := make([]float32, wanted_width*wanted_height*wanted_channels)
		for y := 0; y < wanted_height; y++ {
			for x := 0; x < wanted_width; x++ {
				r, g, b, _ := resized.At(x, y).RGBA()
				ff[(y*wanted_width+x)*3+0] = (float32(r>>8) - 127.5) / 127.5
				ff[(y*wanted_width+x)*3+1] = (float32(g>>8) - 127.5) / 127.5
				ff[(y*wanted_width+x)*3+2] = (float32(b>>8) - 127.5) / 127.5
			}
		}
		err = litert.Write(inputs[0], ff)
	} else {
		log.Println("is not wanted type")
		return
	}
	if err != nil {
		log.Println(err)
		return
	}

	if err := cm.Run(0, inputs, outputs); err != nil {
		log.Println("run failed:", err)
		return
	}

	outType, err := outputs[0].TensorType()
	if err != nil {
		log.Println(err)
		return
	}
	type result struct {
		score float64
		index int
	}
	results := []result{}
	output_size := outType.Shape[len(outType.Shape)-1]
	if outType.ElementType == litert.ElementTypeFloat32 {
		b, err := litert.Read[float32](outputs[0])
		if err != nil {
			log.Println("output failed:", err)
			return
		}
		for i := 0; i < output_size; i++ {
			score := float64(b[i])
			if score < 0.2 {
				continue
			}
			results = append(results, result{score: score, index: i})
		}
	} else if outType.ElementType == litert.ElementTypeUInt8 {
		b, err := litert.Read[uint8](outputs[0])
		if err != nil {
			log.Println("output failed:", err)
			return
		}
		for i := 0; i < output_size; i++ {
			score := float64(b[i]) / 255.0
			if score < 0.2 {
				continue
			}
			results = append(results, result{score: score, index: i})
		}
	}
	sort.Slice(results, func(i, j int) bool {
		return results[i].score > results[j].score
	})
	for i := 0; i < len(results) && i < 5; i++ {
		fmt.Printf("%02d: %s: %f\n", results[i].index, labels[results[i].index], results[i].score)
	}
}
