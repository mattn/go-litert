package main

import (
	"bytes"
	"flag"
	"fmt"
	"image"
	"image/color"
	_ "image/jpeg"
	"image/png"
	"log"
	"os"

	"github.com/disintegration/imaging"
	"github.com/mattn/go-litert"
)

func predict(env *litert.Environment, img image.Image, mpredict string) ([]float32, error) {
	model, err := litert.NewModelFromFile(env, mpredict)
	if err != nil {
		return nil, fmt.Errorf("cannot load model: %w", err)
	}
	defer model.Close()

	cm, err := litert.NewCompiledModel(env, model, nil)
	if err != nil {
		return nil, fmt.Errorf("cannot compile model: %w", err)
	}
	defer cm.Close()

	inputs, err := cm.CreateInputBuffers(0)
	if err != nil {
		return nil, err
	}
	outputs, err := cm.CreateOutputBuffers(0)
	if err != nil {
		return nil, err
	}

	inType, err := cm.InputTensorType(0, 0)
	if err != nil {
		return nil, err
	}
	wanted_height := inType.Shape[1]
	wanted_width := inType.Shape[2]
	wanted_channel := inType.Shape[3]

	resized := imaging.Resize(img, wanted_width, wanted_height, imaging.Linear)
	bounds := resized.Bounds()
	dx, dy := bounds.Dx(), bounds.Dy()

	in := make([]float32, inType.NumElements())
	for y := 0; y < dy; y++ {
		for x := 0; x < dx; x++ {
			r, g, b, _ := resized.At(x, y).RGBA()
			in[(y*dx+x)*wanted_channel+0] = float32(r) / 65535
			in[(y*dx+x)*wanted_channel+1] = float32(g) / 65535
			in[(y*dx+x)*wanted_channel+2] = float32(b) / 65535
		}
	}
	if err := litert.Write(inputs[0], in); err != nil {
		return nil, err
	}

	if err := cm.Run(0, inputs, outputs); err != nil {
		return nil, err
	}

	// Read returns a copy, so it outlives the compiled model.
	return litert.Read[float32](outputs[0])
}

func loadImage(name string) (image.Image, error) {
	b, err := os.ReadFile(name)
	if err != nil {
		return nil, err
	}
	img, _, err := image.Decode(bytes.NewReader(b))
	if err != nil {
		return nil, err
	}
	return img, nil
}

func main() {
	var finput string
	var fstyle string
	var mpredict string
	var mstyle string
	var foutput string

	flag.StringVar(&finput, "input-image", "belfry.jpg", "input image")
	flag.StringVar(&fstyle, "style-image", "style23.jpg", "style image")
	flag.StringVar(&mpredict, "predict-model", "style_predict_quantized_256.tflite", "predict model")
	flag.StringVar(&mstyle, "style-model", "style_transfer_quantized_dynamic.tflite", "transfer model")
	flag.StringVar(&foutput, "output-image", "output.png", "output image")
	flag.Parse()

	img, err := loadImage(finput)
	if err != nil {
		log.Fatal(err)
	}
	style, err := loadImage(fstyle)
	if err != nil {
		log.Fatal(err)
	}

	env, err := litert.NewEnvironment()
	if err != nil {
		log.Fatal(err)
	}
	defer env.Close()

	in2, err := predict(env, style, mpredict)
	if err != nil {
		log.Println(err)
		return
	}

	model, err := litert.NewModelFromFile(env, mstyle)
	if err != nil {
		log.Println("cannot load model:", err)
		return
	}
	defer model.Close()

	cm, err := litert.NewCompiledModel(env, model, nil)
	if err != nil {
		log.Println("cannot compile model:", err)
		return
	}
	defer cm.Close()

	// The transfer model takes the content image and the style bottleneck.
	// Find them by name (or by their channel count) instead of relying on
	// the order of the signature inputs.
	sig, err := cm.Signature(0)
	if err != nil {
		log.Println(err)
		return
	}
	contentIdx, styleIdx := -1, -1
	for i, t := range sig.Inputs {
		switch {
		case t.Name == "content_image":
			contentIdx = i
		case len(t.Type.Shape) == 4 && t.Type.Shape[3] == 3 && contentIdx < 0:
			contentIdx = i
		default:
			styleIdx = i
		}
	}
	if contentIdx < 0 || styleIdx < 0 {
		log.Println("unexpected inputs of the transfer model")
		return
	}

	origbounds := img.Bounds()
	size := origbounds.Dx()
	if size < origbounds.Dy() {
		size = origbounds.Dy()
	}
	if err := cm.ResizeInputTensor(0, contentIdx, []int{1, size, size, 3}); err != nil {
		log.Println(err)
		return
	}
	if err := cm.ResizeInputTensor(0, styleIdx, []int{1, 1, 1, 100}); err != nil {
		log.Println(err)
		return
	}

	// Buffers must be created after resizing.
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

	inType, err := cm.InputTensorType(0, contentIdx)
	if err != nil {
		log.Println(err)
		return
	}
	wanted_height := inType.Shape[1]
	wanted_width := inType.Shape[2]
	wanted_channel := inType.Shape[3]

	// The output of the transfer model has no shape in the model, and LiteRT
	// does not report one before the first run, so the buffer created above
	// is too small. The stylized image has the size of the content image:
	// allocate the output buffer for that shape.
	if outType, err := outputs[0].TensorType(); err == nil && outType.NumElements() < wanted_height*wanted_width*3 {
		ob, err := litert.NewTensorBuffer(env, litert.BufferTypeHostMemory, litert.TensorType{
			ElementType: litert.ElementTypeFloat32,
			Shape:       []int{1, wanted_height, wanted_width, 3},
		})
		if err != nil {
			log.Println(err)
			return
		}
		outputs[0].Close()
		outputs[0] = ob
	}

	resized := imaging.Resize(img, wanted_width, wanted_height, imaging.Linear)
	bounds := resized.Bounds()
	dx, dy := bounds.Dx(), bounds.Dy()

	in1 := make([]float32, dx*dy*wanted_channel)
	for y := 0; y < dy; y++ {
		for x := 0; x < dx; x++ {
			r, g, b, _ := resized.At(x, y).RGBA()
			in1[(y*dx+x)*wanted_channel+0] = float32(r) / 65535
			in1[(y*dx+x)*wanted_channel+1] = float32(g) / 65535
			in1[(y*dx+x)*wanted_channel+2] = float32(b) / 65535
		}
	}

	if err := litert.Write(inputs[contentIdx], in1); err != nil {
		log.Println(err)
		return
	}
	if err := litert.Write(inputs[styleIdx], in2); err != nil {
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
	out, err := litert.Read[float32](outputs[0])
	if err != nil {
		log.Println(err)
		return
	}
	dy = outType.Shape[1]
	dx = outType.Shape[2]
	wanted_channel = outType.Shape[3]
	clamp := func(v float32) uint16 {
		if v < 0 {
			return 0
		}
		if v > 1 {
			return 65535
		}
		return uint16(v * 65535)
	}
	canvas := image.NewRGBA(image.Rect(0, 0, dx, dy))
	for y := 0; y < dy; y++ {
		for x := 0; x < dx; x++ {
			r := clamp(out[(y*dx+x)*wanted_channel+0])
			g := clamp(out[(y*dx+x)*wanted_channel+1])
			b := clamp(out[(y*dx+x)*wanted_channel+2])
			canvas.Set(x, y, color.RGBA64{R: r, G: g, B: b, A: 65535})
		}
	}
	resized = imaging.Resize(canvas, origbounds.Dx(), origbounds.Dy(), imaging.Lanczos)
	f, err := os.Create(foutput)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()
	png.Encode(f, resized)
}
