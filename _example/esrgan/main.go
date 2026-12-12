package main

import (
	"flag"
	"image"
	"image/color"
	"image/jpeg"
	_ "image/jpeg"
	"log"
	"os"

	"github.com/mattn/go-litert"
	"github.com/nfnt/resize"
)

func main() {
	var model_path, image_path string
	flag.StringVar(&model_path, "model", "ESRGAN.tflite", "path to model file")
	flag.StringVar(&image_path, "image", "lr-1.jpg", "path to image file")
	flag.Parse()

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

	f, err := os.Open(image_path)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()

	img, _, err := image.Decode(f)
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

	resized := resize.Resize(uint(wanted_width), uint(wanted_height), img, resize.NearestNeighbor)
	bounds := resized.Bounds()
	dx, dy := bounds.Dx(), bounds.Dy()

	ff := make([]float32, inType.NumElements())
	for y := 0; y < dy; y++ {
		for x := 0; x < dx; x++ {
			col := resized.At(x, y)
			r, g, b, _ := col.RGBA()
			ff[(y*dx+x)*3+0] = float32(r >> 8)
			ff[(y*dx+x)*3+1] = float32(g >> 8)
			ff[(y*dx+x)*3+2] = float32(b >> 8)
		}
	}
	if err := litert.Write(inputs[0], ff); err != nil {
		log.Fatal(err)
	}

	if err := cm.Run(0, inputs, outputs); err != nil {
		log.Println("run failed:", err)
		return
	}

	outType, err := outputs[0].TensorType()
	if err != nil {
		log.Fatal(err)
	}
	ff, err = litert.Read[float32](outputs[0])
	if err != nil {
		log.Fatal(err)
	}
	dy, dx = outType.Shape[1], outType.Shape[2]
	clamp := func(v float32) uint8 {
		if v < 0 {
			return 0
		}
		if v > 255 {
			return 255
		}
		return uint8(v)
	}
	canvas := image.NewRGBA(image.Rect(0, 0, dx, dy))
	for y := 0; y < dy; y++ {
		for x := 0; x < dx; x++ {
			canvas.Set(x, y, color.RGBA{
				R: clamp(ff[(y*dx+x)*3+0]),
				G: clamp(ff[(y*dx+x)*3+1]),
				B: clamp(ff[(y*dx+x)*3+2]),
				A: 255,
			})
		}
	}
	f, err = os.Create("output.jpg")
	if err != nil {
		log.Println("cannot create image file")
		return
	}
	defer f.Close()
	err = jpeg.Encode(f, canvas, nil)
	if err != nil {
		log.Println("cannot output image file")
		return
	}
}
