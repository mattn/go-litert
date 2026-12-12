package main

import (
	"flag"
	"image"
	"image/color"
	"image/draw"
	_ "image/jpeg"
	"image/png"
	"log"
	"os"

	"github.com/mattn/go-litert"
	"github.com/nfnt/resize"
)

var colors = [21][3]uint8{
	{0, 0, 0},
	{128, 0, 0},
	{0, 128, 0},
	{128, 128, 0},
	{0, 0, 128},
	{128, 0, 128},
	{0, 128, 128},
	{128, 128, 128},
	{64, 0, 0},
	{192, 0, 0},
	{64, 128, 0},
	{192, 128, 0},
	{64, 0, 128},
	{192, 0, 128},
	{64, 128, 128},
	{192, 128, 128},
	{0, 64, 0},
	{128, 64, 0},
	{0, 192, 0},
	{128, 192, 0},
	{0, 64, 128},
}

func main() {
	var model_path, image_path string
	var clip bool
	flag.StringVar(&model_path, "model", "deeplabv3_257_mv_gpu.tflite", "path to model file")
	flag.StringVar(&image_path, "image", "example.jpg", "path to image file")
	flag.BoolVar(&clip, "clip", false, "clip foreground image")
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

	inType, err := cm.InputTensorType(0, 0)
	if err != nil {
		log.Println(err)
		return
	}
	// NHWC
	wanted_height := inType.Shape[1]
	wanted_width := inType.Shape[2]
	wanted_type := inType.ElementType

	resized := resize.Resize(uint(wanted_width), uint(wanted_height), img, resize.NearestNeighbor)
	bounds := resized.Bounds()
	dx, dy := bounds.Dx(), bounds.Dy()
	if wanted_type == litert.ElementTypeFloat32 {
		ff := make([]float32, wanted_width*wanted_height*3)
		for y := 0; y < dy; y++ {
			for x := 0; x < dx; x++ {
				col := resized.At(x, y)
				r, g, b, _ := col.RGBA()
				ff[(y*wanted_width+x)*3+0] = (float32(r>>8) - 127.5) / 127.5
				ff[(y*wanted_width+x)*3+1] = (float32(g>>8) - 127.5) / 127.5
				ff[(y*wanted_width+x)*3+2] = (float32(b>>8) - 127.5) / 127.5
			}
		}
		err = litert.Write(inputs[0], ff)
	} else {
		bb := make([]byte, wanted_width*wanted_height*3)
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
	}
	if err != nil {
		log.Println(err)
		return
	}

	if err := cm.Run(0, inputs, outputs); err != nil {
		log.Println("run failed:", err)
		return
	}

	ff, err := litert.Read[float32](outputs[0])
	if err != nil {
		log.Println(err)
		return
	}

	base := image.NewRGBA(img.Bounds())

	if clip {
		bounds = img.Bounds()
		xscale := float64(dx) / float64(bounds.Dx())
		yscale := float64(dy) / float64(bounds.Dy())
		for y := 0; y < bounds.Dy(); y++ {
			for x := 0; x < bounds.Dx(); x++ {
				ci := 0
				cv := float32(-32767)
				off := (int(float64(y)*yscale)*dx + int(float64(x)*xscale)) * 21
				for i := 0; i < 21; i++ {
					v := ff[off+i]
					if cv < v {
						cv = v
						ci = i
					}
				}
				if ci != 0 {
					base.Set(x, y, img.At(x, y))
				} else {
					base.Set(x, y, color.RGBA{R: 0, G: 0, B: 0, A: 0})
				}
			}
		}
	} else {
		canvas := image.NewRGBA(resized.Bounds())
		for y := 0; y < dy; y++ {
			for x := 0; x < dx; x++ {
				ci := 0
				cv := float32(-32767)
				off := (y*dx + x) * 21
				for i := 0; i < 21; i++ {
					v := ff[off+i]
					if cv < v {
						cv = v
						ci = i
					}
				}
				c := colors[ci]
				canvas.Set(x, y, color.NRGBA{R: c[0], G: c[1], B: c[2], A: 100})
			}
		}

		canvasImg := resize.Resize(uint(img.Bounds().Dx()), uint(img.Bounds().Dy()), canvas, resize.NearestNeighbor)
		draw.Draw(base, base.Bounds(), img, image.Pt(0, 0), draw.Src)
		draw.Draw(base, base.Bounds(), canvasImg, image.Pt(0, 0), draw.Over)
	}

	out, err := os.Create("output.png")
	if err != nil {
		log.Fatal(err)
	}
	defer out.Close()
	err = png.Encode(out, base)
	if err != nil {
		log.Fatal(err)
	}
}
