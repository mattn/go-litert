package main

import (
	"flag"
	"fmt"
	"image"
	_ "image/png"
	"log"
	"os"

	"github.com/mattn/go-litert"
	"github.com/nfnt/resize"
)

func top(a []float32) int {
	t := 0
	m := float32(0)
	for i, e := range a {
		if i == 0 || e > m {
			m = e
			t = i
		}
	}
	return t
}

func main() {
	var filename, modelPath string
	flag.StringVar(&filename, "f", "4.png", "input filename")
	flag.StringVar(&modelPath, "model", "mnist_model.tflite", "path to model file")
	flag.Parse()

	f, err := os.Open(filename)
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

	model, err := litert.NewModelFromFile(env, modelPath)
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

	inputs, err := cm.CreateInputBuffers(0)
	if err != nil {
		log.Fatal(err)
	}
	outputs, err := cm.CreateOutputBuffers(0)
	if err != nil {
		log.Fatal(err)
	}

	resized := resize.Resize(28, 28, img, resize.NearestNeighbor)
	in := make([]float32, 28*28)
	for y := 0; y < 28; y++ {
		for x := 0; x < 28; x++ {
			r, g, b, _ := resized.At(x, y).RGBA()
			in[y*28+x] = (float32(b) + float32(g) + float32(r)) / 3.0 / 65535.0
		}
	}
	if err := litert.Write(inputs[0], in); err != nil {
		log.Fatal(err)
	}
	if err := cm.Run(0, inputs, outputs); err != nil {
		log.Println("run failed:", err)
		return
	}

	out, err := litert.Read[float32](outputs[0])
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("%s is %d\n", filename, top(out))
}
