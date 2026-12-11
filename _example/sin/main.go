package main

import (
	"fmt"
	"log"
	"math"

	"github.com/mattn/go-litert"
)

func main() {
	env, err := litert.NewEnvironment()
	if err != nil {
		log.Fatal(err)
	}
	defer env.Close()

	model, err := litert.NewModelFromFile(env, "sin_model.tflite")
	if err != nil {
		log.Fatal(err)
	}
	defer model.Close()

	cm, err := litert.NewCompiledModel(env, model, nil)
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

	var maxErr float64
	for i := -180; i < 180; i += 10 {
		v := float32(i) * math.Pi / 180.0
		if err := litert.Write(inputs[0], []float32{v}); err != nil {
			log.Fatal(err)
		}
		if err := cm.Run(0, inputs, outputs); err != nil {
			log.Fatal(err)
		}
		out, err := litert.Read[float32](outputs[0])
		if err != nil {
			log.Fatal(err)
		}
		got := float64(out[0])
		want := math.Sin(float64(v))
		maxErr = max(maxErr, math.Abs(got-want))
		fmt.Printf("sin(%v) = %v (want %v)\n", v, got, want)
	}
	// The model is a small MLP, so it is only an approximation.
	fmt.Printf("max error: %v\n", maxErr)
}
