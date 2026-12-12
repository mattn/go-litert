// Command xor_embedded runs a model embedded in the binary.
//
// Generate xor_model.tflite with make.py (or copy ../../testdata/xor_model.tflite)
// before building.
package main

import (
	_ "embed"
	"fmt"
	"log"
	"math"

	"github.com/mattn/go-litert"
)

//go:embed xor_model.tflite
var xor_model []byte

func main() {
	env, err := litert.NewEnvironment()
	if err != nil {
		log.Fatal(err)
	}
	defer env.Close()

	model, err := litert.NewModel(env, xor_model)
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

	for _, v := range [][]float32{{0, 0}, {0, 1}, {1, 0}, {1, 1}} {
		if err := litert.Write(inputs[0], v); err != nil {
			log.Fatal(err)
		}
		if err := cm.Run(0, inputs, outputs); err != nil {
			log.Fatal(err)
		}
		got, err := litert.Read[float32](outputs[0])
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("%d xor %d = %d\n", int(v[0]), int(v[1]), int(math.Round(float64(got[0]))))
	}
}
