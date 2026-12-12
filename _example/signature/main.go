package main

import (
	"flag"
	"fmt"
	"log"

	"github.com/mattn/go-litert"
)

func main() {
	var model_path string
	flag.StringVar(&model_path, "model", "../../testdata/xor_model_sig.tflite", "path to model file")
	flag.Parse()

	env, err := litert.NewEnvironment()
	if err != nil {
		log.Fatal(err)
	}
	defer env.Close()

	model, err := litert.NewModelFromFile(env, model_path)
	if err != nil {
		log.Fatal(err)
	}
	defer model.Close()

	cm, err := litert.NewCompiledModel(env, model, nil)
	if err != nil {
		log.Fatal(err)
	}
	defer cm.Close()

	// LiteRT always runs a model through a signature; models without one get
	// a default signature.
	sigs := cm.Signatures()
	if len(sigs) == 0 {
		log.Fatal("model has no signatures")
	}
	for _, s := range sigs {
		fmt.Printf("signature: %s\n", s.Key)
	}

	idx, err := cm.SignatureIndex(sigs[0].Key)
	if err != nil {
		log.Fatal(err)
	}
	sig, err := cm.Signature(idx)
	if err != nil {
		log.Fatal(err)
	}

	for _, t := range sig.Inputs {
		fmt.Printf("  input: %s\n", t.Name)
	}
	for _, t := range sig.Outputs {
		fmt.Printf("  output: %s\n", t.Name)
	}

	// The input of the signature has a dynamic batch dimension; run with a
	// batch of one.
	inType, err := cm.InputTensorType(idx, 0)
	if err != nil {
		log.Fatal(err)
	}
	shape := append([]int(nil), inType.Shape...)
	resize := false
	for i, d := range shape {
		if d < 0 {
			shape[i] = 1
			resize = true
		}
	}
	if resize {
		if err := cm.ResizeInputTensor(idx, 0, shape); err != nil {
			log.Fatal(err)
		}
	}

	input, err := cm.CreateInputBuffer(idx, 0)
	if err != nil {
		log.Fatal(err)
	}
	defer input.Close()
	output, err := cm.CreateOutputBuffer(idx, 0)
	if err != nil {
		log.Fatal(err)
	}
	defer output.Close()

	inputs := map[string]*litert.TensorBuffer{sig.Inputs[0].Name: input}
	outputs := map[string]*litert.TensorBuffer{sig.Outputs[0].Name: output}
	for _, v := range [][]float32{{0, 0}, {0, 1}, {1, 0}, {1, 1}} {
		if err := litert.Write(input, v); err != nil {
			log.Fatal(err)
		}
		if err := cm.RunByName(idx, inputs, outputs); err != nil {
			log.Fatal(err)
		}
		out, err := litert.Read[float32](output)
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("%v xor %v = %v\n", v[0], v[1], int(out[0]+0.5))
	}
}
