package main

import (
	"fmt"
	"log"

	"github.com/mattn/go-litert"
)

func bin(n int, num_digits int) []float32 {
	f := make([]float32, num_digits)
	for i := uint(0); i < uint(num_digits); i++ {
		f[i] = float32((n >> i) & 1)
	}
	return f[:]
}

func dec(b []float32) int {
	t := 0
	for i := 1; i < len(b); i++ {
		if b[i] > b[t] {
			t = i
		}
	}
	return t
}

func display(v []float32, i int) {
	switch dec(v) {
	case 0:
		fmt.Println(i)
	case 1:
		fmt.Println("Fizz")
	case 2:
		fmt.Println("Buzz")
	case 3:
		fmt.Println("FizzBuzz")
	}
}

func main() {
	env, err := litert.NewEnvironment()
	if err != nil {
		log.Fatal(err)
	}
	defer env.Close()

	model, err := litert.NewModelFromFile(env, "fizzbuzz_model.tflite")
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

	for i := 1; i <= 100; i++ {
		if err := litert.Write(inputs[0], bin(i, 7)); err != nil {
			log.Fatal(err)
		}
		if err := cm.Run(0, inputs, outputs); err != nil {
			log.Fatal(err)
		}
		out, err := litert.Read[float32](outputs[0])
		if err != nil {
			log.Fatal(err)
		}
		display(out, i)
	}
}
