package main

import (
	"bufio"
	"fmt"
	"log"
	"os"

	"github.com/mattn/go-litert"
)

func loadData() ([][]float32, []string, error) {
	f, err := os.Open("iris.csv")
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()

	var resultV [][]float32
	var resultS []string

	scanner := bufio.NewScanner(f)
	// skip header
	scanner.Scan()
	for scanner.Scan() {
		var f1, f2, f3, f4 float32
		var s string
		n, err := fmt.Sscanf(scanner.Text(), "%f,%f,%f,%f,%s", &f1, &f2, &f3, &f4, &s)
		if n != 5 || err != nil {
			continue
		}
		resultV = append(resultV, []float32{f1, f2, f3, f4})
		resultS = append(resultS, s)
	}

	if err = scanner.Err(); err != nil {
		return nil, nil, err
	}
	return resultV, resultS, nil
}

func main() {
	xx, yy, err := loadData()
	if err != nil {
		log.Fatal(err)
	}

	env, err := litert.NewEnvironment()
	if err != nil {
		log.Fatal(err)
	}
	defer env.Close()

	model, err := litert.NewModelFromFile(env, "iris.tflite")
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

	ss := []string{
		"Iris-setosa",
		"Iris-versicolor",
		"Iris-virginica",
	}
	a := 0
	for i := 0; i < len(xx); i++ {
		if err := litert.Write(inputs[0], xx[i]); err != nil {
			log.Fatal(err)
		}
		if err := cm.Run(0, inputs, outputs); err != nil {
			log.Fatal(err)
		}
		v, err := litert.Read[float32](outputs[0])
		if err != nil {
			log.Fatal(err)
		}
		var mv float32
		var mj int
		for j, vv := range v {
			if mv < vv {
				mv = vv
				mj = j
			}
		}
		if ss[mj] == yy[i] {
			a++
		}
	}
	fmt.Printf("%.02f\n", float64(a)/float64(len(xx))*100)
}
