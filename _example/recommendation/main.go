package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"os"
	"strconv"

	"github.com/mattn/go-litert"
)

type movie struct {
	Title  string   `json:"title"`
	ID     int      `json:"id"`
	Genres []string `json:"genres"`
	Count  int      `json:"count"`
}

func main() {
	var model_path, vocab_path string
	var topK int
	flag.StringVar(&model_path, "model", "recommendation.tflite", "path to model file")
	flag.StringVar(&vocab_path, "vocab", "sorted_movie_vocab.json", "path to movie vocab file")
	flag.IntVar(&topK, "n", 10, "number of recommendations")
	flag.Parse()

	f, err := os.Open(vocab_path)
	if err != nil {
		log.Fatal(err)
	}
	var movies []movie
	err = json.NewDecoder(f).Decode(&movies)
	f.Close()
	if err != nil {
		log.Fatal(err)
	}
	byID := map[int]movie{}
	for _, m := range movies {
		byID[m.ID] = m
	}

	// Context movie IDs are given as arguments; the most popular movies from
	// the vocab are used when none are given.
	var context []int
	for _, arg := range flag.Args() {
		id, err := strconv.Atoi(arg)
		if err != nil {
			log.Fatalf("movie id must be a number: %v", err)
		}
		context = append(context, id)
	}
	if len(context) == 0 {
		for _, m := range movies[:3] {
			context = append(context, m.ID)
		}
	}

	fmt.Println("watched:")
	for _, id := range context {
		if m, ok := byID[id]; ok {
			fmt.Printf("  %d: %s\n", id, m.Title)
		} else {
			fmt.Printf("  %d: (unknown)\n", id)
		}
	}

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

	opts, err := litert.NewOptions()
	if err != nil {
		log.Fatal(err)
	}
	defer opts.Close()
	if err := opts.SetHardwareAccelerators(litert.AcceleratorCPU); err != nil {
		log.Fatal(err)
	}
	if err := opts.SetCPUOptions(litert.CPUOptions{NumThreads: 4}); err != nil {
		log.Fatal(err)
	}

	cm, err := litert.NewCompiledModel(env, model, opts)
	if err != nil {
		log.Fatal(err)
	}
	defer cm.Close()

	inType, err := cm.InputTensorType(0, 0)
	if err != nil {
		log.Fatal(err)
	}
	inputs, err := cm.CreateInputBuffers(0)
	if err != nil {
		log.Fatal(err)
	}
	outputs, err := cm.CreateOutputBuffers(0)
	if err != nil {
		log.Fatal(err)
	}

	// The context is a fixed-size int32 vector of movie IDs padded with 0.
	input := make([]int32, inType.NumElements())
	for i, id := range context {
		if i < len(input) {
			input[i] = int32(id)
		}
	}
	if err := litert.Write(inputs[0], input); err != nil {
		log.Fatal(err)
	}

	if err := cm.Run(0, inputs, outputs); err != nil {
		log.Fatal(err)
	}

	// One output holds the candidate movie IDs, the other their scores; the
	// order differs between the RNN and CNN variants, so pick by type.
	var ids []int32
	var scores []float32
	for _, output := range outputs {
		t, err := output.TensorType()
		if err != nil {
			log.Fatal(err)
		}
		switch t.ElementType {
		case litert.ElementTypeInt32:
			ids, err = litert.Read[int32](output)
		case litert.ElementTypeFloat32:
			scores, err = litert.Read[float32](output)
		}
		if err != nil {
			log.Fatal(err)
		}
	}
	if ids == nil || scores == nil {
		log.Fatal("unexpected model outputs")
	}

	inContext := map[int]bool{}
	for _, id := range context {
		inContext[id] = true
	}

	fmt.Println("recommended:")
	shown := 0
	for i, id := range ids {
		m, ok := byID[int(id)]
		if !ok || inContext[int(id)] {
			continue
		}
		fmt.Printf("  %.3f %s\n", scores[i], m.Title)
		shown++
		if shown >= topK {
			break
		}
	}
}
