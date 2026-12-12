package main

import (
	"bytes"
	"flag"
	"fmt"
	"image"
	_ "image/png"
	"log"
	"net/http"
	"sync"

	"github.com/mattn/go-litert"
	"github.com/nfnt/resize"
	"github.com/vincent-petithory/dataurl"
)

func argmax(a []float32) int {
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
	modelPath := flag.String("model", "mnist_model.tflite", "path to model file")
	addr := flag.String("addr", ":8080", "address to listen on")
	flag.Parse()

	env, err := litert.NewEnvironment()
	if err != nil {
		log.Fatal(err)
	}
	defer env.Close()

	model, err := litert.NewModelFromFile(env, *modelPath)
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
		log.Println(err)
		return
	}
	outputs, err := cm.CreateOutputBuffers(0)
	if err != nil {
		log.Println(err)
		return
	}

	// The compiled model and its buffers are shared state; concurrent
	// handlers must not interleave their use.
	var mu sync.Mutex

	http.HandleFunc("/picture", func(w http.ResponseWriter, r *http.Request) {
		dataURL, err := dataurl.Decode(r.Body)
		defer r.Body.Close()
		if err != nil {
			log.Println(err)
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if dataURL.ContentType() != "image/png" {
			log.Println("expected image/png")
			http.Error(w, "expected image/png", http.StatusBadRequest)
			return
		}

		img, _, err := image.Decode(bytes.NewReader(dataURL.Data))
		if err != nil {
			log.Println(err)
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		resized := resize.Resize(28, 28, img, resize.NearestNeighbor)
		in := make([]float32, 28*28)
		for y := 0; y < 28; y++ {
			for x := 0; x < 28; x++ {
				r, g, b, _ := resized.At(x, y).RGBA()
				in[y*28+x] = (float32(b) + float32(g) + float32(r)) / 3.0 / 65535.0
			}
		}
		mu.Lock()
		defer mu.Unlock()
		if err := litert.Write(inputs[0], in); err != nil {
			log.Println(err)
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		if err := cm.Run(0, inputs, outputs); err != nil {
			log.Println("run failed:", err)
			http.Error(w, "run failed", http.StatusInternalServerError)
			return
		}
		out, err := litert.Read[float32](outputs[0])
		if err != nil {
			log.Println(err)
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		fmt.Fprintf(w, "%v", argmax(out))
	})

	http.Handle("/", http.FileServer(http.Dir("static")))
	log.Fatal(http.ListenAndServe(*addr, nil))
}
