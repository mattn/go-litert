// Command weights_cache compiles a model several times and shares the packed
// XNNPACK weights between the compiled models through a weight cache file.
package main

import (
	"bufio"
	"flag"
	"fmt"
	"log"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/mattn/go-litert"
)

// rss returns the resident set size of the process in bytes, or 0 when
// /proc is not available.
func rss() int64 {
	f, err := os.Open("/proc/self/status")
	if err != nil {
		return 0
	}
	defer f.Close()
	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		fields := strings.Fields(scanner.Text())
		if len(fields) >= 2 && fields[0] == "VmRSS:" {
			kb, err := strconv.ParseInt(fields[1], 10, 64)
			if err != nil {
				return 0
			}
			return kb * 1024
		}
	}
	return 0
}

func main() {
	var model_path, cache_path string
	var n int
	var share bool
	flag.StringVar(&model_path, "model", "../label_image/mobilenet_quant_v1_224.tflite", "path to model file")
	flag.IntVar(&n, "n", 4, "number of compiled models")
	flag.BoolVar(&share, "share", true, "share packed weights between the compiled models")
	flag.StringVar(&cache_path, "cache", "", "path to the weight cache file (default: a temporary file)")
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

	// XNNPACK packs the weights into the cache file when the first model is
	// compiled; the following ones map the same file instead of packing
	// their own copy.
	if share && cache_path == "" {
		dir, err := os.MkdirTemp("", "weights_cache")
		if err != nil {
			log.Fatal(err)
		}
		defer os.RemoveAll(dir)
		cache_path = filepath.Join(dir, "weights.cache")
	}
	cpu := litert.CPUOptions{NumThreads: 1}
	if share {
		cpu.WeightCacheFilePath = cache_path
	}

	before := rss()
	start := time.Now()

	type instance struct {
		cm      *litert.CompiledModel
		inputs  []*litert.TensorBuffer
		outputs []*litert.TensorBuffer
	}
	instances := make([]instance, n)
	for i := range instances {
		opts, err := litert.NewOptions()
		if err != nil {
			log.Fatal(err)
		}
		defer opts.Close()
		if err := opts.SetHardwareAccelerators(litert.AcceleratorCPU); err != nil {
			log.Fatal(err)
		}
		if err := opts.SetCPUOptions(cpu); err != nil {
			log.Fatal(err)
		}

		cm, err := litert.NewCompiledModel(env, model, opts)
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
		instances[i] = instance{cm: cm, inputs: inputs, outputs: outputs}
	}

	fmt.Printf("created %d compiled models in %v (share=%v)\n", n, time.Since(start), share)
	if before > 0 {
		fmt.Printf("resident set size: %.1f MB -> %.1f MB\n",
			float64(before)/1024/1024, float64(rss())/1024/1024)
	}

	// Run all compiled models in parallel to show they work concurrently.
	start = time.Now()
	var wg sync.WaitGroup
	for _, inst := range instances {
		wg.Add(1)
		go func(inst instance) {
			defer wg.Done()
			if err := inst.cm.Run(0, inst.inputs, inst.outputs); err != nil {
				log.Println("run failed:", err)
			}
		}(inst)
	}
	wg.Wait()
	fmt.Printf("ran %d invocations in parallel in %v\n", n, time.Since(start))
}
