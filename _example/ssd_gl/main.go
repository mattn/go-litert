package main

import (
	"bufio"
	"context"
	"errors"
	"flag"
	"fmt"
	"image"
	"log"
	"os"
	"os/signal"
	"sort"
	"sync"
	"time"

	"github.com/mattn/go-litert"

	"gocv.io/x/gocv"
	"golang.org/x/image/colornames"
)

var (
	video     = flag.String("camera", "0", "video cature")
	modelPath = flag.String("model", "detect.tflite", "path to model file")
	labelPath = flag.String("label", "labelmap.txt", "path to label file")
)

type ssdResult struct {
	loc   [][4]float32
	clazz []float32
	score []float32
	mat   gocv.Mat
}

type ssdClass struct {
	loc   [4]float32
	score float64
	index int
}

func loadLabels(filename string) ([]string, error) {
	labels := []string{}
	f, err := os.Open(filename)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		labels = append(labels, scanner.Text())
	}
	return labels, nil
}

func detect(ctx context.Context, wg *sync.WaitGroup, resultChan chan<- *ssdResult, cm *litert.CompiledModel, inputs, outputs []*litert.TensorBuffer, inputType litert.ElementType, wanted_width, wanted_height int, cam *gocv.VideoCapture) {
	defer wg.Done()
	defer close(resultChan)

	sig, err := cm.Signature(0)
	if err != nil {
		log.Println(err)
		return
	}
	in := sig.Inputs[0]
	if q := in.Quantization; q != nil {
		log.Printf("width: %v, height: %v, type: %v, scale: %v, zeropoint: %v", wanted_width, wanted_height, in.Type.ElementType, q.Scale, q.ZeroPoint)
	} else {
		log.Printf("width: %v, height: %v, type: %v", wanted_width, wanted_height, in.Type.ElementType)
	}
	log.Printf("input tensor count: %v, output tensor count: %v", len(sig.Inputs), len(sig.Outputs))
	if len(outputs) < 4 {
		log.Printf("the model has %d outputs but SSD needs 4", len(outputs))
		return
	}

	for {
		select {
		case <-ctx.Done():
			return
		default:
		}

		if len(resultChan) == cap(resultChan) {
			continue
		}

		frame := gocv.NewMat()
		if ok := cam.Read(&frame); !ok {
			frame.Close()
			break
		}

		resized := gocv.NewMat()
		gocv.CvtColor(frame, &resized, gocv.ColorBGRToRGB)
		gocv.Resize(resized, &resized, image.Pt(wanted_width, wanted_height), 0, 0, gocv.InterpolationDefault)
		var err error
		if inputType == litert.ElementTypeFloat32 {
			resized.ConvertToWithParams(&resized, gocv.MatTypeCV32F, 1/127.5, -1)
			var ff []float32
			if ff, err = resized.DataPtrFloat32(); err == nil {
				err = litert.Write(inputs[0], ff)
			}
		} else {
			var v []uint8
			if v, err = resized.DataPtrUint8(); err == nil {
				err = litert.Write(inputs[0], v)
			}
		}
		resized.Close()
		if err != nil {
			log.Println(err)
			frame.Close()
			return
		}
		if err := cm.Run(0, inputs, outputs); err != nil {
			log.Println("run failed:", err)
			frame.Close()
			return
		}

		// Read returns fresh copies every frame: the slices sent over
		// resultChan must not be overwritten while the display loop is
		// still reading them.
		locs, err1 := litert.Read[float32](outputs[0])
		clazz, err2 := litert.Read[float32](outputs[1])
		score, err3 := litert.Read[float32](outputs[2])
		nums, err4 := litert.Read[float32](outputs[3])
		if err := errors.Join(err1, err2, err3, err4); err != nil {
			log.Println(err)
			frame.Close()
			return
		}
		num := min(int(nums[0]), len(clazz), len(score), len(locs)/4)
		loc := make([][4]float32, num)
		for i := range loc {
			copy(loc[i][:], locs[i*4:])
		}

		resultChan <- &ssdResult{
			loc:   loc,
			clazz: clazz[:num],
			score: score[:num],
			mat:   frame,
		}
	}
}

func main() {
	flag.Parse()

	labels, err := loadLabels(*labelPath)
	if err != nil {
		log.Fatal(err)
	}

	// Setup Pixel window
	window := gocv.NewWindow("Webcam Window")
	defer window.Close()

	ctx, cancel := context.WithCancel(context.Background())

	cam, err := gocv.OpenVideoCapture(*video)
	if err != nil {
		log.Printf("cannot open camera: %v", err)
		return
	}
	defer cam.Close()

	window.ResizeWindow(
		int(cam.Get(gocv.VideoCaptureFrameWidth)),
		int(cam.Get(gocv.VideoCaptureFrameHeight)),
	)

	env, err := litert.NewEnvironment()
	if err != nil {
		log.Println(err)
		return
	}
	defer env.Close()

	model, err := litert.NewModelFromFile(env, *modelPath)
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
	// go-tflite used the OpenGL ES GPU delegate here. LiteRT picks its GPU
	// accelerator (OpenCL/OpenGL/WebGPU, whichever is available) through the
	// hardware accelerator flags. Ops the GPU cannot run fall back to the CPU.
	options.SetHardwareAccelerators(litert.AcceleratorGPU | litert.AcceleratorCPU)
	options.SetCPUOptions(litert.CPUOptions{NumThreads: 4})

	cm, err := litert.NewCompiledModel(env, model, options)
	if err != nil {
		// The GPU accelerator library is not available (or cannot run this
		// model): fall back to the CPU.
		log.Println("cannot compile model for GPU, falling back to CPU:", err)
		options.SetHardwareAccelerators(litert.AcceleratorCPU)
		cm, err = litert.NewCompiledModel(env, model, options)
	}
	if err != nil {
		log.Println("cannot compile model:", err)
		return
	}
	defer cm.Close()
	if ok, err := cm.IsFullyAccelerated(); err == nil {
		log.Printf("fully accelerated: %v", ok)
	}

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

	inputType, err := cm.InputTensorType(0, 0)
	if err != nil {
		log.Println(err)
		return
	}
	// NHWC
	wanted_height := inputType.Shape[1]
	wanted_width := inputType.Shape[2]

	var wg sync.WaitGroup
	wg.Add(1)

	// Start up the background capture
	resultChan := make(chan *ssdResult, 1)
	go detect(ctx, &wg, resultChan, cm, inputs, outputs, inputType.ElementType, wanted_width, wanted_height, cam)

	sc := make(chan os.Signal, 1)
	defer close(sc)
	signal.Notify(sc, os.Interrupt)
	go func() {
		<-sc
		cancel()
	}()

	// Some local vars to calculate frame rate
	var (
		frames = 0
		second = time.Tick(time.Second)
	)

	for {
		// Run inference if we have a new frame to read
		result, ok := <-resultChan
		if !ok {
			break
		}

		classes := make([]ssdClass, 0, len(result.clazz))
		var i int
		for i = 0; i < len(result.clazz); i++ {
			score := float64(result.score[i])
			if score < 0.6 {
				continue
			}
			classes = append(classes, ssdClass{loc: result.loc[i], score: score, index: int(result.clazz[i]) + 1})
		}
		sort.Slice(classes, func(i, j int) bool {
			return classes[i].score > classes[j].score
		})
		if len(classes) > 5 {
			classes = classes[:5]
		}

		size := result.mat.Size()
		for i, class := range classes {
			label := "unknown"
			if class.index < len(labels) {
				label = labels[class.index]
			}
			c := colornames.Map[colornames.Names[class.index%len(colornames.Names)]]
			gocv.Rectangle(&result.mat, image.Rect(
				int(float32(size[1])*class.loc[1]),
				int(float32(size[0])*class.loc[0]),
				int(float32(size[1])*class.loc[3]),
				int(float32(size[0])*class.loc[2]),
			), c, 2)
			text := fmt.Sprintf("%d %.5f %s", i, class.score, label)
			gocv.PutText(&result.mat, text, image.Pt(
				int(float32(size[1])*class.loc[1]),
				int(float32(size[0])*class.loc[0]),
			), gocv.FontHersheySimplex, 1.2, c, 1)
		}

		window.IMShow(result.mat)
		result.mat.Close()

		k := window.WaitKey(10)
		if k == 0x1b {
			break
		}
		if window.GetWindowProperty(gocv.WindowPropertyVisible) == 0 {
			break
		}

		// calculate frame rate
		frames++
		select {
		case <-second:
			window.SetWindowTitle(fmt.Sprintf("SSD | FPS: %d", frames))
			frames = 0
		default:
		}
	}

	cancel()
	wg.Wait()
}
