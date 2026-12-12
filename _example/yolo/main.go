package main

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"image"
	"log"
	"math"
	"os"
	"os/signal"
	"sort"
	"sync"
	"time"

	"github.com/mattn/go-litert"
	"golang.org/x/image/colornames"

	"gocv.io/x/gocv"
)

var (
	video     = flag.String("camera", "0", "video cature")
	modelPath = flag.String("model", "yolov3-tiny.tflite", "path to model file")
	labelPath = flag.String("label", "coco_labels.txt", "path to label file")
	// go-tflite could run this example on an Edge TPU through its delegate.
	// LiteRT has no Edge TPU support, so pick a LiteRT accelerator instead.
	accelerator = flag.String("accelerator", "cpu", "hardware accelerator: cpu, gpu or npu (gpu and npu fall back to cpu)")
)

// headData holds one YOLO output head, dequantized to float32.
type headData struct {
	loc   []float32
	shape []int
}

type ssdResult struct {
	heads []headData
	mat   gocv.Mat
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

func min(a, b float32) float32 {
	if a < b {
		return a
	}
	return b
}

func max(a, b float32) float32 {
	if a > b {
		return a
	}
	return b
}

func calcIntersectionOverUnion(f1, f2 item) float32 {
	xmin1 := min(f1.x1, f1.x2)
	ymin1 := min(f1.y1, f1.y2)
	xmax1 := max(f1.x1, f1.x2)
	ymax1 := max(f1.y1, f1.y2)
	xmin2 := min(f2.x1, f2.x2)
	ymin2 := min(f2.y1, f2.y2)
	xmax2 := max(f2.x1, f2.x2)
	ymax2 := max(f2.y1, f2.y2)

	area1 := (ymax1 - ymin1) * (xmax1 - xmin1)
	area2 := (ymax2 - ymin2) * (xmax2 - xmin2)
	if area1 <= 0 || area2 <= 0 {
		return 0.0
	}

	ixmin := max(xmin1, xmin2)
	iymin := max(ymin1, ymin2)
	ixmax := min(xmax1, xmax2)
	iymax := min(ymax1, ymax2)

	iarea := max(iymax-iymin, 0.0) * max(ixmax-ixmin, 0.0)

	return iarea / (area1 + area2 - iarea)
}

func omitItems(items []item) []item {
	var result []item

	sort.Slice(items, func(i, j int) bool {
		return items[i].score > items[j].score
	})

	for _, f1 := range items {
		ignore := false
		for _, f2 := range result {
			iou := calcIntersectionOverUnion(f1, f2)
			if iou >= 0.3 {
				ignore = true
				break
			}
		}

		if !ignore {
			result = append(result, f1)
			if len(result) >= 20 {
				break
			}
		}
	}
	return result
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
			resized.ConvertToWithParams(&resized, gocv.MatTypeCV32F, 1.0/255, 0)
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

		var heads []headData
		for t, output := range outputs {
			tt, err := output.TensorType()
			if err != nil {
				log.Println(err)
				continue
			}
			if len(tt.Shape) < 3 {
				continue
			}
			var loc []float32
			switch tt.ElementType {
			case litert.ElementTypeUInt8:
				scale, zeroPoint := float32(1), int64(0)
				if q := sig.Outputs[t].Quantization; q != nil {
					if q.Scale != 0 {
						scale = q.Scale
					}
					zeroPoint = q.ZeroPoint
				}
				f, err := litert.Read[uint8](output)
				if err != nil {
					log.Println(err)
					continue
				}
				loc = make([]float32, len(f))
				for i, v := range f {
					loc[i] = scale * float32(int64(v)-zeroPoint)
				}
			case litert.ElementTypeFloat32:
				// Read returns a copy.
				if loc, err = litert.Read[float32](output); err != nil {
					log.Println(err)
					continue
				}
			}
			if loc != nil {
				heads = append(heads, headData{loc: loc, shape: tt.Shape})
			}
		}
		resultChan <- &ssdResult{
			heads: heads,
			mat:   frame,
		}
	}
}

type item struct {
	x1, y1, x2, y2 float32
	score          float32
	class          int
}

// Anchor sizes in model input pixels: 9 for full YOLOv3 (3 heads), 6 for
// YOLOv3-tiny (2 heads). Each head uses a group of 3, coarse heads first.
var anchors = []float32{
	10, 13,
	16, 30,
	33, 23,
	30, 61,
	62, 45,
	59, 119,
	116, 90,
	156, 198,
	373, 326,
}

var anchorsTiny = []float32{
	10, 14,
	23, 27,
	37, 58,
	81, 82,
	135, 169,
	344, 319,
}

func sigmoid(v float32) float32 {
	return float32(1 / (1 + math.Exp(float64(-v))))
}

// decodedHeads reports whether the model outputs already-decoded boxes, as
// YOLOv4 models converted with hunglc007/tensorflow-yolov4-tflite do: one
// [1,N,4] tensor of (cx,cy,w,h) in model input pixels and one [1,N,classes]
// tensor of per-class scores.
func decodedHeads(heads []headData) (*headData, *headData, bool) {
	if len(heads) != 2 {
		return nil, nil, false
	}
	b, s := &heads[0], &heads[1]
	if len(b.shape) != 3 || len(s.shape) != 3 {
		return nil, nil, false
	}
	if b.shape[2] != 4 {
		b, s = s, b
	}
	if b.shape[2] != 4 || s.shape[2] <= 4 || b.shape[1] != s.shape[1] {
		return nil, nil, false
	}
	return b, s, true
}

func argmax(f []float32) int {
	r, m := 0, f[0]
	for i, v := range f {
		if v > m {
			m = v
			r = i
		}
	}
	return r
}

func main() {
	flag.Parse()

	labels, err := loadLabels(*labelPath)
	if err != nil {
		log.Fatal(err)
	}
	_ = labels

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

	var accel litert.Accelerator
	switch *accelerator {
	case "cpu":
		accel = litert.AcceleratorCPU
	case "gpu":
		accel = litert.AcceleratorGPU | litert.AcceleratorCPU
	case "npu":
		accel = litert.AcceleratorNPU | litert.AcceleratorCPU
	default:
		log.Printf("unknown accelerator: %q", *accelerator)
		return
	}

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
	options.SetHardwareAccelerators(accel)
	options.SetCPUOptions(litert.CPUOptions{NumThreads: 4})

	cm, err := litert.NewCompiledModel(env, model, options)
	if err != nil && accel != litert.AcceleratorCPU {
		// The accelerator library is not available (or cannot run this
		// model): fall back to the CPU.
		log.Printf("cannot compile model for %s, falling back to CPU: %v", *accelerator, err)
		options.SetHardwareAccelerators(litert.AcceleratorCPU)
		cm, err = litert.NewCompiledModel(env, model, options)
	}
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

		const scoreThreshold = 0.3

		var items []item
		size := result.mat.Size()
		if b, s, ok := decodedHeads(result.heads); ok {
			classes := s.shape[2]
			scaleX := float32(size[1]) / float32(wanted_width)
			scaleY := float32(size[0]) / float32(wanted_height)
			for i := 0; i < b.shape[1]; i++ {
				sc := s.loc[i*classes : (i+1)*classes]
				class := argmax(sc)
				score := sc[class]
				if score < scoreThreshold {
					continue
				}
				cx := b.loc[i*4+0] * scaleX
				cy := b.loc[i*4+1] * scaleY
				w := b.loc[i*4+2] * scaleX
				h := b.loc[i*4+3] * scaleY
				items = append(items, item{
					x1:    cx - w/2,
					y1:    cy - h/2,
					x2:    cx + w/2,
					y2:    cy + h/2,
					score: score,
					class: class,
				})
			}
		}
		anchorList := anchors
		if len(result.heads) == 2 {
			anchorList = anchorsTiny
		}
		for hi, head := range result.heads {
			shape := head.shape
			loc := head.loc
			if len(shape) < 4 {
				continue
			}

			// Heads come as either [1,h,w,anchors,5+classes] or with the
			// anchors folded into the channel dimension.
			var anc, per int
			if len(shape) == 5 {
				anc, per = shape[3], shape[4]
			} else if shape[3]%3 == 0 {
				anc, per = 3, shape[3]/3
			} else {
				anc, per = 1, shape[3]
			}

			// Coarse heads use the large anchors at the end of the list.
			maskStart := (len(result.heads) - 1 - hi) * 3
			if (maskStart+anc)*2 > len(anchorList) {
				maskStart = 0
			}

			gridH, gridW := shape[1], shape[2]
			strideX := float32(size[1]) / float32(gridW)
			strideY := float32(size[0]) / float32(gridH)
			scaleX := float32(size[1]) / float32(wanted_width)
			scaleY := float32(size[0]) / float32(wanted_height)
			for i := 0; i < gridH; i++ {
				for j := 0; j < gridW; j++ {
					for k := 0; k < anc; k++ {
						idx := ((i*gridW+j)*anc + k) * per
						objectness := sigmoid(loc[idx+4])
						if objectness < scoreThreshold {
							continue
						}
						class := argmax(loc[idx+5 : idx+per])
						score := objectness * sigmoid(loc[idx+5+class])
						if score < scoreThreshold {
							continue
						}
						// bx = (sigmoid(tx)+cell)*stride, w = anchor*exp(tw),
						// with anchors given in model input pixels.
						cx := (float32(j) + sigmoid(loc[idx+0])) * strideX
						cy := (float32(i) + sigmoid(loc[idx+1])) * strideY
						w := anchorList[(maskStart+k)*2+0] * float32(math.Exp(float64(loc[idx+2]))) * scaleX
						h := anchorList[(maskStart+k)*2+1] * float32(math.Exp(float64(loc[idx+3]))) * scaleY
						items = append(items, item{
							x1:    cx - w/2,
							y1:    cy - h/2,
							x2:    cx + w/2,
							y2:    cy + h/2,
							score: score,
							class: class,
						})
					}
				}
			}
		}

		items = omitItems(items)
		for i, item := range items {
			ci := item.class % len(colornames.Names)
			c := colornames.Map[colornames.Names[ci]]
			gocv.Rectangle(&result.mat, image.Rect(
				int(item.x1),
				int(item.y1),
				int(item.x2),
				int(item.y2),
			), c, 2)
			label := "unknown"
			if item.class < len(labels) {
				label = labels[item.class]
			}
			text := fmt.Sprintf("%d %s", i, label)
			gocv.PutText(&result.mat, text, image.Pt(
				int(item.x1),
				int(item.y1),
			), gocv.FontHersheySimplex, 0.5, c, 1)
		}

		window.IMShow(result.mat)
		result.mat.Close()

		k := window.WaitKey(1)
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
