package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"image"
	"image/color"
	"log"
	"math"
	"os"
	"os/signal"
	"sort"
	"sync"
	"time"

	"github.com/mattn/go-litert"

	"gocv.io/x/gocv"
)

var (
	video     = flag.String("camera", "0", "video capture source (device number or video file)")
	imagePath = flag.String("image", "", "path to image file; when set, writes output.png instead of using the camera")
	modelPath = flag.String("model", "face_detection_front.tflite", "path to model file")
	threshold = flag.Float64("threshold", 0.75, "face score threshold")
	minTile   = flag.Int("min-tile", 0, "smallest tile side scanned in -image mode; smaller finds smaller faces (e.g. 64 for crowd shots) at the cost of speed and false positives (0: half the image)")
	limit     = flag.Int("limit", 1000, "maximum number of faces")
)

type ssdResult struct {
	loc   []float32
	score []float32
	mat   gocv.Mat
}

// detector holds the compiled model and its buffers. The model has two
// outputs, the box regressors [1,N,16] and the classificators [1,N,1]; they
// are told apart by their last dimension since the order of the signature
// outputs is not guaranteed.
type detector struct {
	cm         *litert.CompiledModel
	inputs     []*litert.TensorBuffer
	outputs    []*litert.TensorBuffer
	input      litert.TensorType
	loc, score int // output indices
	numAnchors int
}

func newDetector(cm *litert.CompiledModel) (*detector, error) {
	input, err := cm.InputTensorType(0, 0)
	if err != nil {
		return nil, err
	}
	outTypes, err := cm.OutputTensorTypes(0, false)
	if err != nil {
		return nil, err
	}
	d := &detector{cm: cm, input: input, loc: -1, score: -1}
	for i, t := range outTypes {
		if len(t.Shape) != 3 {
			continue
		}
		switch t.Shape[2] {
		case 16:
			d.loc = i
			d.numAnchors = t.Shape[1]
		case 1:
			d.score = i
		}
	}
	if d.loc < 0 || d.score < 0 {
		return nil, errors.New("unexpected model outputs: not a BlazeFace model?")
	}
	if d.inputs, err = cm.CreateInputBuffers(0); err != nil {
		return nil, err
	}
	if d.outputs, err = cm.CreateOutputBuffers(0); err != nil {
		return nil, err
	}
	return d, nil
}

func (d *detector) Close() {
	for _, b := range d.inputs {
		b.Close()
	}
	for _, b := range d.outputs {
		b.Close()
	}
}

func fillInput(d *detector, frame gocv.Mat, wanted_width, wanted_height int) error {
	resized := gocv.NewMat()
	defer resized.Close()
	gocv.CvtColor(frame, &resized, gocv.ColorBGRToRGB)
	gocv.Resize(resized, &resized, image.Pt(wanted_width, wanted_height), 0, 0, gocv.InterpolationDefault)
	if d.input.ElementType == litert.ElementTypeFloat32 {
		resized.ConvertToWithParams(&resized, gocv.MatTypeCV32F, 1/127.5, -1)
		ff, err := resized.DataPtrFloat32()
		if err != nil {
			return err
		}
		return litert.Write(d.inputs[0], ff)
	}
	v, err := resized.DataPtrUint8()
	if err != nil {
		return err
	}
	return litert.Write(d.inputs[0], v)
}

// invoke runs the model and returns copies of the regressors and the
// classificators.
func (d *detector) invoke() (loc, score []float32, err error) {
	if err := d.cm.Run(0, d.inputs, d.outputs); err != nil {
		return nil, nil, err
	}
	if loc, err = litert.Read[float32](d.outputs[d.loc]); err != nil {
		return nil, nil, err
	}
	if score, err = litert.Read[float32](d.outputs[d.score]); err != nil {
		return nil, nil, err
	}
	return loc, score, nil
}

func detect(ctx context.Context, wg *sync.WaitGroup, resultChan chan<- *ssdResult, d *detector, wanted_width, wanted_height int, cam *gocv.VideoCapture) {
	defer wg.Done()
	defer close(resultChan)

	sig, err := d.cm.Signature(0)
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

		if err := fillInput(d, frame, wanted_width, wanted_height); err != nil {
			log.Println(err)
			frame.Close()
			return
		}
		// invoke returns copies, so the results outlive the next run.
		loc, score, err := d.invoke()
		if err != nil {
			log.Println("run failed:", err)
			frame.Close()
			return
		}

		resultChan <- &ssdResult{
			loc:   loc,
			score: score,
			mat:   frame,
		}
	}
}

type point struct {
	x, y float32
}

type face struct {
	x1, y1, x2, y2 float32
	score          float32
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

// calcOverlap returns the intersection over union of the two boxes, and the
// intersection over the smaller box, which catches cross-scale partial
// detections (an eye or a mouth found inside an already detected face).
func calcOverlap(f1, f2 face) (float32, float32) {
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
		return 0.0, 0.0
	}

	ixmin := max(xmin1, xmin2)
	iymin := max(ymin1, ymin2)
	ixmax := min(xmax1, xmax2)
	iymax := min(ymax1, ymax2)

	iarea := max(iymax-iymin, 0.0) * max(ixmax-ixmin, 0.0)

	return iarea / (area1 + area2 - iarea), iarea / min(area1, area2)
}

func omitFaces(faces []face) []face {
	var result []face

	sort.Slice(faces, func(i, j int) bool {
		return faces[i].score > faces[j].score
	})

	for _, f1 := range faces {
		ignore := false
		for _, f2 := range result {
			iou, iom := calcOverlap(f1, f2)
			if iou >= 0.3 || iom >= 0.6 {
				ignore = true
				break
			}
		}

		if !ignore {
			result = append(result, f1)
			if len(result) >= *limit {
				break
			}
		}
	}
	return result
}

// buildAnchors reproduces the anchor grid of the MediaPipe face detection
// models. Short-range models (face_detection_front/short_range/back) use two
// layers with 2 and 6 anchors per cell; full-range models use a single dense
// layer at stride 4 with one anchor per cell, recognizable by their anchor
// count.
func buildAnchors(wanted_width, wanted_height, numAnchors int) []point {
	strides := []int{wanted_width / 16, wanted_width / 8}
	anchors := []int{2, 6}
	if numAnchors == (wanted_width/4)*(wanted_height/4) {
		strides = []int{4}
		anchors = []int{1}
	}

	var vanchors []point
	for i := 0; i < len(strides); i++ {
		stride := strides[i]
		gridCols := (wanted_width + stride - 1) / stride
		gridRows := (wanted_height + stride - 1) / stride
		anchorNum := anchors[i]

		var anchor point
		for gridY := 0; gridY < gridRows; gridY++ {
			anchor.y = float32(stride) * (float32(gridY) + 0.5)
			for gridX := 0; gridX < gridCols; gridX++ {
				anchor.x = float32(stride) * (float32(gridX) + 0.5)
				for n := 0; n < anchorNum; n++ {
					vanchors = append(vanchors, anchor)
				}
			}
		}
	}
	return vanchors
}

func decodeFaces(loc, score []float32, vanchors []point, wanted_width, wanted_height, frameWidth, frameHeight int) []face {
	var faces []face
	for i := range vanchors {
		s := 1.0 / (1.0 + math.Exp(float64(-score[i])))

		if s < *threshold {
			continue
		}
		p := loc[i*16 : i*16+4]

		sx := p[0]
		sy := p[1]
		w := p[2]
		h := p[3]
		anchor := vanchors[i]
		cx := sx + float32(anchor.x)
		cy := sy + float32(anchor.y)
		cx /= float32(wanted_width)
		cy /= float32(wanted_height)
		w /= float32(wanted_width)
		h /= float32(wanted_height)

		faces = append(faces, face{
			x1:    (cx - w*0.5) * float32(frameWidth),
			y1:    (cy - h*0.5) * float32(frameHeight),
			x2:    (cx + w*0.5) * float32(frameWidth),
			y2:    (cy + h*0.5) * float32(frameHeight),
			score: float32(s),
		})
	}
	return faces
}

func drawFaces(mat *gocv.Mat, faces []face) {
	for _, face := range faces {
		gocv.Rectangle(mat, image.Rect(
			int(face.x1),
			int(face.y1),
			int(face.x2),
			int(face.y2),
		), color.RGBA{R: 255, G: 0, B: 0}, 2)
	}
}

func appendGrid(rects []image.Rectangle, width, height, side int) []image.Rectangle {
	step := side / 2
	for y := 0; ; y += step {
		if y+side > height {
			y = height - side
		}
		for x := 0; ; x += step {
			if x+side > width {
				x = width - side
			}
			rects = append(rects, image.Rect(x, y, x+side, y+side))
			if x >= width-side {
				break
			}
		}
		if y >= height-side {
			break
		}
	}
	return rects
}

// tileRects returns the whole frame plus a pyramid of square tiles with 50%
// overlap, halving the tile side per level down to the model input size.
// BlazeFace works on a small input and only finds faces that fill a good
// part of it, so tiny faces in a large photo are only detected once a tile
// around them is small enough.
func tileRects(width, height, minSide int) []image.Rectangle {
	rects := []image.Rectangle{image.Rect(0, 0, width, height)}
	side := width
	if height < side {
		side = height
	}
	for side > minSide {
		side /= 2
		if side < minSide {
			side = minSide
		}
		rects = appendGrid(rects, width, height, side)
	}
	return rects
}

func runImage(d *detector, image_path string) {
	frame := gocv.IMRead(image_path, gocv.IMReadColor)
	if frame.Empty() {
		log.Fatalf("cannot read image: %v", image_path)
	}
	defer frame.Close()

	// NHWC
	wanted_height := d.input.Shape[1]
	wanted_width := d.input.Shape[2]
	vanchors := buildAnchors(wanted_width, wanted_height, d.numAnchors)

	size := frame.Size()
	minSide := *minTile
	if minSide <= 0 {
		// One level of half-size tiles by default: scanning further down
		// finds smaller faces but makes the front-camera model produce
		// false positives on face-like texture.
		minSide = size[0]
		if size[1] < minSide {
			minSide = size[1]
		}
		minSide /= 2
	}

	var faces []face
	for _, rect := range tileRects(size[1], size[0], minSide) {
		region := frame.Region(rect)
		err := fillInput(d, region, wanted_width, wanted_height)
		region.Close()
		if err != nil {
			log.Fatal(err)
		}
		loc, score, err := d.invoke()
		if err != nil {
			log.Fatal("run failed: ", err)
		}

		for _, f := range decodeFaces(
			loc,
			score,
			vanchors,
			wanted_width, wanted_height, rect.Dx(), rect.Dy()) {
			f.x1 += float32(rect.Min.X)
			f.y1 += float32(rect.Min.Y)
			f.x2 += float32(rect.Min.X)
			f.y2 += float32(rect.Min.Y)
			faces = append(faces, f)
		}
	}
	faces = omitFaces(faces)

	for _, face := range faces {
		fmt.Printf("face score=%f x1=%.1f y1=%.1f x2=%.1f y2=%.1f\n",
			face.score, face.x1, face.y1, face.x2, face.y2)
	}

	drawFaces(&frame, faces)
	if !gocv.IMWrite("output.png", frame) {
		log.Fatal("cannot write output.png")
	}
}

func runVideo(d *detector, video string) {
	window := gocv.NewWindow("BlazeFace")
	defer window.Close()

	cam, err := gocv.OpenVideoCapture(video)
	if err != nil {
		log.Fatal("failed reading cam", err)
	}
	defer cam.Close()

	window.ResizeWindow(
		int(cam.Get(gocv.VideoCaptureFrameWidth)),
		int(cam.Get(gocv.VideoCaptureFrameHeight)),
	)

	ctx, cancel := context.WithCancel(context.Background())

	// NHWC
	wanted_height := d.input.Shape[1]
	wanted_width := d.input.Shape[2]

	var wg sync.WaitGroup
	wg.Add(1)

	// Start up the background capture
	resultChan := make(chan *ssdResult, 1)
	go detect(ctx, &wg, resultChan, d, wanted_width, wanted_height, cam)

	sc := make(chan os.Signal, 1)
	defer close(sc)
	signal.Notify(sc, os.Interrupt)
	go func() {
		<-sc
		cancel()
	}()

	vanchors := buildAnchors(wanted_width, wanted_height, d.numAnchors)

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

		size := result.mat.Size()
		faces := omitFaces(decodeFaces(result.loc, result.score, vanchors, wanted_width, wanted_height, size[1], size[0]))
		drawFaces(&result.mat, faces)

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
			window.SetWindowTitle(fmt.Sprintf("BlazeFace | FPS: %d", frames))
			frames = 0
		default:
		}
	}

	cancel()
	for {
		if result, ok := <-resultChan; ok {
			result.mat.Close()
		} else {
			break
		}
	}
	wg.Wait()
}

func main() {
	flag.Parse()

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
	options.SetHardwareAccelerators(litert.AcceleratorCPU)
	options.SetCPUOptions(litert.CPUOptions{NumThreads: 4})

	cm, err := litert.NewCompiledModel(env, model, options)
	if err != nil {
		log.Println("cannot compile model:", err)
		return
	}
	defer cm.Close()

	d, err := newDetector(cm)
	if err != nil {
		log.Println(err)
		return
	}
	defer d.Close()

	if *imagePath != "" {
		runImage(d, *imagePath)
	} else {
		runVideo(d, *video)
	}
}
