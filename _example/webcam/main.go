package main

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"flag"
	"fmt"
	"image"
	"image/color"
	_ "image/png"
	"log"
	"os"
	"os/signal"
	"sort"
	"sync"
	"time"

	"github.com/mattn/go-litert"
	"golang.org/x/image/colornames"

	"github.com/faiface/pixel"
	"github.com/faiface/pixel/imdraw"
	"github.com/faiface/pixel/pixelgl"
	"github.com/faiface/pixel/text"
	"github.com/nfnt/resize"
	"gocv.io/x/gocv"
	"golang.org/x/image/font/basicfont"
)

var (
	video     = flag.String("camera", "0", "video cature")
	modelPath = flag.String("model", "mobilenet_quant_v1_224.tflite", "path to model file")
	labelPath = flag.String("label", "labels.txt", "path to label file")
)

type result interface {
	Image() image.Image
}

type quantUInt8Result struct {
	output []byte
	img    image.Image
}

func (r *quantUInt8Result) Image() image.Image {
	return r.img
}

type quantFloat32Result struct {
	output []float32
	img    image.Image
}

func (r *quantFloat32Result) Image() image.Image {
	return r.img
}

type ssdResult struct {
	loc   [][4]float32
	clazz []float32
	score []float32
	img   image.Image
}

func (r *ssdResult) Image() image.Image {
	return r.img
}

type quantClass struct {
	score float64
	index int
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

func capture(wg *sync.WaitGroup, frameChan chan image.Image, ctx context.Context, cam *gocv.VideoCapture, win *pixelgl.Window) {
	defer wg.Done()
	defer close(frameChan)
	defer cam.Close()

	frame := gocv.NewMat()
	defer frame.Close()

	for {
		select {
		case <-ctx.Done():
			return
		default:
		}
		if len(frameChan) == cap(frameChan) {
			continue
		}

		if ok := cam.Read(&frame); !ok {
			break
		}

		// Encode Mat as a bmp (uncompressed)
		buf, err := gocv.IMEncode(".png", frame)
		if err != nil {
			log.Printf("Error encoding frame: %v", err)
			return
		}

		// Push the frame to the channel
		img, _, err := image.Decode(bytes.NewReader(buf.GetBytes()))
		buf.Close()
		if err != nil {
			continue
		}
		bounds := img.Bounds()
		height := 500 * bounds.Dy() / bounds.Dx()
		if height != int(win.Bounds().H()) {
			win.SetBounds(pixel.R(0, 0, 500, float64(height)))
		}
		frameChan <- resize.Resize(500, uint(height), img, resize.NearestNeighbor)
	}
}

func maxFloat32(f []float32) (int, float32) {
	mi := 0
	mf := float32(0)
	for i := 1; i < len(f); i++ {
		if mf < f[i] {
			mi = i
			mf = f[i]
		}
	}
	return mi, mf
}

func run() {
	labels, err := loadLabels(*labelPath)
	if err != nil {
		log.Fatal(err)
	}

	// Setup Pixel window
	cfg := pixelgl.WindowConfig{
		Title:  "webcam",
		Bounds: pixel.R(0, 0, 500, 500),
		VSync:  true,
	}
	win, err := pixelgl.NewWindow(cfg)
	if err != nil {
		log.Println(err)
		return
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var wg sync.WaitGroup
	wg.Add(2)

	cam, err := gocv.OpenVideoCapture(*video)
	if err != nil {
		log.Printf("cannot open camera: %v", err)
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
	options.SetHardwareAccelerators(litert.AcceleratorCPU)
	options.SetCPUOptions(litert.CPUOptions{NumThreads: 4})

	cm, err := litert.NewCompiledModel(env, model, options)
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
	wanted_channels := inputType.Shape[3]

	// Start up the background capture
	frameChan := make(chan image.Image, 1)
	resultChan := make(chan result)
	go capture(&wg, frameChan, ctx, cam, win)
	go detect(&wg, resultChan, frameChan, ctx, cm, inputs, outputs, inputType.ElementType, wanted_width, wanted_height, wanted_channels)

	// Setup Pixel requirements for drawing boxes and labels
	atlas := text.NewAtlas(basicfont.Face7x13, text.ASCII)
	imd := imdraw.New(nil)

	sc := make(chan os.Signal, 1)
	signal.Notify(sc, os.Interrupt)
	go func() {
		<-sc
		win.Destroy()
	}()

	// Some local vars to calculate frame rate
	var (
		frames = 0
		second = time.Tick(time.Second)
	)

	for !win.Closed() {
		// Run inference if we have a new frame to read
		resulti, ok := <-resultChan
		if !ok {
			break
		}

		pic := pixel.PictureDataFromImage(resulti.Image())
		bounds := pic.Bounds()
		sprite := pixel.NewSprite(pic, bounds)

		win.Clear(colornames.Black)
		mat := pixel.IM
		mat = mat.Moved(win.Bounds().Center())
		sprite.Draw(win, mat)

		switch t := resulti.(type) {
		case *ssdResult:
			classes := make([]ssdClass, 0, len(t.clazz))
			var i int
			for i = 0; i < len(t.clazz); i++ {
				idx := int(t.clazz[i] + 1)
				score := float64(t.score[i])
				if score < 0.6 {
					continue
				}
				classes = append(classes, ssdClass{loc: t.loc[i], score: score, index: idx})
			}
			sort.Slice(classes, func(i, j int) bool {
				return classes[i].score > classes[j].score
			})

			if len(classes) > 5 {
				classes = classes[:5]
			}
			imd.Clear()
			size := t.img.Bounds()
			for i, class := range classes {
				label := "unknown"
				if class.index < len(labels) {
					label = labels[class.index]
				}
				imd.Color = colornames.Map[colornames.Names[class.index%len(colornames.Names)]]
				pos := pixel.V(float64(size.Dx())*float64(class.loc[1]), float64(size.Dy())*float64(1-class.loc[0]))
				imd.Push(pos)
				imd.Push(pixel.V(float64(size.Dx())*float64(class.loc[3]), float64(size.Dy())*float64(1-class.loc[0])))
				imd.Push(pixel.V(float64(size.Dx())*float64(class.loc[3]), float64(size.Dy())*float64(1-class.loc[2])))
				imd.Push(pixel.V(float64(size.Dx())*float64(class.loc[1]), float64(size.Dy())*float64(1-class.loc[2])))
				imd.Push(pos)
				imd.Line(1)
				txt := text.New(pos, atlas)
				txt.Color = imd.Color
				txt.WriteString(fmt.Sprintf("%d %.5f %s\n", i, class.score, label))
				txt.Draw(win, pixel.IM.Scaled(txt.Orig, 1))
			}
			imd.Draw(win)
		case *quantFloat32Result:
			b := t.output
			classes := make([]quantClass, 0, len(b))
			var i int
			for i = 0; i < len(b); i++ {
				score := float64(b[i])
				if score < 0.1 {
					continue
				}
				classes = append(classes, quantClass{score: score, index: i})
			}
			sort.Slice(classes, func(i, j int) bool {
				return classes[i].score > classes[j].score
			})

			if len(classes) > 5 {
				classes = classes[:5]
			}
			h := win.Bounds().H()
			for i, class := range classes {
				label := "unknown"
				if class.index < len(labels) {
					label = labels[class.index]
				}
				s := fmt.Sprintf("%d %.5f %s\n", i, class.score, label)
				txt := text.New(pixel.V(10.0, h-10-float64(10*i)), atlas)
				txt.Color = color.White
				txt.WriteString(s)
				txt.Draw(win, pixel.IM.Scaled(txt.Orig, 1))
			}
		case *quantUInt8Result:
			b := t.output
			classes := make([]quantClass, 0, len(b))
			var i int
			for i = 0; i < len(b); i++ {
				score := float64(b[i]) / 255.0
				if score < 0.2 {
					continue
				}
				classes = append(classes, quantClass{score: score, index: i})
			}
			sort.Slice(classes, func(i, j int) bool {
				return classes[i].score > classes[j].score
			})

			if len(classes) > 5 {
				classes = classes[:5]
			}
			h := win.Bounds().H()
			for i, class := range classes {
				label := "unknown"
				if class.index < len(labels) {
					label = labels[class.index]
				}
				s := fmt.Sprintf("%d %.5f %s\n", i, class.score, label)
				txt := text.New(pixel.V(10.0, h-10-float64(10*i)), atlas)
				txt.Color = color.White
				txt.WriteString(s)
				txt.Draw(win, pixel.IM.Scaled(txt.Orig, 1))
			}
		}

		win.Update()

		// calculate frame rate
		frames++
		select {
		case <-second:
			win.SetTitle(fmt.Sprintf("%s | FPS: %d", cfg.Title, frames))
			frames = 0
		default:
		}
	}

	cancel()
	for {
		if _, ok := <-resultChan; !ok {
			break
		}
	}
	wg.Wait()
}

func detect(wg *sync.WaitGroup, resultChan chan<- result, frameChan <-chan image.Image, ctx context.Context, cm *litert.CompiledModel, inputs, outputs []*litert.TensorBuffer, inputType litert.ElementType, wanted_width, wanted_height, wanted_channels int) {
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
	bb := make([]byte, wanted_width*wanted_height*wanted_channels)
	ff := make([]float32, wanted_width*wanted_height*wanted_channels)

	for {
		select {
		case <-ctx.Done():
			return
		case img, ok := <-frameChan:
			if !ok {
				return
			}
			resized := resize.Resize(uint(wanted_width), uint(wanted_height), img, resize.NearestNeighbor)
			var err error
			if inputType == litert.ElementTypeFloat32 {
				for y := 0; y < wanted_height; y++ {
					for x := 0; x < wanted_width; x++ {
						r, g, b, _ := resized.At(x, y).RGBA()
						ff[(y*wanted_width+x)*3+0] = (float32(r>>8) - 127.5) / 127.5
						ff[(y*wanted_width+x)*3+1] = (float32(g>>8) - 127.5) / 127.5
						ff[(y*wanted_width+x)*3+2] = (float32(b>>8) - 127.5) / 127.5
					}
				}
				err = litert.Write(inputs[0], ff)
			} else {
				for y := 0; y < wanted_height; y++ {
					for x := 0; x < wanted_width; x++ {
						r, g, b, _ := resized.At(x, y).RGBA()
						bb[(y*wanted_width+x)*3+0] = byte(r >> 8)
						bb[(y*wanted_width+x)*3+1] = byte(g >> 8)
						bb[(y*wanted_width+x)*3+2] = byte(b >> 8)
					}
				}
				err = litert.Write(inputs[0], bb)
			}
			if err != nil {
				log.Println(err)
				return
			}
			if err := cm.Run(0, inputs, outputs); err != nil {
				log.Println("run failed:", err)
				return
			}

			output := outputs[0]
			outputType, err := output.TensorType()
			if err != nil {
				log.Println(err)
				return
			}
			if outputType.ElementType == litert.ElementTypeFloat32 {
				if len(outputs) == 4 {
					locs, err1 := litert.Read[float32](outputs[0])
					clazz, err2 := litert.Read[float32](outputs[1])
					score, err3 := litert.Read[float32](outputs[2])
					nums, err4 := litert.Read[float32](outputs[3])
					if err := errors.Join(err1, err2, err3, err4); err != nil {
						log.Println(err)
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
						img:   img,
					}
				} else {
					// Read returns a copy.
					f, err := litert.Read[float32](output)
					if err != nil {
						log.Println(err)
						return
					}
					output_size := outputType.Shape[len(outputType.Shape)-1]
					resultChan <- &quantFloat32Result{
						output: f[:output_size],
						img:    img,
					}
				}
			} else {
				b, err := litert.Read[uint8](output)
				if err != nil {
					log.Println(err)
					return
				}
				output_size := outputType.Shape[len(outputType.Shape)-1]
				resultChan <- &quantUInt8Result{
					output: b[:output_size],
					img:    img,
				}
			}
		}
	}
}

func main() {
	flag.Parse()
	pixelgl.Run(run)
}
