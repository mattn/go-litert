# go-litert

[![CI](https://github.com/mattn/go-litert/actions/workflows/ci.yml/badge.svg)](https://github.com/mattn/go-litert/actions/workflows/ci.yml)

Go binding for [LiteRT](https://github.com/google-ai-edge/LiteRT), the
successor of TensorFlow Lite.

It wraps the LiteRT C API (`libLiteRt`) and its `CompiledModel` API, which
runs `.tflite` models on the CPU, GPU or NPU through one interface. For the
old `TfLiteInterpreter` API, see
[go-tflite](https://github.com/mattn/go-tflite).

go-litert does not use cgo. It loads `libLiteRt` at run time with
[purego](https://github.com/ebitengine/purego), so it builds with
`CGO_ENABLED=0`, needs no C compiler nor LiteRT headers, and cross-compiles
with `GOOS`/`GOARCH` alone.

## Usage

```go
env, err := litert.NewEnvironment()
if err != nil {
	log.Fatal(err)
}
defer env.Close()

model, err := litert.NewModelFromFile(env, "model.tflite")
if err != nil {
	log.Fatal(err)
}
defer model.Close()

opts, _ := litert.NewOptions()
defer opts.Close()
opts.SetHardwareAccelerators(litert.AcceleratorCPU)
opts.SetCPUOptions(litert.CPUOptions{NumThreads: 4})

cm, err := litert.NewCompiledModel(env, model, opts)
if err != nil {
	log.Fatal(err)
}
defer cm.Close()

inputs, _ := cm.CreateInputBuffers(0)   // signature 0
outputs, _ := cm.CreateOutputBuffers(0)

litert.Write(inputs[0], []float32{1, 0})
if err := cm.Run(0, inputs, outputs); err != nil {
	log.Fatal(err)
}
result, _ := litert.Read[float32](outputs[0])
```

Models are run through their signatures. LiteRT adds a default signature to
models that have none, so signature 0 always exists. Use
`cm.Signatures()` to list the input and output names, types and shapes, and
`cm.RunByName` to pass buffers by tensor name.

Tensor buffers may live in accelerator memory. Access them with
`litert.Write`/`litert.Read`, `SetBytes`/`Bytes`, or `Lock`/`Unlock`.

See [`_example`](_example) for complete programs.

## Benchmarks

`bench_test.go` measures `CompiledModel.Run` on the CPU with 1 and 4
threads, with (`io`) and without (`run`) copying the input and output on
each run. It always uses the small XOR model in `testdata`, the MobileNet
model of `_example/label_image` once it is downloaded, and any models listed
in `LITERT_BENCH_MODELS`:

```
$ go test -run '^$' -bench . -benchmem
$ LITERT_BENCH_MODELS=/path/to/a.tflite:/path/to/b.tflite go test -run '^$' -bench .
```

On an AMD Ryzen 7 7735HS (Linux, LiteRT nightly 2026-12-11):

| model | threads | time per run |
|---|---|---|
| XOR (tiny) | 1 | 0.99 µs |
| MobileNet v1 224 uint8 | 1 | 11.8 ms |
| MobileNet v1 224 uint8 | 4 | 3.8 ms |
| MobileNet v2 224 float32 | 1 | 6.9 ms |
| MobileNet v2 224 float32 | 4 | 2.6 ms |

For the XOR model about 0.7 µs of the time is spent in the runtime itself
and the rest in the binding.

## Installation

```
$ go get github.com/mattn/go-litert
```

At run time go-litert needs the prebuilt LiteRT runtime library:
`libLiteRt.so` (Linux), `libLiteRt.dylib` (macOS) or `libLiteRt.dll`
(Windows). It is searched in this order:

1. the path given to `litert.Load`, if called before anything else
2. the path in the `LITERT_LIBRARY` environment variable
3. the system library search path (`LD_LIBRARY_PATH`, `DYLD_LIBRARY_PATH`,
   `PATH` on Windows, ...)
4. the directory of the executable

`scripts/install-litert.sh` downloads the nightly prebuilt archive (about
500MB) and installs the library and the C headers:

```
$ sudo scripts/install-litert.sh /usr/local
$ sudo ldconfig
```

To reuse an archive you already have, set
`LITERT_ZIP=/path/to/litert_prebuilts.zip`. On Windows (MSYS2 or Git Bash) the
script picks `windows_x86_64` or `windows_arm64`; you can also just put
`libLiteRt.dll` next to your executable.

Supported platforms are those of both LiteRT prebuilts and purego:
Linux, macOS and Windows on amd64 and arm64. Android and iOS work too, but
purego requires `CGO_ENABLED=1` there.

### Checking the ABI

The C structures and enum values used by go-litert are mirrored in Go. To
check them against the LiteRT headers (this needs cgo):

```
$ CGO_CFLAGS=-I/usr/local/include go test -tags litert_abicheck -run ABI .
```

### GPU and NPU

GPU and NPU support is loaded at runtime from separate libraries in the
prebuilt archive, such as `libLiteRtWebGpuAccelerator.so` or
`libLiteRtDispatch_*.so`. Put them next to `libLiteRt.so` or point the
environment at them:

```go
env, err := litert.NewEnvironment(
	litert.WithRuntimeLibraryDir("/path/to/accelerators"),
	litert.WithDispatchLibraryDir("/path/to/npu/dispatch"),
)
```

and select them with `opts.SetHardwareAccelerators(litert.AcceleratorGPU | litert.AcceleratorCPU)`.

## License

MIT

## Author

Yasuhiro Matsumoto (a.k.a. mattn)
