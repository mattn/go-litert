# go-litert

Go binding for [LiteRT](https://github.com/google-ai-edge/LiteRT), the
successor of TensorFlow Lite.

It wraps the LiteRT C API (`libLiteRt`) and its `CompiledModel` API, which
runs `.tflite` models on the CPU, GPU or NPU through one interface. For the
old `TfLiteInterpreter` API, see
[go-tflite](https://github.com/mattn/go-tflite).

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

## Installation

go-litert needs the LiteRT C headers and the prebuilt `libLiteRt` shared
library. `scripts/install-litert.sh` downloads the nightly prebuilt archive
(about 500MB) and installs only what is needed:

```
$ sudo scripts/install-litert.sh /usr/local
```

This installs `include/litert/c/*.h`, `include/litert/build_common/build_config.h`
and `lib/libLiteRt.so` (`libLiteRt.dylib` on macOS). To reuse an archive you
already have, set `LITERT_ZIP=/path/to/litert_prebuilts.zip`.

If you install into another prefix, tell cgo where it is:

```
$ export CGO_CFLAGS=-I$HOME/litert/include
$ export CGO_LDFLAGS="-L$HOME/litert/lib -Wl,-rpath,$HOME/litert/lib"
```

### Windows

The Windows archive ships `libLiteRt.dll` without an import library. That is
fine for cgo: MinGW links against the DLL directly. With MSYS2 (UCRT64) gcc
and Go for Windows:

```
$ scripts/install-litert.sh /c/litert
```

```bat
set CGO_ENABLED=1
set CGO_CFLAGS=-IC:\litert\include
set CGO_LDFLAGS=-LC:\litert\lib
set PATH=C:\litert\lib;%PATH%
go test .
```

`libLiteRt.dll` must be on `PATH` or next to the executable at run time.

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
