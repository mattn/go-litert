module github.com/mattn/go-litert/_example/ssd_xnnpack

go 1.25.0

replace github.com/mattn/go-litert => ../..

require (
	github.com/mattn/go-litert v0.0.0-00010101000000-000000000000
	gocv.io/x/gocv v0.29.0
	golang.org/x/image v0.43.0
)

require github.com/ebitengine/purego v0.11.3 // indirect
