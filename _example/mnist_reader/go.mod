module github.com/mattn/go-litert/_example/mnist_reader

go 1.25.0

replace github.com/mattn/go-litert => ../..

require (
	github.com/mattn/go-litert v0.0.0-00010101000000-000000000000
	github.com/nfnt/resize v0.0.0-20180221191011-83c6a9932646
	github.com/vincent-petithory/dataurl v1.0.0
)

require github.com/ebitengine/purego v0.11.3 // indirect
