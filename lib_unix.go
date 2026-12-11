//go:build !windows

package litert

import (
	"runtime"

	"github.com/ebitengine/purego"
)

var defaultLibraryName = func() string {
	if runtime.GOOS == "darwin" || runtime.GOOS == "ios" {
		return "libLiteRt.dylib"
	}
	return "libLiteRt.so"
}()

var libcName = func() string {
	switch runtime.GOOS {
	case "darwin", "ios":
		return "/usr/lib/libSystem.B.dylib"
	case "linux":
		return "libc.so.6"
	case "freebsd":
		return "libc.so.7"
	default:
		return "libc.so"
	}
}()

func openLibrary(name string) (uintptr, error) {
	return purego.Dlopen(name, purego.RTLD_NOW|purego.RTLD_GLOBAL)
}

func lookupSymbol(lib uintptr, name string) (uintptr, error) {
	return purego.Dlsym(lib, name)
}
