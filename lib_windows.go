package litert

import "syscall"

const (
	defaultLibraryName = "libLiteRt.dll"
	// malloc and free of the Universal CRT, available since Windows 10.
	libcName = "ucrtbase.dll"
)

func openLibrary(name string) (uintptr, error) {
	h, err := syscall.LoadLibrary(name)
	return uintptr(h), err
}

func lookupSymbol(lib uintptr, name string) (uintptr, error) {
	return syscall.GetProcAddress(syscall.Handle(lib), name)
}
