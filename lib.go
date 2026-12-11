package litert

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"unsafe"

	"github.com/ebitengine/purego"
)

// The LiteRT runtime is loaded at run time with purego, so building this
// package needs neither cgo nor the LiteRT headers.

// LibraryEnv is the environment variable that names the LiteRT runtime
// library to load. If it is not set, the platform default name
// (libLiteRt.so, libLiteRt.dylib or libLiteRt.dll) is searched in the
// system library path and next to the executable.
const LibraryEnv = "LITERT_LIBRARY"

var (
	loadMu  sync.Mutex
	loaded  bool
	loadErr error
)

// Load loads the LiteRT runtime from path. It is optional: the runtime is
// loaded on first use from LITERT_LIBRARY or the default library name.
// Load must be called before any other function of this package to take
// effect.
func Load(path string) error {
	loadMu.Lock()
	defer loadMu.Unlock()
	if loaded {
		return loadErr
	}
	loaded = true
	loadErr = load([]string{path})
	return loadErr
}

func ensureLoaded() error {
	loadMu.Lock()
	defer loadMu.Unlock()
	if loaded {
		return loadErr
	}
	loaded = true
	var candidates []string
	if p := os.Getenv(LibraryEnv); p != "" {
		candidates = []string{p}
	} else {
		candidates = []string{defaultLibraryName}
		if exe, err := os.Executable(); err == nil {
			candidates = append(candidates, filepath.Join(filepath.Dir(exe), defaultLibraryName))
		}
	}
	loadErr = load(candidates)
	return loadErr
}

func load(candidates []string) error {
	var errs []error
	var lib uintptr
	for _, c := range candidates {
		h, err := openLibrary(c)
		if err == nil {
			lib = h
			break
		}
		errs = append(errs, err)
	}
	if lib == 0 {
		return fmt.Errorf("litert: cannot load the LiteRT runtime (set %s): %w", LibraryEnv, errors.Join(errs...))
	}
	for _, f := range cfuncs {
		addr, err := lookupSymbol(lib, f.name)
		if err != nil || addr == 0 {
			return fmt.Errorf("litert: symbol %s not found in the LiteRT runtime: %v", f.name, err)
		}
		f.addr = addr
	}
	libc, err := openLibrary(libcName)
	if err != nil {
		return fmt.Errorf("litert: cannot load %s: %w", libcName, err)
	}
	if libcMalloc, err = lookupSymbol(libc, "malloc"); err != nil {
		return fmt.Errorf("litert: malloc: %w", err)
	}
	if libcFree, err = lookupSymbol(libc, "free"); err != nil {
		return fmt.Errorf("litert: free: %w", err)
	}
	return nil
}

// cfunc is a C function of the LiteRT runtime.
type cfunc struct {
	name string
	addr uintptr
}

var cfuncs []*cfunc

func cfn(name string) *cfunc {
	f := &cfunc{name: name}
	cfuncs = append(cfuncs, f)
	return f
}

// call calls the function. Pointers must be converted to uintptr in the
// argument list of the call itself (see unsafe.Pointer rule 4); the
// uintptrescapes directive then keeps the objects they point to alive and
// in place during the call. Go memory passed this way must not hold Go
// pointers nor be retained by C after the call returns.
//
//go:uintptrescapes
func (f *cfunc) call(args ...uintptr) uintptr {
	r, _, _ := purego.SyscallN(f.addr, args...)
	return r
}

// status calls a function returning LiteRtStatus. See call.
//
//go:uintptrescapes
func (f *cfunc) status(args ...uintptr) error {
	r, _, _ := purego.SyscallN(f.addr, args...)
	if st := Status(int32(r)); st != StatusOk {
		return &Error{Op: f.name, Status: st}
	}
	return nil
}

var libcMalloc, libcFree uintptr

// cmalloc allocates C memory, to be released with cfree or by the runtime
// through the libcFree function pointer.
func cmalloc(n int) unsafe.Pointer {
	r, _, _ := purego.SyscallN(libcMalloc, uintptr(n))
	return *(*unsafe.Pointer)(unsafe.Pointer(&r))
}

func cfree(p unsafe.Pointer) {
	purego.SyscallN(libcFree, uintptr(p))
}

// cstring returns s as a NUL terminated string in Go memory, valid for the
// duration of a call.
func cstring(s string) *byte {
	b := make([]byte, len(s)+1)
	copy(b, s)
	return &b[0]
}

// gostring converts a NUL terminated C string.
func gostring(p *byte) string {
	if p == nil {
		return ""
	}
	n := 0
	for *(*byte)(unsafe.Add(unsafe.Pointer(p), n)) != 0 {
		n++
	}
	return string(unsafe.Slice(p, n))
}

func cbool(b bool) uintptr {
	if b {
		return 1
	}
	return 0
}
