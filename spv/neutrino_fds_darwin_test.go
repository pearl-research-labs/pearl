//go:build darwin

package neutrino

import (
	"bytes"
	"os"
	"path/filepath"
	"strconv"
	"syscall"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/require"
)

// openHeaderFilesDarwin lists the header files in dir held open by this process
// on macOS using /dev/fd and F_GETPATH.
func openHeaderFilesDarwin(t *testing.T, dir string) []string {
	t.Helper()

	resolvedDir, err := filepath.EvalSymlinks(dir)
	require.NoError(t, err)

	entries, err := os.ReadDir("/dev/fd")
	require.NoError(t, err)

	var (
		open []string
		buf  [1024]byte
	)
	for _, entry := range entries {
		fd, err := strconv.Atoi(entry.Name())
		if err != nil {
			continue
		}
		_, _, errno := syscall.Syscall(
			syscall.SYS_FCNTL,
			uintptr(fd),
			uintptr(syscall.F_GETPATH),
			uintptr(unsafe.Pointer(&buf[0])),
		)
		if errno != 0 {
			continue
		}
		n := bytes.IndexByte(buf[:], 0)
		if n <= 0 {
			continue
		}
		target := string(buf[:n])
		if filepath.Dir(target) == resolvedDir && filepath.Ext(target) == ".bin" {
			open = append(open, filepath.Base(target))
		}
	}

	return open
}
