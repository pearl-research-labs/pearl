//go:build darwin

package main

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"syscall"
	"testing"
	"unsafe"

	"github.com/stretchr/testify/require"
)

// openSyncFilesDarwin lists the chain sync files in dir held open by this
// process on macOS using /dev/fd and F_GETPATH.
func openSyncFilesDarwin(t *testing.T, dir string) []string {
	t.Helper()

	resolvedDir, err := filepath.EvalSymlinks(dir)
	require.NoError(t, err)

	// Read names only: os.ReadDir stats each entry and fails with EBADF if a
	// parallel test closes a descriptor mid-scan.
	dirFile, err := os.Open("/dev/fd")
	require.NoError(t, err)
	names, err := dirFile.Readdirnames(-1)
	_ = dirFile.Close()
	require.NoError(t, err)

	var (
		open []string
		buf  [1024]byte
	)
	for _, name := range names {
		fd, err := strconv.Atoi(name)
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
		if filepath.Dir(target) == resolvedDir && slices.Contains(syncDataFiles, filepath.Base(target)) {
			open = append(open, filepath.Base(target))
		}
	}

	return open
}
