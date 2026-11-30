// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"cmp"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/pearl-research-labs/pearl/spv/headerfs"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	bbolterrors "go.etcd.io/bbolt/errors"
)

const (
	neutrinoDBName      = "neutrino.db"
	corruptBackupPrefix = ".corrupt-"

	// maxCorruptBackups bounds quarantine copies so repeated failures across restarts cannot grow disk usage unbounded.
	maxCorruptBackups = 3
)

// errNeutrinoDBCorrupt scopes bbolt corruption errors to neutrino.db open so transient I/O or lock errors elsewhere
// cannot trigger quarantine.
var errNeutrinoDBCorrupt = errors.New("neutrino database is corrupt")

// syncDataFiles hold only re-downloadable SPV chain state. Filter headers go first and neutrino.db goes last so a
// partial rename failure never leaves a corrupt filter header file behind after block_headers.bin has moved.
var syncDataFiles = []string{
	headerfs.RegFilterHeadersFileName,
	headerfs.BlockHeadersFileName,
	neutrinoDBName,
}

var (
	syncDataNow    = time.Now
	syncDataRename = os.Rename
)

// classifyNeutrinoDBErr tags provable bbolt corruption on neutrino.db while leaving lock timeouts and OS I/O errors
// untouched so healthy sync data is never discarded on transient failures.
func classifyNeutrinoDBErr(err error) error {
	if err == nil {
		return nil
	}
	if errors.Is(err, walletdb.ErrInvalid) ||
		errors.Is(err, bbolterrors.ErrInvalid) ||
		errors.Is(err, bbolterrors.ErrChecksum) ||
		errors.Is(err, bbolterrors.ErrVersionMismatch) ||
		strings.HasPrefix(err.Error(), "file size too small ") {

		return fmt.Errorf("%w: %w", errNeutrinoDBCorrupt, err)
	}

	return err
}

func isSyncDataCorrupt(err error) bool {
	return errors.Is(err, headerfs.ErrHeaderStoreCorrupt) || errors.Is(err, errNeutrinoDBCorrupt)
}

func resetSyncData(netDir string) error {
	log.Warnf("Attempting to reset the chain sync data in %s: %s will be moved aside and the chain synced again from "+
		"scratch. The wallet database is not touched.", netDir, strings.Join(syncDataFiles, ", "))

	suffix, err := uniqueCorruptSuffix(netDir)
	if err != nil {
		log.Errorf("Unable to pick a quarantine suffix for chain sync data: %v", err)
		return err
	}

	for _, name := range syncDataFiles {
		path := filepath.Join(netDir, name)
		err := syncDataRename(path, path+suffix)
		switch {
		case errors.Is(err, fs.ErrNotExist):
		case err != nil:
			log.Errorf("Unable to reset the chain sync data: %v", err)
			return err
		default:
			log.Infof("Moved %s to %s", path, path+suffix)
		}
	}

	pruneCorruptBackups(netDir, maxCorruptBackups)

	return nil
}

// uniqueCorruptSuffix stays strictly monotonic even after older same-timestamp backups are pruned, so retries never
// overwrite an existing quarantine file.
func uniqueCorruptSuffix(netDir string) (string, error) {
	baseStamp := syncDataNow().UTC().Format("20060102T150405.000000000Z")
	entries, err := os.ReadDir(netDir)
	if err != nil {
		return "", err
	}

	found := false
	maxCounter := 0
	for _, entry := range entries {
		entryName := entry.Name()
		for _, name := range syncDataFiles {
			prefix := name + corruptBackupPrefix
			if !strings.HasPrefix(entryName, prefix) {
				continue
			}
			stamp, counter := splitSuffixCounter(entryName[len(prefix):])
			if stamp == baseStamp {
				if !found || counter > maxCounter {
					maxCounter = counter
				}
				found = true
			}
			break
		}
	}
	if !found {
		return corruptBackupPrefix + baseStamp, nil
	}

	return fmt.Sprintf("%s%s-%d", corruptBackupPrefix, baseStamp, maxCounter+1), nil
}

func pruneCorruptBackups(netDir string, keep int) {
	if keep <= 0 {
		return
	}
	entries, err := os.ReadDir(netDir)
	if err != nil {
		log.Warnf("Unable to scan %s for old corrupt sync backups: %v", netDir, err)
		return
	}

	bySuffix := make(map[string][]string)
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		entryName := entry.Name()
		for _, base := range syncDataFiles {
			prefix := base + corruptBackupPrefix
			if strings.HasPrefix(entryName, prefix) {
				if suffix := entryName[len(prefix):]; suffix != "" {
					bySuffix[suffix] = append(bySuffix[suffix], entryName)
				}
				break
			}
		}
	}
	if len(bySuffix) <= keep {
		return
	}

	suffixes := make([]string, 0, len(bySuffix))
	for suffix := range bySuffix {
		suffixes = append(suffixes, suffix)
	}
	slices.SortFunc(suffixes, compareCorruptSuffix)

	for _, oldSuffix := range suffixes[:len(suffixes)-keep] {
		for _, name := range bySuffix[oldSuffix] {
			path := filepath.Join(netDir, name)
			if err := os.Remove(path); err != nil && !errors.Is(err, fs.ErrNotExist) {
				log.Warnf("Unable to remove old corrupt sync backup %s: %v", path, err)
			}
		}
	}
}

func compareCorruptSuffix(a, b string) int {
	aBase, aNum := splitSuffixCounter(a)
	bBase, bNum := splitSuffixCounter(b)
	if c := strings.Compare(aBase, bBase); c != 0 {
		return c
	}

	return cmp.Compare(aNum, bNum)
}

func splitSuffixCounter(s string) (string, int) {
	idx := strings.LastIndexByte(s, '-')
	if idx < 0 {
		return s, 0
	}
	n, err := strconv.Atoi(s[idx+1:])
	if err != nil {
		return s, 0
	}

	return s[:idx], n
}
