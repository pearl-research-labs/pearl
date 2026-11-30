//go:build !darwin

package main

import "testing"

func openSyncFilesDarwin(*testing.T, string) []string {
	return nil
}
