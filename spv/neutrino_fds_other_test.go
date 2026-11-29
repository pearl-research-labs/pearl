//go:build !darwin

package neutrino

import "testing"

func openHeaderFilesDarwin(*testing.T, string) []string {
	return nil
}
