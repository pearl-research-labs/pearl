// Copyright (c) 2025-2026 The Pearl Research Labs developers
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package zkpow

import (
	"context"
	"fmt"
	"runtime"

	"github.com/pearl-research-labs/pearl/node/wire"
	"golang.org/x/sync/errgroup"
)

// BatchVerify verifies certs[i] against headers[i], up to GOMAXPROCS at once, and returns nil if all are valid or
// else the first VerifyCertificate error to occur. Each verification runs on one thread: one verification gains little
// from the cores it spreads over, so one per core has more throughput.
func BatchVerify(headers []*wire.BlockHeader, certs []wire.BlockCertificate) error {
	if len(headers) != len(certs) {
		return fmt.Errorf("BatchVerify: %d headers but %d certificates", len(headers), len(certs))
	}

	g, ctx := errgroup.WithContext(context.Background())
	g.SetLimit(batchWorkers())
	for i, cert := range certs {
		g.Go(func() error {
			// The first error cancels ctx: start no more verifications.
			if ctx.Err() != nil {
				return nil
			}

			return verifySingleThreaded(headers[i], cert)
		})
	}

	return g.Wait()
}

// batchWorkers returns how many certificates BatchVerify verifies at once.
func batchWorkers() int {
	return runtime.GOMAXPROCS(0)
}
