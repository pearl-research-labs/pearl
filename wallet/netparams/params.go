// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package netparams

import (
	"github.com/pearl-research-labs/pearl/node/chaincfg"
)

// Params is used to group parameters for various networks such as the main
// network and test networks.
type Params struct {
	*chaincfg.Params
	RPCClientPort string
	RPCServerPort string
}

// MainNetParams contains parameters specific running Oyster and
// pearld on the main network (wire.MainNet).
var MainNetParams = Params{
	Params:        &chaincfg.MainNetParams,
	RPCClientPort: "44107",
	RPCServerPort: "44207",
}

// TestNetParams contains parameters specific running Oyster and
// pearld on the test network (wire.TestNet).
var TestNetParams = Params{
	Params:        &chaincfg.TestNetParams,
	RPCClientPort: "44109",
	RPCServerPort: "44209",
}

// TestNet2Params contains parameters specific running Oyster and
// pearld on the test network v2 (wire.TestNet2).
var TestNet2Params = Params{
	Params:        &chaincfg.TestNet2Params,
	RPCClientPort: "44111",
	RPCServerPort: "44211",
}

// SimNetParams contains parameters specific to the simulation test network
// (wire.SimNet).
var SimNetParams = Params{
	Params:        &chaincfg.SimNetParams,
	RPCClientPort: "18556",
	RPCServerPort: "18554",
}

// SigNetParams contains parameters specific to the signet test network
// (wire.SigNet).
var SigNetParams = Params{
	Params:        &chaincfg.SigNetParams,
	RPCClientPort: "38334",
	RPCServerPort: "38332",
}

// RegressionNetParams contains parameters specific to the regression test
// network (wire.RegressionNet).
var RegressionNetParams = Params{
	Params:        &chaincfg.RegressionNetParams,
	RPCClientPort: "18334",
	RPCServerPort: "18332",
}
