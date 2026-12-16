// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package txauthor

import (
	"errors"

	"github.com/pearl-research-labs/pearl/node/btcec"
	"github.com/pearl-research-labs/pearl/node/btcutil"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
)

// TaprootSigner uses a fresh internal key and the output's optional script root.
type TaprootSigner struct {
	Params *chaincfg.Params
	Key    func(btcutil.Address) (*btcec.PrivateKey, []byte, error)
}

func (TaprootSigner) WitnessSize() int {
	return 1 + 1 + 64 // one item, its length and a default sighash signature
}

func (s TaprootSigner) SignInput(tx *wire.MsgTx, hashes *txscript.TxSigHashes, index int,
	prev *wire.TxOut) (wire.TxWitness, error) {

	class, addrs, _, err := txscript.ExtractPkScriptAddrs(prev.PkScript, s.Params)
	if err != nil {
		return nil, err
	}
	if class != txscript.WitnessV1TaprootTy || len(addrs) != 1 {
		return nil, errors.New("expected a Taproot output")
	}
	key, root, err := s.Key(addrs[0])
	if err != nil {
		return nil, err
	}
	defer key.Zero()
	sig, err := txscript.RawTxInTaprootSignature(tx, hashes, index, prev.Value, prev.PkScript, root, txscript.SigHashDefault, key)
	if err != nil {
		return nil, err
	}
	return wire.TxWitness{sig}, nil
}
