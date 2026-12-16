// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package txauthor

import (
	"errors"

	"github.com/pearl-research-labs/pearl/node/btcec"
	"github.com/pearl-research-labs/pearl/node/txscript"
	"github.com/pearl-research-labs/pearl/node/wire"
)

// TaprootSigner uses a fresh internal key and the output's optional script root.
type TaprootSigner struct {
	Key  func() (*btcec.PrivateKey, error)
	Root []byte
}

func (TaprootSigner) WitnessSize() int {
	return 1 + 1 + 64 // one item, its length and a default sighash signature
}

func (s TaprootSigner) SignInput(tx *wire.MsgTx, hashes *txscript.TxSigHashes, index int,
	prev *wire.TxOut) (wire.TxWitness, error) {

	if s.Key == nil || !txscript.IsPayToTaproot(prev.PkScript) {
		return nil, errors.New("missing Taproot key or invalid previous output")
	}
	key, err := s.Key()
	if err != nil {
		return nil, err
	}
	defer key.Zero()
	sig, err := txscript.RawTxInTaprootSignature(
		tx, hashes, index, prev.Value, prev.PkScript, s.Root,
		txscript.SigHashDefault, key,
	)
	if err != nil {
		return nil, err
	}
	return wire.TxWitness{sig}, nil
}
