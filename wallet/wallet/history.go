// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wallet

import (
	"github.com/pearl-research-labs/pearl/wallet/waddrmgr"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
	"github.com/pearl-research-labs/pearl/wallet/wtxmgr"
)

// DropTransactionHistory resets mined history and the scan checkpoint in
// one offline transaction. Pending payments continue to reserve their inputs.
func DropTransactionHistory(db walletdb.DB) error {
	return walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
		if err := wtxmgr.ResetMined(tx.ReadWriteBucket(wtxmgrNamespaceKey)); err != nil {
			return err
		}
		return waddrmgr.ResetSync(tx.ReadWriteBucket(waddrmgrNamespaceKey))
	})
}
