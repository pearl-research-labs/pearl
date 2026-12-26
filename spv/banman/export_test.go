package banman

import (
	"time"

	"github.com/pearl-research-labs/pearl/wallet/walletdb"
)

// NewStoreWithClock is NewStore with the store reading the current time from now instead of time.Now.
func NewStoreWithClock(db walletdb.DB, now func() time.Time) (Store, error) {
	s, err := newBanStore(db)
	if err != nil {
		return nil, err
	}
	s.now = now

	return s, nil
}
