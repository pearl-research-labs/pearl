package banman

// Reason includes the different possible reasons which caused us to ban a peer.
type Reason uint8

// We prevent using `iota` to ensure the order does not have the value since
// these are serialized within the database.
const (
	// ExceededBanThreshold signals that a peer exceeded its ban threshold.
	ExceededBanThreshold Reason = 1

	// NoCompactFilters covers peers without compact filters or witness support.
	NoCompactFilters Reason = 2

	// InvalidFilterHeader signals that a peer served us an invalid filter
	// header.
	InvalidFilterHeader Reason = 3

	// InvalidFilterHeaderCheckpoint signals that a peer served us an
	// invalid filter header checkpoint.
	InvalidFilterHeaderCheckpoint Reason = 4

	// A pre-upgrade verifier could reject valid FP8 blocks. Never reuse
	// its persisted verdict for a block checked under the updated rules.
	invalidBlockBeforeFP8Update Reason = 5
	InvalidBlock                Reason = 6
)

// String returns a human-readable description for the reason a peer was banned.
func (r Reason) String() string {
	switch r {
	case ExceededBanThreshold:
		return "peer exceeded ban threshold"

	case NoCompactFilters:
		return "peer lacks compact filters or witness support"

	case InvalidFilterHeader:
		return "peer served invalid filter header"

	case InvalidFilterHeaderCheckpoint:
		return "peer served invalid filter header checkpoint"

	case InvalidBlock:
		return "peer served an invalid block"

	default:
		return "unknown reason"
	}
}
