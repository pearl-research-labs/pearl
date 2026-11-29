package headerfs

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"time"

	"github.com/pearl-research-labs/pearl/node/blockchain"
	"github.com/pearl-research-labs/pearl/node/btcutil/gcs/builder"
	"github.com/pearl-research-labs/pearl/node/chaincfg"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/pearl-research-labs/pearl/node/wire"
	"github.com/pearl-research-labs/pearl/wallet/walletdb"
)

// Names of the flat header files in a chain service data directory.
const (
	BlockHeadersFileName     = "block_headers.bin"
	RegFilterHeadersFileName = "reg_filter_headers.bin"
)

// BlockStamp represents a block, identified by its height and time stamp in
// the chain. We also lift the timestamp from the block header itself into this
// struct as well.
type BlockStamp struct {
	// Height is the height of the target block.
	Height int32

	// Hash is the hash that uniquely identifies this block.
	Hash chainhash.Hash

	// Timestamp is the timestamp of the block in the chain.
	Timestamp time.Time
}

// BlockHeaderStore is an interface that provides an abstraction for a generic
// store for block headers.
type BlockHeaderStore interface {
	// ChainTip returns the best known block header and height for the
	// BlockHeaderStore.
	ChainTip() (*wire.BlockHeader, uint32, error)

	// LatestBlockLocator returns the latest block locator object based on
	// the tip of the current main chain from the PoV of the
	// BlockHeaderStore.
	LatestBlockLocator() (blockchain.BlockLocator, error)

	// FetchHeaderByHeight attempts to retrieve a target block header based
	// on a block height.
	FetchHeaderByHeight(height uint32) (*wire.BlockHeader, error)

	// FetchHeaderAncestors fetches the numHeaders block headers that are
	// the ancestors of the target stop hash. A total of numHeaders+1
	// headers will be returned, as we'll walk back numHeaders distance to
	// collect each header, then return the final header specified by the
	// stop hash. We'll also return the starting height of the header range
	// as well so callers can compute the height of each header without
	// knowing the height of the stop hash.
	FetchHeaderAncestors(uint32, *chainhash.Hash) ([]wire.BlockHeader,
		uint32, error)

	// HeightFromHash returns the height of a particular block header given
	// its hash.
	HeightFromHash(*chainhash.Hash) (uint32, error)

	// FetchHeader attempts to retrieve a block header determined by the
	// passed block height.
	FetchHeader(*chainhash.Hash) (*wire.BlockHeader, uint32, error)

	// WriteHeaders adds a set of headers to the BlockHeaderStore in a
	// single atomic transaction.
	WriteHeaders(...BlockHeader) error

	// RollbackBlockHeaders rolls back a specified number of headers from
	// the tip of the chain. It removes the most recent 'numHeaders' from
	// the block headers file and updates the corresponding indices. This
	// method is used during blockchain reorganizations to remove headers
	// that are no longer part of the main chain. The function will return
	// an error if the rollback would reach or go before the genesis block
	// (height 0). The information about the new header tip after truncation
	// is returned.
	RollbackBlockHeaders(numHeaders uint32) (*BlockStamp, error)

	// RollbackLastBlock rolls back the BlockHeaderStore by a _single_
	// header. This method is meant to be used in the case of re-org which
	// disconnects the latest block header from the end of the main chain.
	// The information about the new header tip after truncation is
	// returned.
	//
	// NOTE: This function is maintained for backward compatibility since it
	// is a publicly exposed function. It now internally utilizes
	// RollbackBlockHeaders API.
	RollbackLastBlock() (*BlockStamp, error)
}

// headerBufPool is a pool of bytes.Buffer that will be re-used by the various
// headerStore implementations to batch their header writes to disk. By
// utilizing this variable we can minimize the total number of allocations when
// writing headers to disk.
var headerBufPool = sync.Pool{
	New: func() interface{} { return new(bytes.Buffer) },
}

// File defines the minimum file operations needed by headerStore.
type File interface {
	// Basic I/O operations.
	io.Reader
	io.Writer
	io.Closer

	// Extended I/O positioning.
	io.Seeker
	io.ReaderAt

	// File-specific operations.
	Stat() (os.FileInfo, error)
	Sync() error
	Truncate(size int64) error

	// Returns the name of the file.
	Name() string
}

type headerFile struct {
	file File

	// Set when truncateReopen closed h.file and could not reopen it yet, so
	// pending-truncate repair can stat and reopen by path instead of failing
	// permanently with os.ErrClosed.
	reopenPending bool

	// Optional per-instance hooks let tests exercise the Windows
	// close-truncate-reopen path on any OS without mutating package globals.
	truncateByPath bool
	truncatePath   func(name string, size int64) error
	openFile       func(name string, flag int, perm os.FileMode) (File, error)
}

// size returns the size of the flat file in bytes.
func (h *headerFile) size() (int64, error) {
	info, err := h.file.Stat()
	if err != nil {
		return 0, err
	}

	return info.Size(), nil
}

// truncateHeaders truncates one or more headers from the end of the header
// file. This can be used in the case of a re-org to remove headers from the end
// of the main chain.
//
// The numHeaders parameter specifies how many headers to truncate. If
// numHeaders is 1, this is equivalent to the old singleTruncate behavior.
func (h *headerFile) truncateHeaders(numHeaders uint32,
	headerType HeaderType) error {

	// If numHeaders is 0, treat it as a no-op and return no error.
	if numHeaders == 0 {
		return nil
	}

	// In order to truncate the file, we'll need to grab the absolute size
	// of the file as it stands currently.
	fileSize, err := h.size()
	if err != nil {
		return err
	}

	// Calculate the total bytes to truncate based on number of headers.
	headerTypeSize, err := headerType.Size()
	if err != nil {
		return err
	}
	truncateLength := int64(numHeaders) * int64(headerTypeSize)

	// Guard against negative sizes, which fail the truncate syscall (EINVAL / error 87 on Windows).
	if truncateLength > fileSize {
		return fmt.Errorf("cannot truncate %d headers from a file of %d bytes", numHeaders, fileSize)
	}

	// Finally, we'll use both of these values to calculate the new size of
	// the file and truncate it accordingly.
	return h.truncateToSize(fileSize - truncateLength)
}

// truncateToSize truncates the header file to exactly newSize bytes.
//
// This function handles platform-specific differences in file truncation. On
// Windows, the file is closed, truncated, and reopened due to Windows
// limitations on truncating open files. On other platforms, the file is
// truncated directly without closing.
func (h *headerFile) truncateToSize(newSize int64) error {
	if runtime.GOOS == "windows" || h.truncateByPath {
		return h.truncateReopen(newSize)
	}

	return h.file.Truncate(newSize)
}

func (h *headerFile) truncateFileByPath(fileName string, newSize int64) error {
	if h.truncatePath != nil {
		return h.truncatePath(fileName, newSize)
	}

	return os.Truncate(fileName, newSize)
}

func (h *headerFile) reopenFile(fileName string) error {
	openFn := h.openFile
	if openFn == nil {
		openFn = func(name string, flag int, perm os.FileMode) (File, error) {
			f, err := os.OpenFile(name, flag, perm)
			if err != nil {
				return nil, err
			}
			return f, nil
		}
	}

	// Never overwrite h.file on reopen failure so it cannot become nil or a
	// typed-nil (*os.File)(nil).
	fileFlags := os.O_RDWR | os.O_APPEND | os.O_CREATE
	file, openErr := openFn(fileName, fileFlags, 0644)
	if openErr == nil && file == nil {
		openErr = fmt.Errorf("reopen %s returned nil file", fileName)
	}
	if openErr != nil {
		h.reopenPending = true
		return openErr
	}

	h.file = file
	h.reopenPending = false
	return nil
}

func (h *headerFile) truncatePathAndReopen(fileName string, newSize int64, needTruncate bool) error {
	var truncErr error
	if needTruncate {
		truncErr = h.truncateFileByPath(fileName, newSize)
	}

	// Always try to reopen even if truncation failed so a transient sharing
	// error does not leave the store stuck with a closed handle.
	openErr := h.reopenFile(fileName)

	if truncErr != nil && openErr != nil {
		return fmt.Errorf("%w (reopen failed: %w)", truncErr, openErr)
	}
	if truncErr != nil {
		return truncErr
	}

	return openErr
}

func (h *headerFile) truncateReopen(newSize int64) error {
	fileName := h.file.Name()
	if err := h.file.Close(); err != nil {
		return err
	}

	return h.truncatePathAndReopen(fileName, newSize, true)
}

// classifyHeaderReadErr marks EOF and deserialization failures during startup
// reconciliation as ErrHeaderStoreCorrupt while leaving transient OS I/O errors
// unwrapped so callers can retry instead of wiping sync state.
func classifyHeaderReadErr(headerType HeaderType, height uint32, err error) error {
	var notFound *ErrHeaderNotFound
	if errors.As(err, &notFound) {
		if errors.Is(notFound.error, io.EOF) || errors.Is(notFound.error, io.ErrUnexpectedEOF) {
			return corruptErrf("%v %d: %w", headerType, height, err)
		}

		return err
	}

	return corruptErrf("%v %d: %w", headerType, height, err)
}

// headerStore combines a on-disk set of headers within a flat file in addition
// to a database which indexes that flat file. Together, these two abstractions
// can be used in order to build an indexed header store for any type of
// "header" as it deals only with raw bytes, and leaves it to a higher layer to
// interpret those raw bytes accordingly.
//
// TODO(roasbeef): quickcheck coverage.
type headerStore struct {
	mtx sync.RWMutex // nolint:structcheck // false positive because used as embedded struct only

	closed bool

	// Track a failed rollback truncation so the next write or rollback trims
	// EOF back to repairSize instead of appending past misaligned tail bytes.
	truncatePending bool
	repairSize      int64

	*headerFile

	*headerIndex
}

func (h *headerStore) markTruncatePending(wantSize int64) {
	h.truncatePending = true
	h.repairSize = wantSize
}

func (h *headerStore) repairPendingTruncate() error {
	if h.closed {
		return os.ErrClosed
	}
	if !h.truncatePending {
		return nil
	}

	var (
		fileSize int64
		err      error
	)
	if h.reopenPending {
		var info os.FileInfo
		info, err = os.Stat(h.file.Name())
		if err == nil {
			fileSize = info.Size()
		}
	} else {
		fileSize, err = h.size()
	}
	if err != nil {
		return err
	}
	if fileSize < h.repairSize {
		return corruptErrf(
			"header file shrank to %d bytes before pending truncation to %d",
			fileSize, h.repairSize,
		)
	}

	switch {
	case h.reopenPending:
		if err := h.truncatePathAndReopen(
			h.file.Name(), h.repairSize, fileSize > h.repairSize,
		); err != nil {
			return err
		}
	case fileSize > h.repairSize:
		if err := h.truncateToSize(h.repairSize); err != nil {
			return err
		}
	}

	h.truncatePending = false
	h.repairSize = 0
	return nil
}

// Close closes the flat header file while holding the store lock. The index
// database is owned by the caller. Calling Close more than once is a no-op.
func (h *headerStore) Close() error {
	h.mtx.Lock()
	defer h.mtx.Unlock()

	if h.closed {
		return nil
	}
	h.closed = true
	h.reopenPending = false
	h.truncatePending = false
	h.repairSize = 0

	// Keep h.file populated so concurrent or post-close readers observe
	// os.ErrClosed instead of dereferencing nil.
	err := h.file.Close()
	if errors.Is(err, os.ErrClosed) {
		return nil
	}

	return err
}

// newHeaderStore creates a new headerStore given an already open database, a
// target file path for the flat-file and a particular header type. The target
// file will be created as necessary.
func newHeaderStore(db walletdb.DB, filePath string,
	hType HeaderType) (*headerStore, error) {

	var headerFile = &headerFile{}

	var flatFileName string
	switch hType {
	case Block:
		flatFileName = BlockHeadersFileName
	case RegularFilter:
		flatFileName = RegFilterHeadersFileName
	default:
		return nil, fmt.Errorf("unrecognized filter type: %v", hType)
	}

	flatFileName = filepath.Join(filePath, flatFileName)

	// We'll open the file, creating it if necessary and ensuring that all
	// writes are actually appends to the end of the file.
	fileFlags := os.O_RDWR | os.O_APPEND | os.O_CREATE
	file, err := os.OpenFile(flatFileName, fileFlags, 0644)
	if err != nil {
		return nil, err
	}
	headerFile.file = file

	// With the file open, we'll then create the header index so we can
	// have random access into the flat files.
	index, err := newHeaderIndex(db, hType)
	if err != nil {
		_ = file.Close()
		return nil, err
	}

	return &headerStore{
		headerFile:  headerFile,
		headerIndex: index,
	}, nil
}

// blockHeaderStore is an implementation of the BlockHeaderStore interface, a
// fully fledged database for block headers. The blockHeaderStore
// combines a flat file to store the block headers with a database instance for
// managing the index into the set of flat files.
type blockHeaderStore struct {
	*headerStore
}

// Compile-time checks to ensure blockHeaderStore adheres to BlockHeaderStore
// and io.Closer.
var (
	_ BlockHeaderStore = (*blockHeaderStore)(nil)
	_ io.Closer        = (*blockHeaderStore)(nil)
)

// NewBlockHeaderStore creates a new instance of the blockHeaderStore based on
// a target file path, an open database instance, and finally a set of
// parameters for the target chain. These parameters are required as if this is
// the initial start up of the blockHeaderStore, then the initial genesis
// header will need to be inserted.
//
// A file and index that disagree on the tip are reconciled by trimming
// whichever is ahead. Unrecoverable on-disk inconsistency returns an error
// wrapping ErrHeaderStoreCorrupt; transient OS or database errors are returned
// unwrapped.
func NewBlockHeaderStore(filePath string, db walletdb.DB,
	netParams *chaincfg.Params) (_ BlockHeaderStore, err error) {

	hStore, err := newHeaderStore(db, filePath, Block)
	if err != nil {
		return nil, err
	}

	bhs := &blockHeaderStore{
		headerStore: hStore,
	}

	// Release the file handle on constructor failure so callers on Windows can
	// move or remove the file immediately.
	defer func() {
		if err != nil {
			_ = bhs.Close()
		}
	}()

	fileSize, err := bhs.size()
	if err != nil {
		return nil, err
	}

	// If the file holds no complete header (empty or partial genesis), reset to
	// genesis and clear any stale index entries that would point past EOF.
	if fileSize < BlockHeaderSize {
		if fileSize > 0 {
			if err := bhs.truncateToSize(0); err != nil {
				return nil, err
			}
		}

		err = walletdb.Update(db, func(tx walletdb.ReadWriteTx) error {
			return dropEntriesAbove(tx.ReadWriteBucket(indexBucket), 0)
		})
		if err != nil {
			return nil, err
		}

		genesisHeader := BlockHeader{
			BlockHeader: netParams.GenesisBlock.BlockHeader(),
			Height:      0,
		}
		if err := bhs.WriteHeaders(genesisHeader); err != nil {
			return nil, err
		}

		return bhs, nil
	}

	if err := bhs.reconcile(netParams); err != nil {
		return nil, err
	}

	return bhs, nil
}

// reconcile aligns the block header flat file and bbolt index on startup.
func (h *blockHeaderStore) reconcile(netParams *chaincfg.Params) error {
	fileSize, err := h.size()
	if err != nil {
		return err
	}
	numHeaders := uint32(fileSize / BlockHeaderSize)
	if numHeaders == 0 {
		return corruptErrf("block header file has no complete headers (%d bytes)", fileSize)
	}

	tipHash, tipHeight, err := h.chainTip()
	if errors.Is(err, errTipNotFound) || errors.Is(err, ErrHeightNotFound) {
		// A crash right after writing the genesis header to disk leaves a
		// single complete header on disk before its index commit persists.
		if fileSize == BlockHeaderSize {
			genesis, readErr := h.readHeader(0)
			if readErr != nil {
				return classifyHeaderReadErr(h.indexType, 0, readErr)
			}
			genesisHash := genesis.BlockHash()
			if !genesisHash.IsEqual(netParams.GenesisHash) {
				return corruptErrf(
					"block header 0 (%v) does not match genesis %v",
					&genesisHash, netParams.GenesisHash,
				)
			}

			return h.resetGenesisIndex(netParams.GenesisHash)
		}

		return corruptErrf("block header index: %w", err)
	}
	if err != nil {
		return err
	}

	fileHeight := numHeaders - 1
	targetHeight := min(fileHeight, tipHeight)
	wantSize := (int64(targetHeight) + 1) * BlockHeaderSize

	// Trim any trailing partial bytes and unindexed records in one truncation so
	// Windows only runs a single close/truncate/reopen cycle.
	if fileSize > wantSize {
		if err := h.truncateToSize(wantSize); err != nil {
			return err
		}
	}

	latest, err := h.readHeader(targetHeight)
	if err != nil {
		return classifyHeaderReadErr(h.indexType, targetHeight, err)
	}
	latestHash := latest.BlockHash()

	switch {
	case targetHeight < tipHeight:
		// Recover pre-existing stores whose flat file lost its tail relative to
		// the committed index without forcing a full resync.
		return h.rollbackIndex(&latestHash, targetHeight)

	case !tipHash.IsEqual(&latestHash):
		return corruptErrf(
			"block header %d (%v) does not match index tip %v",
			targetHeight, &latestHash, tipHash,
		)
	}

	return nil
}

// FetchHeader attempts to retrieve a block header determined by the passed
// block height.
//
// NOTE: Part of the BlockHeaderStore interface.
func (h *blockHeaderStore) FetchHeader(hash *chainhash.Hash) (*wire.BlockHeader, uint32, error) {
	// Lock store for read.
	h.mtx.RLock()
	defer h.mtx.RUnlock()

	// First, we'll query the index to obtain the block height of the
	// passed block hash.
	height, err := h.heightFromHash(hash)
	if err != nil {
		return nil, 0, err
	}

	// With the height known, we can now read the header from disk.
	header, err := h.readHeader(height)
	if err != nil {
		return nil, 0, err
	}

	return &header, height, nil
}

// FetchHeaderByHeight attempts to retrieve a target block header based on a
// block height.
//
// NOTE: Part of the BlockHeaderStore interface.
func (h *blockHeaderStore) FetchHeaderByHeight(height uint32) (*wire.BlockHeader, error) {
	// Lock store for read.
	h.mtx.RLock()
	defer h.mtx.RUnlock()

	// For this query, we don't need to consult the index, and can instead
	// just seek into the flat file based on the target height and return
	// the full header.
	header, err := h.readHeader(height)
	if err != nil {
		return nil, err
	}

	return &header, nil
}

// FetchHeaderAncestors fetches the numHeaders block headers that are the
// ancestors of the target stop hash. A total of numHeaders+1 headers will be
// returned, as we'll walk back numHeaders distance to collect each header,
// then return the final header specified by the stop hash. We'll also return
// the starting height of the header range as well so callers can compute the
// height of each header without knowing the height of the stop hash.
//
// NOTE: Part of the BlockHeaderStore interface.
func (h *blockHeaderStore) FetchHeaderAncestors(numHeaders uint32,
	stopHash *chainhash.Hash) ([]wire.BlockHeader, uint32, error) {

	// Lock store for read to serialize with Close and Windows truncate-reopen.
	h.mtx.RLock()
	defer h.mtx.RUnlock()

	// First, we'll find the final header in the range, this will be the
	// ending height of our scan.
	endHeight, err := h.heightFromHash(stopHash)
	if err != nil {
		return nil, 0, err
	}
	if numHeaders > endHeight {
		return nil, 0, fmt.Errorf("cannot fetch %d header ancestors ending at height %d", numHeaders, endHeight)
	}
	startHeight := endHeight - numHeaders

	headers, err := h.readHeaderRange(startHeight, endHeight)
	if err != nil {
		return nil, 0, err
	}

	return headers, startHeight, nil
}

// HeightFromHash returns the height of a particular block header given its
// hash.
//
// NOTE: Part of the BlockHeaderStore interface.
func (h *blockHeaderStore) HeightFromHash(hash *chainhash.Hash) (uint32, error) {
	return h.heightFromHash(hash)
}

// RollbackBlockHeaders removes the specified number of block headers from the
// end of the chain. It returns a BlockStamp representing the new chain tip. If
// numHeaders is 0, it returns an empty BlockStamp without performing any
// operations.
//
// The function ensures rollback doesn't remove or go beyond the genesis block
// (height 0). It determines the current chain tip height, reads the header
// range to be removed along with the new tip header, updates the header indices
// to reflect the new chain tip, and truncates the headers file to remove the
// specified number of headers.
func (h *blockHeaderStore) RollbackBlockHeaders(n uint32) (*BlockStamp, error) {
	if n == 0 {
		return &BlockStamp{}, nil
	}

	// Lock store for rollback.
	h.mtx.Lock()
	defer h.mtx.Unlock()

	if err := h.repairPendingTruncate(); err != nil {
		return nil, err
	}

	// First, we'll obtain the latest height that the index knows of.
	_, chainTipHeight, err := h.chainTip()
	if err != nil {
		return nil, err
	}

	// Ensure the rollback doesn't remove or go beyond the genesis block.
	if n > chainTipHeight {
		return nil, fmt.Errorf("cannot roll back %d headers when "+
			"chain height is %d", n, chainTipHeight)
	}

	// With this height obtained, we'll use it to read the previous header
	// from disk, so we can populate our return value which requires the
	// prev header hash.
	headers, err := h.readHeaderRange(chainTipHeight-n, chainTipHeight)
	if err != nil {
		return nil, fmt.Errorf("failed to read headers range: %v", err)
	}
	prevHeader := headers[0]
	prevHeaderHash := prevHeader.BlockHash()

	// Transform to blockhashes for downstream operations, starting at
	// headers + 1 skipping the previous header.
	headersToTruncate := make([]*chainhash.Hash, len(headers)-1)
	for i, header := range headers[1:] {
		blkHash := header.BlockHash()
		headersToTruncate[i] = &blkHash
	}

	// The index is rolled back before the file. If we crash in between,
	// the file is left longer than the index tip, which is repaired on the
	// next startup, whereas the opposite order would leave an index
	// pointing past the end of the file.
	err = h.truncateIndices(&prevHeaderHash, headersToTruncate, true)
	if err != nil {
		return nil, err
	}

	wantSize := (int64(chainTipHeight-n) + 1) * BlockHeaderSize
	if err := h.truncateToSize(wantSize); err != nil {
		h.markTruncatePending(wantSize)
		return nil, err
	}

	return &BlockStamp{
		Height:    int32(chainTipHeight - n),
		Hash:      prevHeaderHash,
		Timestamp: prevHeader.Timestamp,
	}, nil
}

// RollbackLastBlock rollsback both the index, and on-disk header file by a
// _single_ header. This method is meant to be used in the case of re-org which
// disconnects the latest block header from the end of the main chain. The
// information about the new header tip after truncation is returned.
//
// NOTE: Part of the BlockHeaderStore interface.
func (h *blockHeaderStore) RollbackLastBlock() (*BlockStamp, error) {
	return h.RollbackBlockHeaders(1)
}

// BlockHeader is a block header that also has its height included.
type BlockHeader struct {
	*wire.BlockHeader

	// Height is the height of this block header within the current main
	// chain.
	Height uint32
}

// toIndexEntry converts the BlockHeader into a matching headerEntry. This
// method is used when a header is to be written to disk.
func (b *BlockHeader) toIndexEntry() headerEntry {
	return headerEntry{
		hash:   b.BlockHash(),
		height: b.Height,
	}
}

// WriteHeaders writes a set of headers to disk and updates the index in a
// single atomic transaction.
//
// NOTE: Part of the BlockHeaderStore interface.
func (h *blockHeaderStore) WriteHeaders(hdrs ...BlockHeader) error {
	// Lock store for write.
	h.mtx.Lock()
	defer h.mtx.Unlock()

	// Skip empty batches to avoid an unnecessary file sync.
	if len(hdrs) == 0 {
		return nil
	}

	// First, we'll grab a buffer from the write buffer pool so we an
	// reduce our total number of allocations, and also write the headers
	// in a single swoop.
	headerBuf := headerBufPool.Get().(*bytes.Buffer)
	headerBuf.Reset()
	defer headerBufPool.Put(headerBuf)

	// Next, we'll write out all the passed headers in series into the
	// buffer we just extracted from the pool.
	for _, header := range hdrs {
		if err := header.Serialize(headerBuf); err != nil {
			return err
		}
	}

	// With all the headers written to the buffer, we'll now write out the
	// entire batch in a single write call.
	preWriteSize, err := h.appendRawFrom(headerBuf.Bytes())
	if err != nil {
		return err
	}

	// Once those are written, we'll then collate all the headers into
	// headerEntry instances so we can write them all into the index in a
	// single atomic batch.
	headerLocs := make([]headerEntry, len(hdrs))
	for i, header := range hdrs {
		headerLocs[i] = header.toIndexEntry()
	}

	// Attempt to add the headers to the database. If this fails, we'll need
	// to roll back any changes to the header file to maintain consistency.
	// The rollback process bases on the number of header serialized. If
	// both the initial operation and the rollback fail, we return
	// a detailed error explaining both failures to aid in debugging.
	if err := h.addHeaders(headerLocs); err != nil {
		headersToRollback := len(hdrs)
		truncateErr := h.truncateToSize(preWriteSize)
		if truncateErr != nil {
			h.markTruncatePending(preWriteSize)
			return fmt.Errorf("failed to rollback block headers "+
				"from binary file to previous valid state: "+
				"%v, error writing to database: %v, headers "+
				"to rollback: %d", truncateErr, err,
				headersToRollback)
		}
		return fmt.Errorf("failed to add block headers to db: %v", err)
	}

	return nil
}

// blockLocatorFromHash takes a given block hash and then creates a block
// locator using it as the root of the locator. We'll start by taking a single
// step backwards, then keep doubling the distance until genesis after we get
// 10 locators.
//
// TODO(roasbeef): make into single transaction.
func (h *blockHeaderStore) blockLocatorFromHash(hash *chainhash.Hash) (
	blockchain.BlockLocator, error) {

	var locator blockchain.BlockLocator

	// Append the initial hash
	locator = append(locator, hash)

	// If hash isn't found in DB or this is the genesis block, return the
	// locator as is.
	height, err := h.heightFromHash(hash)
	if height == 0 || err != nil {
		return locator, nil
	}

	decrement := uint32(1)
	for height > 0 && len(locator) < wire.MaxBlockLocatorsPerMsg {
		// Decrement by 1 for the first 10 blocks, then double the jump
		// until we get to the genesis hash
		if len(locator) > 10 {
			decrement *= 2
		}

		if decrement > height {
			height = 0
		} else {
			height -= decrement
		}

		// Read directly because callers already hold h.mtx.RLock(); calling
		// FetchHeaderByHeight would recursively re-lock and deadlock against a
		// waiting writer or Close.
		blockHeader, err := h.readHeader(height)
		if err != nil {
			return locator, err
		}
		headerHash := blockHeader.BlockHash()

		locator = append(locator, &headerHash)
	}

	return locator, nil
}

// LatestBlockLocator returns the latest block locator object based on the tip
// of the current main chain from the PoV of the database and flat files.
//
// NOTE: Part of the BlockHeaderStore interface.
func (h *blockHeaderStore) LatestBlockLocator() (blockchain.BlockLocator, error) {
	// Lock store for read.
	h.mtx.RLock()
	defer h.mtx.RUnlock()

	var locator blockchain.BlockLocator

	chainTipHash, _, err := h.chainTip()
	if err != nil {
		return locator, err
	}

	return h.blockLocatorFromHash(chainTipHash)
}

// BlockLocatorFromHash computes a block locator given a particular hash. The
// standard algorithm to compute block locators is employed.
func (h *blockHeaderStore) BlockLocatorFromHash(hash *chainhash.Hash) (
	blockchain.BlockLocator, error) {

	// Lock store for read.
	h.mtx.RLock()
	defer h.mtx.RUnlock()

	return h.blockLocatorFromHash(hash)
}

// CheckConnectivity cycles through all of the block headers on disk, from last
// to first, and makes sure they all connect to each other. Additionally, at
// each block header, we also ensure that the index entry for that height and
// hash also match up properly.
func (h *blockHeaderStore) CheckConnectivity() error {
	// Lock store for read.
	h.mtx.RLock()
	defer h.mtx.RUnlock()

	return walletdb.View(h.db, func(tx walletdb.ReadTx) error {
		// First, we'll fetch the chain tip so we can start our
		// backwards scan.
		_, tipHeight, err := h.chainTipWithTx(tx)
		if err != nil {
			return err
		}

		// With the height extracted, we'll now read the _last_ block
		// header within the file before we kick off our connectivity
		// loop.
		header, err := h.readHeader(tipHeight)
		if err != nil {
			return err
		}

		// We'll now cycle backwards, seeking backwards along the
		// header file to ensure each header connects properly and the
		// index entries are also accurate. To do this, we start from a
		// height of one before our current tip.
		var newHeader wire.BlockHeader
		for height := tipHeight - 1; height > 0; height-- {
			// First, read the block header for this block height,
			// and also compute the block hash for it.
			newHeader, err = h.readHeader(height)
			if err != nil {
				return fmt.Errorf("couldn't retrieve header "+
					"%s: %s", header.PrevBlock, err)
			}
			newHeaderHash := newHeader.BlockHash()

			// With the header retrieved, we'll now fetch the
			// height for this current header hash to ensure the
			// on-disk state and the index matches up properly.
			indexHeight, err := h.heightFromHashWithTx(
				tx, &newHeaderHash,
			)
			if err != nil {
				return fmt.Errorf("index and on-disk file "+
					"out of sync at height: %v", height)
			}

			// With the index entry retrieved, we'll now assert
			// that the height matches up with our current height
			// in this backwards walk.
			if indexHeight != height {
				return fmt.Errorf("index height isn't " +
					"monotonically increasing")
			}

			// Finally, we'll assert that this new header is
			// actually the prev header of the target header from
			// the last loop. This ensures connectivity.
			if newHeader.BlockHash() != header.PrevBlock {
				return fmt.Errorf("block %s doesn't match "+
					"block %s's PrevBlock (%s)",
					newHeader.BlockHash(),
					header.BlockHash(), header.PrevBlock)
			}

			// As all the checks have passed, we'll now reset our
			// header pointer to this current location, and
			// continue our backwards walk.
			header = newHeader
		}

		return nil
	})
}

// ChainTip returns the best known block header and height for the
// blockHeaderStore.
//
// NOTE: Part of the BlockHeaderStore interface.
func (h *blockHeaderStore) ChainTip() (*wire.BlockHeader, uint32, error) {
	// Lock store for read.
	h.mtx.RLock()
	defer h.mtx.RUnlock()

	_, tipHeight, err := h.chainTip()
	if err != nil {
		return nil, 0, fmt.Errorf("unable to fetch chain tip: %v", err)
	}

	latestHeader, err := h.readHeader(tipHeight)
	if err != nil {
		return nil, 0, fmt.Errorf("unable to read block header: %v", err)
	}

	return &latestHeader, tipHeight, nil
}

// FilterHeaderStore defines the interface for storing and retrieving filter
// headers.
type FilterHeaderStore interface {
	// ChainTip returns the hash and height of the latest filter header.
	ChainTip() (*chainhash.Hash, uint32, error)

	// FetchHeader fetches the filter header for a specific block hash.
	FetchHeader(hash *chainhash.Hash) (*chainhash.Hash, error)

	// FetchHeaderAncestors fetches the given number of headers starting
	// from the specified stop hash and working backwards.
	FetchHeaderAncestors(numHeaders uint32,
		stopHash *chainhash.Hash) ([]chainhash.Hash, uint32, error)

	// FetchHeaderByHeight fetches the filter header for a specific block
	// height.
	FetchHeaderByHeight(height uint32) (*chainhash.Hash, error)

	// WriteHeaders writes a set of filter headers to the store.
	WriteHeaders(hdrs ...FilterHeader) error

	// RollbackLastBlock rolls back the last block, returning the new tip
	// after rollback.
	RollbackLastBlock(newTip *chainhash.Hash) (*BlockStamp, error)
}

// filterHeaderStore is an implementation of a fully fledged database for any
// variant of filter headers. The filterHeaderStore combines a flat file to
// store the block headers with a database instance for managing the index into
// the set of flat files.
type filterHeaderStore struct {
	*headerStore
}

// Compile-time assertions to ensure filterHeaderStore implements
// FilterHeaderStore and io.Closer.
var (
	_ FilterHeaderStore = (*filterHeaderStore)(nil)
	_ io.Closer         = (*filterHeaderStore)(nil)
)

func genesisFilterHeaderHash(filterType HeaderType,
	netParams *chaincfg.Params) (chainhash.Hash, error) {

	switch filterType {
	case RegularFilter:
		basicFilter, err := builder.BuildBasicFilter(
			netParams.GenesisBlock, nil,
		)
		if err != nil {
			return chainhash.Hash{}, err
		}

		return builder.MakeHeaderForFilter(
			basicFilter,
			netParams.GenesisBlock.BlockHeader().PrevBlock,
		)

	default:
		return chainhash.Hash{}, fmt.Errorf("unknown filter type: %v", filterType)
	}
}

// NewFilterHeaderStore returns a new instance of the FilterHeaderStore based
// on a target file path, filter type, and target net parameters. These
// parameters are required as if this is the initial start up of the
// FilterHeaderStore, then the initial genesis filter header will need to be
// inserted.
//
// A file and index that disagree on the tip are reconciled by trimming
// whichever is ahead, and clamping against the block header tip when present.
// Unrecoverable on-disk inconsistency returns an error wrapping
// ErrHeaderStoreCorrupt; transient OS or database errors are returned
// unwrapped.
func NewFilterHeaderStore(filePath string, db walletdb.DB,
	filterType HeaderType, netParams *chaincfg.Params,
	headerStateAssertion *FilterHeader) (_ FilterHeaderStore, err error) {

	fStore, err := newHeaderStore(db, filePath, filterType)
	if err != nil {
		return nil, err
	}

	fhs := &filterHeaderStore{
		fStore,
	}

	// Release the file handle on constructor failure so callers on Windows can
	// move or remove the file immediately.
	defer func() {
		if err != nil {
			_ = fhs.Close()
		}
	}()

	headerSize, err := filterType.Size()
	if err != nil {
		return nil, err
	}

	fileSize, err := fhs.size()
	if err != nil {
		return nil, err
	}

	// If the file holds no complete header (empty or partial genesis), reset to
	// genesis.
	if fileSize < int64(headerSize) {
		if fileSize > 0 {
			if err := fhs.truncateToSize(0); err != nil {
				return nil, err
			}
		}

		genesisFilterHash, err := genesisFilterHeaderHash(filterType, netParams)
		if err != nil {
			return nil, err
		}

		genesisHeader := FilterHeader{
			HeaderHash: *netParams.GenesisHash,
			FilterHash: genesisFilterHash,
			Height:     0,
		}
		if err := fhs.WriteHeaders(genesisHeader); err != nil {
			return nil, err
		}

		return fhs, nil
	}

	// Reconcile the flat file against the index before checking
	// headerStateAssertion so orphaned bytes past the tip cannot trigger a
	// spurious reset.
	if err := fhs.reconcile(db, filterType, netParams, headerSize); err != nil {
		return nil, err
	}

	// If we have a state assertion then we'll check it now to see if we
	// need to modify our filter header files before we proceed.
	if headerStateAssertion != nil {
		reset, err := fhs.maybeResetHeaderState(
			headerStateAssertion,
		)
		if err != nil {
			return nil, err
		}

		// If the filter header store was reset, we'll re-initialize it
		// to recreate our on-disk state.
		if reset {
			return NewFilterHeaderStore(
				filePath, db, filterType, netParams, nil,
			)
		}
	}

	return fhs, nil
}

// reconcile aligns the filter header flat file and index on startup, ensuring
// the filter tip never exceeds the block header tip when one is present.
func (f *filterHeaderStore) reconcile(db walletdb.DB, filterType HeaderType,
	netParams *chaincfg.Params, headerSize int) error {

	fileSize, err := f.size()
	if err != nil {
		return err
	}
	numHeaders := uint32(fileSize / int64(headerSize))
	if numHeaders == 0 {
		return corruptErrf("filter header file has no complete headers (%d bytes)", fileSize)
	}

	// Verify offset 0 against the deterministic genesis filter header before
	// mutating the index or file so a corrupted genesis entry cannot silently
	// poison blockManager checkpoint verification.
	genesisFilterHash, err := genesisFilterHeaderHash(filterType, netParams)
	if err != nil {
		return err
	}
	gotGenesis, err := f.readHeader(0)
	if err != nil {
		return classifyHeaderReadErr(f.indexType, 0, err)
	}
	if !gotGenesis.IsEqual(&genesisFilterHash) {
		return corruptErrf(
			"filter header 0 (%v) does not match genesis %v",
			gotGenesis, &genesisFilterHash,
		)
	}

	fileHeight := numHeaders - 1
	blockIndex := &headerIndex{db: db, indexType: Block}

	var (
		targetHeight uint32
		updateTip    bool
	)

	_, tipHeight, err := f.chainTip()
	switch {
	case errors.Is(err, ErrHeightNotFound):
		// The block index dropped the block that regFilterTip pointed to. Clamp
		// to the lower of the filter file and the surviving block tip.
		_, blockHeight, blockErr := blockIndex.chainTip()
		if errors.Is(blockErr, errTipNotFound) || errors.Is(blockErr, ErrHeightNotFound) {
			return corruptErrf("block header index: %w", blockErr)
		}
		if blockErr != nil {
			return blockErr
		}
		targetHeight = min(fileHeight, blockHeight)
		updateTip = true

	case errors.Is(err, errTipNotFound):
		// A crash right after writing the genesis filter header to disk leaves
		// one complete verified record on disk before regFilterTip commits.
		if fileSize == int64(headerSize) {
			// Verify the block index holds genesis at height 0 when present so
			// recovery cannot persist a dangling regFilterTip that fails later.
			_, _, blockErr := blockIndex.chainTip()
			switch {
			case blockErr == nil:
				height, hErr := f.heightFromHash(netParams.GenesisHash)
				if errors.Is(hErr, ErrHashNotFound) {
					return corruptErrf(
						"filter header index: genesis block %v not indexed: %w",
						netParams.GenesisHash, hErr,
					)
				}
				if hErr != nil {
					return hErr
				}
				if height != 0 {
					return corruptErrf(
						"filter header index: genesis block %v indexed at height %d",
						netParams.GenesisHash, height,
					)
				}
			case errors.Is(blockErr, errTipNotFound):
				// Standalone filter store with no block tip recorded yet.
			case errors.Is(blockErr, ErrHeightNotFound):
				return corruptErrf("block header index: %w", blockErr)
			default:
				return blockErr
			}

			return f.truncateIndices(netParams.GenesisHash, nil, false)
		}

		return corruptErrf("filter header index: %w", err)

	case err != nil:
		return err

	default:
		targetHeight = tipHeight
		// Filter headers cannot remain ahead of the block header tip (for
		// example if stale index entries survived above blockTip).
		_, blockHeight, blockErr := blockIndex.chainTip()
		switch {
		case blockErr == nil:
			if targetHeight > blockHeight {
				targetHeight = blockHeight
				updateTip = true
			}
		case errors.Is(blockErr, errTipNotFound):
			// Standalone filter store with no block tip recorded yet.
		case errors.Is(blockErr, ErrHeightNotFound):
			return corruptErrf("block header index: %w", blockErr)
		default:
			return blockErr
		}

		if fileHeight < targetHeight {
			targetHeight = fileHeight
			updateTip = true
		}
	}

	// Update the index before truncating the file so a crash in between leaves
	// the file longer than the index rather than shorter.
	if updateTip {
		if err := f.setTipAtHeight(targetHeight); err != nil {
			return err
		}
	}

	wantSize := (int64(targetHeight) + 1) * int64(headerSize)
	if fileSize > wantSize {
		if err := f.truncateToSize(wantSize); err != nil {
			return err
		}
	}

	return nil
}

// maybeResetHeaderState will reset the header state if the header assertion
// fails, but only if the target height is found. The boolean returned indicates
// that header state was reset.
func (f *filterHeaderStore) maybeResetHeaderState(
	headerStateAssertion *FilterHeader) (bool, error) {

	// First, we'll attempt to locate the header at this height. If no such
	// header is found, then we'll exit early.
	assertedHeader, err := f.FetchHeaderByHeight(
		headerStateAssertion.Height,
	)
	var notFound *ErrHeaderNotFound
	if errors.As(err, &notFound) &&
		(errors.Is(notFound.error, io.EOF) || errors.Is(notFound.error, io.ErrUnexpectedEOF)) {

		return false, nil
	}
	if err != nil {
		return false, err
	}

	// If our on disk state and the provided header assertion don't match,
	// then we'll purge this state so we can sync it anew once we fully
	// start up.
	if *assertedHeader != headerStateAssertion.FilterHash {
		// Close the file before removing it. This is required by some
		// OS, e.g., Windows.
		if err := f.file.Close(); err != nil {
			return true, err
		}
		if err := os.Remove(f.file.Name()); err != nil {
			return true, err
		}
		return true, nil
	}

	return false, nil
}

// FetchHeader returns the filter header that corresponds to the passed block
// height.
//
// NOTE: Part of the FilterHeaderStore interface.
func (f *filterHeaderStore) FetchHeader(
	hash *chainhash.Hash) (*chainhash.Hash, error) {

	// Lock store for read.
	f.mtx.RLock()
	defer f.mtx.RUnlock()

	height, err := f.heightFromHash(hash)
	if err != nil {
		return nil, err
	}

	return f.readHeader(height)
}

// FetchHeaderByHeight returns the filter header for a particular block height.
//
// NOTE: Part of the FilterHeaderStore interface.
func (f *filterHeaderStore) FetchHeaderByHeight(
	height uint32) (*chainhash.Hash, error) {

	// Lock store for read.
	f.mtx.RLock()
	defer f.mtx.RUnlock()

	return f.readHeader(height)
}

// FetchHeaderAncestors fetches the numHeaders filter headers that are the
// ancestors of the target stop block hash. A total of numHeaders+1 headers will be
// returned, as we'll walk back numHeaders distance to collect each header,
// then return the final header specified by the stop hash. We'll also return
// the starting height of the header range as well so callers can compute the
// height of each header without knowing the height of the stop hash.
//
// NOTE: Part of the FilterHeaderStore interface.
func (f *filterHeaderStore) FetchHeaderAncestors(numHeaders uint32,
	stopHash *chainhash.Hash) ([]chainhash.Hash, uint32, error) {

	// Lock store for read to serialize with Close and Windows truncate-reopen.
	f.mtx.RLock()
	defer f.mtx.RUnlock()

	// First, we'll find the final header in the range, this will be the
	// ending height of our scan.
	endHeight, err := f.heightFromHash(stopHash)
	if err != nil {
		return nil, 0, err
	}
	if numHeaders > endHeight {
		return nil, 0, fmt.Errorf("cannot fetch %d header ancestors ending at height %d", numHeaders, endHeight)
	}
	startHeight := endHeight - numHeaders

	headers, err := f.readHeaderRange(startHeight, endHeight)
	if err != nil {
		return nil, 0, err
	}

	return headers, startHeight, nil
}

// FilterHeader represents a filter header (basic or extended). The filter
// header itself is coupled with the block height and hash of the filter's
// block.
type FilterHeader struct {
	// HeaderHash is the hash of the block header that this filter header
	// corresponds to.
	HeaderHash chainhash.Hash

	// FilterHash is the filter header itself.
	FilterHash chainhash.Hash

	// Height is the block height of the filter header in the main chain.
	Height uint32
}

// toIndexEntry converts the filter header into a index entry to be stored
// within the database.
func (f *FilterHeader) toIndexEntry() headerEntry {
	return headerEntry{
		hash:   f.HeaderHash,
		height: f.Height,
	}
}

// WriteHeaders writes a batch of filter headers to persistent storage. The
// headers themselves are appended to the flat file, and then the index updated
// to reflect the new entries.
//
// NOTE: Part of the FilterHeaderStore interface.
func (f *filterHeaderStore) WriteHeaders(hdrs ...FilterHeader) error {
	// Lock store for write.
	f.mtx.Lock()
	defer f.mtx.Unlock()

	// If there are 0 headers to be written, return immediately. This
	// prevents the newTip assignment from panicking because of an index
	// of -1.
	if len(hdrs) == 0 {
		return nil
	}

	// First, we'll grab a buffer from the write buffer pool so we an
	// reduce our total number of allocations, and also write the headers
	// in a single swoop.
	headerBuf := headerBufPool.Get().(*bytes.Buffer)
	headerBuf.Reset()
	defer headerBufPool.Put(headerBuf)

	// Next, we'll write out all the passed headers in series into the
	// buffer we just extracted from the pool.
	for _, header := range hdrs {
		if _, err := headerBuf.Write(header.FilterHash[:]); err != nil {
			return err
		}
	}

	// With all the headers written to the buffer, we'll now write out the
	// entire batch in a single write call.
	preWriteSize, err := f.appendRawFrom(headerBuf.Bytes())
	if err != nil {
		return err
	}

	// As the block headers should already be written, we only need to
	// update the tip pointer for this particular header type.
	newTip := hdrs[len(hdrs)-1].toIndexEntry().hash

	// Attempt to add the headers to the database. If this fails, we'll need
	// to roll back any changes to the header file to maintain consistency.
	// The rollback process bases on the number of header serialized. If
	// both the initial operation and the rollback fail, we return
	// a detailed error explaining both failures to aid in debugging.
	if err := f.truncateIndices(&newTip, nil, false); err != nil {
		truncateErr := f.truncateToSize(preWriteSize)
		if truncateErr != nil {
			f.markTruncatePending(preWriteSize)
			return fmt.Errorf("failed to rollback filter headers "+
				"binary file to previous valid state: %v, "+
				"error writing to database: %v", truncateErr,
				err)
		}
		return fmt.Errorf("failed to add filter headers to db: %v", err)
	}

	return nil
}

// ChainTip returns the latest filter header and height known to the
// FilterHeaderStore.
//
// NOTE: Part of the FilterHeaderStore interface.
func (f *filterHeaderStore) ChainTip() (*chainhash.Hash, uint32, error) {
	// Lock store for read.
	f.mtx.RLock()
	defer f.mtx.RUnlock()

	_, tipHeight, err := f.chainTip()
	if err != nil {
		return nil, 0, fmt.Errorf("unable to fetch chain tip: %v", err)
	}

	latestHeader, err := f.readHeader(tipHeight)
	if err != nil {
		return nil, 0, fmt.Errorf("unable to read filter header: %v", err)
	}

	return latestHeader, tipHeight, nil
}

// RollbackLastBlock rollsback both the index, and on-disk header file by a
// _single_ filter header. This method is meant to be used in the case of
// re-org which disconnects the latest filter header from the end of the main
// chain. The information about the latest header tip after truncation is
// returned.
//
// NOTE: Part of the FilterHeaderStore interface.
func (f *filterHeaderStore) RollbackLastBlock(
	newTip *chainhash.Hash) (*BlockStamp, error) {

	// Lock store for write.
	f.mtx.Lock()
	defer f.mtx.Unlock()

	if err := f.repairPendingTruncate(); err != nil {
		return nil, err
	}

	// First, we'll obtain the latest height that the index knows of.
	_, chainTipHeight, err := f.chainTip()
	if err != nil {
		return nil, err
	}

	// With this height obtained, we'll use it to read what will be the new
	// chain tip from disk.
	newHeightTip := chainTipHeight - 1
	newHeaderTip, err := f.readHeader(newHeightTip)
	if err != nil {
		return nil, err
	}

	// Now that we have the information we need to return from this
	// function, we can now truncate both the header file and the index.
	// The index is rolled back before the file so that a crash in between
	// leaves the file longer than the index tip, which is repaired on the
	// next startup.
	err = f.truncateIndices(newTip, []*chainhash.Hash{}, false)
	if err != nil {
		return nil, err
	}

	wantSize := (int64(newHeightTip) + 1) * RegularFilterHeaderSize
	if err := f.truncateToSize(wantSize); err != nil {
		f.markTruncatePending(wantSize)
		return nil, err
	}

	// TODO(roasbeef): return chain hash also?
	return &BlockStamp{
		Height: int32(newHeightTip),
		Hash:   *newHeaderTip,
	}, nil
}
