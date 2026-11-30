// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wire

import (
	"bytes"
	"io"
	"net"
	"reflect"
	"runtime"
	"testing"
	"time"

	"github.com/davecgh/go-spew/spew"
	"github.com/pearl-research-labs/pearl/node/chaincfg/chainhash"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// makeV2LongForm is a convenience function to make a v2 message in its long form: a zero byte, the command name padded
// to CommandSize, then the payload. It is used to force errors when reading messages.
func makeV2LongForm(command string, payload ...byte) []byte {
	buf := make([]byte, 1+CommandSize, 1+CommandSize+len(payload))
	copy(buf[1:], command)
	return append(buf, payload...)
}

// TestMessage tests the Read/WriteV2MessageN API.
func TestMessage(t *testing.T) {
	pver := ProtocolVersion

	// Create the various types of messages to test.

	// MsgVersion.
	addrYou := &net.TCPAddr{IP: net.ParseIP("192.168.0.1"), Port: 8333}
	you := NewNetAddress(addrYou, SFNodeNetwork)
	you.Timestamp = time.Time{} // Version message has zero value timestamp.
	addrMe := &net.TCPAddr{IP: net.ParseIP("127.0.0.1"), Port: 8333}
	me := NewNetAddress(addrMe, SFNodeNetwork)
	me.Timestamp = time.Time{} // Version message has zero value timestamp.
	msgVersion := NewMsgVersion(me, you, 123123, 0)

	msgVerack := NewMsgVerAck()
	msgGetAddr := NewMsgGetAddr()
	msgAddr := NewMsgAddr()
	msgGetBlocks := NewMsgGetBlocks(&chainhash.Hash{})
	msgBlock := &blockOne
	msgInv := NewMsgInv()
	msgGetData := NewMsgGetData()
	msgNotFound := NewMsgNotFound()
	msgTx := NewMsgTx(1)
	msgPing := NewMsgPing(123123)
	msgPong := NewMsgPong(123123)
	msgGetHeaders := NewMsgGetHeaders()
	msgHeaders := NewMsgHeaders()
	msgReject := NewMsgReject("block", RejectDuplicate, "duplicate block")
	msgGetCFilters := NewMsgGetCFilters(GCSFilterRegular, 0, &chainhash.Hash{})
	msgGetCFHeaders := NewMsgGetCFHeaders(GCSFilterRegular, 0, &chainhash.Hash{})
	msgGetCFCheckpt := NewMsgGetCFCheckpt(GCSFilterRegular, &chainhash.Hash{})
	msgCFilter := NewMsgCFilter(GCSFilterRegular, &chainhash.Hash{},
		[]byte("payload"))
	msgCFHeaders := NewMsgCFHeaders()
	msgCFCheckpt := NewMsgCFCheckpt(GCSFilterRegular, &chainhash.Hash{}, 0)

	// The expected sizes are the payload plus the v2 message type: one byte for a message with a short ID, or a zero
	// byte and the 12-byte command name for the others (version, verack, getaddr and reject here).
	tests := []struct {
		in    Message // Value to encode
		out   Message // Expected decoded value
		pver  uint32  // Protocol version for wire encoding
		bytes int     // Expected num bytes written
	}{
		{msgVersion, msgVersion, pver, 116},
		{msgVerack, msgVerack, pver, 13},
		{msgGetAddr, msgGetAddr, pver, 13},
		{msgAddr, msgAddr, pver, 2},
		{msgGetBlocks, msgGetBlocks, pver, 38},
		// 1 short ID + 212 cert (CertificateV1 with 8-byte proof) + 108 header + 1 varint + 134 tx
		{msgBlock, msgBlock, pver, 456},
		{msgInv, msgInv, pver, 2},
		{msgGetData, msgGetData, pver, 2},
		{msgNotFound, msgNotFound, pver, 2},
		{msgTx, msgTx, pver, 11},
		{msgPing, msgPing, pver, 9},
		{msgPong, msgPong, pver, 9},
		{msgGetHeaders, msgGetHeaders, pver, 39},
		{msgHeaders, msgHeaders, pver, 2},
		{msgReject, msgReject, pver, 68},
		{msgGetCFilters, msgGetCFilters, pver, 38},
		{msgGetCFHeaders, msgGetCFHeaders, pver, 38},
		{msgGetCFCheckpt, msgGetCFCheckpt, pver, 34},
		{msgCFilter, msgCFilter, pver, 42},
		{msgCFHeaders, msgCFHeaders, pver, 67},
		{msgCFCheckpt, msgCFCheckpt, pver, 35},
	}

	t.Logf("Running %d tests", len(tests))
	for i, test := range tests {
		// Encode to wire format.
		var buf bytes.Buffer
		nw, err := WriteV2MessageN(&buf, test.in, test.pver, BaseEncoding)
		if err != nil {
			t.Errorf("WriteV2MessageN #%d error %v", i, err)
			continue
		}

		// Ensure the number of bytes written match the expected value.
		if nw != test.bytes || buf.Len() != test.bytes {
			t.Errorf("WriteV2MessageN #%d unexpected num bytes "+
				"written - got %d (buffered %d), want %d", i, nw, buf.Len(), test.bytes)
		}

		// Decode from wire format.
		msg, _, err := ReadV2MessageN(buf.Bytes(), test.pver, BaseEncoding)
		if err != nil {
			t.Errorf("ReadV2MessageN #%d error %v, msg %v", i, err,
				spew.Sdump(msg))
			continue
		}
		if !reflect.DeepEqual(msg, test.out) {
			t.Errorf("ReadV2MessageN #%d\n got: %v want: %v", i,
				spew.Sdump(msg), spew.Sdump(test.out))
			continue
		}
	}
}

// TestReadV2MessageWireErrors performs negative tests against wire decoding into
// concrete messages to confirm error paths work correctly.
func TestReadV2MessageWireErrors(t *testing.T) {
	pver := ProtocolVersion

	// Ensure message errors are as expected with no function specified.
	wantErr := "something bad happened"
	testErr := MessageError{Description: wantErr}
	if testErr.Error() != wantErr {
		t.Errorf("MessageError: wrong error - got %v, want %v",
			testErr.Error(), wantErr)
	}

	// Ensure message errors are as expected with a function specified.
	wantFunc := "foo"
	testErr = MessageError{Func: wantFunc, Description: wantErr}
	if testErr.Error() != wantFunc+": "+wantErr {
		t.Errorf("MessageError: wrong error - got %v, want %v",
			testErr.Error(), wantErr)
	}

	// A message that exceeds the max overall message length.
	exceedMaxPayloadBytes := append([]byte{v2Messages[CmdBlock]}, make([]byte, MaxProtocolMessageLength+1)...)

	tests := []struct {
		name      string
		plaintext []byte // Wire encoding
		readErr   error  // Expected read error, nil for any error that is not a MessageError
	}{
		{"empty plaintext", []byte{}, nil},
		{"long form shorter than a command name", []byte{0x00, 'i', 'n', 'v'}, nil},
		{"unassigned short ID", []byte{0xff}, ErrUnknownMessage},
		{"valid, but unsupported command", makeV2LongForm("bogus"), ErrUnknownMessage},
		{"exceed max overall message payload length", exceedMaxPayloadBytes, &MessageError{}},
		{"exceed max allowed payload for a message of a specific type", makeV2LongForm(CmdGetAddr, 0x00), &MessageError{}},
		// An addr starts with a varint of the number of addresses in the message. Claim there are two, but don't
		// provide them.
		{"valid command, but wrong format", []byte{v2Messages[CmdAddr], 0x02}, io.EOF},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			msg, payload, err := ReadV2MessageN(test.plaintext, pver, BaseEncoding)
			require.Error(t, err)
			require.Nil(t, msg)
			require.Nil(t, payload)

			var msgErr *MessageError
			switch test.readErr.(type) {
			case nil:
				require.NotErrorAs(t, err, &msgErr)
			case *MessageError:
				require.ErrorAs(t, err, &msgErr)
			default:
				require.ErrorIs(t, err, test.readErr)
			}
		})
	}
}

// TestReadV2MessageRetiredMessages verifies that the BIP0037 and BIP0035 messages decode as unknown messages, by
// their BIP0324 short IDs and by their long-form commands, so that a peer ignores them.
func TestReadV2MessageRetiredMessages(t *testing.T) {
	for _, id := range []byte{6, 7, 8, 15, 16} {
		_, _, err := ReadV2MessageN([]byte{id, 0x01}, ProtocolVersion, LatestEncoding)
		require.ErrorIs(t, err, ErrUnknownMessage, "short ID %d", id)
	}

	for _, cmd := range []string{"filteradd", "filterclear", "filterload", "mempool", "merkleblock"} {
		_, exists := v2Messages[cmd]
		require.False(t, exists, "%s must have no short ID", cmd)

		plaintext := make([]byte, 1+CommandSize, 2+CommandSize)
		copy(plaintext[1:], cmd)
		_, _, err := ReadV2MessageN(append(plaintext, 0x01), ProtocolVersion, LatestEncoding)
		require.ErrorIs(t, err, ErrUnknownMessage, cmd)
	}
}

func TestReadV2MessageTrailingBytes(t *testing.T) {
	t.Parallel()

	// Empty inv (count 0) followed by one unconsumed byte.
	payload := []byte{v2Messages[CmdInv], 0x00, 0xaa}

	_, _, err := ReadV2MessageN(payload, ProtocolVersion, BaseEncoding)

	var msgErr *MessageError
	require.ErrorAs(t, err, &msgErr)
	assert.Contains(t, msgErr.Description, "extra bytes")
}

// TestWriteV2MessageWireErrors performs negative tests against wire encoding from
// concrete messages to confirm error paths work correctly.
func TestWriteV2MessageWireErrors(t *testing.T) {
	pver := ProtocolVersion
	wireErr := &MessageError{}

	// The fake messages have no short ID, so they are written in the long form: a zero byte and the command name.
	const longFormLen = 1 + CommandSize

	// Fake message with a command that is too long.
	badCommandMsg := &fakeMessage{command: "somethingtoolong"}

	// Fake message with a problem during encoding
	encodeErrMsg := &fakeMessage{forceEncodeErr: true}

	// Fake message that has payload which exceeds max overall message size.
	exceedOverallPayload := make([]byte, MaxProtocolMessageLength+1)
	exceedOverallPayloadErrMsg := &fakeMessage{payload: exceedOverallPayload}

	// Fake message that has payload which exceeds max allowed per message.
	exceedPayload := make([]byte, 1)
	exceedPayloadErrMsg := &fakeMessage{payload: exceedPayload, forceLenErr: true}

	// Fake message that is used to force errors in the message type and
	// payload writes.
	bogusPayload := []byte{0x01, 0x02, 0x03, 0x04}
	bogusMsg := &fakeMessage{command: "bogus", payload: bogusPayload}

	tests := []struct {
		msg   Message // Message to encode
		pver  uint32  // Protocol version for wire encoding
		max   int     // Max size of fixed buffer to induce errors
		err   error   // Expected error
		bytes int     // Expected num bytes written
	}{
		// Command too long.
		{badCommandMsg, pver, 0, wireErr, 0},
		// Force error in payload encode.
		{encodeErrMsg, pver, longFormLen, wireErr, longFormLen},
		// Force error due to exceeding max overall message payload size.
		{exceedOverallPayloadErrMsg, pver, longFormLen, wireErr, longFormLen},
		// Force error due to exceeding max payload for message type.
		{exceedPayloadErrMsg, pver, longFormLen, wireErr, longFormLen},
		// Force error in message type write.
		{bogusMsg, pver, 0, io.ErrShortWrite, 0},
		// Force error in payload write.
		{bogusMsg, pver, longFormLen, io.ErrShortWrite, longFormLen},
	}

	t.Logf("Running %d tests", len(tests))
	for i, test := range tests {
		// Encode wire format.
		w := newFixedWriter(test.max)
		nw, err := WriteV2MessageN(w, test.msg, test.pver, BaseEncoding)
		if reflect.TypeOf(err) != reflect.TypeOf(test.err) {
			t.Errorf("WriteV2MessageN #%d wrong error got: %v <%T>, "+
				"want: %T", i, err, err, test.err)
			continue
		}

		// Ensure the number of bytes written match the expected value.
		if nw != test.bytes {
			t.Errorf("WriteV2MessageN #%d unexpected num bytes "+
				"written - got %d, want %d", i, nw, test.bytes)
		}

		// For errors which are not of type MessageError, check them for
		// equality.
		if _, ok := err.(*MessageError); !ok {
			if err != test.err {
				t.Errorf("WriteV2MessageN #%d wrong error got: %v <%T>, "+
					"want: %v <%T>", i, err, err,
					test.err, test.err)
				continue
			}
		}
	}
}

// TestMessageSizeMatchesEncoding verifies MessageSize reports exactly the
// number of payload bytes a message occupies on the wire for both the
// base and witness encodings of populated samples of every message type
// that can grow beyond a few bytes.
func TestMessageSizeMatchesEncoding(t *testing.T) {
	hash := chainhash.Hash{0x01}
	hash2 := chainhash.Hash{0x02}

	// inv with a varint count of three inventory vectors.
	inv := NewMsgInv()
	inv.AddInvVect(NewInvVect(InvTypeTx, &hash))
	inv.AddInvVect(NewInvVect(InvTypeBlock, &hash2))
	inv.AddInvVect(NewInvVect(InvTypeWitnessTx, &hash))

	// getdata with the same shape as inv but a different command.
	getData := NewMsgGetData()
	getData.AddInvVect(NewInvVect(InvTypeTx, &hash))
	getData.AddInvVect(NewInvVect(InvTypeBlock, &hash2))
	getData.AddInvVect(NewInvVect(InvTypeWitnessTx, &hash))

	// notfound with the same shape as inv but a different command.
	notFound := NewMsgNotFound()
	notFound.AddInvVect(NewInvVect(InvTypeTx, &hash))
	notFound.AddInvVect(NewInvVect(InvTypeBlock, &hash2))
	notFound.AddInvVect(NewInvVect(InvTypeWitnessTx, &hash))

	// cfilter carrying an arbitrary amount of filter data.
	cfilter := NewMsgCFilter(GCSFilterRegular, &hash, make([]byte, 300))

	// cfcheckpt with three filter header hashes.
	cfCheckpt := NewMsgCFCheckpt(GCSFilterRegular, &hash, 3)
	cfCheckpt.AddCFHeader(&hash)
	cfCheckpt.AddCFHeader(&hash2)
	cfCheckpt.AddCFHeader(&hash)

	// merkleblock with two transaction hashes and three flag bytes.

	// reject carrying a hash (block rejection) and one without.
	rejectBlock := NewMsgReject(CmdBlock, RejectDuplicate, "duplicate")
	rejectBlock.Hash = hash
	rejectMisc := NewMsgReject(CmdGetAddr, RejectMalformed, "bad")

	// headers with two certified block headers carrying a near-maximum
	// proof, the shape handlers use to stream large replies.
	headers := NewMsgHeaders()
	for i := 0; i < 2; i++ {
		cert := &CertificateV1{
			Hash:      chainhash.Hash{byte(i)},
			ProofData: make([]byte, 51200),
		}
		err := headers.AddBlockHeader(*NewBlockHeader(1, &hash, &hash2, 1), cert)
		require.NoError(t, err)
	}

	// A transaction with witness data, which encodes differently under
	// the base and witness encodings.
	witnessTx := NewMsgTx(1)
	witnessTx.AddTxIn(NewTxIn(&OutPoint{Hash: hash, Index: 0}, []byte{0x01, 0x02}, TxWitness{{0x03}, {0x04}}))
	witnessTx.AddTxOut(&TxOut{
		Value:    1,
		PkScript: []byte{0x51},
	})

	// A block with a certified header and the witness transaction above.
	block := &MsgBlock{
		MsgHeader: MsgHeader{
			BlockHeader: *NewBlockHeader(1, &hash, &hash2, 1),
			MsgCertificate: MsgCertificate{
				Certificate: &CertificateV1{
					Hash:      hash,
					ProofData: make([]byte, 51200),
				},
			},
		},
	}
	require.NoError(t, block.AddTransaction(witnessTx))

	tests := []struct {
		name string
		msg  Message
	}{
		{"inv", inv},
		{"getdata", getData},
		{"notfound", notFound},
		{"cfilter", cfilter},
		{"cfcheckpt", cfCheckpt},
		{"reject with hash", rejectBlock},
		{"reject without hash", rejectMisc},
		{"headers", headers},
		{"tx", witnessTx},
		{"block", block},
	}

	for _, test := range tests {
		for _, enc := range []MessageEncoding{BaseEncoding, WitnessEncoding} {
			var buf bytes.Buffer
			require.NoError(t, test.msg.PrlEncode(&buf, ProtocolVersion, enc), "%s (%v)", test.name, enc)
			assert.Equal(t, buf.Len(), MessageSize(test.msg, ProtocolVersion, enc), "%s (%v)", test.name, enc)
		}
	}
}

// TestReadV2MessageTruncatedCountsDoNotPreallocate ensures a peer cannot make a decoder allocate memory for elements a
// message does not contain. Each payload is zero bytes up to a count field, then the largest count the decoder
// accepts, and nothing after it. The decode must fail having allocated far less than the count claims.
//
// Not parallel: it measures allocation across the whole process.
func TestReadV2MessageTruncatedCountsDoNotPreallocate(t *testing.T) {
	tests := []struct {
		command  string
		prefix   int    // bytes before the count field
		count    uint64 // the largest count the decoder accepts
		elemSize uint64 // the fewest bytes one element takes on the wire
	}{
		// The count is the user agent length, after the version, services, time, two addresses and nonce.
		{CmdVersion, 80, MaxMessagePayload, 1},
		// The count is the length of the rejected command's name, the first field.
		{CmdReject, 0, MaxMessagePayload, 1},
		// The count is the number of hashes, after the block header and the transaction total.
		// The count is the number of transactions, after the certificate and the block header.
		{CmdBlock, 112, maxTxPerBlock, minTxPayload},
		// The count is the number of inventory vectors, the first field.
		{CmdInv, 0, MaxInvPerMsg, maxInvVectPayload},
		{CmdGetData, 0, MaxInvPerMsg, maxInvVectPayload},
		{CmdNotFound, 0, MaxInvPerMsg, maxInvVectPayload},
		// The count is the number of filter headers, after the filter type and the stop hash.
		{CmdCFCheckpt, 33, maxCFHeadersLen, chainhash.HashSize},
		// The count is the number of inputs, after the version. It is not zero, so it is not read as a witness marker.
		{CmdTx, 4, maxTxInPerMessage, minTxInPayload},
	}
	for _, test := range tests {
		t.Run(test.command, func(t *testing.T) {
			var count bytes.Buffer
			require.NoError(t, WriteVarInt(&count, ProtocolVersion, test.count))
			var command [CommandSize]byte
			copy(command[:], test.command)
			// A v2 message: a zero byte, the command name padded to CommandSize, then the payload. Zeros are
			// enough for the fields before the count, since the decoders do not validate them.
			plaintext := bytes.Join([][]byte{{0x00}, command[:], make([]byte, test.prefix), count.Bytes()}, nil)

			// Decode once first: a block decode borrows a 4 MiB script buffer from a pool, and only the first
			// borrow allocates it.
			_, _, err := ReadV2MessageN(plaintext, ProtocolVersion, WitnessEncoding)
			require.Error(t, err)

			var before, after runtime.MemStats
			runtime.ReadMemStats(&before)
			_, _, err = ReadV2MessageN(plaintext, ProtocolVersion, WitnessEncoding)
			runtime.ReadMemStats(&after)
			require.Error(t, err)

			// Allocating for the count means allocating all of claimed. A decoder that allocates only for data it
			// has may reserve a little up front, but stays far below a tenth of it.
			claimed := test.count * test.elemSize
			allocated := after.TotalAlloc - before.TotalAlloc
			require.Lessf(t, allocated, claimed/10, "a %s message claiming %d bytes allocated %d bytes",
				test.command, claimed, allocated)
		})
	}
}
