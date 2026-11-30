// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package wire

import (
	"bytes"
	"fmt"
	"io"
)

// CommandSize is the fixed size of all commands in the common message
// header.  Shorter commands must be zero padded.
const CommandSize = 12

// MaxMessagePayload is the maximum bytes a message can be regardless of other individual limits imposed by
// messages themselves. This is used as a serialization bound for all contexts (disk, RPC, network, etc.).
const MaxMessagePayload = (1024 * 1024 * 32) // 32MiB

// MaxProtocolMessageLength is the maximum length of an incoming/outgoing p2p protocol message. This is separate
// from MaxMessagePayload which is used as a general serialization bound. Pearl headers messages carry
// certificates, so this must be at least MsgHeaders.MaxPayloadLength (about 6.5 MiB). Bitcoin Core's equivalent
// is ~4MB.
const MaxProtocolMessageLength = 8_000_000

// Commands used in Pearl message headers which describe the type of message.
const (
	CmdVersion      = "version"
	CmdVerAck       = "verack"
	CmdGetAddr      = "getaddr"
	CmdAddr         = "addr"
	CmdAddrV2       = "addrv2"
	CmdGetBlocks    = "getblocks"
	CmdInv          = "inv"
	CmdGetData      = "getdata"
	CmdNotFound     = "notfound"
	CmdBlock        = "block"
	CmdTx           = "tx"
	CmdGetHeaders   = "getheaders"
	CmdHeaders      = "headers"
	CmdPing         = "ping"
	CmdPong         = "pong"
	CmdReject       = "reject"
	CmdSendHeaders  = "sendheaders"
	CmdFeeFilter    = "feefilter"
	CmdGetCFilters  = "getcfilters"
	CmdGetCFHeaders = "getcfheaders"
	CmdGetCFCheckpt = "getcfcheckpt"
	CmdCFilter      = "cfilter"
	CmdCFHeaders    = "cfheaders"
	CmdCFCheckpt    = "cfcheckpt"
	CmdSendAddrV2   = "sendaddrv2"
)

// The v2 short message IDs follow BIP0324.  IDs 6, 7, 8, 15 and 16 belong to the BIP0037 and BIP0035 messages
// (filteradd, filterclear, filterload, mempool and merkleblock), which this network does not support.  They stay
// unassigned so that such a message is ignored like any other unknown message.
var (
	v2MessageIDs = map[uint8]string{
		1:  CmdAddr,
		2:  CmdBlock,
		5:  CmdFeeFilter,
		9:  CmdGetBlocks,
		11: CmdGetData,
		12: CmdGetHeaders,
		13: CmdHeaders,
		14: CmdInv,
		17: CmdNotFound,
		18: CmdPing,
		19: CmdPong,
		21: CmdTx,
		22: CmdGetCFilters,
		23: CmdCFilter,
		24: CmdGetCFHeaders,
		25: CmdCFHeaders,
		26: CmdGetCFCheckpt,
		27: CmdCFCheckpt,
		28: CmdAddrV2,
	}

	v2Messages = map[string]uint8{
		CmdAddr:         1,
		CmdBlock:        2,
		CmdFeeFilter:    5,
		CmdGetBlocks:    9,
		CmdGetData:      11,
		CmdGetHeaders:   12,
		CmdHeaders:      13,
		CmdInv:          14,
		CmdNotFound:     17,
		CmdPing:         18,
		CmdPong:         19,
		CmdTx:           21,
		CmdGetCFilters:  22,
		CmdCFilter:      23,
		CmdGetCFHeaders: 24,
		CmdCFHeaders:    25,
		CmdGetCFCheckpt: 26,
		CmdCFCheckpt:    27,
		CmdAddrV2:       28,
	}
)

// MessageEncoding represents the wire message encoding format to be used.
type MessageEncoding uint32

const (
	// BaseEncoding encodes all messages in the default format specified
	// for the Pearl wire protocol.
	BaseEncoding MessageEncoding = 1 << iota

	// WitnessEncoding encodes all messages other than transaction messages
	// using the default Pearl wire protocol specification. For transaction
	// messages, the new encoding format detailed in BIP0144 will be used.
	WitnessEncoding
)

// LatestEncoding is the most recently specified encoding for the Pearl wire
// protocol.
var LatestEncoding = WitnessEncoding

// ErrUnknownMessage is the error returned when decoding an unknown message.
var ErrUnknownMessage = fmt.Errorf("received unknown message")

// ErrInvalidHandshake is the error returned when a peer sends us a known
// message that does not belong in the version-verack handshake.
var ErrInvalidHandshake = fmt.Errorf("invalid message during handshake")

// Message is an interface that describes a message.  A type that
// implements Message has complete control over the representation of its data
// and may therefore contain additional or fewer fields than those which
// are used directly in the protocol encoded message.
type Message interface {
	PrlDecode(io.Reader, uint32, MessageEncoding) error
	PrlEncode(io.Writer, uint32, MessageEncoding) error
	Command() string
	MaxPayloadLength(uint32) uint32
}

// serializeSizer is implemented by messages that know their exact
// serialized size regardless of the encoding.
type serializeSizer interface {
	SerializeSize() int
}

// encodedSizer is implemented by messages whose serialized size depends on
// the encoding.
type encodedSizer interface {
	encodedSize(enc MessageEncoding) int
}

// MessageSize returns the number of payload bytes msg occupies on the wire
// when encoded with the given protocol version and encoding
//
// Messages implementing encodedSizer or serializeSizer are measured exactly.
// Every other message is measured by its maximum payload length.
func MessageSize(msg Message, pver uint32, enc MessageEncoding) int {
	switch m := msg.(type) {
	case encodedSizer:
		return m.encodedSize(enc)
	case serializeSizer:
		return m.SerializeSize()
	default:
		return int(msg.MaxPayloadLength(pver))
	}
}

// makeEmptyMessage creates a message of the appropriate concrete type based
// on the command.
func makeEmptyMessage(command string) (Message, error) {
	var msg Message
	switch command {
	case CmdVersion:
		msg = &MsgVersion{}

	case CmdVerAck:
		msg = &MsgVerAck{}

	case CmdSendAddrV2:
		msg = &MsgSendAddrV2{}

	case CmdGetAddr:
		msg = &MsgGetAddr{}

	case CmdAddr:
		msg = &MsgAddr{}

	case CmdAddrV2:
		msg = &MsgAddrV2{}

	case CmdGetBlocks:
		msg = &MsgGetBlocks{}

	case CmdBlock:
		msg = &MsgBlock{}

	case CmdInv:
		msg = &MsgInv{}

	case CmdGetData:
		msg = &MsgGetData{}

	case CmdNotFound:
		msg = &MsgNotFound{}

	case CmdTx:
		msg = &MsgTx{}

	case CmdPing:
		msg = &MsgPing{}

	case CmdPong:
		msg = &MsgPong{}

	case CmdGetHeaders:
		msg = &MsgGetHeaders{}

	case CmdHeaders:
		msg = &MsgHeaders{}

	case CmdReject:
		msg = &MsgReject{}

	case CmdSendHeaders:
		msg = &MsgSendHeaders{}

	case CmdFeeFilter:
		msg = &MsgFeeFilter{}

	case CmdGetCFilters:
		msg = &MsgGetCFilters{}

	case CmdGetCFHeaders:
		msg = &MsgGetCFHeaders{}

	case CmdGetCFCheckpt:
		msg = &MsgGetCFCheckpt{}

	case CmdCFilter:
		msg = &MsgCFilter{}

	case CmdCFHeaders:
		msg = &MsgCFHeaders{}

	case CmdCFCheckpt:
		msg = &MsgCFCheckpt{}

	default:
		return nil, ErrUnknownMessage
	}
	return msg, nil
}

// WriteV2MessageN writes a Message to the passed Writer using the bip324
// v2 encoding.
func WriteV2MessageN(w io.Writer, msg Message, pver uint32,
	encoding MessageEncoding) (int, error) {

	var totalBytes int

	cmd := msg.Command()
	if len(cmd) > CommandSize {
		str := fmt.Sprintf("command [%s] is too long [max %v]",
			cmd, CommandSize)
		return totalBytes, messageError("WriteMessage", str)
	}

	index, exists := v2Messages[cmd]
	if !exists {
		var command [CommandSize]byte
		copy(command[:], cmd)
		hw := bytes.NewBuffer(make([]byte, 0, CommandSize+1))
		writeElements(hw, byte(0x00), command)

		n, err := w.Write(hw.Bytes())
		if err != nil {
			return 0, err
		}

		totalBytes += n
	} else {
		hw := bytes.NewBuffer(make([]byte, 0, 1))
		writeElement(hw, index)

		n, err := w.Write(hw.Bytes())
		if err != nil {
			return 0, err
		}

		totalBytes += n
	}

	var bw bytes.Buffer
	err := msg.PrlEncode(&bw, pver, encoding)
	if err != nil {
		return totalBytes, err
	}

	payload := bw.Bytes()
	lenp := len(payload)

	// Enforce maximum protocol message payload.
	if lenp > MaxProtocolMessageLength {
		str := fmt.Sprintf("message payload is too large - encoded "+
			"%d bytes, but maximum message payload is %d bytes",
			lenp, MaxProtocolMessageLength)
		return totalBytes, messageError("WriteMessage", str)
	}

	mpl := msg.MaxPayloadLength(pver)
	if uint32(lenp) > mpl {
		str := fmt.Sprintf("message payload is too large - encoded "+
			"%d bytes, but maximum message payload size for "+
			"messages of type [%s] is %d.", lenp, cmd, mpl)
		return totalBytes, messageError("WriteMessage", str)
	}

	if len(payload) > 0 {
		n, err := w.Write(payload)
		totalBytes += n

		return totalBytes, err
	}

	return totalBytes, nil
}

// ReadV2MessageN takes the passed plaintext and attempts to construct a
// Message from the bytes using the bip324 v2 encoding.
func ReadV2MessageN(plaintext []byte, pver uint32, enc MessageEncoding) (
	Message, []byte, error) {

	if len(plaintext) == 0 {
		return nil, nil, fmt.Errorf("invalid plaintext length")
	}

	var msgCmd string

	// If the first byte is 0x00, read the next 12 bytes to determine what
	// message this is.
	if plaintext[0] == 0x00 {
		if len(plaintext) < CommandSize+1 {
			return nil, nil, fmt.Errorf("invalid plaintext length")
		}

		// Slice off the first 0x00 and the trailing 0x00 bytes.
		var command [CommandSize]byte
		copy(command[:], plaintext[1:CommandSize+1])

		msgCmd = string(bytes.TrimRight(command[:], "\x00"))

		plaintext = plaintext[CommandSize+1:]
	} else {
		// The first byte denotes what message this is.
		msgCmd = v2MessageIDs[plaintext[0]]

		plaintext = plaintext[1:]
	}

	msg, err := makeEmptyMessage(msgCmd)
	if err != nil {
		return nil, nil, err
	}

	if len(plaintext) > MaxProtocolMessageLength {
		str := fmt.Sprintf("message payload is too large - %d bytes, but max message payload is %d bytes",
			len(plaintext), MaxProtocolMessageLength)
		return nil, nil, messageError("ReadV2MessageN", str)
	}

	mpl := msg.MaxPayloadLength(pver)
	if len(plaintext) > int(mpl) {
		str := fmt.Sprintf("payload exceeds max length - %d bytes, but max payload size for messages of "+
			"type [%v] is %v.", len(plaintext), msgCmd, mpl)
		return nil, nil, messageError("ReadV2MessageN", str)
	}

	buf := bytes.NewBuffer(plaintext)
	err = msg.PrlDecode(buf, pver, enc)
	if err != nil {
		return nil, nil, err
	}

	if buf.Len() > 0 {
		str := fmt.Sprintf("message payload has %d extra bytes after decode", buf.Len())
		return nil, nil, messageError("ReadV2MessageN", str)
	}

	return msg, plaintext, nil
}
