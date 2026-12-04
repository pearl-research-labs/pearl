//go:build xmss

package xmss

/*
#cgo CFLAGS: -I${SRCDIR}/external

#include "params.h"
#include "utils.h"
#include "xmss_core.h"
*/
import "C"

import "unsafe"

type coreParams struct {
	c          C.xmss_params
	n          int
	treeHeight uint32
	indexBytes int
	sigBytes   int
	pkBytes    int
	skBytes    int
}

func initCoreParams(fullHeight, d uint32) (coreParams, int) {
	var p coreParams
	p.c._func = C.XMSS_SHAKE256
	p.c.n = 32
	p.c.padding_len = 32
	p.c.full_height = C.uint(fullHeight)
	p.c.d = C.uint(d)
	p.c.wots_w = 16

	ret := C.xmss_xmssmt_initialize_params(&p.c)
	p.n = int(p.c.n)
	p.treeHeight = uint32(p.c.tree_height)
	p.indexBytes = int(p.c.index_bytes)
	p.sigBytes = int(p.c.sig_bytes)
	p.pkBytes = int(p.c.pk_bytes)
	p.skBytes = int(p.c.sk_bytes)
	return p, int(ret)
}

func (p *coreParams) seedKeypair(privateSeed, publicSeed []byte) ([]byte, []byte, int) {
	pk := make([]byte, p.pkBytes)
	sk := make([]byte, p.skBytes)
	ret := C.xmss_core_seed_keypair(
		&p.c,
		(*C.uchar)(unsafe.Pointer(&pk[0])),
		(*C.uchar)(unsafe.Pointer(&sk[0])),
		(*C.uchar)(unsafe.Pointer(&privateSeed[0])),
		(*C.uchar)(unsafe.Pointer(&publicSeed[0])),
	)
	return pk, sk, int(ret)
}

func (p *coreParams) setIndex(sk []byte, idx uint64) {
	C.ull_to_bytes((*C.uchar)(unsafe.Pointer(&sk[0])), p.c.index_bytes, C.ulonglong(idx))
}

func (p *coreParams) sign(sk, msg []byte) ([]byte, int) {
	sm := make([]byte, p.sigBytes+len(msg))
	var smlen C.ulonglong
	ret := C.xmss_core_sign(
		&p.c,
		(*C.uchar)(unsafe.Pointer(&sk[0])),
		(*C.uchar)(unsafe.Pointer(&sm[0])),
		&smlen,
		(*C.uchar)(unsafe.Pointer(&msg[0])),
		C.ulonglong(len(msg)),
	)
	if ret != 0 {
		return nil, int(ret)
	}
	return sm[:smlen], 0
}

func (p *coreParams) signOpen(pk, sm []byte) ([]byte, int) {
	mOut := make([]byte, len(sm))
	var mlen C.ulonglong
	ret := C.xmss_core_sign_open(
		&p.c,
		(*C.uchar)(unsafe.Pointer(&mOut[0])),
		&mlen,
		(*C.uchar)(unsafe.Pointer(&sm[0])),
		C.ulonglong(len(sm)),
		(*C.uchar)(unsafe.Pointer(&pk[0])),
	)
	if ret != 0 {
		return nil, int(ret)
	}
	return mOut[:mlen], 0
}
