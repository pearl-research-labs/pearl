//go:build xmss

package coretest

/*
#cgo CFLAGS: -I${SRCDIR}/../../external
#cgo LDFLAGS: ${SRCDIR}/../../libxmss.a -lstdc++

#include "params.h"
#include "utils.h"
#include "xmss_core.h"
*/
import "C"

import "unsafe"

type Params struct {
	c          C.xmss_params
	N          int
	TreeHeight uint32
	IndexBytes int
	SigBytes   int
	PKBytes    int
	SKBytes    int
}

func InitParams(fullHeight, d uint32) (Params, int) {
	var p Params
	p.c._func = C.XMSS_SHAKE256
	p.c.n = 32
	p.c.padding_len = 32
	p.c.full_height = C.uint(fullHeight)
	p.c.d = C.uint(d)
	p.c.wots_w = 16

	ret := C.xmss_xmssmt_initialize_params(&p.c)
	p.N = int(p.c.n)
	p.TreeHeight = uint32(p.c.tree_height)
	p.IndexBytes = int(p.c.index_bytes)
	p.SigBytes = int(p.c.sig_bytes)
	p.PKBytes = int(p.c.pk_bytes)
	p.SKBytes = int(p.c.sk_bytes)
	return p, int(ret)
}

func (p *Params) SeedKeypair(privateSeed, publicSeed []byte) ([]byte, []byte, int) {
	pk := make([]byte, p.PKBytes)
	sk := make([]byte, p.SKBytes)
	ret := C.xmss_core_seed_keypair(
		&p.c,
		(*C.uchar)(unsafe.Pointer(&pk[0])),
		(*C.uchar)(unsafe.Pointer(&sk[0])),
		(*C.uchar)(unsafe.Pointer(&privateSeed[0])),
		(*C.uchar)(unsafe.Pointer(&publicSeed[0])),
	)
	return pk, sk, int(ret)
}

func (p *Params) SetIndex(sk []byte, idx uint64) {
	C.ull_to_bytes((*C.uchar)(unsafe.Pointer(&sk[0])), p.c.index_bytes, C.ulonglong(idx))
}

func (p *Params) Sign(sk, msg []byte) ([]byte, int) {
	sm := make([]byte, p.SigBytes+len(msg))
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

func (p *Params) SignOpen(pk, sm []byte) ([]byte, int) {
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
