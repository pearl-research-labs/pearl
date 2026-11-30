// Copyright (c) 2025-2026 The Pearl Research Labs
// Use of this source code is governed by an ISC
// license that can be found in the LICENSE file.

package main

import (
	"os"
	"os/signal"
	"slices"
	"sync"
)

// signals defines the signals handled for clean shutdown; build tags add SIGTERM on Unix and Windows.
var signals = []os.Signal{os.Interrupt}

// interruptHandler serializes LIFO shutdown handler registration with signal delivery so a shutdown arriving during
// startup cannot deadlock late registrations.
type interruptHandler struct {
	mu           sync.Mutex
	started      bool
	shuttingDown bool
	handlers     []func()
	sigChan      chan os.Signal
	simChan      chan struct{}
	done         chan struct{}
	notify       func(c chan<- os.Signal, sig ...os.Signal)
	stopNotify   func(c chan<- os.Signal)
}

func newInterruptHandler() *interruptHandler {
	return &interruptHandler{
		simChan:    make(chan struct{}, 1),
		done:       make(chan struct{}),
		notify:     signal.Notify,
		stopNotify: signal.Stop,
	}
}

func (h *interruptHandler) startLocked() {
	if h.started {
		return
	}
	h.started = true
	h.sigChan = make(chan os.Signal, 1)
	h.notify(h.sigChan, signals...)
	go h.run()
}

func (h *interruptHandler) run() {
	var sig os.Signal
	select {
	case sig = <-h.sigChan:
	case <-h.simChan:
	}

	// Restore default signal handling before logging or callbacks so a second signal terminates a stalled shutdown.
	h.stopNotify(h.sigChan)

	if sig != nil {
		log.Infof("Received signal (%s).  Shutting down...", sig)
	} else {
		log.Info("Received shutdown request.  Shutting down...")
	}

	h.mu.Lock()
	h.shuttingDown = true
	callbacks := slices.Clone(h.handlers)
	h.handlers = nil
	h.mu.Unlock()

	for i := len(callbacks) - 1; i >= 0; i-- {
		callbacks[i]()
	}
	close(h.done)
}

// add registers handlers in LIFO order; if shutdown already started, they run immediately so resources still close.
// Callers must register from a single lifecycle goroutine (as runWalletDaemon does) so late handlers cannot run
// concurrently with callbacks already executing in run() or after done closes.
func (h *interruptHandler) add(handlers ...func()) {
	h.mu.Lock()
	if h.shuttingDown {
		h.mu.Unlock()
		for i := len(handlers) - 1; i >= 0; i-- {
			handlers[i]()
		}
		return
	}
	h.startLocked()
	h.handlers = append(h.handlers, handlers...)
	h.mu.Unlock()
}

func (h *interruptHandler) simulateInterrupt() {
	h.mu.Lock()
	h.startLocked()
	h.mu.Unlock()

	select {
	case h.simChan <- struct{}{}:
	default:
	}
}

func (h *interruptHandler) doneChan() <-chan struct{} {
	return h.done
}

var defaultInterrupt = newInterruptHandler()
