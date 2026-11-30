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

// signals defines the signals that trigger a clean shutdown.
// Conditional compilation adds SIGTERM on Unix and Windows.
var signals = []os.Signal{os.Interrupt}

// interruptHandler coordinates OS signals and internal shutdown requests with
// LIFO handler registration so a shutdown arriving during startup cannot
// deadlock late registrations.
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

	// Restore default OS signal handling before logging or running callbacks so
	// a second SIGINT or SIGTERM terminates the process even if log I/O or
	// shutdown stalls.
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

// add registers handlers to run in LIFO order on shutdown. If shutdown has
// already started, handlers run directly in LIFO order on the caller's
// goroutine so resources are still released instead of deadlocking.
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

// simulateInterrupt requests clean shutdown from an internal component instead
// of an OS signal.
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
