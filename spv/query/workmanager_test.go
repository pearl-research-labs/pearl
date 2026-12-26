package query

import (
	"errors"
	"fmt"
	"sort"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

type mockWorker struct {
	peer    Peer
	nextJob chan *queryJob
	results chan *jobResult
}

var _ Worker = (*mockWorker)(nil)

func (m *mockWorker) NewJob() chan<- *queryJob {
	return m.nextJob
}

func (m *mockWorker) Run(results chan<- *jobResult,
	quit <-chan struct{}) {

	// We'll forward the mocked responses on the result channel.
	for {
		select {
		case r := <-m.results:
			// Set the peer before forwarding it.
			r.peer = m.peer

			results <- r
		case <-m.peer.OnDisconnect():
			return
		case <-quit:
			return
		}
	}
}

type mockPeerRanking struct {
	less func(i, j string) bool

	// resets, if set, receives each peer passed to ResetRanking.
	resets chan string
}

var _ PeerRanking = (*mockPeerRanking)(nil)

func (p *mockPeerRanking) AddPeer(peer string) {
}

func (p *mockPeerRanking) Order(peers []string) {
	if p.less == nil {
		return
	}

	sort.Slice(peers, func(i, j int) bool {
		return p.less(peers[i], peers[j])
	})
}

func (p *mockPeerRanking) Punish(peer string) {
}

func (p *mockPeerRanking) Reward(peer string) {
}

func (p *mockPeerRanking) ResetRanking(peer string) {
	if p.resets != nil {
		p.resets <- peer
	}
}

// startWorkManager starts a new workmanager with the given number of mock
// workers.
func startWorkManager(t *testing.T, numWorkers int) (WorkManager,
	[]*mockWorker) {

	// We set up a custom NewWorker closure for the WorkManager, such that
	// we can start mockWorkers when it is called.
	workerChan := make(chan *mockWorker)

	peerChan := make(chan Peer)
	wm := NewWorkManager(&Config{
		ConnectedPeers: func() (<-chan Peer, func(), error) {
			return peerChan, func() {}, nil
		},
		NewWorker: func(peer Peer) Worker {
			m := &mockWorker{
				peer:    peer,
				nextJob: make(chan *queryJob),
				results: make(chan *jobResult),
			}
			workerChan <- m
			return m
		},
		Ranking: &mockPeerRanking{},
	})

	// Start the work manager.
	wm.Start()

	// We'll notify about a set of connected peers, and expect it to start
	// a new worker for each.
	workers := make([]*mockWorker, numWorkers)
	for i := 0; i < numWorkers; i++ {
		peer := &mockPeer{
			addr: fmt.Sprintf("mock%v", i),
			quit: make(chan struct{}),
		}
		select {
		case peerChan <- peer:
		case <-time.After(time.Second):
			t.Fatal("work manager did not receive peer")
		}

		// Wait for the worker to be started.
		var w *mockWorker
		select {
		case w = <-workerChan:
		case <-time.After(time.Second):
			t.Fatalf("no worker")
		}

		workers[i] = w
	}

	return wm, workers
}

// TestWorkManagerWorkDispatcherSingleWorker tests that the workDispatcher
// goroutine properly schedules the incoming queries in the order of their batch
// and sends them to the worker.
func TestWorkManagerWorkDispatcherSingleWorker(t *testing.T) {
	const numQueries = 100

	// Start work manager with a single worker.
	wm, workers := startWorkManager(t, 1)

	// Schedule a batch of queries.
	var queries []*Request
	for i := 0; i < numQueries; i++ {
		q := &Request{}
		queries = append(queries, q)
	}

	errChan := wm.Query(queries)

	wk := workers[0]

	// Each query should be sent on the nextJob queue, in the order they
	// had in their batch.
	for i := uint64(0); i < numQueries; i++ {
		var job *queryJob
		select {
		case job = <-wk.nextJob:
			if job.index != i {
				t.Fatalf("wrong index")
			}
		case <-errChan:
			t.Fatalf("did not expect on errChan")
		case <-time.After(time.Second):
			t.Fatalf("next job not received")
		}

		// Respond with a success result.
		select {
		case wk.results <- &jobResult{
			job: job,
			err: nil,
		}:
		case <-errChan:
			t.Fatalf("did not expect on errChan")
		case <-time.After(time.Second):
			t.Fatalf("result not handled")
		}
	}

	// The query should exit with a non-error.
	select {
	case err := <-errChan:
		if err != nil {
			t.Fatalf("got error: %v", err)
		}
	case <-time.After(time.Second):
		t.Fatalf("nothing received on errChan")
	}
}

// TestWorkManagerDispatcherFailure tests that queries that fail gets resent to
// workers.
func TestWorkManagerWorkDispatcherFailures(t *testing.T) {
	const numQueries = 100

	// Start work manager with as many workers as queries. This is not very
	// realistic, but makes the work manager able to schedule all queries
	// concurrently.
	wm, workers := startWorkManager(t, numQueries)

	// When the jobs gets scheduled, keep track of which worker was
	// assigned the job.
	type sched struct {
		wk  *mockWorker
		job *queryJob
	}

	// Schedule a batch of queries.
	var scheduledJobs [numQueries]chan sched
	var queries [numQueries]*Request
	for i := 0; i < numQueries; i++ {
		q := &Request{}
		queries[i] = q
		scheduledJobs[i] = make(chan sched)
	}

	// For each worker, spin up a goroutine that will forward the job it
	// got to our slice of scheduled jobs, such that we can handle them in
	// order.
	for i := 0; i < len(workers); i++ {
		wk := workers[i]
		go func() {
			for {
				job := <-wk.nextJob
				scheduledJobs[job.index] <- sched{
					wk:  wk,
					job: job,
				}
			}
		}()
	}

	// Send the batch, and Retrieve all jobs immediately.
	errChan := wm.Query(queries[:])

	var jobs [numQueries]sched
	for i := uint64(0); i < numQueries; i++ {
		var s sched
		select {
		case s = <-scheduledJobs[i]:
			if s.job.index != i {
				t.Fatalf("wrong index")
			}

		case <-errChan:
			t.Fatalf("did not expect on errChan")
		case <-time.After(time.Second):
			t.Fatalf("next job not received")
		}

		jobs[s.job.index] = s
	}

	// Go backwards, and fail half of them.
	for i := numQueries - 1; i >= 0; i-- {
		var err error
		if i%2 == 0 {
			err = fmt.Errorf("failed job")
		}

		select {
		case jobs[i].wk.results <- &jobResult{
			job: jobs[i].job,
			err: err,
		}:
		case <-errChan:
			t.Fatalf("did not expect on errChan")
		case <-time.After(time.Second):
			t.Fatalf("result not handled")
		}
	}

	// Finally, make sure the failed jobs are being retried, in the same
	// order as they were originally scheduled.
	for i := uint64(0); i < numQueries; i += 2 {
		var s sched
		select {
		case s = <-scheduledJobs[i]:
			if s.job.index != i {
				t.Fatalf("wrong index")
			}
		case <-errChan:
			t.Fatalf("did not expect on errChan")
		case <-time.After(time.Second):
			t.Fatalf("next job not received")
		}
		select {
		case s.wk.results <- &jobResult{
			job: s.job,
			err: nil,
		}:
		case <-errChan:
			t.Fatalf("did not expect on errChan")
		case <-time.After(time.Second):
			t.Fatalf("result not handled")
		}
	}

	// The query should ultimately succeed.
	select {
	case err := <-errChan:
		if err != nil {
			t.Fatalf("got error: %v", err)
		}
	case <-time.After(time.Second):
		t.Fatalf("nothing received on errChan")
	}
}

// TestWorkManagerCancelBatch checks that we can cancel a batch query midway,
// and that the jobs it contains are canceled.
func TestWorkManagerCancelBatch(t *testing.T) {
	const numQueries = 100

	// Start the workDispatcher goroutine.
	wm, workers := startWorkManager(t, 1)
	wk := workers[0]

	// Schedule a batch of queries.
	var queries []*Request
	for i := 0; i < numQueries; i++ {
		q := &Request{}
		queries = append(queries, q)
	}

	// Send the query, and include a channel to cancel the batch.
	cancelChan := make(chan struct{})
	errChan := wm.Query(queries, Cancel(cancelChan))

	// Respond with a result to half of the queries.
	for i := 0; i < numQueries/2; i++ {
		var job *queryJob
		select {
		case job = <-wk.nextJob:
		case <-errChan:
			t.Fatalf("did not expect on errChan")
		case <-time.After(time.Second):
			t.Fatalf("next job not received")
		}

		// Respond with a success result.
		select {
		case wk.results <- &jobResult{
			job: job,
			err: nil,
		}:
		case <-errChan:
			t.Fatalf("did not expect on errChan")
		case <-time.After(time.Second):
			t.Fatalf("result not handled")
		}
	}

	// Cancel the batch.
	close(cancelChan)

	// Once the active job reports cancellation, queued work for the
	// batch is discarded without handing it to a worker.
	select {
	case job := <-wk.nextJob:
		require.Equal(t, (<-chan struct{})(cancelChan), job.cancelChan)
		wk.results <- &jobResult{job: job, err: ErrJobCanceled}
	case <-time.After(time.Second):
		t.Fatal("next job not received")
	}

	// The query should exit with an error.
	select {
	case err := <-errChan:
		if err != ErrJobCanceled {
			t.Fatalf("expected ErrJobCanceled, got : %v", err)
		}
	case <-time.After(time.Second):
		t.Fatalf("nothing received on errChan")
	}
}

// TestWorkManagerWorkRankingScheduling checks that the work manager schedules
// jobs among workers according to the peer ranking.
func TestWorkManagerWorkRankingScheduling(t *testing.T) {
	const numQueries = 4
	const numWorkers = 8

	workMgr, workers := startWorkManager(t, numWorkers)

	require.IsType(t, &peerWorkManager{}, workMgr)
	wm := workMgr.(*peerWorkManager) //nolint:forcetypeassert

	// Set up the ranking to prioritize lower numbered workers.
	wm.cfg.Ranking.(*mockPeerRanking).less = func(i, j string) bool {
		return i < j
	}

	// Schedule a batch of queries.
	var queries []*Request
	for i := 0; i < numQueries; i++ {
		q := &Request{}
		queries = append(queries, q)
	}

	// Send the batch, and Retrieve all jobs immediately.
	errChan := wm.Query(queries)

	// The 4 first workers should get the job.
	var jobs []*queryJob
	for i := 0; i < numQueries; i++ {
		select {
		case job := <-workers[i].nextJob:
			if job.index != uint64(i) {
				t.Fatalf("unexpected job")
			}
			jobs = append(jobs, job)

		case <-time.After(time.Second):
			t.Fatalf("job not scheduled")
		}
	}

	// Alter the priority to prioritize even mock workers.
	wm.cfg.Ranking.(*mockPeerRanking).less = func(i, j string) bool {
		even := func(p string) bool {
			if p == "mock0" || p == "mock2" || p == "mock4" ||
				p == "mock6" {

				return true
			}
			return false
		}

		if even(i) && !even(j) {
			return true
		}

		if even(j) && !even(i) {
			return false
		}

		return i < j
	}
	// Go backwards, and succeed the queries.
	for i := numQueries - 1; i >= 0; i-- {
		select {
		case workers[i].results <- &jobResult{
			job: jobs[i],
			err: nil,
		}:
		case <-errChan:
			t.Fatalf("did not expect on errChan")
		case <-time.After(time.Second):
			t.Fatalf("result not handled")
		}
	}

	// Sleep to make sure all results are forwarded to the workmanager.
	time.Sleep(50 * time.Millisecond)

	// Send a new set of queries.
	queries = nil
	for i := 0; i < numQueries; i++ {
		q := &Request{}
		queries = append(queries, q)
	}
	_ = wm.Query(queries)

	// The new jobs should be scheduled on the even numbered workers.
	for i := 0; i < len(workers); i += 2 {
		select {
		case <-workers[i].nextJob:
		case <-time.After(time.Second):
			t.Fatalf("job not scheduled")
		}
	}
}

func TestWorkManagerTimeoutWithoutResponses(t *testing.T) {
	for _, count := range []int{0, 1} {
		wm, workers := startWorkManager(t, count)
		t.Cleanup(func() { require.NoError(t, wm.Stop()) })
		result := wm.Query([]*Request{{}, {}}, Timeout(100*time.Millisecond))
		var active *queryJob
		if count > 0 {
			select {
			case active = <-workers[0].nextJob:
			case <-time.After(time.Second):
				t.Fatal("first job was never scheduled")
			}
		}
		select {
		case err := <-result:
			require.ErrorIs(t, err, ErrQueryTimeout)
		case <-time.After(time.Second):
			t.Fatal("deadline requires a worker response")
		}
		if active == nil {
			continue
		}
		select {
		case <-active.internalCancelChan:
		case <-time.After(time.Second):
			t.Fatal("timed out job still active")
		}
		workers[0].results <- &jobResult{job: active, err: ErrJobCanceled}
		next := wm.Query([]*Request{{}})
		select {
		case job := <-workers[0].nextJob:
			require.Equal(t, uint64(2), job.Index(), "expired queued job dispatched")
			workers[0].results <- &jobResult{job: job}
		case <-time.After(time.Second):
			t.Fatal("new batch was never dispatched")
		}
		select {
		case err := <-next:
			require.NoError(t, err)
		case <-time.After(time.Second):
			t.Fatal("new batch did not finish")
		}
	}
}

// TestWorkManagerMaxRetries checks that a query failing NumRetries times returns its error and is not retried again.
func TestWorkManagerMaxRetries(t *testing.T) {
	const numRetries = 2
	errFailed := errors.New("failed job")

	wm, workers := startWorkManager(t, 1)
	wk := workers[0]
	errChan := wm.Query([]*Request{{}}, NumRetries(numRetries))

	for range numRetries {
		select {
		case job := <-wk.nextJob:
			wk.results <- &jobResult{job: job, err: errFailed}
		case err := <-errChan:
			require.FailNow(t, "query ended early", "err: %v", err)
		case <-time.After(time.Second):
			require.FailNow(t, "job not scheduled")
		}
	}

	select {
	case err := <-errChan:
		require.ErrorIs(t, err, errFailed)
	case <-time.After(time.Second):
		require.FailNow(t, "expected the query to fail")
	}

	select {
	case <-wk.nextJob:
		require.FailNow(t, "job retried past NumRetries")
	case <-time.After(100 * time.Millisecond):
	}
}

// TestWorkManagerRemovesExitedWorker checks that a job skips a worker whose Run has returned.
func TestWorkManagerRemovesExitedWorker(t *testing.T) {
	workMgr, workers := startWorkManager(t, 2)
	wm := workMgr.(*peerWorkManager) //nolint:forcetypeassert

	// Offer jobs to mock0 first, so the dispatcher has to get past it.
	wm.cfg.Ranking.(*mockPeerRanking).less = func(i, j string) bool { return i < j }

	// Disconnect mock0's peer, which ends its worker.
	close(workers[0].peer.(*mockPeer).quit) //nolint:forcetypeassert

	wm.Query([]*Request{{}})

	select {
	case <-workers[1].nextJob:
	case <-time.After(time.Second):
		require.FailNow(t, "job not handed to the live worker")
	}
}

// TestWorkManagerResetsRankOnDisconnect checks that a job failing with ErrPeerDisconnected resets that peer's rank.
func TestWorkManagerResetsRankOnDisconnect(t *testing.T) {
	workMgr, workers := startWorkManager(t, 1)
	wm := workMgr.(*peerWorkManager) //nolint:forcetypeassert
	wk := workers[0]

	resets := make(chan string, 1)
	wm.cfg.Ranking.(*mockPeerRanking).resets = resets

	wm.Query([]*Request{{}})

	select {
	case job := <-wk.nextJob:
		wk.results <- &jobResult{job: job, err: ErrPeerDisconnected}
	case <-time.After(time.Second):
		require.FailNow(t, "job not scheduled")
	}

	select {
	case peer := <-resets:
		require.Equal(t, wk.peer.Addr(), peer)
	case <-time.After(time.Second):
		require.FailNow(t, "rank not reset")
	}
}
