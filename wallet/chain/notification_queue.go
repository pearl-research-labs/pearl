package chain

// runNotificationQueue moves notifications from enqueue to dequeue in the order they arrive, holding the ones the
// reader has not taken yet without bound, so a sender never waits on the reader. It returns when quit is closed,
// dropping the notifications still held, or once enqueue is closed and every held notification was delivered.
// rescanErr, when not nil, is the neutrino client's: it is called before each wait, and an error from the channel it
// returns is logged.
func runNotificationQueue(enqueue <-chan interface{}, dequeue chan<- interface{}, quit <-chan struct{},
	rescanErr func() <-chan error) {

	// TODO: Rather than leaving this as an unbounded queue for all types of
	// notifications, try dropping ones where a later enqueued notification
	// can fully invalidate one waiting to be processed.  For example,
	// blockconnected notifications for greater block heights can remove the
	// need to process earlier blockconnected notifications still waiting
	// here.

	var (
		notifications []interface{}
		out           chan<- interface{}
		next          interface{}
	)
	for {
		var errs <-chan error
		if rescanErr != nil {
			errs = rescanErr()
		}
		select {
		case n, ok := <-enqueue:
			if !ok {
				// If no notifications are queued for handling,
				// the queue is finished.
				if len(notifications) == 0 {
					return
				}
				// nil channel so no more reads can occur.
				enqueue = nil
				continue
			}
			if len(notifications) == 0 {
				next = n
				out = dequeue
			}
			notifications = append(notifications, n)

		case out <- next:
			notifications[0] = nil
			notifications = notifications[1:]
			if len(notifications) != 0 {
				next = notifications[0]
			} else {
				// If no more notifications can be enqueued, the
				// queue is finished.
				if enqueue == nil {
					return
				}
				out = nil
			}

		case err := <-errs:
			if err != nil {
				log.Errorf("Neutrino rescan ended with error: %s", err)
			}

		case <-quit:
			return
		}
	}
}
