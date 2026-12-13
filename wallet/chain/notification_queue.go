package chain

// discardScan drops callbacks from a stopped scan before its replacement
// starts. Rescan runs on the sole consumer of this queue.
type discardScan struct{}

// runNotificationQueue moves notifications from enqueue to dequeue in the order they arrive, holding the ones the
// reader has not taken yet without bound, so a sender never waits on the reader. It returns when quit is closed,
// dropping the notifications still held, or once enqueue is closed and every held notification was delivered.
func runNotificationQueue(enqueue <-chan interface{}, dequeue chan<- interface{}, quit <-chan struct{}) {
	var (
		notifications []interface{}
		out           chan<- interface{}
		next          interface{}
	)
	for {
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
			if _, discard := n.(discardScan); discard {
				notifications, out, next = nil, nil, nil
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

		case <-quit:
			return
		}
	}
}
