"""Strict DP prefill cadence: every prefill runs on a cadence step.

vLLM's DP engine core passes ``throttle_prefills=True`` on steps that are not a multiple of
``--prefill-schedule-interval``. The stock scheduler still prefills on such a step in two cases,
and either one makes the DP ranks' forward passes ragged (one rank runs a long prefill while the
others wait for it in the EP collectives):

* ``prefill_capacity_bound``: the last cadence step left requests waiting, so the stock scheduler
  stops deferring. Here it always reads False, so a backlog waits for the next cadence step.
* A rank with no running decode prefills on every step. Here such a rank schedules nothing on a
  throttled step (the engine core then runs a DP dummy step), until the cadence step.

Installed as vLLM's default async scheduler class by :mod:`.register`.
"""

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.request_queue import create_request_queue

# Queues a throttled step of an idle rank must not admit from.
_WAITING_QUEUES = ("waiting", "kv_holding_waiting", "async_kv_waiting")


class StrictCadenceAsyncScheduler(AsyncScheduler):
    """``AsyncScheduler`` that prefills only on cadence-aligned steps."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        # Only a DP engine core (MoE ranks, data_parallel_size > 1) advances its step counter on
        # a step that schedules nothing. A non-DP engine core that throttles counts executed steps
        # only, so holding its idle rank would hold it forever.
        self._hold_idle_rank = self.parallel_config.data_parallel_size > 1

    @property
    def prefill_capacity_bound(self) -> bool:
        return False

    @prefill_capacity_bound.setter
    def prefill_capacity_bound(self, value: bool) -> None:
        # The stock scheduler records this on every prefill step; strict cadence never reads it.
        pass

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        # A running decode already makes the stock scheduler defer prefill on a throttled step.
        if not (
            throttle_prefills
            and self._hold_idle_rank
            and not any(not r.is_prefill_chunk for r in self.running)
        ):
            return super().schedule(throttle_prefills)
        # Idle rank (prefill work only): hide the waiting queues and the in-flight prefill chunks
        # so the step schedules nothing, then put them back in order. Anything the step itself
        # queued is appended behind them.
        saved = {name: getattr(self, name) for name in _WAITING_QUEUES}
        saved_running = self.running
        for name in _WAITING_QUEUES:
            setattr(self, name, create_request_queue(self.policy))
        self.running = []
        try:
            return super().schedule(throttle_prefills)
        finally:
            for name, queue in saved.items():
                for request in getattr(self, name):
                    queue.add_request(request)
                setattr(self, name, queue)
            saved_running.extend(self.running)
            self.running = saved_running
