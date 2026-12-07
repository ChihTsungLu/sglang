# SPDX-License-Identifier: Apache-2.0
"""Batching independent realtime action sessions: admission, deadlines, mapping.

Runs the production Scheduler against a CPU worker that keeps a real
RealtimeSessionCache and mirrors the GPU worker's attach / discard / commit
sequence, so every outcome a robot client sees (actions, 408, 409) is checked
per request.
"""

import time
from collections import deque
from types import SimpleNamespace

import pytest

from sglang.multimodal_gen.configs.pipeline_configs.pi05 import Pi05PipelineConfig
from sglang.multimodal_gen.configs.sample.pi05 import Pi05SamplingParams
from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker
from sglang.multimodal_gen.runtime.managers.scheduler import Scheduler
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import (
    OutputBatch,
    Req,
)
from sglang.multimodal_gen.runtime.realtime.session import RealtimeSessionCache

CONFLICT = "action_chunk_conflict"


def now_ms():
    return time.time_ns() // 1_000_000


def chunk(name, session, step, *, deadline_ms=60_000, rtc=False):
    req = Req(
        request_id=name,
        sampling_params=Pi05SamplingParams(prompt="pick", num_inference_steps=10),
    )
    req.extra["vla"] = {}
    req.realtime_session_id = f"action/{session}"
    req.extra["action_session"] = True
    req.extra["action_realtime"] = {
        "session_id": session,
        "start_step": step,
        "deadline_unix_ms": now_ms() + deadline_ms,
        "request_id": name,
        "action_prefix": [[0.0] * 7] if rtc else None,
        "guidance_actions": None,
    }
    return req


class CpuWorker:
    """GPU worker stand-in: real session cache, same attach/commit order."""

    realtime_admission_error = GPUWorker.realtime_admission_error
    _commit_realtime_sessions = GPUWorker._commit_realtime_sessions

    def __init__(self, swap_rows=False):
        self._realtime_sessions = RealtimeSessionCache()
        self.calls = []
        self.swap_rows = swap_rows

    def is_sleeping(self):
        return False

    def execute_forward(self, reqs, **kwargs):
        self.calls.append([r.request_id for r in reqs])
        sessions = [r.realtime_session_id for r in reqs]
        assert len(sessions) == len(set(sessions)), "duplicate session in a batch"
        try:
            for req in reqs:
                self._realtime_sessions.attach(req)
        except ValueError as e:
            for req in reqs:
                self._realtime_sessions.discard(req)
            return OutputBatch(error=f"action_input_rejected: {e}")
        rows = [{"request_id": r.request_id, "actions": [[1.0] * 7]} for r in reqs]
        if self.swap_rows:
            rows.reverse()
        self._commit_realtime_sessions(reqs)
        return OutputBatch(output=rows)

    def commit(self, session, step):
        seed = chunk("seed", session, step)
        self._realtime_sessions.attach(seed)
        self._realtime_sessions.commit(seed)


def make_scheduler(worker=None, *, batching=True, max_size=8, delay_s=0.05):
    config = Pi05PipelineConfig()  # a native-grouped action pipeline as the host
    if batching is not None:
        config.supports_independent_action_sessions = batching
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.server_args = SimpleNamespace(
        pipeline_config=config,
        batching_mode="dynamic",
        enable_batching_metrics=False,
    )
    scheduler.worker = worker or CpuWorker()
    scheduler.waiting_queue = deque()
    scheduler._batching_max_size = max_size
    scheduler._batching_delay_s = delay_s
    scheduler._action_service_times = {}
    scheduler._batch_metrics_enabled = False
    scheduler._async_output_save = False
    scheduler._batch_admission = SimpleNamespace(
        enabled=True,
        batch_is_full=lambda reqs: False,
        reject_reason_for_candidate=lambda reqs, req: None,
        limit_reason_for_batch=lambda reqs: None,
        max_admissible_batch_size=lambda req: max_size,
    )
    scheduler._record_batch_dispatch_metrics = lambda **kwargs: None
    scheduler._pi05_segments_enabled = lambda: False
    return scheduler


def run(scheduler, reqs):
    outs = scheduler._handle_generation(reqs, allow_dynamic_batching=len(reqs) > 1)
    return outs if isinstance(outs, list) else [outs]


def owner(out):
    return out.output[0]["request_id"] if out.output else None


def dispatch_all(scheduler, reqs, at=None):
    t = time.monotonic() if at is None else at
    scheduler.waiting_queue.extend((None, r, t) for r in reqs)
    batches = []
    while scheduler.waiting_queue:
        items = scheduler.get_next_batch_to_run()
        assert items, "queue stalled"
        batches.append([r.request_id for _, r in items])
    return batches


# ----------------------------------------------------- per-request admission --


def test_stale_member_gets_its_own_409_and_peers_stay_batched():
    worker = CpuWorker()
    worker.commit("b", 5)
    scheduler = make_scheduler(worker)
    reqs = [chunk("a", "a", 1), chunk("b", "b", 5), chunk("c", "c", 1)]
    outs = run(scheduler, reqs)
    assert worker.calls == [["a", "c"]]  # one grouped forward, no sequential rerun
    assert [owner(o) for o in outs] == ["a", None, "c"]
    assert (
        outs[1].error.startswith("action_input_rejected:") and CONFLICT in outs[1].error
    )
    assert outs[0].error is None and outs[2].error is None
    # the stale chunk did not touch the committed history; peers committed
    cache = worker._realtime_sessions
    assert cache._sessions["action/b"].last_action_step == 5
    assert cache._sessions["action/a"].last_action_step == 1


def test_expired_member_gets_its_own_408_and_never_occupies_a_row():
    worker = CpuWorker()
    scheduler = make_scheduler(worker)
    reqs = [
        chunk("a", "a", 1),
        chunk("late", "l", 1, deadline_ms=-1),
        chunk("c", "c", 1),
    ]
    outs = run(scheduler, reqs)
    assert worker.calls == [["a", "c"]]
    assert outs[1].error == "action_deadline_exceeded"
    assert "action/l" not in worker._realtime_sessions._sessions  # nothing committed
    assert [owner(o) for o in outs] == ["a", None, "c"]


def test_single_survivor_runs_alone_and_all_rejected_never_reach_the_worker():
    worker = CpuWorker()
    worker.commit("b", 9)
    scheduler = make_scheduler(worker)
    outs = run(scheduler, [chunk("a", "a", 1), chunk("b", "b", 9)])
    assert worker.calls == [["a"]]
    assert owner(outs[0]) == "a" and CONFLICT in outs[1].error
    worker.calls.clear()
    outs = run(scheduler, [chunk("x", "b", 2), chunk("y", "y", 1, deadline_ms=-1)])
    assert worker.calls == []
    assert CONFLICT in outs[0].error and outs[1].error == "action_deadline_exceeded"


def test_plain_request_batched_with_session_chunks_is_not_failed_by_a_stale_peer():
    worker = CpuWorker()
    worker.commit("b", 5)
    scheduler = make_scheduler(worker)
    plain = chunk("plain", "unused", 0)
    plain.realtime_session_id = None
    del plain.extra["action_session"], plain.extra["action_realtime"]
    outs = run(scheduler, [chunk("a", "a", 1), plain, chunk("b", "b", 5)])
    assert worker.calls == [["a", "plain"]]
    assert [owner(o) for o in outs] == ["a", "plain", None]
    assert CONFLICT in outs[2].error


def test_admission_check_is_read_only():
    worker = CpuWorker()
    worker.commit("a", 3)
    before = worker._realtime_sessions._sessions["action/a"]
    req = chunk("a4", "a", 4)
    assert worker.realtime_admission_error(req) is None
    assert req.session is None  # not forked
    assert worker._realtime_sessions._sessions["action/a"] is before
    assert CONFLICT in worker.realtime_admission_error(chunk("a3", "a", 3))
    assert worker.realtime_admission_error(chunk("x", "x", 0, deadline_ms=-1)) == (
        "action_deadline_exceeded"
    )


def test_conflict_check_matches_attach():
    cache = RealtimeSessionCache()
    seed = chunk("seed", "s", 4)
    cache.attach(seed)
    cache.commit(seed)
    for step, conflicts in ((3, True), (4, True), (5, False)):
        req = chunk("r", "s", step)
        assert (cache.action_conflict(req) is not None) == conflicts
        if conflicts:
            with pytest.raises(ValueError, match=CONFLICT):
                cache.attach(req)
        else:
            cache.attach(req)
            assert req.session.last_action_step == 5


def test_race_after_admission_still_isolated_by_the_sequential_fallback():
    # A commit that lands between admission and the forward is caught by
    # attach; the existing sequential rerun answers each member alone.
    worker = CpuWorker()
    scheduler = make_scheduler(worker)
    reqs = [chunk("a", "a", 1), chunk("b", "b", 1)]
    original = worker.realtime_admission_error

    def admit_then_race(req):
        error = original(req)
        if req.request_id == "b":
            worker.commit("b", 7)
        return error

    worker.realtime_admission_error = admit_then_race
    outs = run(scheduler, reqs)
    assert worker.calls == [["a", "b"], ["a"], ["b"]]
    assert owner(outs[0]) == "a" and CONFLICT in outs[1].error


# ------------------------------------------------------ request/output map --


def test_rows_that_do_not_belong_to_their_request_fail_closed():
    scheduler = make_scheduler(CpuWorker(swap_rows=True))
    outs = run(scheduler, [chunk("a", "a", 1), chunk("b", "b", 1)])
    assert all(o.output is None and "could not split" in o.error for o in outs)


def test_rows_keep_request_order_for_mixed_rtc_and_ordinary_chunks():
    worker = CpuWorker()
    scheduler = make_scheduler(worker)
    reqs = [
        chunk("rtc", "r", 1, rtc=True),
        chunk("plain", "p", 1),
        chunk("rtc2", "q", 1, rtc=True),
    ]
    outs = run(scheduler, reqs)
    assert worker.calls == [["rtc", "plain", "rtc2"]]
    assert [owner(o) for o in outs] == ["rtc", "plain", "rtc2"]


# ------------------------------------------------- formation and affinity --


def test_one_chunk_per_session_per_batch():
    scheduler = make_scheduler(delay_s=0.0)
    reqs = [
        chunk("a1", "a", 1),
        chunk("b1", "b", 1),
        chunk("a2", "a", 2),
        chunk("c1", "c", 1),
    ]
    assert dispatch_all(scheduler, reqs, at=0.0) == [["a1", "b1", "c1"], ["a2"]]


def test_in_flight_session_chunk_waits_for_commit_then_is_checked():
    worker = CpuWorker()
    scheduler = make_scheduler(worker, delay_s=0.0)
    scheduler.waiting_queue.extend(
        (None, r, 0.0)
        for r in [chunk("a1", "a", 1), chunk("b1", "b", 1), chunk("a1again", "a", 1)]
    )
    first = [r for _, r in scheduler.get_next_batch_to_run()]
    assert [r.request_id for r in first] == ["a1", "b1"]
    run(scheduler, first)  # committed before the next dispatch (one worker thread)
    second = [r for _, r in scheduler.get_next_batch_to_run()]
    assert [r.request_id for r in second] == ["a1again"]
    out = run(scheduler, second)[0]
    assert CONFLICT in out.error  # a resend of a committed step is a 409


# ----------------------------------------------------- deadline-aware dwell --


def test_service_estimate_is_keyed_by_batch_size():
    scheduler = make_scheduler()
    assert scheduler._estimate_action_service_s(4) is None
    scheduler._action_service_times = {1: deque([0.05, 0.06])}
    assert scheduler._estimate_action_service_s(1) == 0.06
    assert scheduler._estimate_action_service_s(4) == pytest.approx(0.24)  # scaled up
    scheduler._action_service_times[8] = deque([0.40])
    assert scheduler._estimate_action_service_s(4) == 0.40  # bounded by a larger batch
    assert scheduler._estimate_action_service_s(8) == 0.40


def test_batch_stops_growing_before_the_earliest_deadline_would_expire():
    scheduler = make_scheduler(delay_s=0.0)
    scheduler._action_service_times = {
        1: deque([0.1]),
        2: deque([0.2]),
        3: deque([0.35]),
    }
    reqs = [chunk("a", "a", 1, deadline_ms=300)] + [chunk(n, n, 1) for n in "bcd"]
    batches = dispatch_all(scheduler, reqs, at=0.0)
    assert batches[0] == ["a", "b"]  # a third member (0.35 s) would miss a's 300 ms
    assert sum(batches, []) == ["a", "b", "c", "d"]


def test_dwell_uses_the_estimate_for_a_larger_batch():
    scheduler = make_scheduler(delay_s=0.05)
    reqs = [chunk("a", "a", 1, deadline_ms=200)]
    scheduler._action_service_times = {1: deque([0.02])}
    assert scheduler._can_wait_for_action_batch(reqs, 0.05)  # est(2)=0.04 + 0.05 < 0.2
    scheduler._action_service_times = {1: deque([0.02]), 2: deque([0.18])}
    assert not scheduler._can_wait_for_action_batch(reqs, 0.05)  # 0.18 + 0.05 > 0.2


def test_cold_scheduler_does_not_dwell_or_cap_the_batch():
    scheduler = make_scheduler(delay_s=0.0)
    reqs = [chunk(n, n, 1, deadline_ms=10) for n in "abc"]
    assert not scheduler._can_wait_for_action_batch(reqs[:1], 0.05)
    assert dispatch_all(scheduler, reqs, at=0.0) == [["a", "b", "c"]]


def test_dispatch_records_service_time_under_the_batch_size():
    worker = CpuWorker()
    scheduler = make_scheduler(worker)
    scheduler._dispatch_items([(None, chunk("a", "a", 1)), (None, chunk("b", "b", 1))])
    scheduler._dispatch_items([(None, chunk("c", "c", 1))])
    assert set(scheduler._action_service_times) == {1, 2}
