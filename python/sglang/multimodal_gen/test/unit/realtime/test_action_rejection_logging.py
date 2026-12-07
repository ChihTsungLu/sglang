# SPDX-License-Identifier: Apache-2.0
"""Expected realtime rejections (408 / 409) are logged without a traceback.

Unexpected forward failures keep the error log with the full traceback, and
every case keeps the error the frontend maps to its HTTP status.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from sglang.multimodal_gen.runtime.managers import gpu_worker as gpu_worker_module
from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker
from sglang.multimodal_gen.runtime.realtime.action_chunk import ActionDeadlineExceeded

CONFLICT = (
    "action_chunk_conflict: a chunk for this or a later control step already committed"
)


@pytest.fixture
def worker(monkeypatch):
    device = SimpleNamespace(reset_peak_memory_stats=Mock(), empty_cache=Mock())
    monkeypatch.setattr(gpu_worker_module.torch, "get_device_module", lambda: device)
    monkeypatch.setattr(
        type(gpu_worker_module.current_platform), "is_cpu", lambda self: False
    )
    monkeypatch.setattr(
        type(gpu_worker_module.current_platform), "is_mps", lambda self: False
    )
    log = Mock()
    monkeypatch.setattr(gpu_worker_module, "logger", log)
    worker = GPUWorker.__new__(GPUWorker)
    worker.is_output_rank = True
    worker.server_args = SimpleNamespace(
        pipeline_config=SimpleNamespace(supports_auto_residency=False)
    )
    worker._realtime_sessions = SimpleNamespace(
        attach=lambda req: None, discard=lambda req: None
    )
    worker._release_warmup_pool = lambda req: None
    worker._record_output_peak_memory = Mock()
    return worker, log


def forward_raising(worker, error, *, session=True):
    req = SimpleNamespace(
        request_id="req",
        realtime_session_id="action/r" if session else None,
        is_warmup=False,
        extra={"action_session": True} if session else {},
        metrics=None,
        trace_ctx=MagicMock(),
        log=lambda **kwargs: None,
    )

    def forward():
        raise error

    return worker._execute_forward_common(
        req,
        forward_fn=forward,
        log_reqs=[req],
        return_req=False,
        save_output_paths=lambda output_batch: None,
        error_context="request req",
    )


def tracebacks(log):
    return [c for c in log.error.call_args_list if c.kwargs.get("exc_info")]


@pytest.mark.parametrize(
    "error, expected",
    [
        (ActionDeadlineExceeded("Action deadline elapsed"), "action_deadline_exceeded"),
        (ValueError(CONFLICT), f"action_input_rejected: {CONFLICT}"),
    ],
)
def test_expected_rejection_keeps_its_error_without_a_traceback(
    worker, error, expected
):
    worker, log = worker
    out = forward_raising(worker, error)
    assert out.error == expected
    assert not tracebacks(log)
    assert log.info.called


@pytest.mark.parametrize(
    "error, session, expected",
    [
        # another input rejection of a session chunk is not a 409
        (
            ValueError("Session exceeds the retained GPU memory budget"),
            True,
            "action_input_rejected: Session exceeds the retained GPU memory budget",
        ),
        # a conflict message outside an action session is not a realtime rejection
        (ValueError(CONFLICT), False, f"Error executing request req: {CONFLICT}"),
        (RuntimeError("boom"), True, "Error executing request req: boom"),
    ],
)
def test_unexpected_failure_keeps_the_full_traceback(worker, error, session, expected):
    worker, log = worker
    out = forward_raising(worker, error, session=session)
    assert out.error == expected
    assert len(tracebacks(log)) == 1
