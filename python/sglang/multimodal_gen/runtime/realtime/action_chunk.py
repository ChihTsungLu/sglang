# SPDX-License-Identifier: Apache-2.0
"""Timing and handoff of controller-space action chunks."""

from __future__ import annotations

import time

import numpy as np


class ActionChunkConflict(ValueError):
    pass


class ActionDeadlineExceeded(TimeoutError):
    pass


def remaining_ms(deadline_ms: int) -> int:
    remaining = deadline_ms - time.time_ns() // 1_000_000
    if remaining <= 0:
        raise ActionDeadlineExceeded("Action deadline elapsed")
    return remaining


def parse_chunk_request(value, config):
    if not isinstance(value, dict):
        raise ValueError("realtime must be an object")
    deadline = value.get("deadline_unix_ms")
    if type(deadline) is not int or not 0 < deadline < 2**63:
        raise ValueError("realtime.deadline_unix_ms must be a positive integer")
    remaining_ms(deadline)
    session = value.get("session_id")
    if not isinstance(session, str) or not session or len(session) > 256:
        raise ValueError("realtime.session_id must contain 1 to 256 characters")
    step = value.get("start_step")
    if type(step) is not int or step < 0:
        raise ValueError("realtime.start_step must be a nonnegative control step")
    # Rows use the same space and width as the actions the policy returns.
    width = getattr(config, "output_action_dim", config.action_dim)

    def action_rows(name, capability, message):
        rows = value.get(name)
        if rows is not None and not isinstance(rows, (list, tuple, np.ndarray)):
            raise ValueError(f"{name} must be an array of controller commands")
        if rows is not None and np.asarray(rows).ndim == 0:
            raise ValueError(f"{name} must be a matrix")
        if rows is None or not len(rows):
            return None
        if not getattr(config, capability, False):
            raise ValueError(message)
        rows = np.asarray(rows, dtype=np.float32)
        if (
            rows.ndim != 2
            or rows.shape[1] != width
            or len(rows) > config.action_horizon
            or not np.isfinite(rows).all()
        ):
            raise ValueError(
                f"{name} must be finite controller-space rows [steps, action_dim] within the policy horizon"
            )
        return rows

    prefix = action_rows(
        "action_prefix",
        "supports_action_prefix",
        "This policy does not support action-prefix conditioning",
    )
    # Soft rows after the committed prefix. The client keeps the new actions
    # for these steps; unsupported policies reject them instead of ignoring them.
    guidance = action_rows(
        "guidance_actions",
        "supports_rtc_guidance",
        "This policy does not support RTC guidance actions",
    )
    if (
        guidance is not None
        and (0 if prefix is None else len(prefix)) + len(guidance)
        > config.action_horizon
    ):
        raise ValueError("action_prefix and guidance_actions exceed the policy horizon")
    request_id = value.get("request_id")
    if request_id is not None and (
        not isinstance(request_id, str) or not 1 <= len(request_id) <= 256
    ):
        raise ValueError("Invalid realtime.request_id")
    return {
        "request_id": request_id,
        "deadline_unix_ms": deadline,
        "session_id": session,
        "start_step": step,
        "action_prefix": prefix,
        "guidance_actions": guidance,
    }
