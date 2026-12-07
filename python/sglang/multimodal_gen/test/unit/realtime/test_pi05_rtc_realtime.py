# SPDX-License-Identifier: Apache-2.0
"""Realtime chunk contract for pi0.5 RTC guidance: parser, client buffer, action stage."""

import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang.multimodal_gen.action_client import ActionChunkBuffer
from sglang.multimodal_gen.configs.pipeline_configs.pi05 import Pi05PipelineConfig
from sglang.multimodal_gen.runtime.pipelines_core.stages import vla
from sglang.multimodal_gen.runtime.realtime.action_chunk import parse_chunk_request

OLD = [[100.0 + i, 0.0] for i in range(5)]  # A0..A4
NEW = [[200.0 + i, 0.0] for i in range(8)]  # N0..N7, row 0 at start_step


def tag(**rows):
    return {
        "session_id": "robot",
        "start_step": 0,
        "deadline_unix_ms": time.time_ns() // 1_000_000 + 60_000,
        **rows,
    }


def config(**kw):
    base = dict(
        action_dim=32,
        output_action_dim=2,
        action_horizon=8,
        supports_action_prefix=True,
        supports_rtc_guidance=True,
    )
    return SimpleNamespace(**{**base, **kw})


def test_pi05_declares_prefix_and_guidance_support():
    cfg = Pi05PipelineConfig()
    assert cfg.supports_action_prefix and cfg.supports_rtc_guidance


def test_parser_reads_guidance_rows_at_output_width():
    parsed = parse_chunk_request(
        tag(action_prefix=OLD[:2], guidance_actions=OLD[2:]), config()
    )
    assert parsed["action_prefix"].shape == (2, 2)
    assert parsed["guidance_actions"].shape == (3, 2)
    assert (
        parse_chunk_request(tag(action_prefix=OLD[:2]), config())["guidance_actions"]
        is None
    )
    assert (
        parse_chunk_request(tag(guidance_actions=[]), config())["guidance_actions"]
        is None
    )


def test_parser_rejects_guidance_instead_of_dropping_it():
    with pytest.raises(ValueError, match="RTC guidance"):
        parse_chunk_request(
            tag(guidance_actions=OLD), config(supports_rtc_guidance=False)
        )
    no_output_dim = SimpleNamespace(
        action_dim=2, action_horizon=8, supports_action_prefix=True
    )
    with pytest.raises(ValueError, match="RTC guidance"):
        parse_chunk_request(tag(guidance_actions=OLD), no_output_dim)


def reply(request, rows):
    meta = {
        k: v
        for k, v in request.items()
        if k not in ("action_prefix", "guidance_actions")
    }
    return {"realtime": meta, "data": [{"action": {"values": rows}}]}


def seeded():
    buf = ActionChunkBuffer("robot")
    assert buf.accept(reply(buf.request(time.time_ns() // 1_000_000 + 60_000, 0), OLD))
    return buf


def drain(buf):
    out = []
    while (row := buf.pop()) is not None:
        out.append(int(row[0]))
    return out


def test_buffer_without_guidance_sends_the_same_payload():
    request = seeded().request(time.time_ns() // 1_000_000 + 60_000, 5)
    assert "guidance_actions" not in request
    assert len(request["action_prefix"]) == 5


def test_buffer_keeps_guided_new_rows_and_commits_only_the_prefix():
    buf = seeded()
    request = buf.request(time.time_ns() // 1_000_000 + 60_000, 2, guidance_steps=3)
    assert request["action_prefix"] == OLD[:2]
    assert request["guidance_actions"] == OLD[2:5]
    assert [int(buf.pop()[0]) for _ in range(2)] == [100, 101]
    assert buf.accept(reply(request, NEW))
    assert drain(buf) == [202, 203, 204, 205, 206, 207]


def test_buffer_commit_all_overwrites_the_overlap():
    buf = seeded()
    request = buf.request(time.time_ns() // 1_000_000 + 60_000, 5)
    buf.pop(), buf.pop()
    assert buf.accept(reply(request, NEW))
    assert drain(buf) == [102, 103, 104, 205, 206, 207]


def test_buffer_rejects_invalid_guidance_steps():
    with pytest.raises(ValueError):
        seeded().request(time.time_ns() // 1_000_000 + 60_000, 2, guidance_steps=-1)


class Policy:
    device = torch.device("cpu")

    def __init__(self):
        self.calls = []

    def _offload_action_expert_between_requests(self):
        return False

    def should_run_action_denoise(self, prefix_context):
        return True

    def action_parallel_info(self, prefix_context):
        return {}

    def sample_actions(self, observation, prefix_context, **kwargs):
        self.calls.append(kwargs)
        return torch.full((1, 8, 32), 9.0)


def batch(prefix=None, guidance=None):
    realtime = {
        "action_prefix": None if prefix is None else np.asarray(prefix, np.float32),
        "guidance_actions": None
        if guidance is None
        else np.asarray(guidance, np.float32),
    }
    return SimpleNamespace(
        is_warmup=False,
        num_inference_steps=10,
        generator=None,
        extra={
            "vla": {"observation_batch": SimpleNamespace(noise=None), "options": {}},
            "action_realtime": realtime,
        },
    )


@pytest.fixture
def stage(monkeypatch):
    monkeypatch.setattr(vla, "get_vla_split_group", lambda: None)
    return vla.VLAActionDenoisingStage(Policy())


def test_stage_builds_guidance_and_returns_prefix_verbatim(stage):
    req = batch(OLD[:2], OLD[2:])
    stage.forward(req, None)
    guide = stage.policy_model.calls[0]["rtc_guidance"]
    assert guide.inference_delay == 2 and guide.execution_horizon == 5
    assert torch.equal(guide.actions[0], torch.tensor(OLD))
    actions = req.extra["vla"]["actions"]
    assert torch.equal(actions[0, :2, :2], torch.tensor(OLD[:2]))
    assert (actions[0, :2, 2:] == 9).all() and (actions[0, 2:] == 9).all()


def test_stage_guidance_only_has_zero_delay(stage):
    stage.forward(batch(None, OLD), None)
    guide = stage.policy_model.calls[0]["rtc_guidance"]
    assert guide.inference_delay == 0 and guide.execution_horizon == 5


def test_stage_without_realtime_passes_no_guidance(stage):
    req = batch()
    req.extra.pop("action_realtime")
    stage.forward(req, None)
    assert "rtc_guidance" not in stage.policy_model.calls[0]
    assert (req.extra["vla"]["actions"] == 9).all()


def test_stage_rejects_split_before_any_broadcast(monkeypatch):
    stage = vla.VLAActionDenoisingStage(Policy())
    monkeypatch.setattr(vla, "get_vla_split_group", lambda: object())
    with pytest.raises(ValueError, match="split"):
        stage.forward(batch(OLD[:2]), None)
    assert stage.policy_model.calls == []


def test_stage_rejects_segmented_requests(stage):
    req = batch(OLD[:2])
    req.extra["vla"]["pi05_segment_length"] = 2
    cfg = Pi05PipelineConfig()
    cfg.enable_segmented_actions = True
    with pytest.raises(ValueError, match="segmented"):
        stage.forward(req, SimpleNamespace(pipeline_config=cfg))
    assert stage.policy_model.calls == []
