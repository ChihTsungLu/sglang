# SPDX-License-Identifier: Apache-2.0
"""Pi0.5 RTC over the realtime action API: HTTP/WebSocket wire, the real
sample_actions call behind VLAActionDenoisingStage, batching routes, and the
client handoff (committed prefix, soft guidance, late and stale replies)."""

import json
import time
from types import SimpleNamespace

import msgpack
import numpy as np
import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sglang.multimodal_gen.action_client import ActionChunkBuffer
from sglang.multimodal_gen.configs.pipeline_configs.pi05 import Pi05PipelineConfig
from sglang.multimodal_gen.runtime.entrypoints.action import api, protocol
from sglang.multimodal_gen.runtime.models.vlas.pi05_policy import Pi05PolicyModel
from sglang.multimodal_gen.runtime.pipelines_core.stages import vla
from sglang.multimodal_gen.runtime.realtime.action_chunk import parse_chunk_request
from sglang.multimodal_gen.runtime.vla.pi05_rtc import (
    Pi05RTCGuidance,
    rtc_guidance_weight,
    rtc_guided_velocity,
)

H = 8


def now_ms():
    return time.time_ns() // 1_000_000


# --- the real model-call boundary --------------------------------------------


def toy_velocity(x, t):
    return 0.7 * torch.tanh(1.3 * x) - 0.2 * x.roll(1, dims=1) + 0.1 * t


class ToyPolicy:
    """Runs the real Pi05PolicyModel.sample_actions over a toy denoiser."""

    device = torch.device("cpu")

    def __init__(self, width):
        self.config = SimpleNamespace(action_horizon=H, action_dim=width)
        self.graph_runner = SimpleNamespace(enabled=True)
        self.core_model = SimpleNamespace(prepare_denoise_layout=lambda *a, **k: None)
        self.graph_flags = []
        self.kwargs = []

    _compact_action_prefix = Pi05PolicyModel._compact_action_prefix

    def _offload_action_expert_between_requests(self):
        return False

    def _can_use_action_sequence_parallel(self, prefix_context, horizon):
        return False

    def should_run_action_denoise(self, prefix_context):
        return True

    def action_parallel_info(self, prefix_context):
        return {}

    def denoise_step(self, prefix_context, x_t, timestep, **kwargs):
        self.graph_flags.append(kwargs["use_cuda_graph"])
        return toy_velocity(x_t, timestep[:, None, None])

    def sample_actions(self, *args, **kwargs):
        self.kwargs.append(kwargs)
        return Pi05PolicyModel.sample_actions(self, *args, **kwargs)


PREFIX_CONTEXT = SimpleNamespace(
    layout={}, past_key_values=None, prefix_pad_masks=torch.ones(1, 4, dtype=bool)
)


def reference(noise, guide=None, steps=10):
    x = noise.clone()
    if guide is not None:
        target, weights = guide.prepare(x)
    for t in torch.linspace(1.0, 1.0 / steps, steps).tolist():
        v = toy_velocity(x, torch.tensor(t))
        if guide is not None:
            w = rtc_guidance_weight(t, guide.max_guidance_weight)
            v = rtc_guided_velocity(x, v, t, target, weights, w)
        x = x + (-1.0 / steps) * v
    return x


def stage_request(noise, prefix=None, guidance=None, **extra):
    realtime = {
        "action_prefix": prefix,
        "guidance_actions": guidance,
        "session_id": "robot",
        "start_step": 3,
    }
    return SimpleNamespace(
        is_warmup=False,
        metrics=None,
        num_inference_steps=10,
        generator=None,
        extra={
            "vla": {
                "observation_batch": SimpleNamespace(batch_size=1, noise=noise),
                "prefix_context": PREFIX_CONTEXT,
                "options": {},
            },
            "action_realtime": realtime,
            **extra,
        },
    )


@pytest.fixture
def no_split(monkeypatch):
    monkeypatch.setattr(vla, "get_vla_split_group", lambda: None)
    from sglang.multimodal_gen.runtime.models.vlas import pi05_policy

    monkeypatch.setattr(pi05_policy, "get_vla_split_group", lambda: None)


@pytest.mark.parametrize("model_width,output_width", [(32, 32), (32, 7), (5, 2)])
def test_stage_output_equals_direct_rtc_with_committed_prefix(
    no_split, model_width, output_width
):
    gen = torch.Generator().manual_seed(output_width)
    noise = torch.randn(1, H, model_width, generator=gen)
    old = torch.randn(6, output_width, generator=gen).numpy()
    prefix, soft = old[:2], old[2:]
    policy = ToyPolicy(model_width)
    req = stage_request(noise, prefix, soft)
    vla.VLAActionDenoisingStage(policy).forward(req, None)
    got = req.extra["vla"]["actions"]

    guide = policy.kwargs[0]["rtc_guidance"]
    assert (guide.inference_delay, guide.execution_horizon) == (2, 6)
    assert guide.actions.shape == (1, 6, output_width)
    assert policy.graph_flags == [True] * 10  # the guided call asks for the graph
    direct_guide = Pi05RTCGuidance(torch.from_numpy(old)[None], 2)
    direct = Pi05PolicyModel.sample_actions(
        ToyPolicy(model_width),
        SimpleNamespace(batch_size=1),
        PREFIX_CONTEXT,
        noise=noise,
        num_steps=10,
        rtc_guidance=direct_guide,
    )
    # Independent loop as a sanity check of the direct call.
    torch.testing.assert_close(
        direct, reference(noise, direct_guide), rtol=0, atol=1e-6
    )
    # API path == direct model-side RTC, except that committed rows come back
    # verbatim, in the client-visible columns only.
    expected = direct.clone()
    expected[0, :2, :output_width] = torch.from_numpy(prefix)
    assert torch.equal(got, expected)
    assert torch.equal(got[0, :2, output_width:], direct[0, :2, output_width:])
    # Soft rows are the new guided actions, pulled toward the old plan.
    unguided = reference(noise)
    old_t = torch.from_numpy(soft)
    assert (got[0, 2:6, :output_width] - old_t).abs().mean() < (
        unguided[0, 2:6, :output_width] - old_t
    ).abs().mean()
    assert not torch.equal(got[0, 2:6, :output_width], old_t)


def test_stage_without_rows_is_the_unchanged_call(no_split):
    noise = torch.randn(1, H, 4, generator=torch.Generator().manual_seed(0))
    policy = ToyPolicy(4)
    req = stage_request(noise)
    vla.VLAActionDenoisingStage(policy).forward(req, None)
    assert "rtc_guidance" not in policy.kwargs[0]
    direct = Pi05PolicyModel.sample_actions(
        ToyPolicy(4),
        SimpleNamespace(batch_size=1),
        PREFIX_CONTEXT,
        noise=noise,
        num_steps=10,
    )
    assert torch.equal(req.extra["vla"]["actions"], direct)


def test_stage_does_not_mutate_request_rows(no_split):
    noise = torch.randn(1, H, 4, generator=torch.Generator().manual_seed(1))
    prefix = np.ones((2, 4), np.float32)
    soft = np.full((3, 4), 2.0, np.float32)
    req = stage_request(noise, prefix.copy(), soft.copy())
    noise_before = noise.clone()
    vla.VLAActionDenoisingStage(ToyPolicy(4)).forward(req, None)
    rt = req.extra["action_realtime"]
    assert np.array_equal(rt["action_prefix"], prefix)
    assert np.array_equal(rt["guidance_actions"], soft)
    assert torch.equal(noise, noise_before)


def test_warmup_never_builds_guidance(no_split):
    req = stage_request(None, np.ones((2, 4), np.float32))
    req.is_warmup = True
    assert vla.rtc_guidance(req) is None and not vla._has_rtc_rows(req)


# --- batching routes ------------------------------------------------------------


def test_prefix_stage_keeps_rtc_requests_out_of_groups(no_split):
    req = stage_request(None, np.ones((2, 4), np.float32))
    assert vla._grouped_fingerprint(req, None)[0] == "single"


class GroupPolicy(ToyPolicy):
    def __init__(self):
        super().__init__(4)
        self.ragged = []

    def ragged_actions_supported(self, prefix_context):
        return True

    def sample_actions_ragged(self, prefix_context, noise, **kwargs):
        self.ragged.append(noise.shape[0])
        return torch.zeros(noise.shape[0], H, 4)


class DirectStage(vla.VLAActionDenoisingStage):
    """Skips PipelineStage.__call__ bookkeeping; routing is under test here."""

    def __call__(self, batch, server_args):
        return self.forward(batch, server_args)


def test_action_stage_runs_rtc_alone_and_groups_the_rest(no_split):
    group_ctx = object()
    group_obs = SimpleNamespace(noise=torch.zeros(2, H, 4))

    def ordinary():
        r = stage_request(None)
        r.extra.pop("action_realtime")
        r.extra["vla"].update(
            prefix_context_group=group_ctx, observation_group=group_obs
        )
        return r

    noise = torch.randn(1, H, 4, generator=torch.Generator().manual_seed(2))
    rtc = stage_request(noise, np.ones((2, 4), np.float32))
    policy = GroupPolicy()
    server_args = SimpleNamespace(pipeline_config=SimpleNamespace(output_action_dim=4))
    out = DirectStage(policy).run_grouped_requests(
        [ordinary(), rtc, ordinary()], server_args
    )
    assert len(out) == 3
    assert policy.ragged == [2]  # both ordinary requests in one grouped call
    assert [type(k.get("rtc_guidance")) for k in policy.kwargs] == [Pi05RTCGuidance]


def test_action_stage_refuses_an_rtc_request_inside_a_prefix_group(no_split):
    rtc = stage_request(torch.zeros(1, H, 4), np.ones((2, 4), np.float32))
    rtc.extra["vla"]["prefix_context_group"] = object()
    with pytest.raises(RuntimeError, match="grouped at prefix encoding"):
        vla.VLAActionDenoisingStage(GroupPolicy()).run_grouped_requests(
            [rtc], SimpleNamespace()
        )


def test_policy_rejects_batched_guidance_at_the_model_boundary(no_split):
    policy = ToyPolicy(4)
    guide = Pi05RTCGuidance(torch.zeros(1, 2, 4), 1)
    with pytest.raises(ValueError, match="one observation"):
        Pi05PolicyModel.sample_actions(
            policy,
            SimpleNamespace(batch_size=2),
            PREFIX_CONTEXT,
            noise=torch.zeros(2, H, 4),
            num_steps=2,
            rtc_guidance=guide,
        )


def test_policy_rejects_action_sequence_parallel_guidance(no_split):
    policy = ToyPolicy(4)
    policy._can_use_action_sequence_parallel = lambda *a: True
    with pytest.raises(ValueError, match="sequence parallelism"):
        Pi05PolicyModel.sample_actions(
            policy,
            SimpleNamespace(batch_size=1),
            PREFIX_CONTEXT,
            noise=torch.zeros(1, H, 4),
            num_steps=2,
            rtc_guidance=Pi05RTCGuidance(torch.zeros(1, 2, 4), 1),
        )


# --- the HTTP and WebSocket wire --------------------------------------------------


def server_args(output_dim=32, **config):
    cfg = Pi05PipelineConfig(output_action_dim=output_dim, action_horizon=H)
    for key, value in config.items():
        setattr(cfg, key, value)
    return SimpleNamespace(
        model_id=None,
        model_path="lerobot/pi05_base",
        served_model_name="pi05",
        output_path=None,
        comfyui_mode=False,
        num_gpus=1,
        tp_size=1,
        sp_degree=1,
        ulysses_degree=1,
        ring_degree=1,
        kv_gather_degree=1,
        pipeline_config=cfg,
        attention_backend_config={},
        enable_trace=False,
    )


@pytest.fixture
def wire(monkeypatch):
    """Action API whose scheduler records each Req and plays a fixed plan."""
    seen = []
    app = FastAPI()
    app.include_router(api.router)

    async def forward(req, timeout_ms=None):
        seen.append(req)
        width = app.state.server_args.pipeline_config.output_action_dim
        rt = req.extra.get("action_realtime") or {}
        plan = (
            200.0
            + np.arange(H, dtype=np.float32)[:, None]
            + np.zeros(width, np.float32)
        )
        if rt.get("action_prefix") is not None:  # the server keeps committed rows
            plan[: len(rt["action_prefix"])] = rt["action_prefix"]
        return SimpleNamespace(output=[{"request_id": req.request_id, "actions": plan}])

    monkeypatch.setattr(protocol.async_scheduler_client, "forward", forward)

    def make(output_dim=32, **config):
        app.state.server_args = server_args(output_dim, **config)
        return TestClient(app), seen

    return make


def observation(buf_payload, state_dim=2):
    return {
        "input": {"task": "pick", "observation": {"state": [0.0] * state_dim}},
        "realtime": buf_payload,
    }


def bootstrap(buf, client, width):
    request = buf.request(now_ms() + 60_000, 0)
    reply = client.post("/v1/actions/generations", json=observation(request))
    assert reply.status_code == 200, reply.text
    assert buf.accept(reply.json())
    assert buf._actions.shape == (H, width)


@pytest.mark.parametrize("width", [32, 7])
def test_http_round_trip_commits_prefix_and_replaces_soft_rows(wire, width):
    client, seen = wire(width)
    buf = ActionChunkBuffer("robot-1")
    bootstrap(buf, client, width)
    first = buf._actions.copy()
    buf.pop(), buf.pop()  # executed before the next request
    request = buf.request(now_ms() + 60_000, 2, guidance_steps=3)
    assert request["action_prefix"] == first[2:4].tolist()
    assert request["guidance_actions"] == first[4:7].tolist()
    reply = client.post("/v1/actions/generations", json=observation(request))
    assert reply.status_code == 200, reply.text
    rt = seen[-1].extra["action_realtime"]
    assert rt["action_prefix"].shape == (2, width)
    assert rt["guidance_actions"].shape == (3, width)
    assert seen[-1].realtime_session_id == "action/robot-1"
    body = reply.json()
    assert body["realtime"] == {
        k: request[k]
        for k in ("request_id", "session_id", "start_step", "deadline_unix_ms")
    }
    buf.pop()  # one committed row executes while the reply is in flight
    assert buf.accept(body)
    new = np.asarray(body["data"][0]["action"]["values"], np.float32)
    assert np.array_equal(buf._actions[0], first[3])  # remaining committed row kept
    assert np.array_equal(buf._actions[1:], new[2:])  # soft rows replaced by new plan


def test_websocket_round_trip_carries_guidance(wire):
    client, seen = wire(7)
    buf = ActionChunkBuffer("robot-ws")
    bootstrap(buf, client, 7)
    request = buf.request(now_ms() + 60_000, 1, guidance_steps=2)
    with client.websocket_connect("/v1/actions/realtime") as ws:
        ws.receive_bytes()  # metadata
        ws.send_bytes(msgpack.packb(observation(request)))
        envelope = protocol.unpack_msgpack(ws.receive_bytes())
    assert envelope["realtime"]["request_id"] == request["request_id"]
    assert seen[-1].extra["action_realtime"]["guidance_actions"].shape == (2, 7)
    values = np.asarray(envelope["data"][0]["action"]["values"])
    assert values.shape == (H, 7)
    buf.pop()
    assert buf.accept(
        {
            "realtime": envelope["realtime"],
            "data": [{"action": {"values": values.tolist()}}],
        }
    )


@pytest.mark.parametrize(
    "rows,match",
    [
        ({"guidance_actions": [[0.0] * 6]}, "guidance_actions must be finite"),
        (
            {"guidance_actions": [[0.0] * 7] * (H + 1)},
            "guidance_actions must be finite",
        ),
        ({"guidance_actions": [[float("nan")] * 7]}, "guidance_actions must be finite"),
        (
            {"action_prefix": [[0.0] * 7] * 5, "guidance_actions": [[0.0] * 7] * 4},
            "exceed the policy horizon",
        ),
        ({"guidance_actions": "rows"}, "array of controller commands"),
    ],
)
def test_http_rejects_invalid_guidance(wire, rows, match):
    client, seen = wire(7)
    payload = {
        "session_id": "r",
        "start_step": 0,
        "deadline_unix_ms": now_ms() + 60_000,
        **rows,
    }
    reply = client.post(
        "/v1/actions/generations",
        content=json.dumps(observation(payload)),  # allows NaN, unlike json=
        headers={"Content-Type": "application/json"},
    )
    assert reply.status_code == 400 and match in reply.json()["detail"]
    assert seen == []  # rejected before scheduling


def test_http_rejects_guidance_for_a_policy_without_rtc(wire):
    client, seen = wire(7, supports_rtc_guidance=False)
    payload = {
        "session_id": "r",
        "start_step": 0,
        "deadline_unix_ms": now_ms() + 60_000,
        "guidance_actions": [[0.0] * 7],
    }
    reply = client.post("/v1/actions/generations", json=observation(payload))
    assert reply.status_code == 400 and "RTC guidance" in reply.json()["detail"]
    assert seen == []


def test_http_rejects_an_expired_deadline(wire):
    client, seen = wire(7)
    payload = {
        "session_id": "r",
        "start_step": 0,
        "deadline_unix_ms": now_ms() - 1,
        "guidance_actions": [[0.0] * 7],
    }
    reply = client.post("/v1/actions/generations", json=observation(payload))
    assert reply.status_code == 408 and seen == []


def test_parser_width_follows_output_action_dim():
    deadline = now_ms() + 60_000
    tag = {"session_id": "r", "start_step": 0, "deadline_unix_ms": deadline}
    for width in (7, 32):
        cfg = Pi05PipelineConfig(output_action_dim=width)
        assert parse_chunk_request({**tag, "guidance_actions": [[0.0] * width]}, cfg)[
            "guidance_actions"
        ].shape == (1, width)
        other = 32 if width == 7 else 7
        with pytest.raises(ValueError):
            parse_chunk_request({**tag, "guidance_actions": [[0.0] * other]}, cfg)


# --- client handoff: late, stale and expired replies ------------------------------


def reply_for(request, rows):
    meta = {
        k: request[k]
        for k in ("request_id", "session_id", "start_step", "deadline_unix_ms")
    }
    return {"realtime": meta, "data": [{"action": {"values": rows}}]}


def seeded():
    buf = ActionChunkBuffer("robot")
    rows = [[100.0 + i] for i in range(H)]
    assert buf.accept(reply_for(buf.request(now_ms() + 60_000, 0), rows))
    return buf


NEW = [[200.0 + i] for i in range(H)]


def test_late_reply_past_the_committed_prefix_is_rejected():
    """Upstream rule, kept as is: once the controller has executed more rows than
    it committed, even rows that were only soft guidance, the reply is dropped
    and the old plan continues."""
    buf = seeded()
    request = buf.request(now_ms() + 60_000, 2, guidance_steps=3)
    for _ in range(3):  # executes into the soft-guidance region
        buf.pop()
    before = buf._actions.copy()
    assert not buf.accept(reply_for(request, NEW))
    assert np.array_equal(buf._actions, before)
    assert buf.pop()[0] == 103


def test_reply_exactly_at_the_prefix_end_is_accepted():
    buf = seeded()
    request = buf.request(now_ms() + 60_000, 2, guidance_steps=3)
    buf.pop(), buf.pop()
    assert buf.accept(reply_for(request, NEW))
    assert [buf.pop()[0] for _ in range(2)] == [202, 203]


def test_stale_and_foreign_replies_are_rejected():
    buf = seeded()
    older = buf.request(now_ms() + 60_000, 1, guidance_steps=2)
    newer = buf.request(now_ms() + 60_000, 1, guidance_steps=2)
    assert not buf.accept(reply_for(older, NEW))
    foreign = reply_for(newer, NEW)
    foreign["realtime"] = {**foreign["realtime"], "session_id": "other"}
    assert not buf.accept(foreign)
    assert buf.accept(reply_for(newer, NEW))
    assert not buf.accept(reply_for(newer, NEW))  # one reply per request


def test_expired_reply_is_rejected(monkeypatch):
    buf = seeded()
    request = buf.request(now_ms() + 50, 1, guidance_steps=2)
    later = time.time_ns() + 100_000_000
    monkeypatch.setattr(time, "time_ns", lambda: later)
    assert not buf.accept(reply_for(request, NEW))
    with pytest.raises(TimeoutError):
        buf.request(request["deadline_unix_ms"], 1)


def test_reply_with_wrong_width_is_rejected():
    buf = seeded()
    request = buf.request(now_ms() + 60_000, 1, guidance_steps=2)
    assert not buf.accept(reply_for(request, [[1.0, 2.0]] * H))
