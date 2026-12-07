# SPDX-License-Identifier: Apache-2.0
"""Grouped pi0.5 RTC (research prototype): per-row guidance in one batched call.

Every check compares a grouped call against independent batch-1 RTC calls
through the real Pi05PolicyModel code. The toy denoiser uses only multiply and
add, so each element is computed the same way at every batch size; outputs
must then match bit for bit, and the unguided grouped baseline is checked
first so a parity failure points at guidance rather than at batching.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang.multimodal_gen.configs.pipeline_configs.pi05 import Pi05PipelineConfig
from sglang.multimodal_gen.runtime.models.vlas import pi05_policy
from sglang.multimodal_gen.runtime.models.vlas.pi05_policy import Pi05PolicyModel
from sglang.multimodal_gen.runtime.pipelines_core.stages import vla
from sglang.multimodal_gen.runtime.vla.pi05_rtc import (
    Pi05RTCBatchGuidance,
    Pi05RTCBatchState,
    Pi05RTCGuidance,
    rtc_guidance_weight,
    rtc_guided_velocity,
)

H, A = 8, 5


def toy_velocity(x, t):
    # Nonlinear in x and mixing rows within a request, never across requests.
    return 0.5 * x - 0.1 * x * x * x - 0.2 * x.roll(1, dims=1) + 0.1 * t


class FakeRaggedRunner:
    """Mimics VLARaggedDenoiseRunner: fixed input buffers and one static
    output per batch size, overwritten by every replay."""

    def __init__(self, policy):
        self.policy = policy
        self.static = {}

    def cache(self, batch_size):
        return SimpleNamespace(
            batch_size=batch_size,
            load=lambda prefix: None,
            action_position_ids=lambda: torch.zeros(batch_size, H, dtype=torch.long),
        )

    def step(self, step_fn, cache, position_ids, x_t, timestep):
        self.policy.ragged_replays += 1
        b = cache.batch_size
        if b not in self.static:
            self.static[b] = (x_t.clone(), timestep.clone(), torch.zeros_like(x_t))
        static_x, static_t, static_out = self.static[b]
        static_x.copy_(x_t)
        static_t.copy_(timestep)
        static_out.copy_(step_fn(cache, position_ids, static_x, static_t))
        return static_out


class BatchToyPolicy:
    """Runs the real sample_actions / sample_actions_ragged / ragged_denoise."""

    device = torch.device("cpu")

    def __init__(self, ragged=True, width=A):
        self.config = SimpleNamespace(action_horizon=H, action_dim=width)
        self.graph_runner = SimpleNamespace(enabled=True)
        self.core_model = SimpleNamespace(
            prepare_denoise_layout=lambda *a, **k: None,
            denoise_step=lambda prefix, cache, x, t, **k: toy_velocity(
                x, t[:, None, None]
            ),
        )
        self.ragged = ragged
        self.runner = FakeRaggedRunner(self)
        self.ragged_replays = 0
        self.padded_static = {}
        self.calls = []

    _compact_action_prefix = Pi05PolicyModel._compact_action_prefix
    ragged_denoise = Pi05PolicyModel.ragged_denoise

    def _offload_action_expert_between_requests(self):
        return False

    def _can_use_action_sequence_parallel(self, prefix_context, horizon):
        return False

    def _ragged_denoise_runner(self, batch_size):
        return self.runner

    def ragged_actions_supported(self, prefix_context):
        return self.ragged

    def should_run_action_denoise(self, prefix_context):
        return True

    def action_parallel_info(self, prefix_context):
        return {}

    def denoise_step(self, prefix_context, x_t, timestep, **kwargs):
        # The padded graph path: a static output reused by every step.
        if not kwargs["use_cuda_graph"]:
            return toy_velocity(x_t, timestep[:, None, None])
        b = x_t.shape[0]
        if b not in self.padded_static:
            self.padded_static[b] = (x_t.clone(), torch.zeros_like(x_t))
        static_x, static_out = self.padded_static[b]
        static_x.copy_(x_t)
        static_out.copy_(toy_velocity(static_x, timestep[:, None, None]))
        return static_out

    def sample_actions(self, *args, **kwargs):
        self.calls.append(("padded", kwargs.get("rtc_guidance")))
        return Pi05PolicyModel.sample_actions(self, *args, **kwargs)

    def sample_actions_ragged(self, *args, **kwargs):
        self.calls.append(("ragged", kwargs.get("rtc_guidance")))
        return Pi05PolicyModel.sample_actions_ragged(self, *args, **kwargs)


def prefix(batch):
    return SimpleNamespace(
        layout={},
        past_key_values=None,
        prefix_pad_masks=torch.ones(batch, 4, dtype=bool),
    )


@pytest.fixture(autouse=True)
def no_split(monkeypatch):
    monkeypatch.setattr(vla, "get_vla_split_group", lambda: None)
    monkeypatch.setattr(pi05_policy, "get_vla_split_group", lambda: None)


def single(noise_row, guide, steps):
    """The GPU-validated batch-1 path, unchanged."""
    kwargs = {} if guide is None else {"rtc_guidance": guide}
    return Pi05PolicyModel.sample_actions(
        BatchToyPolicy(ragged=False),
        SimpleNamespace(batch_size=1),
        prefix(1),
        noise=noise_row,
        num_steps=steps,
        **kwargs,
    )


def grouped(noise, guides, steps, ragged, policy=None):
    policy = policy or BatchToyPolicy(ragged=ragged)
    rtc = (
        None if all(g is None for g in guides) else Pi05RTCBatchGuidance(tuple(guides))
    )
    kwargs = {} if rtc is None else {"rtc_guidance": rtc}
    if ragged:
        return policy.sample_actions_ragged(
            prefix(noise.shape[0]), noise=noise, num_steps=steps, **kwargs
        )
    return policy.sample_actions(
        SimpleNamespace(batch_size=noise.shape[0]),
        prefix(noise.shape[0]),
        noise=noise,
        num_steps=steps,
        **kwargs,
    )


def make_rows(batch, seed, rtc_every=1):
    """Heterogeneous rows: guidance length, delay, width and max weight vary."""
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn(batch, H, A, generator=gen)
    guides = []
    for row in range(batch):
        if row % rtc_every:
            guides.append(None)
            continue
        rows = 2 + (row * 3) % (H - 1)
        width = A - row % 3
        delay = (row * 2) % (rows + 1)
        weight = (1.0, 5.0, 10.0, 25.0)[row % 4]
        guides.append(
            Pi05RTCGuidance(torch.randn(1, rows, width, generator=gen), delay, weight)
        )
    return noise, guides


def parity_failures(noise, guides, steps, ragged, policy=None):
    out = grouped(noise, guides, steps, ragged, policy)
    return [
        row
        for row in range(noise.shape[0])
        if not torch.equal(
            out[row : row + 1], single(noise[row : row + 1], guides[row], steps)
        )
    ]


# --- the guidance math ---------------------------------------------------------


def test_batch_state_matches_batch1_correction_per_row():
    noise, guides = make_rows(4, 1, rtc_every=2)
    gen = torch.Generator().manual_seed(2)
    x, v = torch.randn(4, H, A, generator=gen), torch.randn(4, H, A, generator=gen)
    times = [[0.7, 0.3]] * 4
    state = Pi05RTCBatchGuidance(tuple(guides)).prepare(x, times)
    for step in range(2):
        out = state.guided_velocity(x, v, step)
        for row, guide in enumerate(guides):
            if guide is None:
                assert torch.equal(out[row], v[row])
                continue
            target, weights = guide.prepare(x[row : row + 1])
            t = times[row][step]
            expected = rtc_guided_velocity(
                x[row : row + 1],
                v[row : row + 1],
                t,
                target,
                weights,
                rtc_guidance_weight(t, guide.max_guidance_weight),
            )
            assert torch.equal(out[row : row + 1], expected)


@pytest.mark.parametrize("value", [float("inf"), float("-inf")], ids=["inf", "-inf"])
def test_inactive_rows_keep_a_non_finite_velocity_instead_of_turning_nan(value):
    """Why the batch state masks inactive rows instead of relying on zeros.

    An ordinary row has strength 0, a zero target and zero weights, so for a
    finite velocity its correction is exactly 0 and the mask changes nothing.
    For an infinite velocity, ``x - t * v`` is infinite and ``0 * inf`` is
    nan: unmasked, the ordinary row would come back nan only because it
    shares a batch with an RTC row. Masked, it keeps its own velocity, as it
    would in an unguided batch, and the RTC row is unaffected either way.
    """
    guided = Pi05RTCGuidance(torch.zeros(1, 2, A), 1)
    x = torch.zeros(2, H, A)
    v = torch.randn(2, H, A, generator=torch.Generator().manual_seed(30))
    v[1, 3, 2] = value
    state = Pi05RTCBatchGuidance((guided, None)).prepare(x, [[0.9]] * 2)
    out = state.guided_velocity(x, v, 0)
    assert torch.equal(out[1], v[1])
    assert torch.isfinite(out[0]).all()
    # The same arithmetic without the mask: the inactive row becomes nan.
    unmasked = rtc_guided_velocity(
        x, v, state.times[0], state.target, state.weights, state.strengths[0]
    )
    assert torch.isnan(unmasked[1, 3, 2])
    assert torch.equal(unmasked[0], out[0])


def test_inactive_rows_are_exact_without_the_mask_for_finite_values():
    """The finite case: strength 0 makes the correction exactly 0, even for
    values near float32 max, so the mask is defense in depth only."""
    guided = Pi05RTCGuidance(torch.zeros(1, 2, A), 1)
    x = torch.full((2, H, A), -3.0e38)
    v = torch.full((2, H, A), 3.0e38)
    state = Pi05RTCBatchGuidance((guided, None)).prepare(x, [[0.9]] * 2)
    unmasked = rtc_guided_velocity(
        x, v, state.times[0], state.target, state.weights, state.strengths[0]
    )
    assert torch.equal(unmasked[1], v[1])


def test_batch_guidance_rejects_malformed_rows():
    one = Pi05RTCGuidance(torch.zeros(1, 2, A), 1)
    with pytest.raises(ValueError, match="no guided row"):
        Pi05RTCBatchGuidance((None, None))
    with pytest.raises(ValueError, match="one request"):
        Pi05RTCBatchGuidance((Pi05RTCGuidance(torch.zeros(2, 2, A), 1),))
    with pytest.raises(ValueError, match="does not match"):
        Pi05RTCBatchGuidance((one, None)).prepare(torch.zeros(3, H, A), [[1.0]] * 3)
    with pytest.raises(ValueError, match="one time per loop step"):
        Pi05RTCBatchGuidance((one, None)).prepare(torch.zeros(2, H, A), [[1.0], []])


# --- grouped vs independent batch-1 RTC -----------------------------------------


@pytest.mark.parametrize("ragged", [True, False], ids=["ragged", "padded"])
@pytest.mark.parametrize("batch", [1, 2, 4, 8])
@pytest.mark.parametrize("steps", [10, 5, 3, 1])
def test_unguided_grouped_baseline_matches_batch1(ragged, batch, steps):
    noise, _ = make_rows(batch, 10 + batch)
    assert parity_failures(noise, [None] * batch, steps, ragged) == []


@pytest.mark.parametrize("ragged", [True, False], ids=["ragged", "padded"])
@pytest.mark.parametrize("batch", [1, 2, 4, 8])
@pytest.mark.parametrize("rtc_every", [1, 2, 3])
@pytest.mark.parametrize("steps", [10, 5, 3])
def test_grouped_rtc_matches_independent_batch1_rtc(ragged, batch, rtc_every, steps):
    noise, guides = make_rows(batch, 100 * batch + rtc_every, rtc_every)
    assert parity_failures(noise, guides, steps, ragged) == []


@pytest.mark.parametrize("ragged", [True, False], ids=["ragged", "padded"])
def test_rows_are_isolated_and_follow_reordering(ragged):
    noise, guides = make_rows(6, 7, rtc_every=2)
    base = grouped(noise, guides, 10, ragged)
    perm = [3, 0, 5, 1, 4, 2]
    shuffled = grouped(noise[perm], [guides[i] for i in perm], 10, ragged)
    assert torch.equal(shuffled, base[perm])
    # Changing one row's guidance never moves another row.
    changed = list(guides)
    changed[0] = Pi05RTCGuidance(torch.full((1, 3, A), 4.0), 1, 10.0)
    other = grouped(noise, changed, 10, ragged)
    assert not torch.equal(other[0], base[0])
    assert torch.equal(other[1:], base[1:])


@pytest.mark.parametrize("ragged", [True, False], ids=["ragged", "padded"])
def test_static_graph_output_is_only_read_and_inputs_are_kept(ragged):
    noise, guides = make_rows(4, 9)
    noise_before = noise.clone()
    rows_before = [g.actions.clone() for g in guides]
    policy = BatchToyPolicy(ragged=ragged)
    out = grouped(noise, guides, 10, ragged, policy)
    buffers = policy.runner.static if ragged else policy.padded_static
    assert all(out.data_ptr() != t.data_ptr() for ts in buffers.values() for t in ts)
    assert torch.equal(noise, noise_before)
    assert all(torch.equal(g.actions, r) for g, r in zip(guides, rows_before))
    if ragged:
        assert policy.ragged_replays == 10  # one graph replay per step, batch 4


def test_heterogeneous_schedules_in_one_ragged_call():
    """Rows on different step budgets (the segmented case) keep their own
    times, guidance strengths and dt."""
    noise, guides = make_rows(3, 11)
    budgets, length = [10, 5, 4], 4
    grids = [torch.linspace(1.0, 1.0 / n, n, dtype=torch.float32) for n in budgets]
    x = noise.clone()
    state = Pi05RTCBatchGuidance(tuple(guides)).prepare(
        x, [g[:length].tolist() for g in grids]
    )
    Pi05PolicyModel.ragged_denoise(
        BatchToyPolicy(),
        prefix(3),
        x,
        [torch.stack([g[s] for g in grids]) for s in range(length)],
        [-1.0 / n for n in budgets],
        rtc=state,
    )
    for row, (guide, n) in enumerate(zip(guides, budgets)):
        ref = noise[row : row + 1].clone()
        target, weights = guide.prepare(ref)
        for t in grids[row][:length].tolist():
            v = toy_velocity(ref, torch.tensor([t])[:, None, None])
            v = rtc_guided_velocity(
                ref,
                v,
                t,
                target,
                weights,
                rtc_guidance_weight(t, guide.max_guidance_weight),
            )
            ref.add_(v, alpha=-1.0 / n)
        assert torch.equal(x[row : row + 1], ref)
    # The row that used its full budget equals the batch-1 path exactly.
    assert torch.equal(x[2:3], single(noise[2:3], guides[2], 4))


def test_no_guidance_call_is_the_unchanged_ragged_call(monkeypatch):
    seen = []
    original = Pi05PolicyModel.ragged_denoise

    def spy(self, *args, **kwargs):
        seen.append(kwargs)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(BatchToyPolicy, "ragged_denoise", spy)
    noise, _ = make_rows(3, 12)
    grouped(noise, [None] * 3, 4, ragged=True)
    assert seen == [{"use_cuda_graph": True}]


# --- mutants: each must break parity ------------------------------------------------


def test_mutant_dropped_guidance_is_detected(monkeypatch):
    monkeypatch.setattr(
        Pi05RTCBatchState, "guided_velocity", lambda self, x, v, step: v
    )
    noise, guides = make_rows(4, 13, rtc_every=2)
    for ragged in (True, False):
        assert parity_failures(noise, guides, 10, ragged) == [0, 2]


def test_mutant_wrong_row_mapping_is_detected(monkeypatch):
    original = Pi05RTCBatchGuidance.prepare

    def swapped(self, x_t, row_times):
        return original(Pi05RTCBatchGuidance(self.rows[::-1]), x_t, row_times)

    monkeypatch.setattr(Pi05RTCBatchGuidance, "prepare", swapped)
    noise, guides = make_rows(4, 14, rtc_every=2)
    for ragged in (True, False):
        assert parity_failures(noise, guides, 10, ragged) == [0, 1, 2, 3]


# --- the action stage -------------------------------------------------------------


def stage_request(noise, committed=None, soft=None, row=None, steps=10):
    realtime = {"action_prefix": committed, "guidance_actions": soft}
    state = {
        "observation_batch": SimpleNamespace(batch_size=1, noise=noise),
        "prefix_context": prefix(1),
        "options": {},
    }
    if row is not None:
        state["prefix_group_row"] = row
    extra = {"vla": state}
    if committed is not None or soft is not None:
        extra["action_realtime"] = realtime
    return SimpleNamespace(
        is_warmup=False,
        metrics=None,
        num_inference_steps=steps,
        generator=None,
        extra=extra,
    )


class DirectStage(vla.VLAActionDenoisingStage):
    def __call__(self, batch, server_args):
        return self.forward(batch, server_args)


SERVER_ARGS = SimpleNamespace(
    pipeline_config=SimpleNamespace(
        output_action_dim=A, supports_independent_action_sessions=True
    )
)
# The shipped default: session batching (and so grouped RTC) off.
SERVER_ARGS_OFF = SimpleNamespace(
    pipeline_config=SimpleNamespace(
        output_action_dim=A, supports_independent_action_sessions=False
    )
)


def stage_group(seed, batch=6):
    """Mixed RTC and ordinary requests, rows as the prefix stage assigns them."""
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn(batch, H, A, generator=gen)
    rows = []
    for row in range(batch):
        if row % 3 == 2:
            rows.append((None, None))
            continue
        committed = (
            np.random.default_rng(row)
            .standard_normal((row % 3 + 1, A))
            .astype(np.float32)
        )
        soft = (
            np.random.default_rng(10 + row)
            .standard_normal((2 + row, A))
            .astype(np.float32)
        )
        rows.append((committed, soft if row != 3 else None))
    ctx, obs = prefix(batch), SimpleNamespace(noise=noise, batch_size=batch)
    reqs = []
    for row, (committed, soft) in enumerate(rows):
        req = stage_request(noise[row : row + 1], committed, soft, row=row)
        req.extra["vla"].update(prefix_context_group=ctx, observation_group=obs)
        reqs.append(req)
    return noise, rows, reqs


def batch1_stage_output(noise_row, committed, soft):
    req = stage_request(noise_row, committed, soft)
    DirectStage(BatchToyPolicy(ragged=False)).forward(req, SERVER_ARGS)
    return req.extra["vla"]["actions"][0].numpy()


@pytest.mark.parametrize("ragged", [True, False], ids=["ragged", "padded"])
def test_stage_grouped_rtc_equals_batch1_stage_per_request(ragged):
    noise, rows, reqs = stage_group(21)
    order = [4, 1, 5, 0, 3, 2]  # the action stage may see another order
    policy = BatchToyPolicy(ragged=ragged)
    out = DirectStage(policy).run_grouped_requests(
        [reqs[i] for i in order], SERVER_ARGS
    )
    assert len(out) == 6
    assert [kind for kind, _ in policy.calls] == ["ragged" if ragged else "padded"]
    rtc = policy.calls[0][1]
    assert [g is not None for g in rtc.rows] == [c is not None for c, _ in rows]
    for row, req in enumerate(reqs):
        got = np.asarray(req.extra["vla"]["actions_output"], np.float32)
        committed, soft = rows[row]
        expected = batch1_stage_output(noise[row : row + 1], committed, soft)
        assert np.array_equal(got, expected), row
        if committed is not None:
            assert np.array_equal(got[: len(committed)], committed)


def test_stage_mutant_reversed_rows_is_detected(monkeypatch):
    original = vla._grouped_rtc_rows
    monkeypatch.setattr(vla, "_grouped_rtc_rows", lambda *a: original(*a)[::-1])
    noise, rows, reqs = stage_group(22)
    DirectStage(BatchToyPolicy()).run_grouped_requests(reqs, SERVER_ARGS)
    mismatched = [
        row
        for row, req in enumerate(reqs)
        if not np.array_equal(
            np.asarray(req.extra["vla"]["actions_output"], np.float32),
            batch1_stage_output(noise[row : row + 1], *rows[row]),
        )
    ]
    assert mismatched  # a wrong mapping cannot pass silently


def test_stage_mutant_dropped_batch_guidance_is_detected(monkeypatch):
    monkeypatch.setattr(vla, "Pi05RTCBatchGuidance", lambda rows: None)
    noise, rows, reqs = stage_group(23)
    # The model receives rtc_guidance=None, i.e. guidance dropped; the committed
    # overwrite still runs, so only the soft rows can reveal it.
    DirectStage(BatchToyPolicy()).run_grouped_requests(reqs, SERVER_ARGS)
    mismatched = [
        row
        for row, req in enumerate(reqs)
        if not np.array_equal(
            np.asarray(req.extra["vla"]["actions_output"], np.float32),
            batch1_stage_output(noise[row : row + 1], *rows[row]),
        )
    ]
    assert mismatched == [row for row, (c, _) in enumerate(rows) if c is not None]


def test_stage_refuses_inconsistent_row_mapping():
    stage = DirectStage(BatchToyPolicy())
    _, _, reqs = stage_group(24)
    with pytest.raises(RuntimeError, match="missing a prefix row"):
        stage.run_grouped_requests(reqs[:-1], SERVER_ARGS)
    _, _, reqs = stage_group(25)
    reqs[1].extra["vla"]["prefix_group_row"] = 0
    with pytest.raises(RuntimeError, match="mapping is inconsistent"):
        stage.run_grouped_requests(reqs, SERVER_ARGS)


def test_default_config_keeps_rtc_on_the_batch1_path():
    assert not Pi05PipelineConfig().supports_independent_action_sessions
    _, _, reqs = stage_group(26)
    with pytest.raises(RuntimeError, match="grouped at prefix encoding"):
        DirectStage(BatchToyPolicy()).run_grouped_requests(reqs, SERVER_ARGS_OFF)
    req = stage_request(None, np.ones((2, A), np.float32))
    assert vla._grouped_fingerprint(req, None)[0] == "single"
    assert vla._grouped_fingerprint(req, SERVER_ARGS_OFF)[0] == "single"


def test_opt_in_lets_rtc_into_prefix_groups():
    req = stage_request(None, np.ones((2, A), np.float32))
    req.action_horizon, req.action_dim = H, A
    req.extra["vla"]["observation_batch"] = SimpleNamespace(
        metadata={"camera_order": ()},
        state=None,
        noise=None,
        tokens=torch.zeros(1, 3),
        token_masks=torch.zeros(1, 3),
    )
    args = SimpleNamespace(
        disable_conditioning_cache=True, pipeline_config=SERVER_ARGS.pipeline_config
    )
    assert vla._grouped_fingerprint(req, args)[0] == "grouped"


def test_ordinary_groups_are_unchanged():
    """Without RTC rows the group keeps the original order-based mapping."""
    for server_args in (SERVER_ARGS_OFF, SERVER_ARGS):
        gen = torch.Generator().manual_seed(27)
        noise = torch.randn(3, H, A, generator=gen)
        ctx, obs = prefix(3), SimpleNamespace(noise=noise, batch_size=3)
        reqs = []
        for row in range(3):
            r = stage_request(noise[row : row + 1])
            r.extra["vla"].update(prefix_context_group=ctx, observation_group=obs)
            reqs.append(r)
        policy = BatchToyPolicy()
        DirectStage(policy).run_grouped_requests(reqs, server_args)
        assert policy.calls == [("ragged", None)]
        for row, req in enumerate(reqs):
            assert np.array_equal(
                np.asarray(req.extra["vla"]["actions_output"], np.float32),
                single(noise[row : row + 1], None, 10)[0].numpy(),
            )
