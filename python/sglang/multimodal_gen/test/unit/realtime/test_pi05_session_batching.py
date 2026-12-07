# SPDX-License-Identifier: Apache-2.0
"""Pi0.5 side of realtime session batching: default off, shared ragged buffers."""

from types import SimpleNamespace

import pytest

from sglang.multimodal_gen.configs.pipeline_configs.pi05 import Pi05PipelineConfig
from sglang.multimodal_gen.test.unit.realtime.test_action_session_batching import (
    chunk,
    dispatch_all,
    make_scheduler,
)


def test_pi05_does_not_declare_independent_sessions_by_default():
    assert Pi05PipelineConfig().supports_independent_action_sessions is False


def test_pi05_sessions_are_never_batched_by_default():
    scheduler = make_scheduler(batching=None)
    reqs = [chunk(n, n, 1) for n in "abc"]
    assert dispatch_all(scheduler, reqs, at=0.0) == [["a"], ["b"], ["c"]]


def test_ragged_denoise_is_not_reentrant_and_releases_the_guard():
    import torch

    from sglang.multimodal_gen.runtime.models.vlas.pi05_policy import Pi05PolicyModel

    ragged = Pi05PolicyModel.ragged_denoise.__wrapped__
    x = torch.zeros(1, 2, 3)
    policy = SimpleNamespace(_ragged_active=False)

    def runner_that_reenters(batch_size):
        # a second ragged call while the first one holds the shared buffers
        with pytest.raises(RuntimeError, match="not reentrant"):
            ragged(policy, None, x, [], [])
        raise ValueError("forward failed")

    policy._ragged_denoise_runner = runner_that_reenters
    with pytest.raises(ValueError, match="forward failed"):
        ragged(policy, None, x, [], [])
    assert policy._ragged_active is False  # released on error
