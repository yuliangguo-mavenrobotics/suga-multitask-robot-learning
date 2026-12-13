from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

pytest.importorskip("openpi")

from suga import pi05, validation  # noqa: E402
from suga.lora import Routing  # noqa: E402
from suga.pi05 import ABCInputs, Pi05  # noqa: E402
from suga.recipe import JOINT_DIM, MODEL_DIM, TASKS, Recipe  # noqa: E402


@pytest.mark.parametrize("rtc_max_prefix", [0, 4])
def test_validation_routes_all_tasks_and_scores_denoised_actions_reproducibly(monkeypatch, rtc_max_prefix):
    tasks = tuple(reversed(TASKS))
    data = [SimpleNamespace(val=[f"val-{i}"]) for i in range(len(tasks))]
    recipe = replace(
        Recipe(),
        val_batch_size=2,
        val_batches=2,
        horizon=4,
        rtc_max_prefix=rtc_max_prefix,
        flow_loss_min_time=0.03,
    )
    prefix_len = rtc_max_prefix // 2
    seen = []
    noise_inputs = []
    postfix = torch.arange(recipe.horizon)[None, :].expand(recipe.val_batch_size, -1) >= prefix_len

    def sample(pool, count, horizon, rng, workers):
        seen.append((pool[0], int(rng.integers(10_000))))
        return None, None, np.zeros((count, horizon, JOINT_DIM), dtype=np.float32)

    class Model(torch.nn.Module):
        routing = Routing()
        flow_loss = Pi05.flow_loss

        def encode(self, obs, *, augment):
            assert not self.training and not torch.is_grad_enabled() and not augment
            assert obs == TASKS[tasks[self.routing.task]][1]
            assert self.routing.gates is None
            return obs

        def flow_error(self, obs, actions, time, noise, lengths, prefix_noise):
            assert actions.shape == (recipe.val_batch_size, recipe.horizon, MODEL_DIM)
            assert torch.all(lengths == prefix_len)
            assert not prefix_noise[..., JOINT_DIM:].any()
            assert not prefix_noise[:, prefix_len:].any()
            if prefix_len:
                assert prefix_noise[:, :prefix_len, :JOINT_DIM].any()
            self.sampling_prefix = actions[:, :prefix_len] + prefix_noise[:, :prefix_len]
            noise_inputs.extend((time, noise, prefix_noise))
            error = torch.full_like(actions, self.routing.task + 1)
            error[:, :prefix_len] = 1e4
            return error, postfix

        def sample_chunk(self, obs, noise, prefix, steps):
            assert obs == TASKS[tasks[self.routing.task]][1]
            assert not self.training and not torch.is_grad_enabled()
            assert steps == 10 and not torch.equal(noise, noise_inputs[-2])
            if prefix_len:
                torch.testing.assert_close(prefix, self.sampling_prefix)
            else:
                assert prefix is None
            noise_inputs.append(noise)
            # A normalized error of 0.25 maps to an absolute error of 0.5 in joint units.
            sampled = torch.full_like(noise, -1 + 0.25 * (self.routing.task + 1))
            sampled[:, :prefix_len] = 1e4
            sampled[..., JOINT_DIM:] = 1e4
            return sampled

    model = Model()
    monkeypatch.setattr(pi05, "PaligemmaTokenizer", Mock())
    quantiles = np.stack(
        (np.zeros(2 * JOINT_DIM, dtype=np.float32), np.full(2 * JOINT_DIM, 4, dtype=np.float32))
    )
    inputs = ABCInputs(quantiles, torch.device("cpu"))
    monkeypatch.setattr(inputs, "observation", lambda image, state, prompt: prompt)
    monkeypatch.setattr(validation, "sample_batch", sample)
    monkeypatch.setattr(validation, "quantile_to_flow", lambda q: np.full_like(q, 0.01))
    rng_state = torch.get_rng_state()
    numpy_state = np.random.get_state()
    with ThreadPoolExecutor() as workers:
        first = validation.validate(model, inputs, data, tasks, recipe, workers)
        second = validation.validate(model, inputs, data, tasks, recipe, workers)

    assert first == second and model.training and model.routing.task is None
    expected = {"val/loss": 11, "val/mse": 2.75, "val/mae": 1.5}
    for i, task in enumerate(tasks, start=1):
        label = TASKS[task][0]
        expected.update({f"val/{label}/loss": i**2, f"val/{label}/mse": (i / 2) ** 2})
    assert first == expected
    half = len(seen) // 2
    assert seen[:half] == seen[half:]
    assert [name for name, _ in seen[:half]] == [f"val-{i}" for i in range(len(tasks)) for _ in range(2)]
    half = len(noise_inputs) // 2
    for a, b in zip(noise_inputs[:half], noise_inputs[half:], strict=True):
        torch.testing.assert_close(a, b)
    torch.testing.assert_close(torch.get_rng_state(), rng_state)
    np.testing.assert_equal(np.random.get_state(), numpy_state)

    # Each rank computes only its assigned batches; all-reduce produces the same task means.
    unsharded = sorted(seen[: len(tasks) * recipe.val_batches])
    seen.clear()
    totals = []
    monkeypatch.setattr(validation.dist, "all_reduce", lambda packed: totals.append(packed.clone()))
    with ThreadPoolExecutor() as workers:
        for rank in range(3):
            validation.validate(model, inputs, data, tasks, recipe, workers, rank=rank, world=3)
    np.testing.assert_allclose(
        torch.stack(totals).sum(dim=0).numpy() / recipe.val_batches,
        [[i**2, (i / 2) ** 2, i / 2] for i in range(1, len(tasks) + 1)],
    )
    assert sorted(seen) == unsharded
