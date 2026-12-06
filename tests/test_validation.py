from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("openpi")

from suga import probe  # noqa: E402
from suga.lora import Routing  # noqa: E402
from suga.recipe import JOINT_DIM, MODEL_DIM, TASKS, Recipe  # noqa: E402


def test_validation_excludes_committed_rows_and_action_padding() -> None:
    error = torch.full((2, 2, MODEL_DIM), 10.0)
    error[0, 1, :JOINT_DIM] = -2.0
    error[1, 0, :JOINT_DIM] = 4.0
    time = torch.tensor([0.25, 0.5])
    postfix = torch.tensor([[False, True], [True, False]])
    torch.testing.assert_close(
        probe.validation_errors(error, time, postfix), torch.tensor([60.625, 2.125, 1.25])
    )


def test_validation_samples_only_requested_holdout_tasks_reproducibly(monkeypatch) -> None:
    tasks = tuple(TASKS)[:3]
    data = [SimpleNamespace(train=[f"train-{i}"], probe=[f"val-{i}"]) for i in range(len(tasks))]
    recipe = replace(Recipe(), probe_batch_size=1, probe_val_batches=2)
    seen = []

    def sample(pool, count, horizon, rng, workers):
        seen.append((pool[0], int(rng.integers(10_000))))
        return None, None, np.zeros((count, horizon, MODEL_DIM), dtype=np.float32)

    class Model(torch.nn.Module):
        routing = Routing()

        def encode(self, obs, *, augment):
            assert not self.training and not torch.is_grad_enabled() and not augment
            return obs

        def flow_error(self, obs, actions, time, noise, lengths, prefix_noise):
            assert isinstance(self.routing.task, int)
            assert obs == TASKS[tasks[self.routing.task]][1]
            return torch.ones_like(actions), torch.ones(actions.shape[:2], dtype=torch.bool)

    model = Model()
    inputs = SimpleNamespace(
        device=torch.device("cpu"),
        observation=lambda image, state, prompt: prompt,
        actions=torch.from_numpy,
    )
    monkeypatch.setattr(probe, "sample_batch", sample)
    with ThreadPoolExecutor() as workers:
        first = probe.validate_subset(model, inputs, data, tasks, (0, 2), recipe, workers)
        second = probe.validate_subset(model, inputs, data, tasks, (0, 2), recipe, workers)
    assert first == second and model.training and model.routing.task is None
    assert first["val/loss"] == 1 and 0 < first["val/mse"] < first["val/mae"] < 1
    assert seen[:4] == seen[4:]
    assert [name for name, _ in seen[:4]] == ["val-0", "val-0", "val-2", "val-2"]
