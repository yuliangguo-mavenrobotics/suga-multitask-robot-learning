from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("openpi")

from suga import probe  # noqa: E402
from suga.lora import Routing  # noqa: E402
from suga.pi05 import Pi05  # noqa: E402
from suga.recipe import MODEL_DIM, TASKS, Recipe  # noqa: E402


def test_source_probes_use_training_mask_and_targets_remain_unmasked(monkeypatch):
    tasks = tuple(TASKS)[:2]
    recipe = Recipe(
        bins=2, probe_batch_size=1, probe_val_batches=2, horizon=3, rtc_max_prefix=0, flow_loss_min_time=0.03
    )
    datasets = [SimpleNamespace(train=["train"], probe=["target"]) for _ in tasks]
    losses = {"target": [], "train": []}

    class Model:
        routing = Routing()
        weight = torch.nn.Parameter(torch.tensor(1.0))

        def encode(self, obs, *, augment):
            assert augment == (obs == "train")
            return obs

        def flow_error(self, prefix, actions, time, noise, lengths, prefix_noise):
            rows = torch.arange(recipe.horizon)[None, :] >= lengths[:, None]
            return self.weight.expand_as(actions), rows

        def flow_loss(self, prefix, *args, **kwargs):
            loss = Pi05.flow_loss(self, prefix, *args, **kwargs)
            losses[prefix].append(loss.item())
            return loss

    model = Model()
    inputs = SimpleNamespace(
        device=torch.device("cpu"),
        observation=lambda image, state, prompt: image,
        actions=torch.as_tensor,
    )
    monkeypatch.setattr(
        probe, "sample_batch", lambda pool, *_: (pool[0], None, torch.zeros((1, recipe.horizon, MODEL_DIM)))
    )
    monkeypatch.setattr(probe, "probe_parameters", lambda _: ((0, model.weight),))
    # The target average sees one low-time sample and one high-time sample.
    monkeypatch.setattr(probe, "quantile_to_flow", lambda q: np.where(q < 0.5, 0.01, 0.1))
    with ThreadPoolExecutor() as workers:
        influence, _ = probe.align(model, inputs, datasets, tasks, recipe, workers, step=1, rank=0, world=1)

    np.testing.assert_array_equal(influence[..., 0], np.zeros((2, 2)))
    np.testing.assert_allclose(influence[..., 1], np.full((2, 2), 2.0))
    assert losses == {"target": [1.0] * 4, "train": [0.0, 1.0] * 2}
    assert model.weight.grad is None
