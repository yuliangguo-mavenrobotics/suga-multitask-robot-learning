import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import safetensors.torch
import torch
from torch import nn

from suga import train
from suga.checkpoint import MODEL_FILE, OPTIMIZER_FILE, Checkpoint, controller_state, restore_controller
from suga.controller import Curriculum
from suga.recipe import DEFAULT_SUGA_RECIPE, JOINT_DIM, TASKS, Recipe


def test_resume_preserves_optimizer_and_curriculum_warmup(tmp_path: Path) -> None:
    config = replace(DEFAULT_SUGA_RECIPE, bins=2, ema_warmup=2)
    tasks = tuple(reversed(tuple(TASKS)[:2]))
    curriculum = Curriculum(config, tasks=2, modules=1)
    scores = np.tile([[1.0, 0.0], [0.0, 1.0]], (2, 1, 1))
    modules = -np.ones((2, 2, 2, 1))
    curriculum.update(scores, modules)

    sample = torch.ones(1, 2)
    model = nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    model(sample).square().sum().backward()
    optimizer.step()

    stats = np.stack((np.zeros(2 * JOINT_DIM, np.float32), np.ones(2 * JOINT_DIM, np.float32)))
    checkpoint = Checkpoint(config, tasks, stats, 1, 1, None, controller_state(curriculum))
    location = checkpoint.save(tmp_path, model, optimizer)
    saved = Checkpoint.load(location)
    assert saved.recipe == config
    assert saved.tasks == tasks
    np.testing.assert_array_equal(saved.quantiles, stats)

    model2 = nn.Linear(2, 1)
    optimizer2 = torch.optim.AdamW(model2.parameters())
    safetensors.torch.load_model(model2, location / MODEL_FILE)
    optimizer2.load_state_dict(torch.load(location / OPTIMIZER_FILE, weights_only=True))
    optimizer.zero_grad()
    for backbone, optim in ((model, optimizer), (model2, optimizer2)):
        backbone(sample).square().sum().backward()
        optim.step()
    torch.testing.assert_close(model2(sample), model(sample))

    resumed = Curriculum(saved.recipe, tasks=2, modules=1)
    restore_controller(resumed, saved.controller)
    resumed.update(scores, modules)
    curriculum.update(scores, modules)
    np.testing.assert_allclose(resumed.joint, curriculum.joint)
    assert resumed.gates.max() < 1


@pytest.mark.parametrize("has_reporting", [False, True])
def test_legacy_resume_without_config_reuses_saved_recipe(monkeypatch, tmp_path: Path, has_reporting) -> None:
    recipe = Recipe(flow_loss_min_time=0.0)
    legacy_recipe = {
        key: value
        for key, value in asdict(recipe).items()
        if key not in {"lr_schedule_steps", "flow_loss_min_time"}
        and (has_reporting or not key.startswith("val_"))
    }
    payload = {
        "format": 1,
        "recipe": legacy_recipe,
        "tasks": list(TASKS),
        "quantiles": [[0.0] * (2 * JOINT_DIM), [1.0] * (2 * JOINT_DIM)],
        "step": 1000,
        "world_size": 8,
        "train_episode_limit": None,
        "controller": {},
    }
    (tmp_path / "checkpoint.json").write_text(json.dumps(payload))
    argv = ["suga.train", "--resume", str(tmp_path), "--data-root", "data", "--output", "runs/test"]
    run = Mock()
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(train, "run", run)

    train.main()

    _, resolved, tasks = run.call_args.args
    expected = recipe if has_reporting else replace(recipe, val_every=0)
    assert (resolved, tasks) == (expected, tuple(TASKS))
