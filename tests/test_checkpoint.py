from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import safetensors.torch
import torch
from torch import nn

pytest.importorskip("openpi")

from suga.checkpoint import (  # noqa: E402
    MODEL_FILE,
    OPTIMIZER_FILE,
    Checkpoint,
    controller_state,
    restore_controller,
)
from suga.controller import Curriculum  # noqa: E402
from suga.recipe import JOINT_DIM, TASKS, Recipe  # noqa: E402


def test_resume_preserves_optimizer_and_curriculum_warmup(tmp_path: Path) -> None:
    config = replace(Recipe(), bins=2, ema_warmup=2)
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
