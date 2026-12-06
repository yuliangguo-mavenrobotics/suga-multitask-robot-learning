import sys
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from suga.recipe import TASKS, Recipe
from suga.train import start_wandb


def test_wandb_sends_only_explicit_project_and_recipe(monkeypatch, tmp_path):
    sdk = SimpleNamespace(init=Mock(), Settings=Mock())
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    tasks = tuple(TASKS)[:2]
    recipe = Recipe(batch_size=2)

    assert start_wandb("test-project", tmp_path, recipe, tasks, 2) is sdk.init.return_value
    sdk.init.assert_called_once_with(
        project="test-project",
        dir=str(tmp_path),
        config={"recipe": asdict(recipe), "tasks": list(tasks), "world_size": 2},
        settings=sdk.Settings.return_value,
    )
    sdk.Settings.assert_called_once_with(
        console="off",
        disable_git=True,
        disable_code=True,
        host="",
        save_code=False,
        x_disable_meta=True,
        x_disable_stats=True,
        x_save_requirements=False,
    )


def test_wandb_missing_optional_dependency_points_to_extra(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "wandb", None)
    with pytest.raises(RuntimeError, match=r"suga-abc-sim\[wandb\]"):
        start_wandb("suga", tmp_path, Recipe(), tuple(TASKS), 1)


def test_wandb_records_the_optional_validation_subset(monkeypatch, tmp_path):
    sdk = SimpleNamespace(init=Mock(), Settings=Mock())
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    tasks = tuple(TASKS)

    start_wandb("suga", tmp_path, Recipe(), tasks, 8, tasks[:2])
    assert sdk.init.call_args.kwargs["config"]["validation_tasks"] == list(tasks[:2])
