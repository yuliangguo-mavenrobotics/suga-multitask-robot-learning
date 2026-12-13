import sys
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from suga import train
from suga.recipe import TASKS, Recipe
from suga.train import start_wandb


@pytest.mark.parametrize("checkpointing", [False, True])
def test_wandb_sends_only_explicit_project_and_recipe(monkeypatch, tmp_path, checkpointing):
    sdk = SimpleNamespace(init=Mock(), Settings=Mock())
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    tasks = tuple(TASKS)[:2]
    recipe = Recipe(batch_size=2)

    flags = {"gradient_checkpointing": True} if checkpointing else {}
    assert start_wandb("test-project", tmp_path, recipe, tasks, 2, **flags) is sdk.init.return_value
    sdk.init.assert_called_once_with(
        project="test-project",
        dir=str(tmp_path),
        config={
            "recipe": asdict(recipe),
            "tasks": list(tasks),
            "world_size": 2,
            "gradient_checkpointing": checkpointing,
            "validation_tasks": list(tasks),
        },
        settings=sdk.Settings.return_value,
    )
    sdk.Settings.assert_called_once_with(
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


@pytest.mark.parametrize("val_every", [0, 500])
def test_wandb_records_whether_validation_is_enabled(monkeypatch, tmp_path, val_every):
    sdk = SimpleNamespace(init=Mock(), Settings=Mock())
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    tasks = tuple(TASKS)

    start_wandb("suga", tmp_path, replace(Recipe(), val_every=val_every), tasks, 8)
    assert sdk.init.call_args.kwargs["config"]["validation_tasks"] == (list(tasks) if val_every else [])


@pytest.mark.parametrize("args", [[], ["--no-validation"], ["--val-every", "23"]])
def test_validation_cli_defaults_to_all_training_tasks(monkeypatch, args):
    base = ["suga.train", "--base-weights", "base", "--data-root", "data", "--output", "runs/test"]
    run = Mock()
    monkeypatch.setattr(sys, "argv", [*base, *args])
    monkeypatch.setattr(train, "run", run)
    train.main()
    _, recipe, tasks = run.call_args.args
    assert tasks == tuple(TASKS)
    cadence = {"--no-validation": 0, "--val-every": 23}
    assert recipe.val_every == (cadence[args[0]] if args else 500)
