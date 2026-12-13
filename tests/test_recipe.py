import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from suga import train
from suga.recipe import DEFAULT_SUGA_RECIPE, TASKS, Recipe, load_training_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_suga_preset_matches_cli_default_and_preserves_mt_settings():
    suga = Recipe.load(CONFIGS / "pi05_abc_sim_rtc_mt_suga.toml")
    mt = Recipe.load(CONFIGS / "pi05_abc_sim_rtc_mt.toml")
    for recipe in (suga, mt):
        recipe.validate(tuple(TASKS))

    assert suga == DEFAULT_SUGA_RECIPE
    assert (suga.mode, suga.steps, suga.lr_schedule_steps) == ("suga", 40_000, 40_000)
    assert (suga.probe_val_batches, suga.probe_batch_size, suga.batch_size * 8) == (8, 16, 256)
    assert (suga.rtc_max_prefix, suga.rtc_prefix_noise, suga.flow_loss_min_time) == (8, 0.02, 0.03)
    assert mt == replace(suga, mode="mt", probe_val_batches=4)
    assert (suga.val_every, suga.val_batch_size, suga.val_batches, suga.val_episodes) == (500, 32, 16, 32)
    assert (suga.val_denoise_steps, suga.val_rtc_prefix_noise) == (10, 0.05)


def test_suga_reaches_the_end_of_the_reference_learning_rate_schedule():
    suga = DEFAULT_SUGA_RECIPE
    original = Recipe(steps=40_000, probe_val_batches=8)
    for step in range(1, suga.steps + 1):
        assert train.learning_rate(suga, step) == train.learning_rate(original, step)
    assert train.learning_rate(suga, 30_000) == pytest.approx(1.19137e-5, rel=1e-5)
    assert train.learning_rate(suga, suga.steps) == suga.min_lr
    assert train.learning_rate(suga, 41_000) == suga.min_lr


@pytest.mark.parametrize(
    ("mode", "preset"),
    [
        (None, "mt_suga"),
        ("suga", "mt_suga"),
        ("mt", "mt"),
        ("st", "st"),
    ],
)
def test_fresh_cli_recipe_defaults_match_rtc_presets(monkeypatch, mode, preset):
    expected, checkpointing = load_training_config(CONFIGS / f"pi05_abc_sim_rtc_{preset}.toml")
    argv = ["suga.train", "--base-weights", "base", "--data-root", "data", "--output", "runs/test"]
    tasks = tuple(TASKS)
    if mode is not None:
        argv.extend(("--mode", mode))
    if mode == "st":
        tasks = tasks[:1]
        argv.extend(("--tasks", *tasks))
    run = Mock()
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(train, "run", run)

    train.main()

    args, recipe, selected = run.call_args.args
    assert (recipe, selected) == (expected, tasks)
    assert args.gradient_checkpointing is checkpointing is False


@pytest.mark.parametrize(
    ("configured", "flags", "expected"),
    [
        (False, [], False),
        (False, ["--gradient-checkpointing"], True),
        (True, [], True),
        (True, ["--no-gradient-checkpointing"], False),
    ],
)
def test_gradient_checkpointing_is_a_runtime_option(monkeypatch, tmp_path, configured, flags, expected):
    config = tmp_path / "train.toml"
    config.write_text(f"gradient_checkpointing = {str(configured).lower()}\n")
    argv = [
        "suga.train",
        "--base-weights",
        "base",
        "--data-root",
        "data",
        "--output",
        "runs/test",
        "--config",
        str(config),
        *flags,
    ]
    run = Mock()
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(train, "run", run)

    train.main()

    args, recipe, _ = run.call_args.args
    assert args.gradient_checkpointing is expected
    assert recipe == DEFAULT_SUGA_RECIPE


def test_config_rejects_non_boolean_checkpointing(tmp_path):
    config = tmp_path / "train.toml"
    config.write_text('gradient_checkpointing = "false"\n')
    with pytest.raises(ValueError, match="gradient_checkpointing"):
        Recipe.load(config)


def test_cli_can_override_stop_and_schedule_independently(monkeypatch):
    argv = [
        "suga.train",
        "--base-weights",
        "base",
        "--data-root",
        "data",
        "--output",
        "runs/test",
        "--config",
        str(CONFIGS / "pi05_abc_sim_rtc_mt_suga.toml"),
        "--steps",
        "25000",
        "--lr-schedule-steps",
        "35000",
    ]
    run = Mock()
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(train, "run", run)

    train.main()

    assert run.call_args.args[1] == replace(DEFAULT_SUGA_RECIPE, steps=25_000, lr_schedule_steps=35_000)


def test_cli_can_disable_the_suga_loss_mask(monkeypatch):
    argv = [
        "suga.train",
        "--base-weights",
        "base",
        "--data-root",
        "data",
        "--output",
        "runs/test",
        "--flow-loss-min-time",
        "0",
    ]
    run = Mock()
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(train, "run", run)

    train.main()

    assert run.call_args.args[1] == replace(DEFAULT_SUGA_RECIPE, flow_loss_min_time=0)


def test_st_preset_matches_mt_except_for_mode_and_budget():
    mt = Recipe.load(CONFIGS / "pi05_abc_sim_rtc_mt.toml")
    st = Recipe.load(CONFIGS / "pi05_abc_sim_rtc_st.toml")
    assert st == replace(mt, mode="st", steps=20_000, lr_schedule_steps=20_000)
    assert 4 * st.batch_size == 128

    for task in TASKS:
        st.validate((task,))
        mt.validate((task,))  # Existing single-task checkpoints used mode=mt.

    with pytest.raises(ValueError, match="requires exactly one task"):
        st.validate(tuple(TASKS))


@pytest.mark.parametrize("changes", [{"val_every": -1}, {"val_batch_size": 0}, {"val_denoise_steps": 0}])
def test_invalid_reporting_recipe_is_rejected(changes):
    with pytest.raises(ValueError, match="Validation"):
        replace(Recipe(), **changes).validate(tuple(TASKS))


@pytest.mark.parametrize("schedule_end", [0, 1000, 1001.5, True])
def test_invalid_lr_schedule_is_rejected(schedule_end):
    with pytest.raises(ValueError, match="lr_schedule_steps"):
        replace(Recipe(), lr_schedule_steps=schedule_end).validate(tuple(TASKS))


@pytest.mark.parametrize("min_time", [-0.01, 1, float("inf"), float("nan"), True, "0.03"])
def test_invalid_flow_loss_min_time_is_rejected(min_time):
    with pytest.raises(ValueError, match="flow_loss_min_time"):
        replace(Recipe(), flow_loss_min_time=min_time).validate(tuple(TASKS))
