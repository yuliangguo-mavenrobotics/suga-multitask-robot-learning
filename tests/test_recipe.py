from dataclasses import asdict, replace
from pathlib import Path

import pytest

from suga.recipe import TASKS, Recipe

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_comparison_presets_select_distinct_modes_with_matching_shared_settings():
    suga = Recipe.load(CONFIGS / "pi05_abc_sim_rtc_mt_suga.toml")
    mt = Recipe.load(CONFIGS / "pi05_abc_sim_rtc_mt.toml")
    assert (suga.mode, mt.mode) == ("suga", "mt")
    for recipe in (suga, mt):
        recipe.validate(tuple(TASKS))

    assert asdict(mt) == asdict(replace(suga, mode="mt"))
    assert (suga.val_every, suga.val_batch_size, suga.val_batches, suga.val_episodes) == (500, 32, 16, 32)
    assert (suga.val_denoise_steps, suga.val_rtc_prefix_noise) == (10, 0.05)


def test_st_preset_matches_mt_except_for_mode_and_budget():
    mt = Recipe.load(CONFIGS / "pi05_abc_sim_rtc_mt.toml")
    st = Recipe.load(CONFIGS / "pi05_abc_sim_rtc_st.toml")
    assert st == replace(mt, mode="st", steps=20_000)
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
