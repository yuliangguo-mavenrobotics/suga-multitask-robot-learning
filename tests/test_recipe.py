from pathlib import Path

from suga.recipe import TASKS, Recipe


def test_comparison_presets_select_distinct_modes_with_matching_shared_settings():
    configs = Path(__file__).resolve().parents[1] / "configs"
    suga = Recipe.load(configs / "pi05_abc_sim_rtc.toml")
    mt = Recipe.load(configs / "pi05_abc_sim_rtc_mt.toml")
    assert (suga.mode, mt.mode) == ("suga", "mt")
    for recipe in (suga, mt):
        recipe.validate(tuple(TASKS))

    fields = (
        "seed",
        "steps",
        "batch_size",
        "horizon",
        "warmup_steps",
        "lr",
        "min_lr",
        "weight_decay",
        "grad_clip",
        "save_every",
        "rtc_max_prefix",
        "rtc_prefix_noise",
        "bins",
        "probe_every",
        "probe_batch_size",
        "probe_val_batches",
        "probe_episodes",
    )
    assert {key: getattr(mt, key) for key in fields} == {key: getattr(suga, key) for key in fields}
