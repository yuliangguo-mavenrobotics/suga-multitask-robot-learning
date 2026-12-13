"""The five-task ABC-Sim contract and local training recipe."""

import math
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

TASKS = {
    "put_plastic_bottles_in_bin": ("bottles", "sim put the plastic bottles in the bin"),
    "sweep_away_paper_scraps_from_table": ("sweep", "sim sweep away paper scraps from the table"),
    "turn_mug_right_side_up": ("turn_mug", "sim turn the mug right side up"),
    "load_plates_into_dish_rack": ("plates", "sim load the plates into the dish rack"),
    "hang_mug_on_mug_rack": ("hang", "sim hang the mug on the mug rack"),
}
CAMERAS = ("top", "left", "right")
IMAGE_HEIGHT = 168
IMAGE_WIDTH = 224
IMAGE_SHAPE = (len(CAMERAS), IMAGE_HEIGHT, IMAGE_WIDTH, 3)
JOINT_DIM = 14
MODEL_DIM = 32
FPS = 30


@dataclass(frozen=True)
class Recipe:
    """Hyperparameters shared by the trainer and checkpoint loader."""

    mode: str = "suga"
    seed: int = 42
    steps: int = 40_000
    batch_size: int = 32  # per GPU
    horizon: int = 30
    warmup_steps: int = 1_000
    lr: float = 5e-5
    min_lr: float = 5e-6
    weight_decay: float = 1e-6
    grad_clip: float = 1.0
    save_every: int = 10_000
    lora_rank: int = 64
    lora_alpha: float = 64.0
    rtc_max_prefix: int = 8  # exclusive
    rtc_prefix_noise: float = 0.02
    probe_every: int = 1_000
    probe_batch_size: int = 16
    probe_val_batches: int = 4
    probe_episodes: int = 64
    bins: int = 8
    tau: float = 1.0
    allowed_regression: float = 0.0
    strength: float = 0.5
    ema_decay: float = 0.8
    ema_warmup: int = 3
    gate_tau: float = 2.0
    gate_floor: float = 0.5
    val_every: int = 500  # zero disables reporting and its episode reservation
    val_batch_size: int = 32
    val_batches: int = 16
    val_episodes: int = 32
    val_denoise_steps: int = 10
    val_rtc_prefix_noise: float = 0.05
    lr_schedule_steps: int | None = None  # final step of cosine decay; None uses steps
    flow_loss_min_time: float = 0.03  # training/source loss mask; zero disables it

    @staticmethod
    def load(path: Path) -> "Recipe":
        """Read only the checkpoint-compatible recipe from a training config."""
        return load_training_config(path)[0]

    def validate(self, tasks: tuple[str, ...]) -> None:
        """Reject invalid or incompatible training options."""
        if not tasks or len(set(tasks)) != len(tasks) or any(t not in TASKS for t in tasks):
            raise ValueError("Select distinct ABC-Sim tasks.")
        if self.mode not in ("suga", "mt", "st"):
            raise ValueError("Select mode=suga, mode=mt, or mode=st.")
        if self.mode == "suga" and len(tasks) < 2:
            raise ValueError("mode=suga requires at least two tasks.")
        if self.mode == "st" and len(tasks) != 1:
            raise ValueError("mode=st requires exactly one task; pass --tasks <task>.")
        if self.seed < 0 or self.warmup_steps < 0:
            raise ValueError("seed and warmup_steps must be nonnegative.")
        if self.lr_schedule_steps is not None and (
            type(self.lr_schedule_steps) is not int or self.lr_schedule_steps <= self.warmup_steps
        ):
            raise ValueError("lr_schedule_steps must be an integer greater than warmup_steps.")
        if (
            min(
                self.steps,
                self.batch_size,
                self.save_every,
                self.lora_rank,
                self.horizon,
                self.probe_every,
                self.probe_batch_size,
                self.probe_val_batches,
                self.probe_episodes,
                self.bins,
                self.ema_warmup,
            )
            < 1
        ):
            raise ValueError("Step, batch, horizon, rank and probe counts must be positive.")
        if (
            self.val_every < 0
            or min(self.val_batch_size, self.val_batches, self.val_episodes, self.val_denoise_steps) < 1
        ):
            raise ValueError("Validation cadence must be nonnegative and validation counts must be positive.")
        if not math.isfinite(self.val_rtc_prefix_noise) or self.val_rtc_prefix_noise < 0:
            raise ValueError("Validation RTC prefix noise must be finite and nonnegative.")
        if not 0 <= self.rtc_max_prefix <= self.horizon:
            raise ValueError("rtc_max_prefix must be between zero (off) and the horizon.")
        if type(self.flow_loss_min_time) not in (int, float) or not 0 <= self.flow_loss_min_time < 1:
            raise ValueError("flow_loss_min_time must be in [0, 1).")
        numbers = (
            self.lr,
            self.min_lr,
            self.weight_decay,
            self.grad_clip,
            self.lora_alpha,
            self.rtc_prefix_noise,
            self.tau,
            self.gate_tau,
            self.allowed_regression,
            self.strength,
            self.ema_decay,
            self.gate_floor,
        )
        if not all(map(math.isfinite, numbers)) or not (
            0 < self.min_lr <= self.lr
            and min(self.grad_clip, self.lora_alpha, self.tau, self.gate_tau) > 0
            and min(self.weight_decay, self.rtc_prefix_noise, self.allowed_regression) >= 0
            and 0 <= self.strength <= 1
            and 0 <= self.ema_decay < 1
            and 0 <= self.gate_floor <= 1
        ):
            raise ValueError("Invalid optimizer, RTC noise, controller or gate values.")


DEFAULT_SUGA_RECIPE = Recipe(lr_schedule_steps=40_000, probe_val_batches=8)
DEFAULT_RECIPES = {
    "suga": DEFAULT_SUGA_RECIPE,
    "mt": Recipe(mode="mt", lr_schedule_steps=40_000),
    "st": Recipe(mode="st", steps=20_000, lr_schedule_steps=20_000),
}


def load_training_config(path: Path, *, mode: str | None = None) -> tuple[Recipe, bool]:
    """Apply TOML overrides to the mode preset; checkpointing is a launch option only."""
    with path.open("rb") as stream:
        values = tomllib.load(stream)
    configured_mode = values.pop("mode", "suga")
    if not isinstance(configured_mode, str) or configured_mode not in DEFAULT_RECIPES:
        raise ValueError("Select mode=suga, mode=mt, or mode=st.")
    checkpointing = values.pop("gradient_checkpointing", False)
    if not isinstance(checkpointing, bool):
        raise ValueError("gradient_checkpointing must be a boolean.")
    return replace(DEFAULT_RECIPES[mode or configured_mode], **values), checkpointing
