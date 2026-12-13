"""Portable checkpoints shared by local training and the policy server."""

import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import safetensors.torch
import torch

from suga.abc_data import FloatArray
from suga.controller import Curriculum
from suga.lora import attach_adapters
from suga.recipe import Recipe

if TYPE_CHECKING:
    from suga.pi05 import Pi05

MODEL_FILE = "model.safetensors"
OPTIMIZER_FILE = "optimizer.pt"


@dataclass(frozen=True)
class Checkpoint:
    """Data and architecture required to re-open one release checkpoint."""

    recipe: Recipe
    tasks: tuple[str, ...]
    quantiles: FloatArray
    step: int
    world_size: int
    train_episode_limit: int | None
    controller: dict[str, Any]

    @classmethod
    def load(cls, root: Path) -> "Checkpoint":
        """Read the explicit task order and normalization next to the weights."""
        data = json.loads((root / "checkpoint.json").read_text())
        if data.pop("format") != 1:
            raise ValueError(f"{root}: unsupported SuGA checkpoint format.")
        # Older checkpoints used the full probe pool, without a separate reporting split.
        data["recipe"].setdefault("val_every", 0)
        # Checkpoints predating the low-time mask must resume with their original objective.
        data["recipe"].setdefault("flow_loss_min_time", 0.0)
        data["recipe"] = Recipe(**data["recipe"])
        data["tasks"] = tuple(data["tasks"])
        data["recipe"].validate(data["tasks"])
        data["quantiles"] = np.asarray(data["quantiles"], dtype=np.float32)
        return cls(**data)

    def save(self, root: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer | None) -> Path:
        """Publish a complete checkpoint directory only after all files have been written."""
        dest = root / f"step_{self.step:06d}"
        if dest.exists():
            raise FileExistsError(dest)
        data = asdict(self)
        data["quantiles"] = self.quantiles.tolist()
        with tempfile.TemporaryDirectory(prefix=".saving-", dir=root) as scratch:
            staging = Path(scratch)
            safetensors.torch.save_model(model, str(staging / MODEL_FILE))
            if optimizer is not None:
                torch.save(optimizer.state_dict(), staging / OPTIMIZER_FILE)
            (staging / "checkpoint.json").write_text(
                json.dumps({"format": 1, **data}, indent=2, allow_nan=False)
            )
            staging.rename(dest)
        return dest


def build_model(
    weights: Path, recipe: Recipe, task_count: int, device: torch.device, *, trained: bool
) -> "Pi05":
    """Load an OpenPI base file or an already-routed release checkpoint."""
    from suga.pi05 import Pi05

    model = Pi05(recipe.horizon)
    if trained and recipe.mode == "suga":
        attach_adapters(model, task_count, recipe.lora_rank, recipe.lora_alpha, model.routing)
    safetensors.torch.load_model(model, weights, strict=True)
    if not trained and recipe.mode == "suga":
        attach_adapters(model, task_count, recipe.lora_rank, recipe.lora_alpha, model.routing)
    return model.to(device)


def controller_state(curriculum: Curriculum) -> dict[str, Any]:
    """Capture the EMA as well as the deployed task and gate schedules."""
    return {
        "updates": curriculum.updates,
        "joint": curriculum.joint.tolist(),
        "gates": curriculum.gates.tolist(),
        "average": None if curriculum.average is None else curriculum.average.tolist(),
        "module_average": None if curriculum.module_average is None else curriculum.module_average.tolist(),
    }


def restore_controller(curriculum: Curriculum, state: dict[str, Any]) -> None:
    """Resume the saved controller without dropping its accumulated alignment."""
    curriculum.updates = int(state["updates"])
    curriculum.joint = np.asarray(state["joint"], dtype=np.float64)
    curriculum.gates = np.asarray(state["gates"], dtype=np.float64)
    for key in ("average", "module_average"):
        value = state[key]
        setattr(curriculum, key, None if value is None else np.asarray(value, dtype=np.float64))
