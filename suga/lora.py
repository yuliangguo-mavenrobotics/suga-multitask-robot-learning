"""Task-private LoRA banks and pre-reduction shared-gradient gates."""

import contextlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import partial

from torch import Tensor, nn
from torch.nn import functional as F

MODULES = ("vision", "paligemma_language", "expert_shared", "action_time_heads")
HEADS = ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out")


@dataclass
class Routing:
    """Rank-local context shared with the model's autograd workers."""

    task: int | None = None
    gates: Sequence[float] | None = None

    @contextlib.contextmanager
    def use(self, task: int, gates: Sequence[float] | None = None) -> Iterator[None]:
        """Keep the task and gates in scope through forward and checkpointed backward."""
        previous = self.task, self.gates
        self.task, self.gates = task, gates
        try:
            yield
        finally:
            self.task, self.gates = previous


def module_index(name: str) -> int | None:
    """Match the four projection groups on the pinned OpenPI model."""
    if "vision_tower." in name:
        return 0
    if "paligemma." in name and "language_model." in name:
        return 1
    if "gemma_expert." in name:
        return 2
    if name.split(".", 1)[0] in HEADS:
        return 3
    return None


def is_adapter(name: str) -> bool:
    """Identify a task-private bank by its parameter name."""
    return name.rsplit(".", 1)[-1] in ("task_lora_a", "task_lora_b")


class RoutedLinear(nn.Module):
    """Reuse the original weight and add only the active task's low-rank residual."""

    def __init__(self, base: nn.Linear, tasks: int, rank: int, alpha: float, routing: Routing) -> None:
        super().__init__()
        self.in_features, self.out_features = base.in_features, base.out_features
        self.weight, self.bias = base.weight, base.bias
        self.scale = alpha / rank
        self.routing = routing
        self.task_lora_a = nn.Parameter(base.weight.new_empty(tasks, rank, self.in_features))
        nn.init.normal_(self.task_lora_a, std=0.01)
        self.task_lora_b = nn.Parameter(base.weight.new_zeros(tasks, self.out_features, rank))

    def forward(self, x: Tensor) -> Tensor:
        """Evaluate the shared linear projection and one bank."""
        task = self.routing.task
        if task is None or not 0 <= task < len(self.task_lora_a):
            raise RuntimeError("The projection needs an active task from this checkpoint.")
        residual = F.linear(F.linear(x, self.task_lora_a[task]), self.task_lora_b[task])
        return F.linear(x, self.weight, self.bias) + self.scale * residual


def attach_adapters(model: nn.Module, tasks: int, rank: int, alpha: float, routing: Routing) -> None:
    """Attach all-module LoRA without freezing or renaming base parameters."""
    for name, linear in list(model.named_modules()):
        if isinstance(linear, nn.Linear) and module_index(f"{name}.weight") is not None:
            parent, _, child = name.rpartition(".")
            model.get_submodule(parent).set_submodule(
                child, RoutedLinear(linear, tasks, rank, alpha, routing)
            )


def scale_shared_gradient(gradient: Tensor, *, index: int, routing: Routing) -> Tensor:
    """Apply the rank-local gate before DDP combines different tasks' gradients."""
    gates = routing.gates
    scale = gates[index] if gates is not None else 1.0
    return gradient if scale == 1.0 else gradient * scale


def install_gates(model: nn.Module, routing: Routing) -> None:
    """Install hooks on the shared trunk, leaving adapter gradients unattenuated."""
    for name, parameter in model.named_parameters():
        index = module_index(name)
        if index is not None and not is_adapter(name) and parameter.requires_grad:
            parameter.register_hook(partial(scale_shared_gradient, index=index, routing=routing))


def probe_parameters(model: nn.Module) -> tuple[tuple[int, nn.Parameter], ...]:
    """Select the internal probe's representative blocks plus the action/time heads."""
    layers = (
        ("vision_tower.vision_model.encoder.layers.", (8, 13, 26)),
        ("language_model.layers.", (3, 9, 17)),
        ("gemma_expert.model.layers.", (3, 9, 17)),
    )
    selected = []
    for name, parameter in model.named_parameters():
        index = module_index(name)
        if index is None or is_adapter(name) or not parameter.requires_grad:
            continue
        if index == 3 or any(f"{layers[index][0]}{i}." in name for i in layers[index][1]):
            selected.append((index, parameter))
    if {index for index, _ in selected} != set(range(len(MODULES))):
        raise ValueError("Could not find probe parameters for all four OpenPI modules.")
    return tuple(selected)
