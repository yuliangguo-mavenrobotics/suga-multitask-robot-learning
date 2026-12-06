"""Online gradient alignment using disjoint held-out ABC episodes."""

from concurrent.futures import Executor

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor

from suga.abc_data import TaskData, sample_batch
from suga.controller import Array, quantile_to_flow
from suga.lora import MODULES, probe_parameters
from suga.pi05 import ABCInputs, Pi05, postfix_mean
from suga.recipe import JOINT_DIM, TASKS, Recipe


def corruption(actions: Tensor, recipe: Recipe, seed: int) -> tuple[Tensor, Tensor, Tensor]:
    """Draw common Gaussian noise and RTC prefixes with an independent RNG."""
    rng = torch.Generator(device=actions.device).manual_seed(seed)
    noise = torch.randn(actions.shape, generator=rng, device=actions.device)
    lengths = torch.randint(
        max(1, recipe.rtc_max_prefix), (len(actions),), generator=rng, device=actions.device
    )
    prefix_noise = torch.randn(actions.shape, generator=rng, device=actions.device) * recipe.rtc_prefix_noise
    return noise, lengths, prefix_noise


def validation_errors(error: Tensor, time: Tensor, postfix: Tensor) -> Tensor:
    """Return flow loss and one-step normalized action MSE/MAE without padded joints."""
    # x_t - t * predicted_velocity differs from the clean action by -t * error.
    action_error = error[..., :JOINT_DIM] * time[:, None, None]
    return torch.stack(
        (
            postfix_mean(error.square(), postfix),
            postfix_mean(action_error.square(), postfix),
            postfix_mean(action_error.abs(), postfix),
        )
    )


@torch.no_grad()
def validate_subset(
    model: Pi05,
    inputs: ABCInputs,
    datasets: list[TaskData],
    tasks: tuple[str, ...],
    selected: tuple[int, ...],
    recipe: Recipe,
    workers: Executor,
) -> dict[str, float]:
    """Measure the same held-out chunks and flow samples every time."""
    sums = torch.zeros(3, dtype=torch.float64, device=inputs.device)
    batch_size = recipe.probe_batch_size
    was_training = model.training
    model.eval()
    try:
        for task in selected:
            rng = np.random.default_rng([recipe.seed, task, 2])
            with model.routing.use(task):
                for _ in range(recipe.probe_val_batches):
                    image, state, joints = sample_batch(
                        datasets[task].probe, batch_size, recipe.horizon, rng, workers
                    )
                    obs = inputs.observation(image, state, TASKS[tasks[task]][1])
                    actions = inputs.actions(joints)
                    quantiles = (np.arange(batch_size) + rng.random(batch_size)) / batch_size
                    time = torch.as_tensor(
                        quantile_to_flow(quantiles), device=inputs.device, dtype=torch.float32
                    )
                    error, postfix = model.flow_error(
                        model.encode(obs, augment=False),
                        actions,
                        time,
                        *corruption(actions, recipe, rng_seed(rng)),
                    )
                    sums += validation_errors(error, time, postfix)
    finally:
        model.train(was_training)
    means = (sums / (len(selected) * recipe.probe_val_batches)).tolist()
    return dict(zip(("val/loss", "val/mse", "val/mae"), means, strict=True))


def align(
    model: Pi05,
    inputs: ABCInputs,
    datasets: list[TaskData],
    tasks: tuple[str, ...],
    recipe: Recipe,
    workers: Executor,
    step: int,
    rank: int,
    world: int,
) -> tuple[Array, Array]:
    """Return (validation, source, bin) and (validation, source, bin, module) alignment.

    Validation microbatches and source cells are split across local DDP
    ranks. No probe writes model .grad or applies the training-time gates.
    """
    selected = probe_parameters(model)
    params = tuple(p for _, p in selected)
    device = inputs.device
    sizes = [0] * len(MODULES)
    slices = []
    for group, param in selected:
        slices.append((group, slice(sizes[group], sizes[group] + param.numel())))
        sizes[group] += param.numel()
    targets = [torch.zeros((len(tasks), n), device=device) for n in sizes]
    val_count = recipe.probe_val_batches
    batch_size = recipe.probe_batch_size
    bins = recipe.bins

    for work in range(rank, len(tasks) * val_count, world):
        task, batch = divmod(work, val_count)
        rng = np.random.default_rng([recipe.seed, step, task, batch, 0])
        image, state, joints = sample_batch(datasets[task].probe, batch_size, recipe.horizon, rng, workers)
        obs = inputs.observation(image, state, TASKS[tasks[task]][1])
        actions = inputs.actions(joints)
        quantiles = (np.arange(batch_size) + rng.random(batch_size)) / batch_size
        time = torch.as_tensor(quantile_to_flow(quantiles), device=device, dtype=torch.float32)
        with model.routing.use(task):
            loss = model.flow_loss(
                model.encode(obs, augment=False), actions, time, *corruption(actions, recipe, rng_seed(rng))
            )
            gradients = torch.autograd.grad(loss, params, allow_unused=True)
        for (group, span), gradient in zip(slices, gradients, strict=True):
            if gradient is not None:
                targets[group][task, span].add_(gradient.detach().reshape(-1), alpha=1 / val_count)
        del gradients

    if world > 1:
        for target in targets:
            dist.all_reduce(target)
    module_norm = torch.stack([torch.linalg.vector_norm(row, dim=1) for row in targets], dim=-1)
    global_norm = torch.linalg.vector_norm(module_norm, dim=-1)

    # Contiguous cells keep each rank's source batches reusable across bins.
    flat = np.array_split(np.arange(len(tasks) * bins), world)[rank]
    dots = torch.zeros((len(tasks), len(tasks), bins, len(MODULES)), device=device)
    for task in np.unique(flat // bins):
        rng = np.random.default_rng([recipe.seed, step, int(task), 1])
        image, state, joints = sample_batch(datasets[task].train, batch_size, recipe.horizon, rng, workers)
        obs = inputs.observation(image, state, TASKS[tasks[task]][1])
        actions = inputs.actions(joints)
        seed = rng_seed(rng)
        noise, lengths, prefix_noise = corruption(actions, recipe, seed)
        unit = (np.arange(batch_size) + rng.random(batch_size)) / batch_size
        cells = flat[flat // bins == task] % bins
        fork_devices = [device] if device.type == "cuda" else []
        with model.routing.use(int(task)), torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(seed)
            prefix = model.encode(obs, augment=True)
            for cell in cells:
                time = torch.as_tensor(
                    quantile_to_flow((cell + unit) / bins), device=device, dtype=torch.float32
                )
                loss = model.flow_loss(prefix, actions, time, noise, lengths, prefix_noise)
                gradients = torch.autograd.grad(
                    loss, params, allow_unused=True, retain_graph=cell != cells[-1]
                )
                for (group, span), gradient in zip(slices, gradients, strict=True):
                    if gradient is not None:
                        # Contract immediately; do not keep a second full-size source snapshot.
                        dots[:, task, cell, group].add_(
                            targets[group][:, span] @ gradient.detach().reshape(-1).float()
                        )
                del gradients
    if world > 1:
        dist.all_reduce(dots)
    influence = dots.sum(dim=-1) / (global_norm[:, None, None] + 1e-12)
    module_influence = dots / (module_norm[:, None, None, :] + 1e-12)
    return influence.double().cpu().numpy(), module_influence.double().cpu().numpy()


def rng_seed(rng: np.random.Generator) -> int:
    """Draw a reproducible seed representable by NumPy and Torch."""
    return int(rng.integers(2**32))
