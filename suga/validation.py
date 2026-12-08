"""Fixed, open-loop reporting on episodes that the SuGA controller never probes."""

from concurrent.futures import Executor

import numpy as np
import torch
import torch.distributed as dist

from suga.abc_data import TaskData, sample_batch
from suga.controller import quantile_to_flow
from suga.pi05 import ABCInputs, Pi05
from suga.recipe import JOINT_DIM, TASKS, Recipe


@torch.no_grad()
def validate(
    model: Pi05,
    inputs: ABCInputs,
    datasets: list[TaskData],
    tasks: tuple[str, ...],
    recipe: Recipe,
    workers: Executor,
    rank: int = 0,
    world: int = 1,
) -> dict[str, float]:
    """Report each task's flow loss and sampled action MSE, plus aggregate loss/MSE/MAE."""
    sums = np.zeros((len(tasks), 3), dtype=np.float64)
    batch_size = recipe.val_batch_size
    prefix_len = recipe.rtc_max_prefix // 2
    lengths = torch.full((batch_size,), prefix_len, dtype=torch.long, device=inputs.device)
    was_training = model.training
    model.eval()
    try:
        # A batch's seed depends on its identity, not the step or the evaluating rank.
        for work in range(rank, len(tasks) * recipe.val_batches, world):
            task, batch = divmod(work, recipe.val_batches)
            rng = np.random.default_rng([recipe.seed, task, batch, 2])
            image, state, joints = sample_batch(datasets[task].val, batch_size, recipe.horizon, rng, workers)
            obs = inputs.observation(image, state, TASKS[tasks[task]][1])
            actions = inputs.actions(joints)
            quantiles = (np.arange(batch_size) + rng.random(batch_size)) / batch_size
            time = torch.as_tensor(quantile_to_flow(quantiles), device=inputs.device, dtype=torch.float32)
            generator = torch.Generator(device=inputs.device).manual_seed(int(rng.integers(2**32)))
            flow_noise = torch.randn(actions.shape, generator=generator, device=inputs.device)
            sample_noise = torch.randn(actions.shape, generator=generator, device=inputs.device)
            prefix_noise = torch.zeros_like(actions)
            prefix_actions = None
            if prefix_len:
                # Only true joints in the committed prefix are perturbed.
                prefix_noise[:, :prefix_len, :JOINT_DIM].normal_(
                    std=recipe.val_rtc_prefix_noise, generator=generator
                )
                prefix_actions = actions[:, :prefix_len] + prefix_noise[:, :prefix_len]
            with model.routing.use(task):
                loss = model.flow_loss(
                    model.encode(obs, augment=False), actions, time, flow_noise, lengths, prefix_noise
                )
                sampled = model.sample_chunk(obs, sample_noise, prefix_actions, recipe.val_denoise_steps)

            error = inputs.decode(sampled[:, prefix_len:]) - joints[:, prefix_len:]
            sums[task] += (
                loss.item(),
                np.square(error).mean(dtype=np.float64),
                np.abs(error).mean(dtype=np.float64),
            )
    finally:
        model.train(was_training)

    if world > 1:
        packed = torch.from_numpy(sums).to(inputs.device)
        dist.all_reduce(packed)
        sums = packed.cpu().numpy()
    means = sums / recipe.val_batches
    results = dict(zip(("val/loss", "val/mse", "val/mae"), means.mean(axis=0).tolist(), strict=True))
    for task, (loss, mse, _) in zip(tasks, means.tolist(), strict=True):
        label = TASKS[task][0]
        results[f"val/{label}/loss"] = loss
        results[f"val/{label}/mse"] = mse
    return results
