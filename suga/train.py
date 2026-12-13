"""Local π0.5 training on one GPU or single-node torchrun."""

import argparse
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from suga.recipe import DEFAULT_RECIPES, TASKS, Recipe, load_training_config


def learning_rate(recipe: Recipe, step: int) -> float:
    """Linear warmup followed by cosine decay on the configured step horizon."""
    if step <= recipe.warmup_steps:
        return recipe.lr * step / recipe.warmup_steps
    end = recipe.lr_schedule_steps or recipe.steps
    ratio = min(1.0, (step - recipe.warmup_steps) / max(1, end - recipe.warmup_steps))
    return recipe.min_lr + 0.5 * (recipe.lr - recipe.min_lr) * (1 + math.cos(math.pi * ratio))


def start_wandb(
    project: str,
    output: Path,
    recipe: Recipe,
    tasks: tuple[str, ...],
    world: int,
    *,
    gradient_checkpointing: bool = False,
):
    """Track the recipe, metrics, and rank-zero console via W&B."""
    try:
        import wandb
    except ModuleNotFoundError as exc:
        if exc.name != "wandb":
            raise
        raise RuntimeError("Install the optional suga-abc-sim[wandb] extra to use --wandb-project.") from exc

    config = {
        "recipe": asdict(recipe),
        "tasks": list(tasks),
        "world_size": world,
        "gradient_checkpointing": gradient_checkpointing,
        "validation_tasks": list(tasks) if recipe.val_every else [],
    }
    return wandb.init(
        project=project,
        dir=str(output),
        config=config,
        settings=wandb.Settings(
            disable_git=True,
            disable_code=True,
            host="",
            save_code=False,
            x_disable_meta=True,
            x_disable_stats=True,
            x_save_requirements=False,
        ),
    )


def run(args: argparse.Namespace, recipe: Recipe, tasks: tuple[str, ...]) -> None:
    """Fine-tune a base policy, probing and adapting on the optimizer-step clock."""
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    from suga.abc_data import open_training_data, sample_batch, training_quantiles
    from suga.checkpoint import (
        MODEL_FILE,
        OPTIMIZER_FILE,
        Checkpoint,
        build_model,
        controller_state,
        restore_controller,
    )
    from suga.controller import Curriculum, draw_flow
    from suga.lora import MODULES, install_gates
    from suga.pi05 import ABCInputs
    from suga.plots import sampling_media
    from suga.probe import align, corruption, rng_seed
    from suga.recipe import JOINT_DIM
    from suga.validation import validate

    # torchrun owns these runtime variables. No training knobs come from the environment.
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if not torch.cuda.is_available():
        raise RuntimeError("π0.5 training requires an NVIDIA CUDA GPU.")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    saved = Checkpoint.load(args.resume) if args.resume is not None else None
    if saved and (
        (saved.recipe, saved.tasks, saved.world_size, saved.train_episode_limit)
        != (recipe, tasks, world, args.max_train_episodes)
    ):
        raise ValueError("Resume requires the original recipe, task order, GPU count and episode limit.")
    if saved and saved.step >= recipe.steps:
        raise ValueError("This checkpoint already completed the recipe.")
    if args.resume and not (args.resume / OPTIMIZER_FILE).is_file():
        raise ValueError("A model-only checkpoint can be evaluated but does not support training resume.")
    existing = [int(p.name[5:]) for p in args.output.glob("step_*") if p.name[5:].isdigit()]
    if (not saved and (existing or (args.output / "curriculum.jsonl").exists())) or (
        saved and any(step > saved.step for step in existing)
    ):
        raise FileExistsError("This output contains training beyond the starting step. Pick a new --output.")
    with ExitStack() as cleanup:
        if world > 1:
            dist.init_process_group("nccl", device_id=device)
            cleanup.callback(dist.destroy_process_group)
        tracker = None
        if rank == 0:
            args.output.mkdir(parents=True, exist_ok=True)
            if args.wandb_project:
                tracker = cleanup.enter_context(
                    start_wandb(
                        args.wandb_project,
                        args.output,
                        recipe,
                        tasks,
                        world,
                        gradient_checkpointing=args.gradient_checkpointing,
                    )
                )
        adapting = recipe.mode == "suga"
        datasets = open_training_data(args.data_root, tasks, recipe, args.max_train_episodes)
        if saved:
            quantiles = saved.quantiles
        else:
            packed = torch.empty((2, 2 * JOINT_DIM), device=device)
            if rank == 0:
                packed.copy_(torch.from_numpy(training_quantiles(datasets)))
            if world > 1:
                dist.broadcast(packed, src=0)
            quantiles = packed.cpu().numpy()

        torch.manual_seed(recipe.seed)
        weights = args.resume / MODEL_FILE if saved else args.base_weights
        model = build_model(weights, recipe, len(tasks), device, trained=saved is not None)
        model.train()
        if args.gradient_checkpointing:
            model.gradient_checkpointing_enable()
        else:
            model.gradient_checkpointing_disable()
        if adapting:
            install_gates(model, model.routing)
        train_model = (
            DistributedDataParallel(
                model,
                device_ids=[local_rank],
                find_unused_parameters=True,
                gradient_as_bucket_view=True,
                broadcast_buffers=False,
            )
            if world > 1
            else model
        )
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=recipe.lr,
            betas=(0.9, 0.95),
            weight_decay=recipe.weight_decay,
            fused=True,
        )
        inputs = ABCInputs(quantiles, device)
        curriculum = Curriculum(recipe, len(tasks), len(MODULES))
        if saved:
            optimizer.load_state_dict(
                torch.load(args.resume / OPTIMIZER_FILE, map_location="cpu", weights_only=True, mmap=True)
            )
            restore_controller(curriculum, saved.controller)
        start = saved.step if saved else 0
        if rank == 0:
            checkpointing = "on" if args.gradient_checkpointing else "off"
            print(
                f"{recipe.mode}: {len(tasks)} tasks, global batch {world * recipe.batch_size}, "
                f"step {start}, gradient checkpointing {checkpointing}",
                flush=True,
            )
        with ThreadPoolExecutor(max_workers=args.data_workers) as workers:
            for step in range(start + 1, recipe.steps + 1):
                rng = np.random.default_rng([recipe.seed, step, rank])
                marginals = curriculum.joint.sum(axis=1)
                task = int(rng.choice(len(tasks), p=marginals))
                conditional = curriculum.joint[task] / marginals[task]
                times = draw_flow(rng, conditional, recipe.batch_size)
                image, state, joints = sample_batch(
                    datasets[task].train, recipe.batch_size, recipe.horizon, rng, workers
                )
                obs = inputs.observation(image, state, TASKS[tasks[task]][1])
                actions = inputs.actions(joints)
                t = torch.as_tensor(times, dtype=torch.float32, device=device)
                seed = rng_seed(rng)
                torch.manual_seed(seed)  # Image augmentation also follows the step/rank seed.
                lr = learning_rate(recipe, step)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                noise, lengths, prefix_noise = corruption(actions, recipe, seed)
                with model.routing.use(task, curriculum.gates[task].tolist()):
                    loss = train_model(
                        obs,
                        actions,
                        noise=noise,
                        time=t,
                        lengths=lengths,
                        prefix_noise=prefix_noise,
                        flow_loss_min_time=recipe.flow_loss_min_time,
                    )
                    loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.grad_clip, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                log_step = step == 1 or step % args.log_every == 0
                if rank == 0 and log_step:
                    print(f"step={step} local_task={tasks[task]} loss={loss.item():.5g}", flush=True)
                metrics: dict[str, Any] = {}
                if args.wandb_project and (log_step or step == recipe.steps):
                    total_loss = loss.detach().float().clone()
                    if world > 1:
                        dist.reduce(total_loss, dst=0)
                    if tracker is not None:
                        metrics.update({"train/loss": total_loss.item() / world, "train/lr": lr})
                del loss, obs, image, state, joints, actions, noise, lengths, prefix_noise
                probe_step = adapting and step % recipe.probe_every == 0
                if probe_step:
                    if args.probe_offload_optimizer:
                        for state in optimizer.state.values():
                            for key, value in state.items():
                                state[key] = value.cpu()
                    scores, modules = align(
                        model, inputs, datasets, tasks, recipe, workers, step, rank, world
                    )
                    if args.probe_offload_optimizer:
                        for state in optimizer.state.values():
                            for key, value in state.items():
                                state[key] = value.to(device)
                    if rank == 0:
                        curriculum.update(scores, modules)
                        event = {
                            "step": step,
                            "tasks": tasks,
                            "modules": MODULES,
                            # Preserve invalid probes for debugging without writing nonstandard JSON.
                            "influence": np.where(np.isfinite(scores), scores, None).tolist(),
                            "module_influence": np.where(np.isfinite(modules), modules, None).tolist(),
                            **controller_state(curriculum),
                        }
                        with (args.output / "curriculum.jsonl").open("a") as log:
                            log.write(json.dumps(event, allow_nan=False) + "\n")
                        probabilities = curriculum.joint.sum(axis=1)
                        print(f"probe={step} task_probabilities={probabilities.round(3)}", flush=True)
                    if world > 1:
                        values = torch.as_tensor(
                            np.concatenate((curriculum.joint, curriculum.gates), axis=1),
                            device=device,
                        )
                        dist.broadcast(values, src=0)
                        table = values.cpu().numpy()
                        curriculum.joint, curriculum.gates = table[:, : recipe.bins], table[:, recipe.bins :]
                if recipe.val_every and (step in (1, recipe.steps) or step % recipe.val_every == 0):
                    val = validate(model, inputs, datasets, tasks, recipe, workers, rank, world)
                    if rank == 0:
                        print(
                            f"validation={step} " + " ".join(f"{k}={v:.5g}" for k, v in val.items()),
                            flush=True,
                        )
                        metrics.update(val)
                if tracker is not None and probe_step:
                    try:
                        metrics.update(sampling_media(args.output, step, tasks, curriculum))
                    except Exception as exc:
                        print(f"probe={step} could not create grad_align plots: {exc}", flush=True)
                if tracker is not None and metrics:
                    tracker.log(metrics, step=step, commit=True)
                if step % recipe.save_every == 0 or step == recipe.steps:
                    if rank == 0:
                        checkpoint = Checkpoint(
                            recipe,
                            tasks,
                            quantiles,
                            step,
                            world,
                            args.max_train_episodes,
                            controller_state(curriculum),
                        )
                        print(
                            checkpoint.save(args.output, model, None if args.model_only else optimizer),
                            flush=True,
                        )
                    if world > 1:
                        dist.barrier()


def main() -> None:
    """Parse local paths and optional recipe overrides."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        help="TOML preset; defaults to the selected RTC mode (SuGA if omitted) or the saved recipe on resume.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--base-weights", type=Path, help="Converted OpenPI π0.5 base model.safetensors.")
    source.add_argument("--resume", type=Path, help="Checkpoint from the same recipe with optimizer state.")
    parser.add_argument(
        "--data-root", type=Path, required=True, help="Directory containing one cache per ABC task."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", choices=tuple(TASKS), nargs="+", default=tuple(TASKS))
    parser.add_argument(
        "--mode",
        choices=tuple(DEFAULT_RECIPES),
        help="Full SuGA, uniform multi-task, or single-task training.",
    )
    parser.add_argument("--steps", type=int, help="Final optimizer step.")
    parser.add_argument("--lr-schedule-steps", type=int, help="Optimizer step at which cosine decay ends.")
    parser.add_argument(
        "--flow-loss-min-time", type=float, help="Mask training/source loss below this flow time; 0 disables."
    )
    parser.add_argument("--batch-size", type=int, help="Training batch per GPU.")
    parser.add_argument("--probe-every", type=int)
    parser.add_argument("--probe-batch-size", type=int)
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        help="Override gradient_checkpointing in TOML. Recompute activations to save GPU memory (default off).",
    )
    parser.add_argument(
        "--probe-offload-optimizer", action="store_true", help="Move AdamW state to CPU during probes only."
    )
    parser.add_argument(
        "--max-train-episodes", type=int, help="Limit training episodes per task for smoke runs."
    )
    parser.add_argument("--data-workers", type=int, default=8, help="Video decoding threads per GPU.")
    parser.add_argument("--log-every", type=int, default=50)
    validation = parser.add_mutually_exclusive_group()
    validation.add_argument(
        "--val-every", type=int, help="Optimizer steps between all-task validation passes."
    )
    validation.add_argument(
        "--no-validation",
        dest="val_every",
        action="store_const",
        const=0,
        help="Skip validation and use the full probe pool.",
    )
    parser.add_argument("--val-batch-size", type=int, help="Validation batch per GPU.")
    parser.add_argument("--val-batches", type=int, help="Validation batches per task, across GPUs.")
    parser.add_argument("--wandb-project", metavar="PROJECT", help="Opt in to W&B metrics, logs, and plots.")
    parser.add_argument(
        "--model-only", action="store_true", help="Save inference checkpoints without optimizer state."
    )
    args = parser.parse_args()
    checkpointing = False
    if args.config is not None:
        try:
            recipe, checkpointing = load_training_config(args.config, mode=args.mode)
        except (TypeError, ValueError) as exc:
            parser.error(f"{args.config}: {exc}")
    elif args.resume is not None:
        from suga.checkpoint import Checkpoint

        recipe = Checkpoint.load(args.resume).recipe
    else:
        recipe = DEFAULT_RECIPES[args.mode or "suga"]
    if args.gradient_checkpointing is None:
        args.gradient_checkpointing = checkpointing
    overrides = (
        "mode",
        "steps",
        "lr_schedule_steps",
        "flow_loss_min_time",
        "batch_size",
        "probe_every",
        "probe_batch_size",
        "val_every",
        "val_batch_size",
        "val_batches",
    )
    changes = {key: getattr(args, key) for key in overrides if getattr(args, key) is not None}
    recipe = replace(recipe, **changes)
    tasks = tuple(args.tasks)
    try:
        recipe.validate(tasks)
        if min(args.data_workers, args.log_every) < 1 or (
            args.max_train_episodes is not None and args.max_train_episodes < 1
        ):
            raise ValueError("Worker, logging and episode limits must be positive.")
    except ValueError as exc:
        parser.error(str(exc))
    run(args, recipe, tasks)


if __name__ == "__main__":
    main()
