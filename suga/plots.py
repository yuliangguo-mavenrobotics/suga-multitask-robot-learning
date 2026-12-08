"""Compact W&B media for the schedule deployed after a SuGA probe."""

from pathlib import Path
from typing import Any

import numpy as np

from suga.controller import Curriculum, quantile_to_flow
from suga.recipe import TASKS


def sampling_plots(
    output: Path, step: int, tasks: tuple[str, ...], curriculum: Curriculum
) -> dict[str, Path]:
    """Render task probabilities and per-task flow-time densities to two local PNGs."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    root = output / "grad_align" / f"step_{step:06d}"
    root.mkdir(parents=True, exist_ok=True)
    labels = [TASKS[task][0] for task in tasks]
    marginal = curriculum.joint.sum(axis=1)

    figure = Figure(figsize=(8, 4), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    x = np.arange(len(tasks))
    for offset, probabilities, name in (
        (-0.19, curriculum.prior.sum(axis=1), "Uniform baseline"),
        (0.19, marginal, "Deployed SuGA"),
    ):
        bars = axis.bar(x + offset, 100 * probabilities, width=0.36, label=name)
        axis.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
    axis.set_xticks(x, labels)
    axis.set(title="Task sampling probabilities", ylabel="Probability (%)")
    axis.set_ylim(0, 1.18 * 100 * max(marginal.max(), 1 / len(tasks)))
    axis.grid(axis="y", alpha=0.2)
    axis.legend()
    task_path = root / "task_probabilities.png"
    figure.savefig(task_path, dpi=140)

    bins = curriculum.joint.shape[1]
    edges = np.linspace(0, 1, bins + 1)
    quantiles = np.linspace(edges[:-1], edges[1:], 40, axis=1)
    times = quantile_to_flow(quantiles)
    # Change of variables: dt/du = (2/3) * time_span * u**(-1/3).
    base_density = 1.5 * np.cbrt(quantiles) / (times[-1, -1] - times[0, 0])
    figure = Figure(figsize=(11, 4), layout="constrained")
    FigureCanvasAgg(figure)
    q_axis, t_axis = figure.subplots(1, 2)
    for label, mass, row in zip(labels, marginal, curriculum.joint, strict=True):
        if mass == 0:
            continue  # A task that is never drawn has no conditional flow-time law.
        density = row / mass * bins
        curve = q_axis.stairs(density, edges, baseline=None, label=label)
        t_axis.plot(times.ravel(), (density[:, None] * base_density).ravel(), color=curve.get_edgecolor())
    q_axis.axhline(1, color="gray", linestyle="--", label="Baseline")
    t_axis.plot(times.ravel(), base_density.ravel(), color="gray", linestyle="--")
    q_axis.set(title="Baseline quantile", xlabel="Noise quantile")
    t_axis.set(title="Physical flow time", xlabel="Flow time (noise mix)")
    for axis in (q_axis, t_axis):
        axis.set(xlim=(0, 1), ylim=(0, None), ylabel="Density")
        axis.grid(axis="y", alpha=0.2)
    q_axis.legend(fontsize=8, ncols=2)
    flow_path = root / "task_conditional_flow_distributions.png"
    figure.savefig(flow_path, dpi=140)
    return {f"grad_align/{path.stem}": path for path in (task_path, flow_path)}


def sampling_media(output: Path, step: int, tasks: tuple[str, ...], curriculum: Curriculum) -> dict[str, Any]:
    """Build the two W&B media values without uploading the raw probe tensors."""
    import wandb

    return {
        key: wandb.Image(str(path), caption=f"SuGA probe at step {step}")
        for key, path in sampling_plots(output, step, tasks, curriculum).items()
    }
