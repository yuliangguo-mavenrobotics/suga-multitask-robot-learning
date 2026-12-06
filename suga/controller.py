"""Hard-bin SuGA: constrained joint sampling and module-wise gradient gates."""

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import logsumexp

from suga.recipe import Recipe

Array = NDArray[np.float64]


def quantile_to_flow(u: Array) -> Array:
    """Map uniform quantile space to the OpenPI Beta(1.5, 1) time law."""
    return 0.001 + 0.999 * u ** (2.0 / 3.0)


def draw_flow(rng: np.random.Generator, conditional: Array, count: int) -> Array:
    """Draw a cell, then sample the original time law restricted to that cell."""
    bins = rng.choice(conditional.size, size=count, p=conditional)
    return quantile_to_flow((bins + rng.random(count)) / conditional.size)


def solve_joint(influence: Array, prior: Array, tau: float, delta: float, strength: float) -> Array:
    """Solve the Gibbs dual and deploy a verified, prior-mixed curriculum.

    Influence is (held-out task, source task, time bin). The uniform ABC-Sim
    prior has full support; flatten the last two axes only. A failed solve
    must never change the sampler to an unchecked distribution.
    """
    a = influence.reshape(influence.shape[0], -1)
    p = prior.ravel()
    floor = a @ p - delta
    utility = a.mean(axis=0)
    log_p = np.log(p)

    def distribution(mu: Array) -> tuple[Array, float]:
        logits = log_p + (utility + mu @ a) / tau
        log_z = float(logsumexp(logits))
        return np.exp(logits - log_z), log_z

    def dual(mu: Array) -> tuple[float, Array]:
        q, log_z = distribution(mu)
        return tau * log_z - float(mu @ floor), a @ q - floor

    def verified(mu: Array) -> Array | None:
        q, _ = distribution(mu)
        slack = a @ q - floor
        if (
            not np.isfinite(q).all()
            or abs(q.sum() - 1) > 1e-7
            or slack.min() < -1e-7
            or np.max(np.abs(mu * slack)) > 1e-7
        ):
            return None
        return q

    if not np.isfinite(a).all() or strength == 0:
        return prior.copy()
    bounds = [(0.0, None)] * a.shape[0]
    result = minimize(
        dual,
        np.zeros(a.shape[0]),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"ftol": 1e-14, "gtol": 1e-12, "maxiter": 2000},
    )
    q = verified(result.x)
    if q is None:
        result = minimize(
            dual,
            result.x,
            jac=True,
            method="TNC",
            bounds=bounds,
            options={"ftol": 0.0, "gtol": 1e-12, "maxfun": 2000},
        )
        q = verified(result.x)
    if q is not None:
        deployed = (1 - strength) * p + strength * q
        deployed /= deployed.sum()
        if np.all(a @ deployed >= floor - 1e-7):
            return deployed.reshape(prior.shape)
    return prior.copy()


def module_gates(module_influence: Array, joint: Array, tau: float, floor: float) -> Array:
    """Gate the worst cross-task gain in each module under the deployed time law."""
    if joint.shape[0] == 1:
        return np.ones((1, module_influence.shape[-1]))
    conditional = joint / joint.sum(axis=1, keepdims=True)
    mean_alignment = np.einsum("jibm,ib->jim", module_influence, conditional)
    tasks = np.arange(joint.shape[0])
    mean_alignment[tasks, tasks] = np.inf  # Never gate based on self-alignment.
    worst = mean_alignment.min(axis=0)
    rms = np.sqrt(np.mean(worst**2, axis=0))
    return np.maximum(floor, np.exp(np.minimum(0.0, worst / (rms + 1e-12) / tau)))


class Curriculum:
    """Update forward and backward schedules from the same probe."""

    def __init__(self, recipe: Recipe, tasks: int, modules: int) -> None:
        self.recipe = recipe
        self.prior: Array = np.full((tasks, recipe.bins), 1.0 / (tasks * recipe.bins))
        self.joint = self.prior.copy()
        self.gates: Array = np.ones((tasks, modules))
        self.average: Array | None = None
        self.module_average: Array | None = None
        self.updates = 0

    def update(self, influence: Array, modules: Array) -> None:
        """Center and RMS-scale global rows before EMA; keep module scores in their own units."""
        self.joint = self.prior.copy()
        self.gates.fill(1.0)
        if not (np.isfinite(influence).all() and np.isfinite(modules).all()):
            return
        centered = influence - (influence * self.prior).sum(axis=(1, 2), keepdims=True)
        rms = np.sqrt((centered**2 * self.prior).sum(axis=(1, 2), keepdims=True))
        normalized = centered / np.where(rms > 1e-12, rms, 1.0)
        decay = self.recipe.ema_decay
        self.average = normalized if self.average is None else decay * self.average + (1 - decay) * normalized
        self.module_average = (
            modules if self.module_average is None else decay * self.module_average + (1 - decay) * modules
        )
        self.updates += 1
        if self.updates >= self.recipe.ema_warmup:
            self.joint = solve_joint(
                self.average,
                self.prior,
                self.recipe.tau,
                self.recipe.allowed_regression,
                self.recipe.strength,
            )
            self.gates = module_gates(
                self.module_average, self.joint, self.recipe.gate_tau, self.recipe.gate_floor
            )
