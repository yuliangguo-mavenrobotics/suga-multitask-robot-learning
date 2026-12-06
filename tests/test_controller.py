from dataclasses import replace

import numpy as np

from suga.controller import Curriculum, draw_flow, module_gates, solve_joint
from suga.recipe import Recipe


def test_joint_schedule_improves_gain_without_sacrificing_other_task() -> None:
    # The most attractive cell harms target 1; an unconstrained Gibbs tilt fails its floor.
    scores = np.array([[[8.0, 0.5], [0.0, 0.5]], [[-4.0, 1.0], [1.0, 0.0]]])
    prior = np.full((2, 2), 0.25)
    a = scores.reshape(2, 4)
    naive = np.exp(a.mean(axis=0))
    assert (a @ (naive / naive.sum() - prior.ravel()))[1] < 0

    joint = solve_joint(scores, prior, tau=1.0, delta=0.0, strength=0.5)
    gains = a @ (joint - prior).ravel()
    assert gains.min() >= -1e-7
    assert gains.mean() - np.sum(joint * np.log(joint / prior)) > 1e-3
    assert np.isclose(joint.sum(), 1)
    assert (joint >= prior * 0.5).all()
    assert not np.allclose(joint[0] / joint[0].sum(), joint[1] / joint[1].sum())


def test_gate_uses_cross_task_alignment_under_the_deployed_time_law() -> None:
    align = np.ones((2, 2, 2, 2))
    align[0, 0] = -100  # Self-conflict is not evidence for a gate.
    align[1, 0, :, 0] = [-10, 4]
    low = np.array([[0.45, 0.05], [0.25, 0.25]])
    high = np.array([[0.05, 0.45], [0.25, 0.25]])
    low_gates = module_gates(align, low, tau=0.5, floor=0.6)
    assert low_gates[0, 0] == 0.6
    np.testing.assert_array_equal(low_gates[:, 1], 1)
    np.testing.assert_array_equal(module_gates(align, high, tau=0.5, floor=0.6), 1)


def test_probe_warmup_and_invalid_probe_do_not_deploy_unchecked_schedules() -> None:
    config = replace(Recipe(), bins=2, ema_warmup=2)
    controller = Curriculum(config, tasks=2, modules=1)
    scores = np.tile([[1.0, 0.0], [0.0, 1.0]], (2, 1, 1))
    module_scores = -np.ones((2, 2, 2, 1))
    controller.update(scores, module_scores)
    np.testing.assert_array_equal(controller.joint, controller.prior)
    np.testing.assert_array_equal(controller.gates, 1)
    controller.update(scores, module_scores)
    assert controller.joint[0, 0] > controller.prior[0, 0]
    assert controller.gates[0, 0] < 1
    controller.update(scores * np.nan, module_scores)
    np.testing.assert_array_equal(controller.joint, controller.prior)
    np.testing.assert_array_equal(controller.gates, 1)
    assert controller.updates == 2


def test_flow_sampler_stays_within_the_selected_baseline_quantile_cell() -> None:
    times = draw_flow(np.random.default_rng(42), np.array([0.0, 1.0, 0.0, 0.0]), 512)
    u = ((times - 0.001) / 0.999) ** 1.5
    assert np.all((0.25 <= u) & (u < 0.5))
    assert np.isclose(u.mean(), 0.375, atol=0.015)
