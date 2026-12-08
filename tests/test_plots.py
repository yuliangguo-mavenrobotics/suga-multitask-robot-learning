import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from suga.controller import Curriculum, quantile_to_flow
from suga.plots import sampling_media
from suga.recipe import TASKS, Recipe


def test_probe_media_plots_the_deployed_schedule(monkeypatch, tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    written = {}
    savefig = Figure.savefig

    def capture(figure, path, **kwargs):
        written[path.stem] = figure
        savefig(figure, path, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    sdk = SimpleNamespace(Image=Mock())
    monkeypatch.setitem(sys.modules, "wandb", sdk)
    tasks = tuple(TASKS)[:2]
    curriculum = Curriculum(Recipe(bins=2), len(tasks), 4)
    curriculum.joint = np.array([[0.09, 0.21], [0.35, 0.35]])

    media = sampling_media(tmp_path, 1000, tasks, curriculum)
    assert set(media) == {"grad_align/task_probabilities", "grad_align/task_conditional_flow_distributions"}
    for key in media:
        path = tmp_path / "grad_align" / "step_001000" / f"{key.split('/')[-1]}.png"
        assert path.read_bytes().startswith(b"\x89PNG")
        sdk.Image.assert_any_call(str(path), caption="SuGA probe at step 1000")

    (axis,) = written["task_probabilities"].axes
    baseline, deployed = axis.containers
    np.testing.assert_allclose(baseline.datavalues, [50, 50])
    np.testing.assert_allclose(deployed.datavalues, [30, 70])
    assert [tick.get_text() for tick in axis.get_xticklabels()] == ["bottles", "sweep"]

    q_axis, t_axis = written["task_conditional_flow_distributions"].axes
    np.testing.assert_allclose(q_axis.patches[0].get_data().values, [0.6, 1.4])
    np.testing.assert_allclose(q_axis.patches[1].get_data().values, [1, 1])
    bottles, sweep, baseline_time = t_axis.lines
    x = bottles.get_xdata()
    np.testing.assert_allclose(x[[0, x.size // 2, -1]], quantile_to_flow(np.array([0, 0.5, 1])))
    base = baseline_time.get_ydata()
    np.testing.assert_allclose(bottles.get_ydata().reshape(2, -1), base.reshape(2, -1) * [[0.6], [1.4]])
    np.testing.assert_allclose(sweep.get_ydata(), base)
