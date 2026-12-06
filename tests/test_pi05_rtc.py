import pytest
import torch

pytest.importorskip("openpi")

from suga.pi05 import rtc_flow_inputs  # noqa: E402


def test_training_prefix_is_conditioned_at_zero_time_and_unsupervised() -> None:
    actions = torch.ones(3, 4, 2)
    noise = torch.full_like(actions, 3)
    time = torch.full((len(actions),), 0.25)
    lengths = torch.tensor([0, 1, 3])
    noisy, by_row, supervised = rtc_flow_inputs(actions, noise, time, lengths, torch.full_like(actions, 0.1))

    torch.testing.assert_close(supervised.sum(dim=1), torch.tensor([4, 3, 1]))
    torch.testing.assert_close(by_row[~supervised], torch.zeros(4))
    torch.testing.assert_close(noisy[~supervised], torch.full((4, 2), 1.1))
    torch.testing.assert_close(noisy[supervised], torch.full((8, 2), 1.5))
