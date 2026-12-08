from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("openpi")

from suga.pi05 import Pi05, rtc_flow_inputs  # noqa: E402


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


def test_euler_sampling_pins_prefix_and_restores_training_attention_config() -> None:
    language = SimpleNamespace(_attn_implementation="sdpa")
    expert = SimpleNamespace(_attn_implementation="sdpa")
    cache = object()
    prefix = torch.full((1, 1, 2), 0.5)
    calls = []

    class Gemma:
        paligemma = SimpleNamespace(language_model=SimpleNamespace(config=language))
        gemma_expert = SimpleNamespace(model=SimpleNamespace(config=expert))

        def __call__(self, **kwargs):
            assert language._attn_implementation == "eager"
            assert kwargs["use_cache"]
            return None, cache

    class Model:
        sample_chunk = Pi05.sample_chunk
        _sample_rtc_chunk = Pi05._sample_rtc_chunk
        paligemma_with_expert = Gemma()
        _prepare_attention_masks_4d = staticmethod(lambda mask: mask[:, None])

        def encode(self, obs, *, augment):
            assert not augment
            return (
                torch.zeros(1, 2, 1),
                torch.ones(1, 2, dtype=torch.bool),
                torch.zeros(1, 2, dtype=torch.bool),
            )

        def denoise_step(self, state, valid, past_key_values, actions, time):
            expert._attn_implementation = "eager"
            assert past_key_values is cache
            torch.testing.assert_close(actions[:, :1], prefix)
            calls.append(time[0].tolist())
            return torch.ones_like(actions)

    noise = torch.zeros(1, 3, 2)
    result = Model().sample_chunk(SimpleNamespace(state=None), noise, prefix, 4)
    torch.testing.assert_close(result[:, :1], prefix)
    torch.testing.assert_close(result[:, 1:], torch.full((1, 2, 2), -1.0))
    assert calls == [[0, 1, 1], [0, 0.75, 0.75], [0, 0.5, 0.5], [0, 0.25, 0.25]]
    assert language._attn_implementation == expert._attn_implementation == "sdpa"
