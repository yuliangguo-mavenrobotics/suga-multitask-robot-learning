from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("openpi")

from suga.pi05 import CheckpointControlledGemma, Pi05, rtc_flow_inputs  # noqa: E402
from suga.recipe import MODEL_DIM  # noqa: E402


@pytest.mark.parametrize("enabled", [False, True])
def test_joint_gemma_honors_checkpointing_without_changing_child_training(monkeypatch, enabled):
    class Norm(torch.nn.Module):
        def forward(self, x, cond):
            assert self.training and torch.is_grad_enabled()
            return x.square(), None

    # Run OpenPI's actual joint forward with only its final norms, no full checkpoint weights.
    bridge = CheckpointControlledGemma.__new__(CheckpointControlledGemma)
    torch.nn.Module.__init__(bridge)
    bridge.paligemma = torch.nn.Module()
    bridge.paligemma.config = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=0))
    bridge.paligemma.language_model = torch.nn.Module()
    bridge.paligemma.language_model.norm = Norm()
    bridge.gemma_expert = torch.nn.Module()
    bridge.gemma_expert.model = torch.nn.Module()
    bridge.gemma_expert.model.norm = Norm()
    bridge.gemma_expert.model.gradient_checkpointing = enabled
    checkpoint = Mock(wraps=torch.utils.checkpoint.checkpoint)
    monkeypatch.setattr(torch.utils.checkpoint, "checkpoint", checkpoint)

    inputs = [torch.randn(2, 4, requires_grad=True) for _ in range(2)]
    outputs, _ = bridge(inputs_embeds=inputs)
    grads = torch.autograd.grad(sum(output.sum() for output in outputs), inputs)

    assert bridge.training and bridge.gemma_expert.model.gradient_checkpointing is enabled
    assert checkpoint.call_count == int(enabled)
    for inp, out, grad in zip(inputs, outputs, grads, strict=True):
        torch.testing.assert_close(out, inp.square())
        torch.testing.assert_close(grad, 2 * inp)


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


@pytest.mark.parametrize("min_time", [0.0, 0.03, 0.5])
@pytest.mark.parametrize("rtc", [False, True])
def test_forward_masks_all_channels_and_keeps_original_loss_scale(min_time, rtc) -> None:
    time = torch.tensor([0.01, 0.03, 0.2])
    lengths = torch.tensor([0, 1, 2]) if rtc else torch.zeros(3, dtype=torch.long)
    postfix = torch.arange(4)[None, :] >= lengths[:, None]
    error = torch.linspace(0.1, 2.0, 3 * 4 * MODEL_DIM).reshape(3, 4, MODEL_DIM).requires_grad_()
    actions = torch.zeros_like(error)
    noise = torch.ones_like(error)
    jitter = noise * 0.02

    class Model:
        forward = Pi05.forward
        flow_loss = Pi05.flow_loss

        def encode(self, obs, *, augment):
            assert obs == "observed" and augment
            return obs

        def flow_error(self, prefix, clean, times, eps, prefix_lengths, prefix_noise):
            assert prefix == "observed"
            assert clean is actions and times is time and eps is noise
            assert prefix_lengths is lengths and prefix_noise is jitter
            return error, postfix

    loss = Model().forward(
        "observed",
        actions,
        noise,
        time,
        lengths=lengths,
        prefix_noise=jitter,
        flow_loss_min_time=min_time,
    )
    kept = postfix & (time >= min_time)[:, None]
    denominator = postfix.sum() * MODEL_DIM
    torch.testing.assert_close(loss, error.detach()[kept].square().sum() / denominator)
    loss.backward()
    torch.testing.assert_close(error.grad, 2 * error.detach() * kept[..., None] / denominator)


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
