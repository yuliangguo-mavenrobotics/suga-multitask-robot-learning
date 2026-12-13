"""The narrow OpenPI bridge for joint-space ABC-Sim and training-time RTC."""

from typing import Any, cast

import numpy as np
import torch
from openpi.models.model import Observation
from openpi.models.pi0_config import Pi0Config
from openpi.models.tokenizer import PaligemmaTokenizer
from openpi.models_pytorch.gemma_pytorch import PaliGemmaWithExpertModel
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch, create_sinusoidal_pos_embedding, make_att_2d_masks
from torch import Tensor, nn
from torch.nn import functional as F
from transformers.models.gemma import modeling_gemma

from suga.abc_data import FloatArray, Images
from suga.lora import Routing
from suga.recipe import JOINT_DIM, MODEL_DIM

OPENPI_CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


class ABCInputs:
    """Apply the same joint normalization, letterboxing and prompt encoding in train and eval."""

    def __init__(self, quantiles: FloatArray, device: torch.device) -> None:
        if quantiles.shape != (2, 2 * JOINT_DIM) or not np.isfinite(quantiles).all():
            raise ValueError("Expected finite 1st/99th percentiles for 14 state and 14 action columns.")
        self.low = quantiles[0]
        self.span = quantiles[1] - self.low
        if np.any(self.span < 0):
            raise ValueError("The 99th percentiles must not be smaller than the 1st percentiles.")
        self.span[self.span == 0] = 1e-8
        self.device = device
        self.tokenizer = PaligemmaTokenizer(max_len=200)

    def observation(self, images: Images, state: FloatArray, prompt: str) -> Observation:
        """Build the three-camera observation with state tokens and dynamic text padding."""
        state = 2 * (state - self.low[:JOINT_DIM]) / self.span[:JOINT_DIM] - 1
        tokens, masks = zip(*(self.tokenizer.tokenize(prompt, row) for row in state), strict=True)
        length = max(int(mask.sum()) for mask in masks)
        rgb = torch.as_tensor(images, device=self.device).permute(0, 1, 4, 2, 3).float() / 127.5 - 1
        # Official sim_224 has 168x224 RGB. Use black bands above and below.
        rgb = F.pad(rgb, (0, 0, 28, 28), value=-1)
        return Observation(
            images={key: rgb[:, i].contiguous() for i, key in enumerate(OPENPI_CAMERAS)},
            image_masks={
                key: torch.ones(len(state), device=self.device, dtype=torch.bool) for key in OPENPI_CAMERAS
            },
            state=self.pad(state),
            tokenized_prompt=torch.as_tensor(np.stack(tokens)[:, :length], device=self.device),
            tokenized_prompt_mask=torch.as_tensor(np.stack(masks)[:, :length], device=self.device),
        )

    def actions(self, raw: FloatArray) -> Tensor:
        """Normalize 14 commanded joints/grippers and zero-pad to OpenPI's width."""
        return self.pad(2 * (raw - self.low[JOINT_DIM:]) / self.span[JOINT_DIM:] - 1)

    def decode(self, actions: Tensor) -> FloatArray:
        """Return absolute simulator commands with the trained joint scale."""
        values = actions[..., :JOINT_DIM].float().cpu().numpy()
        return (values + 1) * 0.5 * self.span[JOINT_DIM:] + self.low[JOINT_DIM:]

    def pad(self, values: FloatArray) -> Tensor:
        """Move a 14-dimensional tensor to the model's padded action/state space."""
        return F.pad(
            torch.as_tensor(values, dtype=torch.float32, device=self.device), (0, MODEL_DIM - JOINT_DIM)
        )


def sdpa_attention(
    module: nn.Module,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attention_mask: Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> tuple[Tensor, None]:
    """Keep OpenPI's eager Gemma signature while using memory-efficient Torch SDPA."""
    if attention_mask is not None:
        attention_mask = attention_mask[..., : key.shape[-2]]
        if attention_mask.dtype != torch.bool:
            attention_mask = attention_mask.to(query.dtype)
    groups = cast(int, module.num_key_value_groups)
    key = modeling_gemma.repeat_kv(key, groups)
    value = modeling_gemma.repeat_kv(value, groups)
    result = F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attention_mask,
        dropout_p=dropout,
        scale=scaling,
    )
    return result.transpose(1, 2).contiguous(), None


class TokenwiseRMSNorm(modeling_gemma.GemmaRMSNorm):
    """The same adaptive RMSNorm weights, with one time embedding per action row."""

    def forward(self, x: Tensor, cond: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        """Handle the RTC case without inserting a singleton time dimension."""
        if cond is None or cond.ndim != 3 or self.dense is None:
            return super().forward(x, cond)
        scale, shift, gate = self.dense(cond.to(self.dense.weight.dtype)).chunk(3, dim=-1)
        return (self._norm(x) * (1 + scale.float()) + shift.float()).to(x.dtype), gate.to(x.dtype)


def rtc_flow_inputs(
    actions: Tensor,
    noise: Tensor,
    time: Tensor,
    lengths: Tensor,
    prefix_noise: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Blend actions/noise on postfix rows and condition the prefix at time zero."""
    prefix = torch.arange(actions.shape[1], device=actions.device)[None, :] < lengths[:, None]
    time_by_row = torch.where(prefix, 0.0, time[:, None])
    noisy = actions.lerp(noise, time_by_row[..., None])
    return torch.where(prefix[..., None], actions + prefix_noise, noisy), time_by_row, ~prefix


def postfix_mean(values: Tensor, postfix: Tensor) -> Tensor:
    """Reduce only action rows that the model is meant to predict."""
    return (values * postfix[..., None]).sum() / (postfix.sum() * values.shape[-1])


def _mask_flow_loss(values: Tensor, time: Tensor, min_time: float) -> Tensor:
    """Zero low-time examples across channels without changing the mean's denominator."""
    return values * (time >= min_time)[:, None, None] if min_time else values


class CheckpointControlledGemma(PaliGemmaWithExpertModel):
    """Honor the activation-checkpointing policy on the pinned OpenPI bridge."""

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        if not self.training or self.gemma_expert.model.gradient_checkpointing:
            return super().forward(*args, **kwargs)
        # Only this wrapper's flag selects checkpointing in the pinned forward.
        # Suppress the forced checkpoint path without putting either child in eval mode.
        self.training = False
        try:
            return super().forward(*args, **kwargs)
        finally:
            self.training = True


class Pi05(PI0Pytorch):
    """OpenPI π0.5 weights with an optional per-action RTC prefix."""

    def __init__(self, horizon: int) -> None:
        super().__init__(
            Pi0Config(pi05=True, action_dim=MODEL_DIM, action_horizon=horizon, pytorch_compile_mode=None)
        )
        self.routing = Routing()
        self.paligemma_with_expert.__class__ = CheckpointControlledGemma
        for layer in self.paligemma_with_expert.gemma_expert.modules():
            if isinstance(layer, modeling_gemma.GemmaRMSNorm) and layer.dense is not None:
                layer.__class__ = TokenwiseRMSNorm
        # This process runs only the pinned OpenPI model.
        modeling_gemma.eager_attention_forward = sdpa_attention

    def embed_suffix(self, state: Tensor, noisy_actions: Tensor, timestep: Tensor) -> Any:
        """Keep upstream scalar conditioning, adding a path for RTC time matrices."""
        if timestep.ndim == 1:
            return super().embed_suffix(state, noisy_actions, timestep)
        shape = timestep.shape
        time = create_sinusoidal_pos_embedding(
            timestep.flatten(),
            self.action_in_proj.out_features,
            min_period=4e-3,
            max_period=4.0,
            device=timestep.device,
        ).to(self.time_mlp_in.weight.dtype)
        cond = F.silu(self.time_mlp_out(F.silu(self.time_mlp_in(time)))).reshape(*shape, -1)
        valid = torch.ones_like(timestep, dtype=torch.bool)
        block = torch.zeros_like(valid)
        block[:, 0] = True
        return self.action_in_proj(noisy_actions), valid, block, cond

    def encode(self, observation: Observation, *, augment: bool) -> tuple[Tensor, Tensor, Tensor]:
        """Encode RGB and prompt once; reuse these embeddings across source probe cells."""
        images, masks, tokens, token_masks, _ = self._preprocess_observation(observation, train=augment)
        return self.embed_prefix(images, masks, tokens, token_masks)

    def forward(
        self,
        observation: Observation,
        actions: Tensor,
        noise: Tensor | None = None,
        time: Tensor | None = None,
        *,
        lengths: Tensor | None = None,
        prefix_noise: Tensor | None = None,
        flow_loss_min_time: float = 0.0,
    ) -> Tensor:
        """Use the RTC loss when given prefix lengths; otherwise use OpenPI's forward."""
        if lengths is None:
            if flow_loss_min_time and time is None:
                raise ValueError("Masking flow loss requires explicit flow times.")
            values = super().forward(observation, actions, noise=noise, time=time)
            return _mask_flow_loss(values, time, flow_loss_min_time) if time is not None else values
        if time is None or noise is None or prefix_noise is None:
            raise ValueError("RTC training requires explicit flow time, noise and prefix noise.")
        return self.flow_loss(
            self.encode(observation, augment=True),
            actions,
            time,
            noise,
            lengths,
            prefix_noise,
            flow_loss_min_time=flow_loss_min_time,
        )

    def flow_loss(
        self,
        prefix: tuple[Tensor, Tensor, Tensor],
        actions: Tensor,
        time: Tensor,
        noise: Tensor,
        lengths: Tensor,
        prefix_noise: Tensor,
        *,
        flow_loss_min_time: float = 0.0,
    ) -> Tensor:
        """Compute the native 32-channel loss; the 14 real channels are used for control."""
        error, postfix = self.flow_error(prefix, actions, time, noise, lengths, prefix_noise)
        return postfix_mean(_mask_flow_loss(error.square(), time, flow_loss_min_time), postfix)

    def flow_error(
        self,
        prefix: tuple[Tensor, Tensor, Tensor],
        actions: Tensor,
        time: Tensor,
        noise: Tensor,
        lengths: Tensor,
        prefix_noise: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return the signed velocity residual and its supervised RTC rows."""
        noisy, time_by_row, postfix = rtc_flow_inputs(actions, noise, time, lengths, prefix_noise)
        encoded, prefix_valid, prefix_blocks = prefix
        suffix, suffix_valid, suffix_blocks, cond = self.embed_suffix(actions[:, 0], noisy, time_by_row)
        valid = torch.cat((prefix_valid, suffix_valid), dim=1)
        mask = make_att_2d_masks(valid, torch.cat((prefix_blocks, suffix_blocks), dim=1))
        position = torch.cumsum(valid, dim=1) - 1
        dtype = self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
        (_, hidden), _ = self.paligemma_with_expert(
            attention_mask=mask[:, None],
            position_ids=position,
            inputs_embeds=[encoded.to(dtype), suffix.to(dtype)],
            use_cache=False,
            adarms_cond=[None, cond],
        )
        velocity = self.action_out_proj(hidden.to(self.action_out_proj.weight.dtype)).float()
        return velocity - (noise - actions), postfix

    @torch.no_grad()
    def sample_chunk(
        self, observation: Observation, noise: Tensor, prefix_actions: Tensor | None, steps: int
    ) -> Tensor:
        """Euler-denoise a fresh chunk or pin the supplied in-flight actions."""
        gemma = self.paligemma_with_expert
        configs = (gemma.paligemma.language_model.config, gemma.gemma_expert.model.config)
        implementations = [config._attn_implementation for config in configs]
        try:
            if prefix_actions is None:
                return self.sample_actions(noise.device, observation, noise=noise, num_steps=steps)
            return self._sample_rtc_chunk(observation, noise, prefix_actions, steps)
        finally:
            # The cached OpenPI sampling path switches attention implementations in place.
            for config, implementation in zip(configs, implementations, strict=True):
                config._attn_implementation = implementation

    def _sample_rtc_chunk(
        self, observation: Observation, noise: Tensor, prefix_actions: Tensor, steps: int
    ) -> Tensor:
        prefix, valid, blocks = self.encode(observation, augment=False)
        mask = self._prepare_attention_masks_4d(make_att_2d_masks(valid, blocks))
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
        _, cache = self.paligemma_with_expert(
            attention_mask=mask,
            position_ids=torch.cumsum(valid, dim=1) - 1,
            inputs_embeds=[prefix, None],
            use_cache=True,
        )
        length = prefix_actions.shape[1]
        rows = torch.arange(noise.shape[1], device=noise.device)[None, :].expand(noise.shape[0], -1) < length
        committed = F.pad(prefix_actions, (0, 0, 0, noise.shape[1] - length))
        x = noise
        for step in range(steps):
            x = torch.where(rows[..., None], committed, x)
            time = (~rows).float() * (1 - step / steps)
            velocity = self.denoise_step(observation.state, valid, cache, x, time)
            x = x - velocity / steps
        return torch.where(rows[..., None], committed, x)
