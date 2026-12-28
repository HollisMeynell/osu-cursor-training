"""Single-layer GRU + 3-component 28D diagonal Gaussian MDN and weighted NLL loss (stage C2)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import INPUT_DIM, TARGET_DIM

HIDDEN_DIM = 32
NUM_COMPONENTS = 3
COMPONENT_STRIDE = 1 + 2 * TARGET_DIM  # 57 = 1 logit + 28 mean + 28 raw_scale
OUTPUT_DIM = NUM_COMPONENTS * COMPONENT_STRIDE  # 171
DEFAULT_SCALE_EPS = 1e-3
LOG_TWO_PI = math.log(2.0 * math.pi)


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Immutable architecture specification shared by training, evaluation, and FP32 export."""

    input_dim: int = INPUT_DIM
    hidden_dim: int = HIDDEN_DIM
    num_components: int = NUM_COMPONENTS
    target_dim: int = TARGET_DIM
    scale_eps: float = DEFAULT_SCALE_EPS

    @property
    def component_stride(self) -> int:
        return 1 + 2 * self.target_dim

    @property
    def output_dim(self) -> int:
        return self.num_components * self.component_stride

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "num_components": self.num_components,
            "target_dim": self.target_dim,
            "output_dim": self.output_dim,
            "scale_eps": float(self.scale_eps),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ModelSpec:
        return cls(
            input_dim=int(payload.get("input_dim", INPUT_DIM)),
            hidden_dim=int(payload.get("hidden_dim", HIDDEN_DIM)),
            num_components=int(payload.get("num_components", NUM_COMPONENTS)),
            target_dim=int(payload.get("target_dim", TARGET_DIM)),
            scale_eps=float(payload.get("scale_eps", DEFAULT_SCALE_EPS)),
        )


@dataclass(frozen=True, slots=True)
class MdnParams:
    """Decoded MDN parameters for `raw = K x [logit, mean[D], raw_scale[D]]`."""

    logits: torch.Tensor  # [..., K]
    log_probs: torch.Tensor  # [..., K]
    probs: torch.Tensor  # [..., K]
    means: torch.Tensor  # [..., K, D]
    raw_scales: torch.Tensor  # [..., K, D]
    scales: torch.Tensor  # [..., K, D]


@dataclass(frozen=True, slots=True)
class LossBreakdown:
    """Training / validation loss components and diagnostic statistics."""

    total_loss: torch.Tensor
    weighted_nll: torch.Tensor
    unweighted_nll: torch.Tensor
    smoothness_loss: torch.Tensor
    top1_mse: torch.Tensor
    component_counts: torch.Tensor  # [K] int64 over valid masked timesteps
    valid_steps: int


def decode_mdn(
    raw: torch.Tensor,
    num_components: int = NUM_COMPONENTS,
    target_dim: int = TARGET_DIM,
    scale_eps: float = DEFAULT_SCALE_EPS,
) -> MdnParams:
    """Decode raw network outputs `[..., K * (1 + 2*D)]` into mixture logits, means, and positive scales."""
    stride = 1 + 2 * target_dim
    expected_dim = num_components * stride
    if raw.shape[-1] != expected_dim:
        raise ValueError(f"Expected raw last dim {expected_dim}, got {raw.shape[-1]}.")

    blocks = raw.reshape(*raw.shape[:-1], num_components, stride)
    logits = blocks[..., 0]
    means = blocks[..., 1 : 1 + target_dim]
    raw_scales = blocks[..., 1 + target_dim :]
    scales = F.softplus(raw_scales) + scale_eps
    log_probs = F.log_softmax(logits, dim=-1)
    probs = torch.softmax(logits, dim=-1)
    return MdnParams(
        logits=logits,
        log_probs=log_probs,
        probs=probs,
        means=means,
        raw_scales=raw_scales,
        scales=scales,
    )


def mdn_nll_loss(
    raw: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    mask: torch.Tensor,
    *,
    num_components: int = NUM_COMPONENTS,
    target_dim: int = TARGET_DIM,
    scale_eps: float = DEFAULT_SCALE_EPS,
    smoothness_weight: float = 0.0,
) -> LossBreakdown:
    """Weighted masked 28D diagonal Gaussian mixture NLL loss with optional smoothness penalty."""
    params = decode_mdn(
        raw,
        num_components=num_components,
        target_dim=target_dim,
        scale_eps=scale_eps,
    )

    # [B, T, K, D]
    diff = targets.unsqueeze(-2) - params.means
    z = diff / params.scales
    # Sum log-density across all 28 coordinates within each component first, then logsumexp across K.
    log_gauss = -0.5 * (z * z + 2.0 * torch.log(params.scales) + LOG_TWO_PI).sum(dim=-1)
    log_mix = torch.logsumexp(params.log_probs + log_gauss, dim=-1)  # [B, T]
    nll = -log_mix

    valid_mask = (mask > 0.5).to(dtype=raw.dtype)
    eff_weights = weights.clamp_min(0.0) * valid_mask
    weight_denom = eff_weights.sum().clamp_min(1e-8)
    mask_denom = valid_mask.sum().clamp_min(1e-8)

    weighted_nll = (nll * eff_weights).sum() / weight_denom
    unweighted_nll = (nll * valid_mask).sum() / mask_denom

    if smoothness_weight > 0.0:
        # Build full 16-point trajectories (0,0) -> mean[1..14] -> (1,0) and compute 2nd finite difference.
        batch_size, seq_len = raw.shape[0], raw.shape[1]
        num_interior = target_dim // 2
        interior = params.means.reshape(batch_size, seq_len, num_components, num_interior, 2)
        start_pt = torch.zeros(
            (batch_size, seq_len, num_components, 1, 2), dtype=raw.dtype, device=raw.device
        )
        end_pt = torch.zeros(
            (batch_size, seq_len, num_components, 1, 2), dtype=raw.dtype, device=raw.device
        )
        end_pt[..., 0] = 1.0
        full_pts = torch.cat([start_pt, interior, end_pt], dim=-2)  # [B, T, K, 16, 2]
        second_diff = full_pts[..., 2:, :, :] - 2.0 * full_pts[..., 1:-1, :, :] + full_pts[..., :-2, :, :]
        accel_sq = second_diff.pow(2).sum(dim=(-2, -1))  # [B, T, K]
        expected_accel = (params.probs * accel_sq).sum(dim=-1)  # [B, T]
        smoothness_loss = (expected_accel * eff_weights).sum() / weight_denom
    else:
        smoothness_loss = torch.zeros((), dtype=raw.dtype, device=raw.device)

    total_loss = weighted_nll + smoothness_weight * smoothness_loss

    with torch.no_grad():
        top_idx = params.logits.argmax(dim=-1)  # [B, T]
        gather_idx = top_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, target_dim)
        top_means = params.means.gather(dim=-2, index=gather_idx).squeeze(-2)  # [B, T, D]
        step_mse = (top_means - targets).pow(2).mean(dim=-1)  # [B, T]
        top1_mse = (step_mse * valid_mask).sum() / mask_denom

        valid_bool = mask > 0.5
        valid_steps = int(valid_bool.sum().item())
        if valid_steps > 0:
            component_counts = torch.bincount(
                top_idx[valid_bool].reshape(-1), minlength=num_components
            )
        else:
            component_counts = torch.zeros(num_components, dtype=torch.int64, device=raw.device)

    return LossBreakdown(
        total_loss=total_loss,
        weighted_nll=weighted_nll,
        unweighted_nll=unweighted_nll,
        smoothness_loss=smoothness_loss,
        top1_mse=top1_mse,
        component_counts=component_counts,
        valid_steps=valid_steps,
    )


def select_component_mean(
    raw: torch.Tensor,
    *,
    mode: str = "sample",
    generator: torch.Generator | None = None,
    num_components: int = NUM_COMPONENTS,
    target_dim: int = TARGET_DIM,
    scale_eps: float = DEFAULT_SCALE_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select one mixture component per step and return its mean trajectory `[..., 28]` and index `[...]`."""
    params = decode_mdn(
        raw,
        num_components=num_components,
        target_dim=target_dim,
        scale_eps=scale_eps,
    )
    if mode == "argmax":
        chosen = params.logits.argmax(dim=-1)
    elif mode == "sample":
        flat_probs = params.probs.reshape(-1, num_components)
        chosen_flat = torch.multinomial(flat_probs, num_samples=1, generator=generator).squeeze(-1)
        chosen = chosen_flat.reshape(params.probs.shape[:-1])
    else:
        raise ValueError(f"Unsupported selection mode={mode!r}; expected 'sample' or 'argmax'.")

    gather_idx = chosen.unsqueeze(-1).unsqueeze(-1).expand(*chosen.shape, 1, target_dim)
    chosen_mean = params.means.gather(dim=-2, index=gather_idx).squeeze(-2)
    return chosen_mean, chosen


class CursorTrajectoryModel(nn.Module):
    """Single-layer GRU(32, 32) + Linear(32, 171) MDN cursor trajectory generator."""

    def __init__(self, spec: ModelSpec | None = None) -> None:
        super().__init__()
        self.spec = spec or ModelSpec()
        self.gru = nn.GRU(
            input_size=self.spec.input_dim,
            hidden_size=self.spec.hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Linear(self.spec.hidden_dim, self.spec.output_dim)
        self._init_head_bias()

    def _init_head_bias(self) -> None:
        """Initialize MDN biases near linear trajectories with slight arch diversity and safe initial scale."""
        with torch.no_grad():
            self.head.bias.zero_()
            num_k = self.spec.num_components
            stride = self.spec.component_stride
            target_dim = self.spec.target_dim
            num_pts = target_dim // 2

            init_scale = max(0.25 - self.spec.scale_eps, 1e-3)
            raw_scale_init = math.log(math.expm1(init_scale))

            if num_k == 1:
                arch_offsets = [0.0]
            else:
                arch_offsets = [
                    -0.05 + 0.10 * (k / (num_k - 1)) for k in range(num_k)
                ]

            for k in range(num_k):
                base = k * stride
                # Mixture logit starts neutral (0.0 -> uniform prior).
                self.head.bias[base] = 0.0
                # Interior points i = 1..14 along t_i = i / 15 with subtle lateral diversity.
                for idx in range(num_pts):
                    t_i = (idx + 1) / (num_pts + 1)
                    x_init = t_i
                    y_init = arch_offsets[k] * math.sin(math.pi * t_i)
                    self.head.bias[base + 1 + 2 * idx] = x_init
                    self.head.bias[base + 1 + 2 * idx + 1] = y_init
                self.head.bias[base + 1 + target_dim : base + stride] = raw_scale_init

    def forward(
        self,
        features: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run sequence forward pass: `[B, T, 32]` -> `(raw [B, T, 171], next_hidden [1, B, 32])`."""
        gru_out, next_hidden = self.gru(features, hidden)
        raw = self.head(gru_out)
        return raw, next_hidden

    def step(
        self,
        features: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-step inference matching runtime interface: `([32], [32]) -> ([171], [32])` (or batched)."""
        unbatched = features.ndim == 1
        if unbatched:
            x = features.unsqueeze(0).unsqueeze(0)  # [1, 1, 32]
            h = None if hidden is None else hidden.unsqueeze(0).unsqueeze(0)  # [1, 1, 32]
        elif features.ndim == 2:
            x = features.unsqueeze(1)  # [B, 1, 32]
            h = None if hidden is None else hidden.unsqueeze(0)  # [1, B, 32]
        else:
            raise ValueError(f"Expected 1D or 2D features for step(), got shape {tuple(features.shape)}.")

        raw_seq, next_h = self.forward(x, h)
        if unbatched:
            return raw_seq[0, 0], next_h[0, 0]
        return raw_seq[:, 0, :], next_h[0]

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
