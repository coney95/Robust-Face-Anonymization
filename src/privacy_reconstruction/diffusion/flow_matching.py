"""Rectified flow objective recovered from the surviving training script."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def expand_time(t: Tensor, reference: Tensor) -> Tensor:
    """Expand batch times ``[B]`` to broadcast across image/video tensors."""
    if t.ndim != 1 or t.shape[0] != reference.shape[0]:
        raise ValueError(f"Expected t [B] for reference {tuple(reference.shape)}, got {tuple(t.shape)}")
    return t.reshape(t.shape[0], *((1,) * (reference.ndim - 1)))


def sample_time(
    batch_size: int,
    *,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
    distribution: str = "legacy_logit_normal_div3",
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample continuous times without constructing a 1000-step schedule."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if distribution == "uniform":
        return torch.rand(batch_size, device=device, dtype=dtype, generator=generator)
    if distribution == "legacy_logit_normal_div3":
        normal = torch.randn(batch_size, device=device, dtype=dtype, generator=generator)
        return torch.sigmoid(normal) / 3.0
    if distribution == "logit_normal":
        normal = torch.randn(batch_size, device=device, dtype=dtype, generator=generator)
        return torch.sigmoid(normal)
    raise ValueError(f"Unknown time distribution: {distribution}")


def interpolate(data: Tensor, noise: Tensor, t: Tensor) -> Tensor:
    """Return ``x_t=(1-t)*data+t*noise`` for image or video latents."""
    if data.shape != noise.shape:
        raise ValueError(f"data/noise shape mismatch: {tuple(data.shape)} vs {tuple(noise.shape)}")
    time = expand_time(t, data)
    return (1.0 - time) * data + time * noise


def velocity_target(data: Tensor, noise: Tensor) -> Tensor:
    """Return the constant rectified-flow velocity ``noise-data``."""
    if data.shape != noise.shape:
        raise ValueError(f"data/noise shape mismatch: {tuple(data.shape)} vs {tuple(noise.shape)}")
    return noise - data


def estimate_data(noisy: Tensor, velocity: Tensor, t: Tensor) -> Tensor:
    """Estimate the clean endpoint at t=0 using ``x_t - t*v``."""
    if noisy.shape != velocity.shape:
        raise ValueError("noisy and velocity must have identical shapes")
    return noisy - expand_time(t, noisy) * velocity


def flow_matching_loss(
    velocity_prediction: Tensor,
    data: Tensor,
    noise: Tensor,
    *,
    mask: Tensor | None = None,
    preserved_weight: float = 1.0,
) -> Tensor:
    """MSE velocity objective with optional edited/preserved-region weighting."""
    target = velocity_target(data, noise)
    if velocity_prediction.shape != target.shape:
        raise ValueError(
            f"prediction/target shape mismatch: {tuple(velocity_prediction.shape)} vs {tuple(target.shape)}"
        )
    error = F.mse_loss(velocity_prediction.float(), target.float(), reduction="none")
    if mask is None:
        return error.mean()
    if mask.shape != data.shape and not (
        mask.ndim == data.ndim and mask.shape[0] == data.shape[0] and mask.shape[1] == 1
    ):
        raise ValueError(f"mask {tuple(mask.shape)} is not broadcastable to {tuple(data.shape)}")
    weights = mask + preserved_weight * (1.0 - mask)
    return (error * weights).mean()

