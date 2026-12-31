"""Few-step ODE solvers for velocity-prediction flow models."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor


VelocityModel = Callable[..., Tensor]


def make_schedule(
    steps: int,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
    start: float = 1.0,
    end: float = 0.0,
) -> Tensor:
    if steps <= 0:
        raise ValueError("steps must be positive")
    if start <= end:
        raise ValueError("Generation schedule must run from noise (high t) to data (low t)")
    return torch.linspace(start, end, steps + 1, device=device, dtype=dtype)


def _batch_time(value: Tensor, batch_size: int) -> Tensor:
    return value.expand(batch_size)


@torch.no_grad()
def euler_solve(
    model: VelocityModel,
    noise: Tensor,
    *,
    steps: int,
    model_kwargs: dict[str, Any] | None = None,
    return_trajectory: bool = False,
) -> Tensor | tuple[Tensor, list[Tensor]]:
    """Integrate ``dx/dt=v_theta(x,t)`` from t=1 to t=0 with Euler."""
    kwargs = model_kwargs or {}
    schedule = make_schedule(steps, device=noise.device, dtype=noise.dtype)
    x = noise
    trajectory = [x.detach().clone()] if return_trajectory else []
    for current, following in zip(schedule[:-1], schedule[1:]):
        t = _batch_time(current, x.shape[0])
        velocity = model(x, t, **kwargs)
        if velocity.shape != x.shape:
            raise ValueError(f"Velocity shape {tuple(velocity.shape)} != state {tuple(x.shape)}")
        x = x + (following - current) * velocity
        if return_trajectory:
            trajectory.append(x.detach().clone())
    return (x, trajectory) if return_trajectory else x


@torch.no_grad()
def heun_solve(
    model: VelocityModel,
    noise: Tensor,
    *,
    steps: int,
    model_kwargs: dict[str, Any] | None = None,
    return_trajectory: bool = False,
) -> Tensor | tuple[Tensor, list[Tensor]]:
    """Integrate from t=1 to t=0 with the explicit trapezoidal/Heun method."""
    kwargs = model_kwargs or {}
    schedule = make_schedule(steps, device=noise.device, dtype=noise.dtype)
    x = noise
    trajectory = [x.detach().clone()] if return_trajectory else []
    for current, following in zip(schedule[:-1], schedule[1:]):
        dt = following - current
        t_current = _batch_time(current, x.shape[0])
        v_current = model(x, t_current, **kwargs)
        predictor = x + dt * v_current
        t_following = _batch_time(following, x.shape[0])
        v_following = model(predictor, t_following, **kwargs)
        if v_current.shape != x.shape or v_following.shape != x.shape:
            raise ValueError("Velocity model must preserve the latent shape")
        x = x + dt * 0.5 * (v_current + v_following)
        if return_trajectory:
            trajectory.append(x.detach().clone())
    return (x, trajectory) if return_trajectory else x

