"""Interchangeable temporal refiners with a common video-latent interface."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn


def _group_count(channels: int, maximum: int = 8) -> int:
    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def _validate_video(latents: Tensor, channels: int) -> None:
    if latents.ndim != 5 or latents.shape[2] != channels:
        raise ValueError(f"Expected [B,T,{channels},H,W], got {tuple(latents.shape)}")


class NoTemporalRefiner(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels

    def forward(self, latents: Tensor, state: Any = None) -> tuple[Tensor, Any]:
        _validate_video(latents, self.channels)
        return latents, state


class Conv3DRefiner(nn.Module):
    def __init__(self, channels: int, hidden_channels: int | None = None) -> None:
        super().__init__()
        self.channels = channels
        hidden = hidden_channels or channels
        self.network = nn.Sequential(
            nn.Conv3d(channels, hidden, 3, padding=1),
            nn.GroupNorm(_group_count(hidden), hidden),
            nn.SiLU(),
            nn.Conv3d(hidden, channels, 3, padding=1),
        )
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, latents: Tensor, state: Any = None) -> tuple[Tensor, None]:
        _validate_video(latents, self.channels)
        if state is not None:
            raise ValueError("Conv3DRefiner is clip-based and does not accept recurrent state")
        channels_first = latents.permute(0, 2, 1, 3, 4)
        residual = self.network(channels_first).permute(0, 2, 1, 3, 4)
        return latents + self.gamma * residual, None


class ConvLSTMCell(nn.Module):
    def __init__(self, input_channels: int, hidden_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.hidden_channels = hidden_channels
        self.gates = nn.Conv2d(
            input_channels + hidden_channels,
            4 * hidden_channels,
            kernel_size,
            padding=kernel_size // 2,
        )

    def forward(self, x: Tensor, state: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
        hidden, cell = state
        input_gate, forget_gate, output_gate, candidate = self.gates(
            torch.cat((x, hidden), dim=1)
        ).chunk(4, dim=1)
        input_gate = torch.sigmoid(input_gate)
        forget_gate = torch.sigmoid(forget_gate)
        output_gate = torch.sigmoid(output_gate)
        candidate = torch.tanh(candidate)
        cell = forget_gate * cell + input_gate * candidate
        hidden = output_gate * torch.tanh(cell)
        return hidden, cell


class ConvLSTMRefiner(nn.Module):
    def __init__(self, channels: int, hidden_channels: int | None = None) -> None:
        super().__init__()
        self.channels = channels
        self.hidden_channels = hidden_channels or channels
        self.cell = ConvLSTMCell(channels, self.hidden_channels)
        self.output = nn.Conv2d(self.hidden_channels, channels, 1)
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        latents: Tensor,
        state: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        _validate_video(latents, self.channels)
        batch, frames, _, height, width = latents.shape
        if state is None:
            hidden = latents.new_zeros(batch, self.hidden_channels, height, width)
            cell = latents.new_zeros(batch, self.hidden_channels, height, width)
        else:
            hidden, cell = state
        outputs = []
        for frame in range(frames):
            hidden, cell = self.cell(latents[:, frame], (hidden, cell))
            outputs.append(latents[:, frame] + self.gamma * self.output(hidden))
        return torch.stack(outputs, dim=1), (hidden, cell)


class MambaTemporalRefiner(nn.Module):
    """Real mamba-ssm sequence model applied along time at each spatial site."""

    def __init__(
        self,
        channels: int,
        model_dim: int = 128,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ) -> None:
        super().__init__()
        self.channels = channels
        try:
            from mamba_ssm import Mamba
        except ImportError as error:
            raise ImportError(
                "MambaTemporalRefiner requires the real `mamba_ssm` package; "
                "no MLP fallback is permitted."
            ) from error
        self.input = nn.Linear(channels, model_dim)
        self.norm = nn.LayerNorm(model_dim)
        self.mamba = Mamba(d_model=model_dim, d_state=d_state, d_conv=d_conv, expand=expand)
        self.output = nn.Linear(model_dim, channels)
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, latents: Tensor, state: Any = None) -> tuple[Tensor, None]:
        _validate_video(latents, self.channels)
        if state is not None:
            raise NotImplementedError(
                "Streaming Mamba cache must use the installed mamba_ssm inference API; "
                "clip mode does not silently ignore state."
            )
        batch, frames, channels, height, width = latents.shape
        sequence = latents.permute(0, 3, 4, 1, 2).reshape(batch * height * width, frames, channels)
        residual = self.output(self.mamba(self.norm(self.input(sequence))))
        residual = residual.reshape(batch, height, width, frames, channels).permute(0, 3, 4, 1, 2)
        return latents + self.gamma * residual, None


def build_temporal_refiner(name: str, channels: int, **kwargs: Any) -> nn.Module:
    if name == "none":
        return NoTemporalRefiner(channels)
    if name == "convlstm":
        return ConvLSTMRefiner(channels, **kwargs)
    if name == "conv3d":
        return Conv3DRefiner(channels, **kwargs)
    if name == "mamba":
        return MambaTemporalRefiner(channels, **kwargs)
    raise ValueError(f"Unknown temporal refiner: {name}")
