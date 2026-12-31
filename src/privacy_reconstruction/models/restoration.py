"""Authorized latent restoration without storing identity in the marker."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def _group_count(channels: int) -> int:
    """Return the largest conventional GroupNorm divisor not exceeding 32."""
    for groups in (32, 16, 8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class KeyFiLMResidualBlock(nn.Module):
    """Spatial residual block modulated by an authorization-key embedding."""

    def __init__(self, channels: int, key_dim: int) -> None:
        super().__init__()
        groups = _group_count(channels)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.film = nn.Sequential(nn.SiLU(), nn.Linear(key_dim, 2 * channels))
        self.activation = nn.SiLU()

    def forward(self, features: Tensor, key_embedding: Tensor) -> Tensor:
        scale, shift = self.film(key_embedding.float()).to(features.dtype).chunk(2, dim=1)
        hidden = self.conv1(self.activation(self.norm1(features)))
        hidden = self.norm2(hidden)
        hidden = hidden * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        return features + self.conv2(self.activation(hidden))


class KeyConditionedRestorer(nn.Module):
    """Predict a key-conditioned residual over a re-encoded anonymous latent.

    Identity evidence must come from ``anonymized_latent``.  The output layer is
    zero-initialized, so an untrained model exactly preserves the anonymous
    latent instead of producing an arbitrary image.
    """

    def __init__(
        self,
        latent_channels: int,
        key_dim: int,
        hidden_channels: int = 128,
        num_blocks: int = 4,
    ) -> None:
        super().__init__()
        if num_blocks < 1:
            raise ValueError("num_blocks must be positive")
        self.latent_channels = latent_channels
        self.input = nn.Conv2d(latent_channels, hidden_channels, 3, padding=1)
        self.blocks = nn.ModuleList(
            KeyFiLMResidualBlock(hidden_channels, key_dim) for _ in range(num_blocks)
        )
        self.output_norm = nn.GroupNorm(_group_count(hidden_channels), hidden_channels)
        self.output = nn.Conv2d(hidden_channels, latent_channels, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, anonymized_latent: Tensor, key_embedding: Tensor) -> Tensor:
        if anonymized_latent.ndim != 4 or anonymized_latent.shape[1] != self.latent_channels:
            raise ValueError("Unexpected anonymized latent shape")
        if key_embedding.ndim != 2 or key_embedding.shape[0] != anonymized_latent.shape[0]:
            raise ValueError("key_embedding must be [B,D]")
        features = self.input(anonymized_latent)
        for block in self.blocks:
            features = block(features, key_embedding)
        residual = self.output(torch.nn.functional.silu(self.output_norm(features)))
        return anonymized_latent + residual


class FixedMarkerAuthorizationGate(nn.Module):
    """Hard access-control gate comparing a query with a registered marker."""

    def __init__(self, registered_marker: Tensor, minimum_bit_accuracy: float = 1.0) -> None:
        super().__init__()
        marker = registered_marker.detach().float()
        if marker.ndim == 2 and marker.shape[0] == 1:
            marker = marker[0]
        if marker.ndim != 1 or marker.numel() == 0:
            raise ValueError("registered_marker must be a non-empty [L] tensor")
        if not 0.0 < minimum_bit_accuracy <= 1.0:
            raise ValueError("minimum_bit_accuracy must be in (0, 1]")
        self.register_buffer("registered_marker", (marker >= 0.5).float())
        self.minimum_bit_accuracy = float(minimum_bit_accuracy)

    def authorize(self, query_bits: Tensor) -> tuple[Tensor, Tensor]:
        if query_bits.ndim != 2 or query_bits.shape[1] != self.registered_marker.numel():
            raise ValueError("query_bits must be [B,L] and match the registered marker length")
        accuracy = (
            (query_bits >= 0.5) == self.registered_marker.bool()[None, :]
        ).float().mean(dim=1)
        return accuracy >= self.minimum_bit_accuracy, accuracy

    def forward(
        self,
        anonymous_latent: Tensor,
        candidate_restored_latent: Tensor,
        query_bits: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if anonymous_latent.shape != candidate_restored_latent.shape:
            raise ValueError("anonymous and candidate restored latents must have equal shapes")
        authorized, accuracy = self.authorize(query_bits)
        decision = authorized.reshape(-1, *([1] * (anonymous_latent.ndim - 1)))
        delivered = torch.where(decision, candidate_restored_latent, anonymous_latent)
        return delivered, authorized, accuracy
