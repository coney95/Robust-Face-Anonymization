"""Input-conditioned FiLM watermark/authorization components."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _check_bits(bits: Tensor, num_bits: int) -> None:
    if bits.ndim != 2 or bits.shape[1] != num_bits:
        raise ValueError(f"Expected bit tensor [B,{num_bits}], got {tuple(bits.shape)}")


def _fixed_orthogonal_basis(
    rank: int, channels: int, spatial_size: int, seed: int = 3407
) -> Tensor:
    """Return deterministic zero-mean, unit-RMS orthogonal latent codes."""
    dimension = channels * spatial_size * spatial_size
    if rank > dimension:
        raise ValueError("basis rank exceeds latent dimensionality")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    matrix = torch.randn(dimension, rank, generator=generator)
    matrix = matrix - matrix.mean(dim=0, keepdim=True)
    orthogonal, _ = torch.linalg.qr(matrix, mode="reduced")
    basis = orthogonal.T.reshape(rank, channels, spatial_size, spatial_size)
    return basis * math.sqrt(dimension)


class KeyEncoder(nn.Module):
    """Encode a binary authorization marker without carrying identity data."""

    def __init__(self, num_bits: int, embedding_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        if num_bits <= 0 or embedding_dim <= 0:
            raise ValueError("num_bits and embedding_dim must be positive")
        self.num_bits = num_bits
        if embedding_dim < num_bits:
            raise ValueError("embedding_dim must be at least num_bits for anchored bit semantics")
        self.network = nn.Sequential(
            nn.Linear(num_bits, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )

    def forward(self, bits: Tensor) -> Tensor:
        _check_bits(bits, self.num_bits)
        signed_bits = bits.float().mul(2.0).sub(1.0)
        embedding = self.network(signed_bits)
        return torch.cat((signed_bits.to(embedding.dtype), embedding[:, self.num_bits :]), dim=1)


class ConditionalWatermarkAdapter(nn.Module):
    """Generate an image-dependent latent residual using FiLM modulation."""

    def __init__(
        self,
        latent_channels: int,
        key_dim: int,
        hidden_channels: int = 128,
        basis_rank: int = 32,
        basis_size: int = 32,
    ) -> None:
        super().__init__()
        self.latent_channels = latent_channels
        if basis_rank > key_dim:
            raise ValueError("basis_rank cannot exceed key_dim")
        self.context = nn.Sequential(
            nn.Linear(latent_channels + key_dim, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, 2 * hidden_channels),
        )
        self.features = nn.Sequential(
            nn.Conv2d(latent_channels, hidden_channels, 3, padding=1),
            nn.GroupNorm(min(32, hidden_channels), hidden_channels),
            nn.SiLU(),
        )
        self.output = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, latent_channels, 1),
            nn.Tanh(),
        )
        self.register_buffer(
            "spatial_basis",
            _fixed_orthogonal_basis(basis_rank, latent_channels, basis_size),
            persistent=True,
        )
        self.structured_gain = nn.Parameter(torch.tensor(1.0))
        nn.init.normal_(self.output[2].weight, std=1e-3)
        nn.init.zeros_(self.output[2].bias)

    def forward(self, latent: Tensor, key_embedding: Tensor) -> Tensor:
        if latent.ndim != 4 or latent.shape[1] != self.latent_channels:
            raise ValueError(
                f"Expected latent [B,{self.latent_channels},H,W], got {tuple(latent.shape)}"
            )
        if key_embedding.ndim != 2 or key_embedding.shape[0] != latent.shape[0]:
            raise ValueError("key_embedding must be [B,D] with the same batch size")
        pooled = latent.mean(dim=(-2, -1))
        scale, shift = self.context(torch.cat((pooled, key_embedding), dim=1)).chunk(2, dim=1)
        features = self.features(latent)
        modulated = features * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        content_residual = self.output(modulated)
        coefficients = key_embedding[:, : self.spatial_basis.shape[0]].to(latent.dtype)
        basis = self.spatial_basis.to(latent.dtype)
        structured = torch.einsum("br,rchw->bchw", coefficients, basis) / math.sqrt(
            basis.shape[0]
        )
        if structured.shape[-2:] != latent.shape[-2:]:
            structured = F.interpolate(
                structured, size=latent.shape[-2:], mode="bicubic", align_corners=False
            )
        return torch.tanh(content_residual + self.structured_gain.to(latent.dtype) * structured)


class WatermarkExtractor(nn.Module):
    """Recover authorization-marker logits from re-encoded delivered images."""

    def __init__(self, latent_channels: int, num_bits: int, hidden_channels: int = 128) -> None:
        super().__init__()
        self.latent_channels = latent_channels
        self.num_bits = num_bits
        self.features = nn.Sequential(
            nn.Conv2d(latent_channels, hidden_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(4),
        )
        self.head = nn.Linear(hidden_channels * 4 * 4, num_bits)
        self.register_buffer(
            "spatial_basis",
            _fixed_orthogonal_basis(num_bits, latent_channels, 32),
            persistent=True,
        )
        self.matched_head = nn.Linear(num_bits, num_bits)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.matched_head.weight)
        nn.init.zeros_(self.matched_head.bias)
        with torch.no_grad():
            self.matched_head.weight.diagonal().fill_(50.0)

    def forward(self, latent: Tensor) -> Tensor:
        if latent.ndim != 4 or latent.shape[1] != self.latent_channels:
            raise ValueError(
                f"Expected latent [B,{self.latent_channels},H,W], got {tuple(latent.shape)}"
            )
        convolutional = self.head(self.features(latent).flatten(1))
        basis = self.spatial_basis.to(latent.dtype)
        if basis.shape[-2:] != latent.shape[-2:]:
            basis = F.interpolate(basis, size=latent.shape[-2:], mode="bicubic", align_corners=False)
        matched = torch.einsum("bchw,rchw->br", latent, basis) / (
            latent.shape[1] * latent.shape[2] * latent.shape[3]
        )
        return convolutional + self.matched_head(matched.float())


class FixedResidualWatermark(nn.Module):
    """Image-independent MLP(key) residual retained only for security ablation."""

    def __init__(self, key_dim: int, latent_channels: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.latent_channels = latent_channels
        self.network = nn.Sequential(
            nn.Linear(key_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_channels),
            nn.Tanh(),
        )

    def forward(self, latent: Tensor, key_embedding: Tensor) -> Tensor:
        if latent.ndim != 4 or key_embedding.shape[0] != latent.shape[0]:
            raise ValueError("Expected latent [B,C,H,W] and key_embedding [B,D]")
        return self.network(key_embedding)[:, :, None, None].expand_as(latent)
