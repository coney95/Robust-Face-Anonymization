"""Identity-displacement losses on face-recognition embeddings."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def normalized_cosine(source: Tensor, anonymized: Tensor, eps: float = 1e-6) -> Tensor:
    if source.shape != anonymized.shape or source.ndim != 2:
        raise ValueError(
            f"Expected matching [B,D] embeddings, got {tuple(source.shape)} and {tuple(anonymized.shape)}"
        )
    source = F.normalize(source.float(), dim=1, eps=eps)
    anonymized = F.normalize(anonymized.float(), dim=1, eps=eps)
    return (source * anonymized).sum(dim=1).clamp(-1.0 + eps, 1.0 - eps)


class ReciprocalAngularLoss(nn.Module):
    """Recovered ``1/acos(cos)`` objective; minimizing increases ID angle."""

    def __init__(self, eps_angle: float = 1e-4, max_loss: float | None = 1e4) -> None:
        super().__init__()
        self.eps_angle = eps_angle
        self.max_loss = max_loss

    def forward(self, source: Tensor, anonymized: Tensor) -> Tensor:
        angle = torch.acos(normalized_cosine(source, anonymized)).clamp_min(self.eps_angle)
        values = angle.reciprocal()
        if self.max_loss is not None:
            values = values.clamp_max(self.max_loss)
        return values.mean()


class CosineHingePrivacyLoss(nn.Module):
    """Penalize identity similarity above a configured verification margin."""

    def __init__(self, margin: float = 0.2) -> None:
        super().__init__()
        if not -1.0 < margin < 1.0:
            raise ValueError("margin must lie in (-1, 1)")
        self.margin = margin

    def forward(self, source: Tensor, anonymized: Tensor) -> Tensor:
        return F.relu(normalized_cosine(source, anonymized) - self.margin).mean()


class NormalizedL2PrivacyLoss(nn.Module):
    """Equivalent cosine-space hinge expressed through normalized L2 distance."""

    def __init__(self, cosine_margin: float = 0.2) -> None:
        super().__init__()
        self.min_distance = math.sqrt(2.0 - 2.0 * cosine_margin)

    def forward(self, source: Tensor, anonymized: Tensor) -> Tensor:
        source = F.normalize(source.float(), dim=1)
        anonymized = F.normalize(anonymized.float(), dim=1)
        distance = torch.linalg.vector_norm(source - anonymized, dim=1)
        return F.relu(self.min_distance - distance).mean()


def build_identity_loss(name: str, **kwargs: float) -> nn.Module:
    if name == "reciprocal_angular":
        return ReciprocalAngularLoss(**kwargs)
    if name == "cosine_hinge":
        return CosineHingePrivacyLoss(**kwargs)
    if name == "normalized_l2":
        return NormalizedL2PrivacyLoss(**kwargs)
    raise ValueError(f"Unknown identity loss: {name}")
