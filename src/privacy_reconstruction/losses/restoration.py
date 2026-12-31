"""Losses for the auxiliary authorized-restoration stage."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def correct_query_restoration_loss(
    *,
    source_latent: Tensor,
    restored_latent: Tensor,
    source_image: Tensor,
    restored_image: Tensor,
    source_identity: Tensor,
    restored_identity: Tensor,
    lambda_latent: float = 1.0,
    lambda_pixel: float = 1.0,
    lambda_identity: float = 1.0,
) -> dict[str, Tensor]:
    latent = F.l1_loss(restored_latent.float(), source_latent.float())
    pixel = F.l1_loss(restored_image.float(), source_image.float())
    identity = (
        1.0 - F.cosine_similarity(source_identity.float(), restored_identity.float())
    ).mean()
    total = lambda_latent * latent + lambda_pixel * pixel + lambda_identity * identity
    return {"total": total, "latent": latent, "pixel": pixel, "identity": identity}


def wrong_query_resistance_loss(
    *,
    anonymous_latent: Tensor,
    wrong_restored_latent: Tensor,
    source_identity: Tensor,
    wrong_restored_identity: Tensor,
    identity_margin: float = 0.2,
    lambda_latent: float = 1.0,
    lambda_identity: float = 1.0,
) -> dict[str, Tensor]:
    """Keep a soft wrong-query branch anonymous and below an identity margin."""
    latent = F.l1_loss(wrong_restored_latent.float(), anonymous_latent.float())
    similarity = F.cosine_similarity(source_identity.float(), wrong_restored_identity.float())
    identity = torch.relu(similarity - identity_margin).mean()
    total = lambda_latent * latent + lambda_identity * identity
    return {
        "total": total,
        "latent": latent,
        "identity": identity,
        "identity_cosine": similarity.mean().detach(),
    }
