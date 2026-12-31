"""End-to-end reconstructed privacy system with named training evidence."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from privacy_reconstruction.diffusion.flow_matching import (
    estimate_data,
    flow_matching_loss,
    interpolate,
    sample_time,
)
from privacy_reconstruction.diffusion.solvers import euler_solve, heun_solve
from privacy_reconstruction.losses.identity import build_identity_loss


class PrivacySystem(nn.Module):
    def __init__(
        self,
        *,
        vae: nn.Module,
        face_encoder: nn.Module,
        backbone: nn.Module,
        key_encoder: nn.Module,
        watermark_adapter: nn.Module,
        watermark_extractor: nn.Module,
        identity_loss: str = "reciprocal_angular",
        watermark_alpha: float = 0.01,
    ) -> None:
        super().__init__()
        self.vae = vae
        self.face_encoder = face_encoder
        self.backbone = backbone
        self.key_encoder = key_encoder
        self.watermark_adapter = watermark_adapter
        self.watermark_extractor = watermark_extractor
        self.identity_objective = build_identity_loss(identity_loss)
        self.watermark_alpha = nn.Parameter(torch.tensor(float(watermark_alpha)))

    def encode_locked(self, images: Tensor, bits: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        with torch.no_grad():
            source = self.vae.encode(images, sample=False)
        key = self.key_encoder(bits)
        residual = self.watermark_adapter(source, key)
        locked = source + self.watermark_alpha.to(source.dtype) * residual
        return source, locked, key

    def training_losses(
        self,
        images: Tensor,
        bits: Tensor,
        *,
        lambda_identity: float = 10.0,
        lambda_watermark: float = 1.0,
        time_distribution: str = "uniform",
    ) -> dict[str, Tensor]:
        source, locked, key = self.encode_locked(images, bits)
        noise = torch.randn_like(locked)
        t = sample_time(
            images.shape[0], device=images.device, dtype=locked.dtype, distribution=time_distribution
        )
        noisy = interpolate(locked, noise, t)
        velocity = self.backbone(noisy, t, conditioning=locked, key_embedding=key)
        flow = flow_matching_loss(velocity, locked, noise)
        predicted = estimate_data(noisy, velocity, t)
        delivered = self.vae.decode(predicted)
        reencoded = self.vae.encode(delivered, sample=False)
        marker_logits = self.watermark_extractor(reencoded)
        watermark = F.binary_cross_entropy_with_logits(marker_logits.float(), bits.float())
        with torch.no_grad():
            source_identity = self.face_encoder(images).detach()
        anonymized_identity = self.face_encoder(delivered)
        identity = self.identity_objective(source_identity, anonymized_identity)
        total = flow + lambda_identity * identity + lambda_watermark * watermark
        bit_accuracy = ((marker_logits >= 0) == (bits >= 0.5)).float().mean()
        identity_cosine = (source_identity * anonymized_identity).sum(dim=1).mean()
        return {
            "total": total,
            "flow": flow,
            "identity": identity,
            "watermark": watermark,
            "bit_accuracy": bit_accuracy.detach(),
            "identity_cosine": identity_cosine.detach(),
            "predicted_latent": predicted,
            "delivered": delivered,
        }

    @torch.no_grad()
    def anonymize(
        self,
        images: Tensor,
        bits: Tensor,
        *,
        steps: int = 10,
        solver: str = "euler",
        noise: Tensor | None = None,
    ) -> dict[str, Tensor]:
        source, locked, key = self.encode_locked(images, bits)
        initial = torch.randn_like(locked) if noise is None else noise

        def velocity(state: Tensor, t: Tensor) -> Tensor:
            return self.backbone(state, t, conditioning=locked, key_embedding=key)

        if solver == "euler":
            anonymized = euler_solve(velocity, initial, steps=steps)
        elif solver == "heun":
            anonymized = heun_solve(velocity, initial, steps=steps)
        else:
            raise ValueError(f"Unknown solver: {solver}")
        delivered = self.vae.decode(anonymized)
        reencoded = self.vae.encode(delivered, sample=False)
        marker_logits = self.watermark_extractor(reencoded)
        return {
            "source_latent": source,
            "anonymized_latent": anonymized,
            "delivered": delivered,
            "marker_logits": marker_logits,
        }

