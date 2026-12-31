"""Loss reconstructed directly from ``legacy/base_experiment/inpIDloss.py``."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from privacy_reconstruction.losses.identity import ReciprocalAngularLoss
from privacy_reconstruction.models.recovered_pre_watermark import unpack_velocity


class RecoveredInpaintingObjective(nn.Module):
    """Masked flow matching plus reciprocal-angular identity displacement.

    ``face_encoder`` must return normalized ``[B,512]`` embeddings. ``vae`` must
    expose ``decode(latent)``. Both can be frozen; gradients still flow through
    their operations to the predicted latent and velocity.
    """

    def __init__(
        self,
        vae: nn.Module,
        face_encoder: nn.Module,
        *,
        lambda_identity: float = 10.0,
        lambda_preserved: float = 100.0,
    ) -> None:
        super().__init__()
        self.vae = vae
        self.face_encoder = face_encoder
        self.lambda_identity = float(lambda_identity)
        self.lambda_preserved = float(lambda_preserved)
        self.identity_loss = ReciprocalAngularLoss()

    def forward(
        self,
        velocity_tokens: Tensor,
        *,
        data_latent: Tensor,
        noise_latent: Tensor,
        noisy_latent: Tensor,
        time: Tensor,
        face_mask: Tensor,
        source_identity: Tensor,
    ) -> dict[str, Tensor]:
        if data_latent.shape != noise_latent.shape or data_latent.shape != noisy_latent.shape:
            raise ValueError("data, noise, and noisy latent shapes must match")
        if time.ndim != 1 or time.shape[0] != data_latent.shape[0]:
            raise ValueError("time must be [B]")
        velocity = unpack_velocity(
            velocity_tokens,
            height=data_latent.shape[-2],
            width=data_latent.shape[-1],
            channels=data_latent.shape[1],
        )
        target = noise_latent - data_latent
        latent_mask = F.interpolate(
            face_mask.float(), size=data_latent.shape[-2:], mode="bilinear", align_corners=False
        ).to(device=data_latent.device, dtype=data_latent.dtype)
        time_field = time.to(data_latent).reshape(time.shape[0], 1, 1, 1)
        predicted_clean = noisy_latent - time_field * velocity
        delivered = self.vae.decode(predicted_clean)
        anonymized_identity = self.face_encoder(delivered)
        identity = self.identity_loss(source_identity.detach(), anonymized_identity)
        edit_flow = F.mse_loss(
            (velocity * latent_mask).float(), (target * latent_mask).float()
        )
        preserved = F.mse_loss(
            (velocity * (1.0 - latent_mask)).float(),
            torch.zeros_like(velocity * (1.0 - latent_mask)).float(),
        )
        total = edit_flow + self.lambda_preserved * preserved + self.lambda_identity * identity
        return {
            "total": total,
            "flow_edit": edit_flow,
            "flow_preserved": preserved,
            "identity": identity,
            "velocity": velocity,
            "predicted_clean": predicted_clean,
            "delivered": delivered,
        }
