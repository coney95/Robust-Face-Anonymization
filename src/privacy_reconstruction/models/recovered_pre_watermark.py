"""Recovered pre-watermark MM-DiT contracts.

This module closes tensor-shape gaps in ``legacy/base_experiment`` without
claiming to recover the missing historical model class or ``dit.bin``.  It is
the local, testable boundary between data preparation and a Fill-style
384-input/64-output velocity transformer.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from einops import rearrange
from torch import Tensor, nn


@dataclass(frozen=True)
class FillTokenBatch:
    model_input: Tensor
    noisy_tokens: Tensor
    masked_tokens: Tensor
    mask_tokens: Tensor
    image_ids: Tensor
    latent_height: int
    latent_width: int


def pack_latent(latent: Tensor) -> Tensor:
    """Pack a 16-channel latent into 64-dimensional 2x2 tokens."""
    if latent.ndim != 4 or latent.shape[-2] % 2 or latent.shape[-1] % 2:
        raise ValueError(f"Expected even [B,C,H,W] latent, got {tuple(latent.shape)}")
    return rearrange(latent, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=2, pw=2)


def unpack_velocity(tokens: Tensor, *, height: int, width: int, channels: int = 16) -> Tensor:
    """Unpack 64-dimensional velocity tokens to a 16-channel latent field."""
    expected = channels * 4
    if tokens.ndim != 3 or tokens.shape[-1] != expected:
        raise ValueError(f"Expected [B,N,{expected}] velocity, got {tuple(tokens.shape)}")
    if height % 2 or width % 2 or tokens.shape[1] != (height // 2) * (width // 2):
        raise ValueError("Velocity token count does not match the latent resolution")
    return rearrange(
        tokens,
        "b (h w) (c ph pw) -> b c (h ph) (w pw)",
        h=height // 2,
        w=width // 2,
        c=channels,
        ph=2,
        pw=2,
    )


def pack_full_resolution_mask(mask: Tensor, *, latent_height: int, latent_width: int) -> Tensor:
    """Reproduce the recovered 8x spatial-to-channel then 2x2 mask packing.

    A 256x256 binary mask paired with a 32x32 latent becomes 64 channels at
    latent resolution, then 256 dimensions per 2x2 token.
    """
    if mask.ndim != 4 or mask.shape[1] != 1:
        raise ValueError(f"Expected mask [B,1,H,W], got {tuple(mask.shape)}")
    factor_h = mask.shape[-2] // latent_height
    factor_w = mask.shape[-1] // latent_width
    if (
        factor_h <= 0
        or factor_w <= 0
        or factor_h != factor_w
        or mask.shape[-2] != latent_height * factor_h
        or mask.shape[-1] != latent_width * factor_w
    ):
        raise ValueError("Mask resolution must be an integer isotropic multiple of latent size")
    batch = mask.shape[0]
    rearranged = mask[:, 0].reshape(
        batch, latent_height, factor_h, latent_width, factor_w
    )
    rearranged = rearranged.permute(0, 2, 4, 1, 3).reshape(
        batch, factor_h * factor_w, latent_height, latent_width
    )
    return pack_latent(rearranged)


def build_image_ids(reference: Tensor) -> Tensor:
    if reference.ndim != 4:
        raise ValueError("reference must be [B,C,H,W]")
    batch, _, height, width = reference.shape
    rows, columns = height // 2, width // 2
    ids = reference.new_zeros(batch, rows, columns, 3)
    ids[..., 1] = torch.arange(rows, device=reference.device, dtype=reference.dtype)[
        None, :, None
    ]
    ids[..., 2] = torch.arange(columns, device=reference.device, dtype=reference.dtype)[
        None, None, :
    ]
    return rearrange(ids, "b h w c -> b (h w) c")


def build_fill_tokens(noisy: Tensor, masked: Tensor, full_mask: Tensor) -> FillTokenBatch:
    """Build the recovered 64 + 64 + 256 = 384 model input."""
    if noisy.shape != masked.shape or noisy.ndim != 4:
        raise ValueError("noisy and masked latents must have identical [B,C,H,W] shapes")
    _, channels, height, width = noisy.shape
    if channels != 16:
        raise ValueError(f"Recovered FLUX VAE contract requires 16 channels, got {channels}")
    noisy_tokens = pack_latent(noisy)
    masked_tokens = pack_latent(masked)
    mask_tokens = pack_full_resolution_mask(
        full_mask, latent_height=height, latent_width=width
    ).to(dtype=noisy.dtype, device=noisy.device)
    model_input = torch.cat((noisy_tokens, masked_tokens, mask_tokens), dim=-1)
    if model_input.shape[-1] != 384:
        raise RuntimeError(
            "Recovered input contract closes at 384 only for a 16-channel latent "
            "and an 8x full-resolution mask"
        )
    return FillTokenBatch(
        model_input=model_input,
        noisy_tokens=noisy_tokens,
        masked_tokens=masked_tokens,
        mask_tokens=mask_tokens,
        image_ids=build_image_ids(noisy),
        latent_height=height,
        latent_width=width,
    )


@dataclass(frozen=True)
class FillConditions:
    context: Tensor
    context_ids: Tensor
    vector: Tensor


class FillConditionBuilder(nn.Module):
    """Repair the dimension gaps in the recovered ID/CLIP conditioning code.

    The historical script concatenated a 1024-D identity/random token with a
    768-D CLIP token, which cannot execute. Both are projected to an explicit
    common context width. The ArcFace vector is separately projected to the
    transformer's vector-conditioning width.
    """

    def __init__(
        self,
        *,
        identity_dim: int = 512,
        stochastic_dim: int = 512,
        clip_dim: int = 1024,
        context_dim: int = 1024,
        vector_dim: int = 768,
    ) -> None:
        super().__init__()
        self.identity_dim = identity_dim
        self.stochastic_dim = stochastic_dim
        self.clip_dim = clip_dim
        self.identity_context = nn.Sequential(
            nn.LayerNorm(identity_dim + stochastic_dim),
            nn.Linear(identity_dim + stochastic_dim, context_dim),
        )
        self.image_context = nn.Sequential(
            nn.LayerNorm(clip_dim), nn.Linear(clip_dim, context_dim)
        )
        self.vector_projection = nn.Sequential(
            nn.LayerNorm(identity_dim), nn.Linear(identity_dim, vector_dim)
        )

    def forward(
        self,
        identity: Tensor,
        clip_image: Tensor,
        *,
        stochastic_code: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> FillConditions:
        if identity.ndim != 2 or identity.shape[1] != self.identity_dim:
            raise ValueError(f"Expected identity [B,{self.identity_dim}]")
        if clip_image.ndim != 2 or clip_image.shape != (identity.shape[0], self.clip_dim):
            raise ValueError(f"Expected CLIP image embedding [B,{self.clip_dim}]")
        parameter = next(self.parameters())
        identity = identity.to(device=parameter.device, dtype=parameter.dtype)
        clip_image = clip_image.to(device=parameter.device, dtype=parameter.dtype)
        if stochastic_code is None:
            stochastic_code = torch.randn(
                identity.shape[0],
                self.stochastic_dim,
                device=identity.device,
                dtype=identity.dtype,
                generator=generator,
            )
        else:
            if stochastic_code.shape != (identity.shape[0], self.stochastic_dim):
                raise ValueError(f"Expected stochastic code [B,{self.stochastic_dim}]")
            stochastic_code = stochastic_code.to(identity)
        identity_token = self.identity_context(
            torch.cat((identity, stochastic_code), dim=1)
        ).unsqueeze(1)
        image_token = self.image_context(clip_image).unsqueeze(1)
        context = torch.cat((identity_token, image_token), dim=1)
        context_ids = context.new_zeros(context.shape[0], context.shape[1], 3)
        return FillConditions(
            context=context,
            context_ids=context_ids,
            vector=self.vector_projection(identity),
        )
