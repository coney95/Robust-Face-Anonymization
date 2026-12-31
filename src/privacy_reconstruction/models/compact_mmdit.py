"""Compact, explicitly inferred MM-DiT used only for reconstruction gates."""

from __future__ import annotations

import math

import torch
from einops import rearrange
from torch import Tensor, nn


def timestep_embedding(t: Tensor, dim: int, max_period: int = 10_000) -> Tensor:
    if t.ndim != 1:
        raise ValueError(f"Expected timestep [B], got {tuple(t.shape)}")
    half = dim // 2
    frequencies = torch.exp(
        -math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    angles = t.float()[:, None] * frequencies[None]
    embedding = torch.cat((torch.cos(angles), torch.sin(angles)), dim=1)
    if dim % 2:
        embedding = torch.cat((embedding, torch.zeros_like(embedding[:, :1])), dim=1)
    return embedding


class JointAttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int, condition_dim: int) -> None:
        super().__init__()
        self.image_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.context_norm = nn.LayerNorm(dim)
        self.joint_attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.image_mlp_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.context_mlp_norm = nn.LayerNorm(dim)
        self.image_mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.context_mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)
        )
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(condition_dim, 6 * dim))

    def forward(self, image: Tensor, context: Tensor, condition: Tensor) -> tuple[Tensor, Tensor]:
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.modulation(condition).chunk(6, dim=1)
        image_input = self.image_norm(image) * (1 + scale_a[:, None]) + shift_a[:, None]
        context_input = self.context_norm(context)
        joint = torch.cat((image_input, context_input), dim=1)
        update, _ = self.joint_attention(joint, joint, joint, need_weights=False)
        image_update, context_update = update.split((image.shape[1], context.shape[1]), dim=1)
        image = image + torch.tanh(gate_a)[:, None] * image_update
        context = context + context_update
        image_input = self.image_mlp_norm(image) * (1 + scale_m[:, None]) + shift_m[:, None]
        image = image + torch.tanh(gate_m)[:, None] * self.image_mlp(image_input)
        context = context + self.context_mlp(self.context_mlp_norm(context))
        return image, context


class CompactMMDiT(nn.Module):
    """Latent velocity predictor with joint noisy/source attention.

    This model is not the missing historical FLUX checkpoint. It exists to
    validate the reconstructed training and evidence pipeline at 256px.
    """

    def __init__(
        self,
        latent_channels: int = 16,
        key_dim: int = 128,
        dim: int = 192,
        depth: int = 4,
        heads: int = 6,
        patch_size: int = 2,
        max_latent_size: int = 32,
    ) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.latent_channels = latent_channels
        self.patch_size = patch_size
        self.image_embed = nn.Conv2d(latent_channels, dim, patch_size, stride=patch_size)
        self.context_embed = nn.Conv2d(latent_channels, dim, patch_size, stride=patch_size)
        max_tokens = (max_latent_size // patch_size) ** 2
        self.position = nn.Parameter(torch.zeros(1, max_tokens, dim))
        self.context_type = nn.Parameter(torch.zeros(1, 1, dim))
        self.time_mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.key_projection = nn.Linear(key_dim, dim)
        self.blocks = nn.ModuleList(JointAttentionBlock(dim, heads, dim) for _ in range(depth))
        self.output_norm = nn.LayerNorm(dim)
        self.output = nn.Linear(dim, latent_channels * patch_size * patch_size)
        nn.init.normal_(self.position, std=0.02)
        nn.init.normal_(self.context_type, std=0.02)

    def forward(
        self,
        latent: Tensor,
        t: Tensor,
        *,
        conditioning: Tensor,
        key_embedding: Tensor,
    ) -> Tensor:
        if latent.shape != conditioning.shape or latent.ndim != 4:
            raise ValueError("latent and conditioning must have matching [B,C,H,W] shapes")
        batch, channels, height, width = latent.shape
        if channels != self.latent_channels or height % self.patch_size or width % self.patch_size:
            raise ValueError(f"Unsupported latent shape: {tuple(latent.shape)}")
        image = rearrange(self.image_embed(latent), "b d h w -> b (h w) d")
        context = rearrange(self.context_embed(conditioning), "b d h w -> b (h w) d")
        if image.shape[1] > self.position.shape[1]:
            raise ValueError("Latent resolution exceeds configured positional capacity")
        position = self.position[:, : image.shape[1]]
        image = image + position
        context = context + position + self.context_type
        projection_dtype = self.key_projection.weight.dtype
        condition = self.time_mlp(
            timestep_embedding(t, image.shape[-1]).to(dtype=projection_dtype)
        ) + self.key_projection(key_embedding.to(dtype=projection_dtype))
        condition = condition.to(dtype=image.dtype)
        for block in self.blocks:
            image, context = block(image, context, condition)
        patches = self.output(self.output_norm(image))
        return rearrange(
            patches,
            "b (h w) (c ph pw) -> b c (h ph) (w pw)",
            h=height // self.patch_size,
            w=width // self.patch_size,
            c=self.latent_channels,
            ph=self.patch_size,
            pw=self.patch_size,
        )
