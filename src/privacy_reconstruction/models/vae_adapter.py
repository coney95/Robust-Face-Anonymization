"""Adapter for the official 16-channel FLUX.1 autoencoder.

This module imports the preserved x-flux implementation without importing its
heavy text encoders or downloading any files. Images use the FLUX convention
``[-1, 1]`` and latents include the official scale/shift transform.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from torch import Tensor, nn


@dataclass(frozen=True)
class FluxAEConfig:
    resolution: int = 256
    in_channels: int = 3
    ch: int = 128
    out_ch: int = 3
    ch_mult: tuple[int, ...] = (1, 2, 4, 4)
    num_res_blocks: int = 2
    z_channels: int = 16
    scale_factor: float = 0.3611
    shift_factor: float = 0.1159


def _import_xflux_autoencoder(xflux_root: Path) -> tuple[type[nn.Module], type[Any]]:
    """Import AutoEncoder classes from an explicit local x-flux checkout."""
    source_root = xflux_root.resolve() / "src"
    module_file = source_root / "flux" / "modules" / "autoencoder.py"
    if not module_file.is_file():
        raise FileNotFoundError(f"x-flux autoencoder source not found: {module_file}")
    source_text = str(source_root)
    if source_text not in sys.path:
        sys.path.insert(0, source_text)
    from flux.modules.autoencoder import AutoEncoder, AutoEncoderParams

    return AutoEncoder, AutoEncoderParams


class FluxVAEAdapter(nn.Module):
    """Load, freeze, encode, and decode with the official FLUX.1 AE weights."""

    def __init__(
        self,
        weights_path: str | Path,
        xflux_root: str | Path,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        config: FluxAEConfig | None = None,
        freeze: bool = True,
    ) -> None:
        super().__init__()
        self.weights_path = Path(weights_path).resolve()
        self.xflux_root = Path(xflux_root).resolve()
        self.config = config or FluxAEConfig()
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"Flux AE weights not found: {self.weights_path}")

        autoencoder_cls, params_cls = _import_xflux_autoencoder(self.xflux_root)
        params = params_cls(
            resolution=self.config.resolution,
            in_channels=self.config.in_channels,
            ch=self.config.ch,
            out_ch=self.config.out_ch,
            ch_mult=list(self.config.ch_mult),
            num_res_blocks=self.config.num_res_blocks,
            z_channels=self.config.z_channels,
            scale_factor=self.config.scale_factor,
            shift_factor=self.config.shift_factor,
        )
        self.ae = autoencoder_cls(params)
        state = load_file(str(self.weights_path), device="cpu")
        incompatible = self.ae.load_state_dict(state, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                "Flux AE state mismatch: "
                f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
            )
        self.ae.to(device=device, dtype=dtype)
        self.ae.eval()
        if freeze:
            self.ae.requires_grad_(False)

    @property
    def latent_channels(self) -> int:
        return self.config.z_channels

    def encode(self, images: Tensor, *, sample: bool = False) -> Tensor:
        """Encode ``[B,3,H,W]`` images in ``[-1,1]`` to scaled latents."""
        if images.ndim != 4 or images.shape[1] != self.config.in_channels:
            raise ValueError(f"Expected images [B,3,H,W], got {tuple(images.shape)}")
        parameter = next(self.ae.parameters())
        images = images.to(device=parameter.device, dtype=parameter.dtype)
        moments = self.ae.encoder(images)
        mean, logvar = torch.chunk(moments, 2, dim=1)
        latent = mean
        if sample:
            latent = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)
        return self.config.scale_factor * (latent - self.config.shift_factor)

    def decode(self, latents: Tensor, *, clamp: bool = True) -> Tensor:
        """Decode scaled ``[B,16,h,w]`` latents to images in ``[-1,1]``."""
        if latents.ndim != 4 or latents.shape[1] != self.config.z_channels:
            raise ValueError(
                f"Expected latents [B,{self.config.z_channels},h,w], got {tuple(latents.shape)}"
            )
        parameter = next(self.ae.parameters())
        latents = latents.to(device=parameter.device, dtype=parameter.dtype)
        raw = latents / self.config.scale_factor + self.config.shift_factor
        images = self.ae.decoder(raw)
        return images.clamp(-1.0, 1.0) if clamp else images

    def roundtrip(self, images: Tensor, *, sample: bool = False) -> tuple[Tensor, Tensor]:
        """Return deterministic/stochastic latents and reconstructed images."""
        latents = self.encode(images, sample=sample)
        return latents, self.decode(latents)

    def forward(self, images: Tensor) -> Tensor:
        return self.roundtrip(images, sample=False)[1]
