"""Auditable RiDDLE/e4e baseline boundary.

Real checkpoint loading is intentionally separated from the reversible W+
protocol. This allows the protocol and manifests to be tested locally while
missing assets remain an explicit blocker rather than falling back to random
weights.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class RiDDLEAssetSpec:
    e4e: Path
    stylegan2: Path
    arcface_ir_se50: Path
    mapper: Path

    def audit(self, *, hash_present: bool = True) -> dict[str, Any]:
        assets: dict[str, Any] = {}
        for name, raw_path in asdict(self).items():
            path = Path(raw_path).resolve()
            exists = path.is_file()
            assets[name] = {
                "path": str(path),
                "exists": exists,
                "size": path.stat().st_size if exists else None,
                "sha256": file_sha256(path) if exists and hash_present else None,
            }
        return {
            "ready": all(record["exists"] for record in assets.values()),
            "assets": assets,
        }

    def require(self) -> dict[str, Any]:
        report = self.audit()
        if not report["ready"]:
            missing = [name for name, item in report["assets"].items() if not item["exists"]]
            raise FileNotFoundError("Missing RiDDLE assets: " + ", ".join(missing))
        return report


@dataclass(frozen=True)
class RiDDLEOutputs:
    source_latent: Tensor
    password_latent: Tensor
    wrong_password_latent: Tensor
    anonymous_latent: Tensor
    restored_latent: Tensor
    wrong_restored_latent: Tensor
    source_image: Tensor
    anonymous_image: Tensor
    restored_image: Tensor
    wrong_restored_image: Tensor


class RiDDLEBaselineAdapter(nn.Module):
    """Execute the recovered shared-mapper encryption/decryption protocol."""

    def __init__(self, *, e4e: nn.Module, mapper: nn.Module, decoder: nn.Module) -> None:
        super().__init__()
        self.e4e = e4e
        self.mapper = mapper
        self.decoder = decoder

    def invert(self, image: Tensor) -> Tensor:
        result = self.e4e(image, return_latents=True, randomize_noise=False)
        if isinstance(result, (tuple, list)):
            if len(result) < 2:
                raise RuntimeError("e4e tuple output does not contain a W+ latent")
            latent = result[1]
        elif isinstance(result, dict) and "latent" in result:
            latent = result["latent"]
        else:
            raise RuntimeError("Unsupported e4e output; expected (_, latent) or {'latent': ...}")
        if latent.ndim != 3 or latent.shape[-1] != 512:
            raise RuntimeError(f"Expected e4e W+ [B,L,512], got {tuple(latent.shape)}")
        return latent

    def sample_password(
        self, batch: int, latent_count: int, *, generator: torch.Generator | None = None
    ) -> Tensor:
        device = next(self.decoder.parameters()).device
        noise = torch.randn(batch, 512, device=device, generator=generator)
        styled = self.decoder.style(noise)
        if styled.ndim != 2 or styled.shape[-1] != 512:
            raise RuntimeError("StyleGAN style network must return [B,512]")
        return styled.unsqueeze(1).repeat(1, latent_count, 1)

    def decode(self, latent: Tensor) -> Tensor:
        result = self.decoder(
            [latent], input_is_latent=True, randomize_noise=False, truncation=1
        )
        image = result[0] if isinstance(result, (tuple, list)) else result
        if image.ndim != 4 or image.shape[1] != 3:
            raise RuntimeError(f"Expected decoded RGB batch, got {tuple(image.shape)}")
        return image

    def forward(
        self,
        image: Tensor,
        *,
        password: Tensor | None = None,
        wrong_password: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> RiDDLEOutputs:
        source = self.invert(image)
        batch, latent_count, _ = source.shape
        password = (
            self.sample_password(batch, latent_count, generator=generator)
            if password is None
            else password
        )
        wrong_password = (
            self.sample_password(batch, latent_count, generator=generator)
            if wrong_password is None
            else wrong_password
        )
        if password.shape != source.shape or wrong_password.shape != source.shape:
            raise ValueError("password W+ tensors must match the source W+ shape")
        anonymous = self.mapper(torch.cat((source, password), dim=-1))
        restored = self.mapper(torch.cat((anonymous, password), dim=-1))
        wrong_restored = self.mapper(torch.cat((anonymous, wrong_password), dim=-1))
        for name, latent in (
            ("anonymous", anonymous),
            ("restored", restored),
            ("wrong_restored", wrong_restored),
        ):
            if latent.shape != source.shape:
                raise RuntimeError(f"{name} mapper output has shape {tuple(latent.shape)}")
        return RiDDLEOutputs(
            source_latent=source,
            password_latent=password,
            wrong_password_latent=wrong_password,
            anonymous_latent=anonymous,
            restored_latent=restored,
            wrong_restored_latent=wrong_restored,
            source_image=self.decode(source),
            anonymous_image=self.decode(anonymous),
            restored_image=self.decode(restored),
            wrong_restored_image=self.decode(wrong_restored),
        )


def write_riddle_manifest(
    output: Path,
    *,
    source_paths: list[str],
    image_paths: list[dict[str, str]],
    asset_report: dict[str, Any],
    seed: int,
) -> None:
    if len(source_paths) != len(image_paths):
        raise ValueError("source_paths and image_paths must have equal lengths")
    payload = {
        "schema": "riddle-baseline-v1",
        "status": "measured-output" if asset_report.get("ready") else "blocked",
        "seed": seed,
        "assets": asset_report,
        "samples": [
            {"source": source, **paths}
            for source, paths in zip(source_paths, image_paths, strict=True)
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
