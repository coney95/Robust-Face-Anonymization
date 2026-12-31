"""Fill-style FLUX/MM-DiT with separate input and velocity widths.

All transformer block names follow the archived XLabs x-flux implementation so
that exact-shape public weights can be reused later. The historical custom
checkpoint is missing; this class is explicitly a reconstruction.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class RecoveredFluxParams:
    in_channels: int = 384
    out_channels: int = 64
    vec_in_dim: int = 768
    context_in_dim: int = 1024
    hidden_size: int = 512
    mlp_ratio: float = 4.0
    num_heads: int = 8
    depth: int = 4
    depth_single_blocks: int = 8
    axes_dim: tuple[int, ...] = (16, 24, 24)
    theta: int = 10_000
    qkv_bias: bool = True
    guidance_embed: bool = True


def _xflux_layers(xflux_root: str | Path):
    root = Path(xflux_root).resolve()
    source = root / "src"
    layers = source / "flux" / "modules" / "layers.py"
    if not layers.is_file():
        raise FileNotFoundError(f"x-flux layers not found: {layers}")
    source_text = str(source)
    if source_text not in sys.path:
        sys.path.insert(0, source_text)
    from flux.modules.layers import (
        DoubleStreamBlock,
        EmbedND,
        LastLayer,
        MLPEmbedder,
        SingleStreamBlock,
        timestep_embedding,
    )

    return (
        DoubleStreamBlock,
        EmbedND,
        LastLayer,
        MLPEmbedder,
        SingleStreamBlock,
        timestep_embedding,
    )


class RecoveredFillFlux(nn.Module):
    """x-flux-compatible dual/single-stream transformer for 384 -> 64 tokens."""

    def __init__(self, params: RecoveredFluxParams, *, xflux_root: str | Path) -> None:
        super().__init__()
        if params.in_channels <= 0 or params.out_channels <= 0:
            raise ValueError("input and output widths must be positive")
        if params.hidden_size % params.num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        pe_dim = params.hidden_size // params.num_heads
        if sum(params.axes_dim) != pe_dim:
            raise ValueError(
                f"axes_dim sums to {sum(params.axes_dim)}, expected head dim {pe_dim}"
            )
        (
            DoubleStreamBlock,
            EmbedND,
            LastLayer,
            MLPEmbedder,
            SingleStreamBlock,
            self._timestep_embedding,
        ) = _xflux_layers(xflux_root)
        self.params = params
        self.in_channels = params.in_channels
        self.out_channels = params.out_channels
        self.hidden_size = params.hidden_size
        self.num_heads = params.num_heads
        self.pe_embedder = EmbedND(dim=pe_dim, theta=params.theta, axes_dim=list(params.axes_dim))
        self.img_in = nn.Linear(params.in_channels, params.hidden_size, bias=True)
        self.time_in = MLPEmbedder(in_dim=256, hidden_dim=params.hidden_size)
        self.vector_in = MLPEmbedder(params.vec_in_dim, params.hidden_size)
        self.guidance_in = (
            MLPEmbedder(in_dim=256, hidden_dim=params.hidden_size)
            if params.guidance_embed
            else nn.Identity()
        )
        self.txt_in = nn.Linear(params.context_in_dim, params.hidden_size)
        self.double_blocks = nn.ModuleList(
            DoubleStreamBlock(
                params.hidden_size,
                params.num_heads,
                mlp_ratio=params.mlp_ratio,
                qkv_bias=params.qkv_bias,
            )
            for _ in range(params.depth)
        )
        self.single_blocks = nn.ModuleList(
            SingleStreamBlock(
                params.hidden_size, params.num_heads, mlp_ratio=params.mlp_ratio
            )
            for _ in range(params.depth_single_blocks)
        )
        self.final_layer = LastLayer(params.hidden_size, 1, params.out_channels)

    @property
    def attn_processors(self) -> dict[str, object]:
        """Expose the native x-flux processor API for LoRA injection."""
        processors: dict[str, object] = {}

        def collect(name: str, module: nn.Module) -> None:
            if hasattr(module, "set_processor"):
                processors[f"{name}.processor"] = module.processor
            for child_name, child in module.named_children():
                collect(f"{name}.{child_name}", child)

        for name, module in self.named_children():
            collect(name, module)
        return processors

    def set_attn_processor(self, processors: dict[str, object] | object) -> None:
        count = len(self.attn_processors)
        if isinstance(processors, dict) and len(processors) != count:
            raise ValueError(f"Expected {count} processors, got {len(processors)}")
        remaining = dict(processors) if isinstance(processors, dict) else processors

        def install(name: str, module: nn.Module) -> None:
            if hasattr(module, "set_processor"):
                processor = (
                    remaining.pop(f"{name}.processor")
                    if isinstance(remaining, dict)
                    else remaining
                )
                module.set_processor(processor)
            for child_name, child in module.named_children():
                install(f"{name}.{child_name}", child)

        for name, module in self.named_children():
            install(name, module)
        if isinstance(remaining, dict) and remaining:
            raise ValueError(f"Unused processor keys: {sorted(remaining)}")

    def forward(
        self,
        *,
        img: Tensor,
        img_ids: Tensor,
        txt: Tensor,
        txt_ids: Tensor,
        timesteps: Tensor,
        y: Tensor,
        guidance: Tensor | None = None,
    ) -> Tensor:
        if img.ndim != 3 or img.shape[-1] != self.in_channels:
            raise ValueError(f"Expected image tokens [B,N,{self.in_channels}]")
        if txt.ndim != 3 or txt.shape[-1] != self.params.context_in_dim:
            raise ValueError(f"Expected context [B,M,{self.params.context_in_dim}]")
        if y.shape != (img.shape[0], self.params.vec_in_dim):
            raise ValueError(f"Expected vector condition [B,{self.params.vec_in_dim}]")
        if img_ids.shape[:2] != img.shape[:2] or img_ids.shape[-1] != 3:
            raise ValueError("img_ids must be [B,N,3]")
        if txt_ids.shape[:2] != txt.shape[:2] or txt_ids.shape[-1] != 3:
            raise ValueError("txt_ids must be [B,M,3]")
        image = self.img_in(img)
        vector = self.time_in(self._timestep_embedding(timesteps, 256))
        if self.params.guidance_embed:
            if guidance is None:
                raise ValueError("guidance is required by this configuration")
            vector = vector + self.guidance_in(self._timestep_embedding(guidance, 256))
        vector = vector + self.vector_in(y)
        context = self.txt_in(txt)
        positional = self.pe_embedder(torch.cat((txt_ids, img_ids), dim=1))
        for block in self.double_blocks:
            image, context = block(img=image, txt=context, vec=vector, pe=positional)
        joint = torch.cat((context, image), dim=1)
        for block in self.single_blocks:
            joint = block(joint, vec=vector, pe=positional)
        image = joint[:, context.shape[1] :]
        output = self.final_layer(image, vector)
        if output.shape != (img.shape[0], img.shape[1], self.out_channels):
            raise RuntimeError(f"Unexpected velocity shape: {tuple(output.shape)}")
        return output


def load_exact_compatible_state(
    model: nn.Module, public_state: Mapping[str, Tensor], *, assign: bool = False
) -> dict[str, object]:
    """Load only exact name-and-shape matches and report every skipped tensor."""
    model_state = model.state_dict()
    compatible: dict[str, Tensor] = {}
    shape_mismatch: dict[str, dict[str, list[int]]] = {}
    unexpected: list[str] = []
    for name, value in public_state.items():
        if name not in model_state:
            unexpected.append(name)
        elif model_state[name].shape == value.shape:
            compatible[name] = value
        else:
            shape_mismatch[name] = {
                "model": list(model_state[name].shape),
                "source": list(value.shape),
            }
    result = model.load_state_dict(compatible, strict=False, assign=assign)
    return {
        "loaded": sorted(compatible),
        "missing": sorted(result.missing_keys),
        "unexpected": sorted(unexpected),
        "shape_mismatch": shape_mismatch,
    }


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
