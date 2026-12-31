"""Pretrained FLUX adapters used by the reconstruction.

``FLUX.1-Fill-dev`` is the recovered pre-watermark backbone: its public
configuration has a 384-dimensional image-token input and a 64-dimensional
velocity output, exactly matching the archived training script.  The older
Schnell loader is retained only to reproduce already-labelled diagnostics; it
must not be used as the paper model.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import torch
from einops import rearrange
from torch import Tensor, nn

from privacy_reconstruction.models.recovered_flux import (
    RecoveredFillFlux,
    RecoveredFluxParams,
    load_exact_compatible_state,
)


OFFICIAL_FLUX_FILL_PARAMS = RecoveredFluxParams(
    in_channels=384,
    out_channels=64,
    vec_in_dim=768,
    context_in_dim=4096,
    hidden_size=3072,
    mlp_ratio=4.0,
    num_heads=24,
    depth=19,
    depth_single_blocks=38,
    axes_dim=(16, 56, 56),
    theta=10_000,
    qkv_bias=True,
    guidance_embed=True,
)


class PrivacyConditionProjector(nn.Module):
    """Map source latent, identity, and authorization embeddings to FLUX context."""

    def __init__(
        self,
        *,
        latent_channels: int = 16,
        identity_dim: int = 512,
        key_dim: int = 128,
        context_dim: int = 4096,
        vector_dim: int = 768,
        context_grid: int = 4,
        hidden_dim: int = 1024,
    ) -> None:
        super().__init__()
        if context_grid <= 0:
            raise ValueError("context_grid must be positive")
        self.context_grid = context_grid
        self.latent_projection = nn.Sequential(
            nn.Linear(latent_channels, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, context_dim),
        )
        self.identity_projection = nn.Sequential(
            nn.LayerNorm(identity_dim),
            nn.Linear(identity_dim, context_dim),
        )
        self.key_projection = nn.Sequential(
            nn.LayerNorm(key_dim),
            nn.Linear(key_dim, context_dim),
        )
        self.vector_projection = nn.Sequential(
            nn.LayerNorm(identity_dim + key_dim),
            nn.Linear(identity_dim + key_dim, vector_dim),
        )
        # Start from the public pretrained FLUX operating point. Random 4096-D
        # context/vector heads can dominate a frozen backbone before LoRA learns.
        for projection in (
            self.latent_projection[-1],
            self.identity_projection[-1],
            self.key_projection[-1],
            self.vector_projection[-1],
        ):
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)

    def forward(
        self,
        source_latent: Tensor,
        identity_embedding: Tensor,
        key_embedding: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if source_latent.ndim != 4:
            raise ValueError(f"Expected source latent [B,C,H,W], got {tuple(source_latent.shape)}")
        if identity_embedding.ndim != 2 or key_embedding.ndim != 2:
            raise ValueError("Identity and key embeddings must be rank-2 tensors")
        if not (
            source_latent.shape[0] == identity_embedding.shape[0] == key_embedding.shape[0]
        ):
            raise ValueError("Conditioning batch sizes do not match")
        parameter = next(self.parameters())
        projection_device = parameter.device
        projection_dtype = parameter.dtype
        pooled = torch.nn.functional.adaptive_avg_pool2d(
            source_latent.float(), (self.context_grid, self.context_grid)
        ).to(device=projection_device, dtype=projection_dtype)
        latent_tokens = rearrange(pooled, "b c h w -> b (h w) c")
        latent_tokens = self.latent_projection(latent_tokens)
        identity_embedding = identity_embedding.to(
            device=projection_device, dtype=projection_dtype
        )
        key_embedding = key_embedding.to(device=projection_device, dtype=projection_dtype)
        identity_token = self.identity_projection(identity_embedding).unsqueeze(1)
        key_token = self.key_projection(key_embedding).unsqueeze(1)
        context = torch.cat((identity_token, key_token, latent_tokens), dim=1)
        vector = self.vector_projection(
            torch.cat((identity_embedding, key_embedding), dim=1)
        )
        context_ids = context.new_zeros(context.shape[0], context.shape[1], 3)
        return context, vector, context_ids


def pack_flux_latent(latent: Tensor, patch_size: int = 2) -> tuple[Tensor, Tensor]:
    """Pack ``[B,C,H,W]`` latent pixels into standard FLUX image tokens."""
    if latent.ndim != 4 or latent.shape[2] % patch_size or latent.shape[3] % patch_size:
        raise ValueError(f"Unsupported latent shape {tuple(latent.shape)} for patch {patch_size}")
    batch, _, height, width = latent.shape
    tokens = rearrange(
        latent,
        "b c (h ph) (w pw) -> b (h w) (c ph pw)",
        ph=patch_size,
        pw=patch_size,
    )
    rows = height // patch_size
    columns = width // patch_size
    ids = latent.new_zeros(batch, rows, columns, 3)
    ids[..., 1] = torch.arange(rows, device=latent.device, dtype=latent.dtype)[None, :, None]
    ids[..., 2] = torch.arange(columns, device=latent.device, dtype=latent.dtype)[None, None, :]
    return tokens, rearrange(ids, "b h w c -> b (h w) c")


def unpack_flux_latent(tokens: Tensor, *, height: int, width: int, channels: int = 16) -> Tensor:
    """Invert :func:`pack_flux_latent` for the standard 2x2 FLUX patching."""
    if tokens.ndim != 3 or tokens.shape[-1] != channels * 4:
        raise ValueError(f"Unexpected FLUX token shape: {tuple(tokens.shape)}")
    if height % 2 or width % 2 or tokens.shape[1] != (height // 2) * (width // 2):
        raise ValueError("Token count and requested latent size do not match")
    return rearrange(
        tokens,
        "b (h w) (c ph pw) -> b c (h ph) (w pw)",
        h=height // 2,
        w=width // 2,
        c=channels,
        ph=2,
        pw=2,
    )


def _import_xflux(xflux_root: Path):
    root = xflux_root.resolve()
    if not (root / "src" / "flux" / "model.py").is_file():
        raise FileNotFoundError(f"Invalid x-flux root: {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from src.flux.model import Flux, FluxParams  # type: ignore[import-not-found]
    from src.flux.modules.layers import (  # type: ignore[import-not-found]
        DoubleStreamBlockLoraProcessor,
        SingleStreamBlockLoraProcessor,
    )

    return Flux, FluxParams, DoubleStreamBlockLoraProcessor, SingleStreamBlockLoraProcessor


def attach_xflux_lora(
    model: nn.Module,
    *,
    rank: int = 4,
    double_blocks: set[int] | None = None,
    single_blocks: set[int] | None = None,
    double_processor: type[nn.Module],
    single_processor: type[nn.Module],
) -> None:
    """Attach trainable x-flux LoRA processors while freezing the base model."""
    if rank <= 0:
        raise ValueError("LoRA rank must be positive")
    double_blocks = set(range(19)) if double_blocks is None else double_blocks
    single_blocks = set(range(38)) if single_blocks is None else single_blocks
    processors: dict[str, nn.Module] = {}
    for name, current in model.attn_processors.items():
        match = re.search(r"\.(\d+)\.", name)
        index = int(match.group(1)) if match else -1
        if name.startswith("double_blocks") and index in double_blocks:
            processors[name] = double_processor(dim=3072, rank=rank)
        elif name.startswith("single_blocks") and index in single_blocks:
            processors[name] = single_processor(dim=3072, rank=rank)
        else:
            processors[name] = current
    model.requires_grad_(False)
    model.set_attn_processor(processors)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_("_lora" in name)


def load_quantized_flux_schnell(
    *,
    xflux_root: str | Path,
    weights_path: str | Path,
    device: torch.device | str,
    lora_rank: int = 4,
    quantization: str = "qfloat8",
) -> nn.Module:
    """Load public FLUX.1-schnell, attach LoRA, quantize frozen base, and move to GPU."""
    weights = Path(weights_path).resolve()
    if not weights.is_file():
        raise FileNotFoundError(weights)
    os.environ["FLUX_SCHNELL"] = str(weights)
    Flux, FluxParams, double_processor, single_processor = _import_xflux(Path(xflux_root))
    params = FluxParams(
        in_channels=64,
        vec_in_dim=768,
        context_in_dim=4096,
        hidden_size=3072,
        mlp_ratio=4.0,
        num_heads=24,
        depth=19,
        depth_single_blocks=38,
        axes_dim=[16, 56, 56],
        theta=10_000,
        qkv_bias=True,
        guidance_embed=False,
    )
    from safetensors.torch import load_file

    with torch.device("meta"):
        model = Flux(params)
    state = load_file(str(weights), device="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    del state
    if missing or unexpected:
        raise RuntimeError(
            f"Public FLUX checkpoint mismatch: {len(missing)} missing, "
            f"{len(unexpected)} unexpected keys"
        )
    attach_xflux_lora(
        model,
        rank=lora_rank,
        double_processor=double_processor,
        single_processor=single_processor,
    )
    if quantization != "none":
        from optimum.quanto import freeze, qfloat8, qint8, quantize

        qtype = {"qfloat8": qfloat8, "qint8": qint8}.get(quantization)
        if qtype is None:
            raise ValueError(f"Unsupported quantization: {quantization}")
        quantize(model, weights=qtype, exclude=["*processor*"])
        freeze(model)
        model.requires_grad_(False)
        for name, parameter in model.named_parameters():
            if "_lora" in name:
                parameter.requires_grad_(True)
    model.to(device)
    return model


def load_flux_fill_backbone(
    *,
    xflux_root: str | Path,
    weights_path: str | Path,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    """Load the official 384 -> 64 FLUX.1-Fill transformer strictly.

    This function intentionally fails if any tensor other than a known
    serialization alias is absent or shape-incompatible.  A failed audit must
    be investigated instead of silently falling back to Schnell weights.
    """
    weights = Path(weights_path).resolve()
    if not weights.is_file():
        raise FileNotFoundError(weights)
    from safetensors.torch import load_file

    with torch.device("meta"):
        model = RecoveredFillFlux(OFFICIAL_FLUX_FILL_PARAMS, xflux_root=xflux_root)
    public_state = load_file(str(weights), device="cpu")
    audit = load_exact_compatible_state(model, public_state, assign=True)
    del public_state
    if audit["missing"] or audit["unexpected"] or audit["shape_mismatch"]:
        raise RuntimeError(
            "FLUX.1-Fill checkpoint is not an exact recovered-model match: "
            f"{len(audit['missing'])} missing, "
            f"{len(audit['unexpected'])} unexpected, and "
            f"{len(audit['shape_mismatch'])} shape mismatches"
        )
    return model.to(device=device, dtype=dtype)


def load_flux_fill_lora(
    *,
    xflux_root: str | Path,
    weights_path: str | Path,
    device: torch.device | str,
    lora_rank: int = 4,
    dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    """Load the exact public Fill backbone and train only native x-flux LoRA."""
    model = load_flux_fill_backbone(
        xflux_root=xflux_root,
        weights_path=weights_path,
        device="cpu",
        dtype=dtype,
    )
    _, _, double_processor, single_processor = _import_xflux(Path(xflux_root))
    attach_xflux_lora(
        model,
        rank=lora_rank,
        double_processor=double_processor,
        single_processor=single_processor,
    )
    model.to(device=device, dtype=dtype)
    return model


def trainable_parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
