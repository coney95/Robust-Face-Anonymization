"""Official InsightFace R50 adapter for evaluation and differentiable loss."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class ArcFaceR50(nn.Module):
    """Load ``buffalo_l/w600k_r50.onnx`` as a frozen PyTorch graph.

    InsightFace normalizes uint8 RGB input as ``(pixel - 127.5) / 127.5``.
    This is the same numerical range as the project's RGB tensors in
    ``[-1, 1]``; only a differentiable resize to 112x112 is required.
    """

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        path = Path(onnx_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"ArcFace ONNX model not found: {path}")
        try:
            import onnx
            from onnx2torch import convert
        except ImportError as error:
            raise ImportError("ArcFaceR50 requires `onnx` and `onnx2torch`") from error
        self.onnx_path = path
        self.graph = convert(onnx.load(str(path))).to(device=device, dtype=torch.float32)
        self.graph.eval().requires_grad_(False)

    def preprocess(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"Expected RGB images [B,3,H,W], got {tuple(images.shape)}")
        return F.interpolate(
            images.float(), size=(112, 112), mode="bilinear", align_corners=False
        ).clamp(-1.0, 1.0)

    def forward(self, images: Tensor, *, normalize: bool = True) -> Tensor:
        embeddings = self.graph(self.preprocess(images))
        if isinstance(embeddings, (tuple, list)):
            embeddings = embeddings[0]
        if embeddings.ndim != 2 or embeddings.shape[1] != 512:
            raise RuntimeError(f"Unexpected ArcFace output shape: {tuple(embeddings.shape)}")
        return F.normalize(embeddings.float(), dim=1) if normalize else embeddings.float()

