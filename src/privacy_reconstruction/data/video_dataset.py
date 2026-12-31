"""Deterministic contiguous-video and cached W+ clip datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import Dataset


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Manifest row {line_number} is not an object")
            rows.append(row)
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    return rows


def _resolve_below(root: Path, relative_path: str) -> Path:
    path = (root / relative_path).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(f"Manifest path escapes dataset root: {relative_path}") from error
    return path


class VoxCelebClipDataset(Dataset[tuple[Tensor, dict[str, Any]]]):
    """Decode real manifest clips as RGB `[T,3,H,W]` tensors in `[-1,1]`."""

    def __init__(self, root: str | Path, manifest: str | Path, image_size: int = 256) -> None:
        self.root = Path(root).resolve()
        self.manifest = Path(manifest)
        self.rows = read_jsonl(self.manifest)
        self.image_size = int(image_size)
        if self.image_size <= 0:
            raise ValueError("image_size must be positive")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[Tensor, dict[str, Any]]:
        row = self.rows[index]
        required = ("relative_path", "start_frame", "stride", "clip_length", "identity")
        missing = [key for key in required if key not in row]
        if missing:
            raise KeyError(f"Manifest row {index} is missing {missing}")
        path = _resolve_below(self.root, str(row["relative_path"]))
        start, stride, length = int(row["start_frame"]), int(row["stride"]), int(row["clip_length"])
        if start < 0 or stride <= 0 or length <= 0:
            raise ValueError(f"Invalid clip coordinates in row {index}")
        target = [start + offset * stride for offset in range(length)]
        decoded: dict[int, Tensor] = {}
        try:
            import av
        except ImportError as error:
            raise ImportError("VoxCelebClipDataset requires the `av` package") from error
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            wanted = set(target)
            for frame_index, frame in enumerate(container.decode(stream)):
                if frame_index in wanted:
                    array = frame.to_rgb().to_ndarray()
                    decoded[frame_index] = torch.from_numpy(array).permute(2, 0, 1)
                if frame_index > target[-1]:
                    break
        absent = [frame_index for frame_index in target if frame_index not in decoded]
        if absent:
            raise RuntimeError(f"Missing requested frames {absent[:5]} from {path}")
        frames = torch.stack([decoded[frame_index] for frame_index in target]).float()
        frames = F.interpolate(frames, (self.image_size, self.image_size), mode="bilinear", align_corners=False, antialias=True)
        frames = frames.div_(127.5).sub_(1.0)
        metadata = dict(row)
        metadata["absolute_path"] = str(path)
        metadata["frame_indices"] = target
        return frames, metadata


class CachedWPlusClipDataset(Dataset[tuple[Tensor, Tensor, dict[str, Any]]]):
    """Load source and frame-wise anonymous checkpoint-native W+ clips."""

    def __init__(self, root: str | Path, manifest: str | Path) -> None:
        self.root = Path(root).resolve()
        self.rows = read_jsonl(manifest)

    def __len__(self) -> int:
        return len(self.rows)

    @staticmethod
    def _validate(tensor: Tensor, label: str, path: Path) -> Tensor:
        tensor = tensor.float()
        if tensor.ndim != 3 or tensor.shape[-1] != 512 or tensor.shape[1] not in (14, 18):
            raise ValueError(f"{label} in {path} must be [T,14|18,512], got {tuple(tensor.shape)}")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{label} in {path} contains non-finite values")
        return tensor

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, dict[str, Any]]:
        row = self.rows[index]
        path = _resolve_below(self.root, str(row["cache_path"]))
        payload = torch.load(path, map_location="cpu", weights_only=True)
        source = self._validate(payload["source_wplus"], "source_wplus", path)
        anonymous = self._validate(payload["anonymous_wplus"], "anonymous_wplus", path)
        if source.shape != anonymous.shape:
            raise ValueError(f"Source/anonymous W+ mismatch in {path}")
        return source, anonymous, dict(row)
