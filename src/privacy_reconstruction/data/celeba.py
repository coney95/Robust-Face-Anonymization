"""Aligned CelebA loader using the published partition file."""

from __future__ import annotations

import random
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF


_SPLITS = {"train": 0, "validation": 1, "test": 2}


class CelebAAligned(Dataset[dict[str, Tensor | str]]):
    def __init__(
        self,
        image_dir: str | Path,
        partition_file: str | Path,
        *,
        split: str = "train",
        image_size: int = 256,
        max_images: int | None = None,
        seed: int = 0,
    ) -> None:
        self.image_dir = Path(image_dir).resolve()
        self.partition_file = Path(partition_file).resolve()
        if split not in _SPLITS:
            raise ValueError(f"Unknown CelebA split: {split}")
        if not self.image_dir.is_dir() or not self.partition_file.is_file():
            raise FileNotFoundError("CelebA image directory or partition file is missing")
        target = _SPLITS[split]
        records: list[str] = []
        with self.partition_file.open("r", encoding="utf-8") as handle:
            for line in handle:
                name, partition = line.split()
                if int(partition) == target:
                    records.append(name)
        if max_images is not None and max_images < len(records):
            records = sorted(random.Random(seed).sample(records, max_images))
        self.records = records
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Tensor | str]:
        name = self.records[index]
        with Image.open(self.image_dir / name) as image:
            image = image.convert("RGB")
            tensor = TF.to_tensor(TF.resize(image, [self.image_size, self.image_size], antialias=True))
        return {"image": tensor.mul(2.0).sub(1.0), "name": name}

