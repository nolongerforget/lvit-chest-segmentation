"""Correctly paired data with separate development and frozen-test access."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch


class DataBank:
    def __init__(self, root: Path, *, testing: bool = False) -> None:
        self.root = Path(root)
        self.manifest = pd.read_csv(root / "prepared/manifest.csv")
        allowed = ["test"] if testing else ["train", "val"]
        self.rows = self.manifest[self.manifest.split.isin(allowed)].copy()
        self.positions = {int(idx): pos for pos, idx in enumerate(self.rows["index"])}
        indices = self.rows["index"].to_numpy()
        # Materialize only allowed pixels. Development objects hold no test pixels.
        self.images = np.array(np.load(root / "prepared/images.npy", mmap_mode="r")[indices])
        self.masks = np.array(np.load(root / "prepared/masks.npy", mmap_mode="r")[indices])
        self.text_ids = dict(zip(self.rows["index"].astype(int), self.rows.text_id.astype(int)))
        self.text = torch.from_numpy(np.load(root / "text/bert.npy")).cuda()

    def indices(self, split: str) -> np.ndarray:
        rows = self.rows[self.rows.split == split]
        if not len(rows):
            raise PermissionError(f"No access to {split} pixels in this data object")
        return rows["index"].to_numpy(dtype=np.int64)

    def batch(self, indices: np.ndarray, condition: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if condition not in {"neutral", "paired"}:
            raise ValueError("Only fixed neutral or correctly paired text is permitted")
        if any(int(idx) not in self.positions for idx in indices):
            raise PermissionError("Requested image is outside the allowed data split")
        pos = [self.positions[int(idx)] for idx in indices]
        image = torch.from_numpy(self.images[pos]).cuda().float().unsqueeze(1) / 255.0
        image = image.expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
        mask = torch.from_numpy(self.masks[pos]).cuda().float().unsqueeze(1)
        ids = [self.text_ids[int(idx)] if condition == "paired" else 0 for idx in indices]
        text = self.text[torch.tensor(ids, device="cuda")]
        return image, mask, text


def augment(image: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Intensity-only augmentation preserves left/right/upper/lower report meaning."""
    shape = (len(image), 1, 1, 1)
    contrast = 0.9 + 0.2*torch.rand(shape, generator=generator, device=image.device)
    brightness = -0.05 + 0.1*torch.rand(shape, generator=generator, device=image.device)
    noise = torch.randn((len(image), 1, 224, 224), generator=generator, device=image.device)*0.01
    return ((image-0.5)*contrast+0.5+brightness+noise).clamp(0, 1)
