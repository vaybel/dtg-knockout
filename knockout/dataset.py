"""Dataset: (input RGB + color-distance channel) → alpha, from a synth_composite manifest."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .metrics import color_distance, hex_to_rgb01


def _pad_square_rgb(im: Image.Image, bg01: np.ndarray) -> Image.Image:
    w, h = im.size
    if w == h:
        return im
    side = max(w, h)
    fill = tuple(int(round(float(v) * 255)) for v in bg01)
    canv = Image.new("RGB", (side, side), fill)
    canv.paste(im, ((side - w) // 2, (side - h) // 2))
    return canv


def _pad_square_alpha(im: Image.Image) -> Image.Image:
    w, h = im.size
    if w == h:
        return im
    side = max(w, h)
    canv = Image.new("L", (side, side), 0)
    canv.paste(im, ((side - w) // 2, (side - h) // 2))
    return canv


class MatteDataset(Dataset):
    def __init__(self, root: str | Path, size: int = 320, pad_to_square: bool = True) -> None:
        self.root = Path(root)
        self.size = size
        self.pad_to_square = pad_to_square
        with (self.root / "manifest.jsonl").open() as f:
            self.items = [json.loads(line) for line in f]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        it = self.items[i]
        s = self.size
        bg01 = hex_to_rgb01(it["bg_hex"])
        with Image.open(self.root / it["input"]) as im_rgb:
            rgb = im_rgb.convert("RGB")
        with Image.open(self.root / it["alpha"]) as im_a:
            alpha = im_a.convert("L")
        if rgb.size != alpha.size:
            raise ValueError(
                f"mismatched input/alpha dimensions for {it.get('id', i)}: "
                f"rgb={rgb.size} vs alpha={alpha.size}"
            )
        if self.pad_to_square:
            rgb = _pad_square_rgb(rgb, bg01)
            alpha = _pad_square_alpha(alpha)
        alpha_orig = np.asarray(alpha, dtype=np.uint8)
        if rgb.size != (s, s):
            rgb = rgb.resize((s, s), Image.BILINEAR)
        if alpha.size != (s, s):
            alpha = alpha.resize((s, s), Image.BILINEAR)

        rgb01 = np.asarray(rgb, dtype=np.float32) / 255.0
        dist = color_distance(rgb01, bg01).astype(np.float32)  # HxW conditioning channel

        x = np.concatenate([rgb01, dist[:, :, None]], axis=-1)  # HxWx4
        x = torch.from_numpy(x).permute(2, 0, 1).contiguous()
        y_bin = np.asarray(alpha, np.float32) >= 127.5
        # Preserve sub-pixel thin strokes (e.g. 1px lines) that bilinear downsampling erodes
        # completely below 0.5, without dilating normal surviving edges.
        if alpha_orig.shape != (s, s) and max(alpha_orig.shape) > s:
            orig_pos = alpha_orig >= 128
            if orig_pos.any():
                oh, ow = orig_pos.shape
                ys, xs = np.nonzero(orig_pos)
                ty = np.minimum((ys * s) // oh, s - 1)
                tx = np.minimum((xs * s) // ow, s - 1)
                # Only restore mapped pixels whose target cell and 4-neighbors are all 0 in y_bin.
                near_surv = y_bin.copy()
                near_surv[1:, :] |= y_bin[:-1, :]
                near_surv[:-1, :] |= y_bin[1:, :]
                near_surv[:, 1:] |= y_bin[:, :-1]
                near_surv[:, :-1] |= y_bin[:, 1:]
                erased = ~near_surv[ty, tx]
                if erased.any():
                    y_bin[ty[erased], tx[erased]] = True
        y_arr = y_bin.astype(np.float32)
        y = torch.from_numpy(y_arr[None])
        bg = torch.from_numpy(bg01.astype(np.float32))  # requested garment color (3,)
        return x, y, bg
