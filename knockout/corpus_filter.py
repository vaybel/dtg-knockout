"""Foreground-corpus hygiene: score out photo content and damaged-alpha labels.

Two failure classes pollute a matting corpus built from found transparent PNGs:

- photo cutouts (real photographs die-cut to a sticker) — off-domain for print graphics,
  detected by their gradient texture: photos shade continuously almost everywhere, flat
  illustration is flat with sharp edges.
- damaged labels (a previous remover's over-crop baked into the PNG's own alpha) — a
  moth-eaten silhouette teaches the model to eat art. Detected by contour raggedness
  relative to a clean shape.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def photo_score(im: Image.Image, size: int = 256) -> float:
    """Fraction of opaque pixels with soft (photographic) shading. Illustration ~0.0-0.2."""
    im = im.convert("RGBA")
    im.thumbnail((size, size))
    arr = np.asarray(im, np.float32) / 255.0
    a = arr[:, :, 3] > 0.5
    if a.sum() < 500:
        return 0.0
    lum = arr[:, :, :3] @ np.array([0.299, 0.587, 0.114], np.float32)
    gy, gx = np.gradient(lum)
    g = np.hypot(gx, gy)
    soft = (g > 0.004) & (g < 0.05)
    return float(soft[a].mean())


def damage_score(im: Image.Image, size: int = 384, band_px: int = 4) -> float:
    """Fraction of the just-removed border band that was NOT the background color.

    Most remover outputs keep RGB under alpha=0. A clean knockout removed a near-uniform
    ground, so the transparent band hugging the contour matches the transparent region's
    dominant color. When a remover bit into artwork, the band still carries the art's
    colors — content continuity across the alpha edge is the damage signature.
    Returns -2.0 when RGB under transparency was wiped to a constant color (signal unavailable).
    """
    rgba = im.convert("RGBA")
    # Split RGB and alpha BEFORE resizing: Pillow's RGBA thumbnail/resize premultiplies color
    # by alpha, which destroys hidden RGB under alpha=0 and bleeds foreground color across edges.
    rgb_im = rgba.convert("RGB")
    a_im = rgba.getchannel("A")
    # Check hidden-RGB constancy strictly on fully transparent pixels (a == 0) at native
    # resolution in uint8 so anti-aliased fringe pixels never hide a wiped background.
    a_raw = np.asarray(a_im)
    t0_raw = a_raw == 0
    if int((a_raw > 127).sum()) < 500 or int(t0_raw.sum()) < 500:
        return 0.0
    rgb_raw_u8 = np.asarray(rgb_im)
    rgb_t_u8 = rgb_raw_u8[t0_raw]
    if int((rgb_t_u8.max(axis=0).astype(np.int16) - rgb_t_u8.min(axis=0).astype(np.int16)).max()) <= 1:
        return -2.0

    w, h = rgba.size
    if max(w, h) > size:
        scale = size / max(w, h)
        new_sz = (max(1, round(w * scale)), max(1, round(h * scale)))
        # Transparency-weighted RGB resampling: opaque pixels have weight 0 so foreground color
        # never bleeds into transparent pixels during downsampling.
        t_weight = t0_raw.astype(np.float32)
        rgb_f = rgb_raw_u8.astype(np.float32) / 255.0
        w_down = np.asarray(
            Image.fromarray(t_weight, mode="F").resize(new_sz, Image.BILINEAR), np.float32
        )
        rgb_ch = [
            np.asarray(
                Image.fromarray((rgb_f[:, :, c] * t_weight), mode="F").resize(new_sz, Image.BILINEAR),
                np.float32,
            )
            for c in range(3)
        ]
        rgb = np.stack(rgb_ch, axis=-1) / np.maximum(w_down[:, :, None], 1e-6)
        a = np.asarray(a_im.resize(new_sz, Image.NEAREST), np.float32) / 255.0 > 0.5
        t = (~a) & (w_down > 0.25)
    else:
        rgb = rgb_raw_u8.astype(np.float32) / 255.0
        a = a_raw > 127
        t = t0_raw

    if int(a.sum()) < 100 or int(t.sum()) < 100:
        return 0.0
    bg_est = np.median(rgb[t], axis=0)
    band = t & ndimage.binary_dilation(a, iterations=band_px)
    if int(band.sum()) < 100:
        return 0.0
    d = np.linalg.norm(rgb[band] - bg_est, axis=1) / np.sqrt(3.0)
    return float((d > 0.12).mean())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--metric", choices=["photo", "damage"], required=True)
    p.add_argument("--out", type=Path, required=True, help="TSV: path<TAB>score")
    args = p.parse_args()
    fn = photo_score if args.metric == "photo" else damage_score
    with args.out.open("w") as f:
        for i, path in enumerate(sorted(args.dir.rglob("*.png"))):
            try:
                with Image.open(path) as im:
                    s = fn(im)
            except Exception:  # noqa: BLE001 — corpus files can be arbitrarily broken
                s = -1.0
            f.write(f"{path}\t{s:.4f}\n")
            if (i + 1) % 1000 == 0:
                print(i + 1, flush=True)
    print("done ->", args.out)


if __name__ == "__main__":
    main()
