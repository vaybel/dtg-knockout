"""Turn transparent-PNG artwork into on-garment training triples (input, alpha, bg_hex).

Each foreground's own alpha IS the ground-truth matte. Composite onto a garment color
sampled from the real prod distribution, with production-matched artifacts (tint drift,
shading, soft shadow, anti-alias, noise, JPEG, disjoint multi-element layouts). The recorded
bg_hex is the *requested* color the pipeline knows; the pixels drift off it, as in prod.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import shutil
import stat
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

from .base_colors import sample_base_hex
from .metrics import hex_to_rgb01

SYNTH_MARKER = ".knockout_synth_pool"
_SYNTH_MARKER_BODY = "owned by knockout.synth_composite\n"


@dataclass
class DriftConfig:
    max_tint_drift: float = 0.34
    shade_strength: float = 0.10
    shadow_prob: float = 0.0   # a blurred-alpha drop shadow darkens the ground most INSIDE an element, so any
                               # ground-coloured band there ends up darker than the ground beside it — a tint
                               # cue real renders never have; the model learned it instead of enclosure
    noise_sigma: float = 0.012
    jpeg_quality: tuple[int, int] = (72, 95)
    multi_element_prob: float = 0.35
    max_side: int = 512
    # tonal-collision op: ground sampled near the art's own color (small drift, or the
    # collision dissolves) — trains the case where the color-distance channel goes blind.
    collision_prob: float = 0.22
    collision_drift: float = 0.06
    # sticker op: white outline ring behind the art — near-iso-luminant edge on light grounds.
    outline_prob: float = 0.18
    # additional data-augmentation ops
    distress_prob: float = 0.15    # grunge holes IN the art; GT carries them (intended speckle)
    badge_prob: float = 0.12       # art enclosed in a solid plate; GT keeps the whole plate
    dense_prob: float = 0.08       # 3-6 elements as one sheet (lockups, stacks)
    dense_max: int = 6
    inline_prob: float = 0.10      # collegiate lettering: ground-colored inline between fill and keyline
    inline_near_fill_prob: float = 0.5  # the fill sits just off the ground (e.g. cream on white)
    pocket_prob: float = 0.10      # ground-colored pocket enclosed deep inside the art; GT keeps it
    scene_prob: float = 0.06       # art on a rectangular scene block whose interior runs near the ground; GT keeps the block


def _np_rng(rng: random.Random) -> np.random.Generator:
    return np.random.default_rng(rng.randrange(2**32))


def _get_ground_mask(fg: Image.Image) -> Image.Image | None:
    m = fg.info.get("ground_mask")
    return m if isinstance(m, Image.Image) and m.size == fg.size else None


def _with_ground_mask(im: Image.Image, mask: Image.Image | None) -> Image.Image:
    if mask is not None:
        im.info["ground_mask"] = mask
    return im


def _pad_ground_mask(fg: Image.Image, size: tuple[int, int], offset: tuple[int, int]) -> Image.Image | None:
    m = _get_ground_mask(fg)
    if m is None:
        return None
    out = Image.new("L", size, 0)
    out.paste(m, offset)
    return out


def _low_freq_shading(h: int, w: int, amp: float, rng: random.Random) -> np.ndarray:
    small = np.array([[1.0 + rng.uniform(-amp, amp) for _ in range(4)] for _ in range(4)], np.float32)
    field = Image.fromarray((small * 127.5).astype(np.uint8)).resize((w, h), Image.BICUBIC)
    return np.asarray(field, np.float32)[:, :, None] / 127.5


def _fit_size(size: tuple[int, int], canvas: tuple[int, int], rng: random.Random) -> tuple[int, int]:
    cw, ch = canvas
    scale = (rng.uniform(0.35, 0.85) * min(cw, ch)) / max(size)
    return max(1, round(size[0] * scale)), max(1, round(size[1] * scale))


def _fit(fg: Image.Image, canvas: tuple[int, int], rng: random.Random) -> Image.Image:
    return fg.resize(_fit_size(fg.size, canvas, rng), Image.LANCZOS)


def _paste(base: Image.Image, fg: Image.Image, rng: random.Random) -> None:
    base.alpha_composite(fg, (rng.randint(0, max(0, base.width - fg.width)),
                              rng.randint(0, max(0, base.height - fg.height))))


def add_outline(fg: Image.Image, rng: random.Random, bg01: np.ndarray) -> Image.Image:
    """Sticker-style ring: white (sometimes colored) fill behind a dilated alpha.

    Pads before dilating so tightly cropped foregrounds receive a full outline, and uses
    putalpha (not paste-with-mask) so anti-aliased ring edges are never double-attenuated.
    """
    k = rng.choice([5, 9, 13, 17])
    pad = k
    W, H = fg.width + 2 * pad, fg.height + 2 * pad
    a_pad = Image.new("L", (W, H), 0)
    a_pad.paste(fg.getchannel("A"), (pad, pad))
    a_dil = a_pad.filter(ImageFilter.MaxFilter(k))
    candidates = [(255, 255, 255), (0, 0, 0),
                  tuple(rng.randint(0, 255) for _ in range(3))]
    if rng.random() < 0.2:
        candidates.reverse()
    color = next(c for c in candidates
                 if np.linalg.norm(np.array(c, np.float32) / 255.0 - bg01) / np.sqrt(3.0) >= 0.22)
    base = Image.new("RGBA", (W, H), color + (255,))
    base.putalpha(a_dil)
    base.alpha_composite(fg, (pad, pad))
    return _with_ground_mask(base, _pad_ground_mask(fg, base.size, (pad, pad)))


def add_distress(fg: Image.Image, rng: random.Random) -> Image.Image:
    """Punch grunge holes INTO the art (noise → blur → threshold → morphology).

    The holes land in the GT alpha, so the label says drop them — teaching that a solid region
    broken up by intentional distress SHOULD be broken up. With the mottle loss (excess-vs-GT
    transitions), this is what separates intended distress from an unintended patchy cut.
    """
    a = np.asarray(fg.getchannel("A"), np.float32) / 255.0
    noise = _np_rng(rng).random(a.shape, dtype=np.float32)
    blur = np.asarray(Image.fromarray((noise * 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(rng.uniform(1.0, 3.0))), np.float32) / 255.0
    keep = (blur > rng.uniform(0.42, 0.60)).astype(np.float32)
    if rng.random() < 0.5:  # speckle vs cracks
        keep = np.asarray(Image.fromarray((keep * 255).astype(np.uint8)).filter(
            ImageFilter.MinFilter(3)), np.float32) / 255.0
    a2 = (a * keep * 255).astype(np.uint8)
    out = fg.copy()
    out.putalpha(Image.fromarray(a2, "L"))
    gm = _get_ground_mask(fg)
    if gm is not None:
        gm2 = np.where(a2 >= 128, np.asarray(gm), 0).astype(np.uint8)
        out = _with_ground_mask(out, Image.fromarray(gm2, "L"))
    return out


def wrap_in_badge(fg: Image.Image, rng: random.Random, bg01: np.ndarray) -> Image.Image:
    """Enclose the art in a solid plate (rounded rect or ellipse), contrast-guarded vs ground.

    GT alpha = the whole plate silhouette, so the ground-colored counters between art and plate
    edge must be KEPT — the badge/card 'keep the enclosed region' case the pool never had.
    """
    from PIL import ImageDraw

    pad = round(max(fg.size) * rng.uniform(0.10, 0.22))
    W, H = fg.width + 2 * pad, fg.height + 2 * pad
    candidates = [(255, 255, 255), (0, 0, 0), tuple(rng.randint(0, 255) for _ in range(3))]
    if rng.random() < 0.3:
        candidates.reverse()
    color = next((c for c in candidates
                  if np.linalg.norm(np.array(c, np.float32) / 255.0 - bg01) / np.sqrt(3.0) >= 0.22),
                 candidates[0])
    plate = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(plate)
    if rng.random() < 0.5:
        d.rounded_rectangle([0, 0, W - 1, H - 1], radius=round(min(W, H) * 0.12),
                            fill=color + (255,))
    else:
        d.ellipse([0, 0, W - 1, H - 1], fill=color + (255,))
    plate.alpha_composite(fg, (pad, pad))
    return _with_ground_mask(plate, _pad_ground_mask(fg, (W, H), (pad, pad)))


def wrap_in_scene_block(fg: Image.Image, rng: random.Random, bg01: np.ndarray) -> Image.Image:
    """Set the art on a hard-edged rectangular scene (a photo/poster block); GT keeps the block.

    The block is a low-frequency cloud field in two or three colours with patches that run
    within the keyer's tolerance of the ground — deliberately at the block's edge too — and a
    sprinkle of bright speckles. A bordered scene whose interior touches the ground colour is
    the class where keying the outer ground bites into the block; the rule is the same as for
    badges and pockets: everything bounded by ink is kept, so the alpha is the whole rectangle.
    """
    pad = round(max(fg.size) * rng.uniform(0.15, 0.35))
    W, H = fg.width + 2 * pad, fg.height + 2 * pad
    ground = np.asarray(bg01, np.float32)
    # two or three cloud colours; one of them is a near-ground tone so the interior meets the
    # ground somewhere, the others must contrast with it
    def far_color() -> np.ndarray:
        for _ in range(20):
            c = np.array([rng.random() for _ in range(3)], np.float32)
            if np.linalg.norm(c - ground) / np.sqrt(3.0) >= 0.25:
                return c
        return 1.0 - ground
    near = np.clip(ground + np.array([rng.uniform(-0.04, 0.04) for _ in range(3)], np.float32), 0, 1)
    colors = [far_color(), far_color() if rng.random() < 0.6 else near, near]
    rng.shuffle(colors)
    fields = [_low_freq_shading(H, W, 1.0, rng)[..., 0] for _ in colors]
    stack = np.stack(fields, 0)
    stack = stack - stack.min(axis=0, keepdims=True)
    weights = stack / (stack.sum(axis=0, keepdims=True) + 1e-6)
    scene = sum(weights[i][..., None] * colors[i][None, None, :] for i in range(len(colors)))
    # a band along one or two edges pulled toward the ground: the bite class
    band = np.zeros((H, W), np.float32)
    bw = max(2, round(min(W, H) * rng.uniform(0.04, 0.12)))
    for side in rng.sample(("top", "bottom", "left", "right"), rng.randint(1, 2)):
        if side == "top":
            band[:bw, :] = 1.0
        elif side == "bottom":
            band[-bw:, :] = 1.0
        elif side == "left":
            band[:, :bw] = 1.0
        else:
            band[:, -bw:] = 1.0
    band = band * _low_freq_shading(H, W, 1.0, rng)[..., 0].clip(0, 1)
    scene = scene * (1 - band[..., None]) + near[None, None, :] * band[..., None]
    rgb = (np.clip(scene, 0, 1) * 255).round().astype(np.uint8)
    # Mark near-ground scene regions (including edge-reaching bands) with a smooth weight so
    # they inherit the exact drifted exterior ground tint instead of leaking nominal-bg cues.
    d_scene = np.linalg.norm(scene - ground[None, None, :], axis=-1) / np.sqrt(3.0)
    scene_gm = np.clip((0.09 - d_scene) / 0.05, 0.0, 1.0)
    # bright speckles (stars / grain) so the block reads as a photo, not a flat plate
    n_spk = rng.randint(0, max(1, W * H // 4000))
    nr = _np_rng(rng)
    ys = nr.integers(0, H, size=n_spk)
    xs = nr.integers(0, W, size=n_spk)
    rgb[ys, xs] = 255 if rng.random() < 0.7 else rng.randint(160, 255)
    scene_gm[ys, xs] = 0.0
    block = Image.fromarray(np.dstack([rgb, np.full((H, W), 255, np.uint8)]), "RGBA")
    block.alpha_composite(fg, (pad, pad))
    # Preserve fg's own ground mask over opaque fg pixels; keep scene_gm everywhere else.
    fg_a_pad = np.zeros((H, W), dtype=np.uint8)
    fg_a_pad[pad : pad + fg.height, pad : pad + fg.width] = np.asarray(fg.getchannel("A"), np.uint8)
    fg_gm_im = _pad_ground_mask(fg, (W, H), (pad, pad))
    fg_gm_arr = np.asarray(fg_gm_im, np.uint8) if fg_gm_im is not None else np.zeros((H, W), dtype=np.uint8)
    combined_gm = np.where(fg_a_pad >= 128, fg_gm_arr, (scene_gm * 255.0).round().astype(np.uint8))
    return _with_ground_mask(block, Image.fromarray(combined_gm, "L"))


def _block_glyph(rng: random.Random, h: int) -> Image.Image:
    """One blocky letterform mask: a few bars, sometimes a counter-bearing frame."""
    w = round(h * rng.uniform(0.55, 0.85))
    m = Image.new("L", (w, h), 0)
    from PIL import ImageDraw

    d = ImageDraw.Draw(m)
    t = max(3, round(h * rng.uniform(0.16, 0.26)))  # stroke thickness
    if rng.random() < 0.35:
        # frame glyph (O/B/D-like): encloses a counter the GT drops, like a real letter
        d.rectangle([0, 0, w - 1, h - 1], outline=255, width=t)
    else:
        # bar glyph (H/I/L/T/E-like)
        d.rectangle([0, 0, t, h - 1], fill=255)
        if rng.random() < 0.7:
            d.rectangle([w - 1 - t, 0, w - 1, h - 1], fill=255)
        for yfrac in rng.sample([0.0, 0.45, 1.0], k=rng.randint(1, 2)):
            y = round(yfrac * (h - 1 - t))
            d.rectangle([0, y, w - 1, y + t], fill=255)
    return m


def make_inline_lettering(rng: random.Random, bg01: np.ndarray, near_fill_prob: float = 0.5) -> Image.Image:
    """Collegiate lettering whose inline stroke is EXACTLY the ground color.

    Structure per word: colored glyph fill -> ground-colored inline band -> colored keyline.
    GT alpha keeps the outer silhouette with its inline band; a glyph counter is fabric, like
    any gap between separate elements — only ground inside a continuous artwork region (an
    inline, a pocket, a plate interior) is ink. The inline is learnable despite matching the ground because it is
    sandwiched between two ink strokes: both boundaries are observable (unlike a ring
    dissolving into open ground). The model split these bands patchily instead of
    keeping them.
    """
    h = rng.randint(48, 96)
    gap = max(2, h // 10)
    glyphs = [_block_glyph(rng, h) for _ in range(rng.randint(3, 7))]
    W = sum(g.width for g in glyphs) + gap * (len(glyphs) + 1)
    word = Image.new("L", (W, h + 2 * gap), 0)
    x = gap
    for g in glyphs:
        word.paste(g, (x, gap), g)
        x += g.width + gap
    k1 = rng.choice([4, 6, 8])    # inline width — survives the canvas-fit downscale
    k2 = rng.choice([4, 6])       # keyline width
    pad = k1 + k2 + 2
    m0 = Image.new("L", (word.width + 2 * pad, word.height + 2 * pad), 0)
    m0.paste(word, (pad, pad))
    m1 = m0.filter(ImageFilter.MaxFilter(2 * k1 + 1))
    m2 = m1.filter(ImageFilter.MaxFilter(2 * k2 + 1))
    a0, a1, a2 = (np.asarray(m, np.float32) / 255.0 > 0.5 for m in (m0, m1, m2))

    def _contrast(cands: list[tuple[int, int, int]]) -> tuple[int, int, int]:
        # every candidate can sit within tolerance of a dark or mid ground: fall back to the
        # ground's complement rather than raising out of the pool build
        fallback = tuple(int(round((1.0 - v) * 255)) for v in bg01)
        return next((c for c in cands
                     if np.linalg.norm(np.array(c, np.float32) / 255.0 - bg01) / np.sqrt(3.0) >= 0.22),
                    fallback)

    if rng.random() < near_fill_prob:
        # a fill within a hair of the ground: the inline is then bounded by low contrast on one
        # side and the keyline on the other — retry so clamping at #ffffff/#000000 never drops
        # separation to zero
        fill = None
        for _ in range(32):
            off = np.array([rng.uniform(-1, 1) for _ in range(3)], np.float32)
            off = off / (np.linalg.norm(off) + 1e-6) * rng.uniform(0.07, 0.20) * np.sqrt(3.0)
            cand = np.clip(bg01 + off, 0, 1)
            if 0.06 <= np.linalg.norm(cand - bg01) / np.sqrt(3.0) <= 0.22:
                fill = tuple(int(round(v * 255)) for v in cand)
                break
        if fill is None:
            step = np.where(bg01 > 0.5, -0.14, 0.14)
            fill = tuple(int(round(v * 255)) for v in np.clip(bg01 + step, 0, 1))
    else:
        fill = _contrast([tuple(rng.randint(0, 255) for _ in range(3)), (20, 60, 90), (0, 0, 0)])
    keyline = _contrast([tuple(rng.randint(0, 255) for _ in range(3)), (200, 160, 40), (0, 0, 0)])
    ground = tuple(int(round(v * 255)) for v in bg01)
    rgb = np.zeros((*a0.shape, 3), np.uint8)
    rgb[a2 & ~a1] = keyline
    rgb[a1 & ~a0] = ground
    rgb[a0] = fill
    # a counter renders as ground and stays fabric; the dilations already close the small ones
    alpha = a2
    out = Image.fromarray(rgb, "RGB").convert("RGBA")
    out.putalpha(Image.fromarray((alpha * 255).astype(np.uint8), "L"))
    gmask = Image.fromarray(((a1 & ~a0) * 255).astype(np.uint8), "L")
    return _with_ground_mask(out, gmask)


def add_interior_pocket(fg: Image.Image, rng: random.Random, bg01: np.ndarray) -> Image.Image:
    """Paint 1-2 ground-colored pockets deep INSIDE the art; GT keeps them (they are ink).

    Uses an exact Euclidean distance transform so pocket circles and triangles are guaranteed
    to remain strictly interior with >=margin clearance even along diagonal artwork edges.
    """
    from PIL import ImageDraw

    a = np.asarray(fg.getchannel("A"), np.float32) / 255.0 > 0.9
    m = min(fg.size)
    r = rng.randint(max(3, m // 30), max(5, m // 14))
    margin = max(4, m // 32)
    # Triangle vertices sit at (cx +/- r, cy + r), radius sqrt(2)*r from (cx, cy).
    clearance = float(np.ceil(np.sqrt(2.0) * r)) + margin
    # Pad with exterior zeros so canvas boundaries are treated as exterior edges (never
    # painting an "interior" pocket touching the edge of a full-height/full-width foreground).
    a_pad = np.pad(a, 1, mode="constant", constant_values=False)
    core = ndimage.distance_transform_edt(a_pad)[1:-1, 1:-1] >= clearance
    ys, xs = np.where(core)
    if ys.size < 64:
        return fg
    out = fg.copy()
    d = ImageDraw.Draw(out)
    prev_gm = _get_ground_mask(fg)
    gmask = prev_gm.copy() if prev_gm is not None else Image.new("L", fg.size, 0)
    dg = ImageDraw.Draw(gmask)
    ground = tuple(int(round(v * 255)) for v in bg01)
    for _ in range(rng.randint(1, 2)):
        i = rng.randrange(ys.size)
        cy, cx = int(ys[i]), int(xs[i])
        if rng.random() < 0.5:
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=ground + (255,))
            dg.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
        else:
            pts = [(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)]
            d.polygon(pts, fill=ground + (255,))
            dg.polygon(pts, fill=255)
    orig_a = fg.getchannel("A")
    out.putalpha(orig_a)
    gm_arr = np.where(np.asarray(orig_a) >= 128, np.asarray(gmask), 0).astype(np.uint8)
    out = _with_ground_mask(out, Image.fromarray(gm_arr, "L"))
    out.info["pocket_added"] = True
    return out


def dominant_color_hex(fg: Image.Image) -> str:
    small = fg.copy()
    small.thumbnail((64, 64))
    arr = np.asarray(small, np.float32)
    opaque = arr[:, :, 3] > 128
    if opaque.sum() < 10:
        return "#808080"
    med = np.median(arr[opaque][:, :3], axis=0).round().astype(int)
    return "#%02x%02x%02x" % tuple(med)


def _jpeg(img: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _apply_layer_ground(
    placed: Image.Image,
    gm_placed: Image.Image | None,
    ground_patch_u8: np.ndarray,
    base: np.ndarray,
    *,
    match_unmarked_interior: bool,
) -> Image.Image:
    """Apply drifted/shaded ground to ground-colored regions of ONE layer BEFORE compositing.

    Uses a smooth blend weight and additive drift shift so exact ground-colored regions
    (pockets, inlines) match ``ground_patch_u8`` while smooth ramps and scene clouds shift
    continuously without hard threshold banding.
    """
    arr = np.asarray(placed).copy()
    w = np.zeros(arr.shape[:2], dtype=np.float32)
    if gm_placed is not None:
        w = np.maximum(w, np.asarray(gm_placed, dtype=np.float32) / 255.0)
    if match_unmarked_interior:
        opaque = arr[:, :, 3] >= 230
        rgb01 = arr[:, :, :3].astype(np.float32) / 255.0
        d_base = np.linalg.norm(rgb01 - base[None, None, :], axis=-1) / np.sqrt(3.0)
        non_ground = opaque & (d_base >= 0.08)
        if non_ground.any():
            enclosed = ndimage.binary_fill_holes(non_ground) & ~non_ground
            w_unmarked = np.clip((0.06 - d_base) / 0.04, 0.0, 1.0)
            w = np.maximum(w, np.where(enclosed & opaque, w_unmarked, 0.0).astype(np.float32))
    if not (w > 0.0).any():
        return placed
    rgb_f = arr[:, :, :3].astype(np.float32) / 255.0
    patch_f = ground_patch_u8.astype(np.float32) / 255.0
    delta = patch_f - base[None, None, :]
    shifted = np.clip(rgb_f + w[:, :, None] * delta, 0.0, 1.0)
    arr[:, :, :3] = (shifted * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def _nudge_collision_hex(base: np.ndarray, rng: random.Random) -> str:
    """Pick a ground hex near ``base`` with guaranteed non-zero separation even at #000/#fff."""
    for _ in range(32):
        off = np.array([rng.uniform(-1, 1) for _ in range(3)], np.float32)
        off = off / (np.linalg.norm(off) + 1e-6) * rng.uniform(0.03, 0.08)
        cand = np.clip(base + off, 0, 1)
        if float(np.linalg.norm(cand - base)) >= 0.03:
            return "#%02x%02x%02x" % tuple((cand * 255).round().astype(int))
    step = np.where(base > 0.5, -0.05, 0.05)
    cand = np.clip(base + step, 0, 1)
    return "#%02x%02x%02x" % tuple((cand * 255).round().astype(int))


def compose_sample(
    fgs: list[Image.Image],
    bg_hex: str,
    cfg: DriftConfig,
    rng: random.Random,
    *,
    n_elements: int | None = None,
    match_unmarked_interior: bool = True,
) -> tuple[Image.Image, Image.Image, int]:
    ss, w, h = 2, cfg.max_side, cfg.max_side
    cw, ch = w * ss, h * ss
    art = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    if n_elements is not None:
        n = min(n_elements, len(fgs))
    elif rng.random() < cfg.dense_prob and len(fgs) >= 3:
        n = rng.randint(3, min(cfg.dense_max, len(fgs)))
    else:
        n = 1 + (1 if rng.random() < cfg.multi_element_prob and len(fgs) > 1 else 0)

    # Sample element placement geometry first (preserving rng call order), then compute the
    # drifted ground field and apply it to each layer before Porter-Duff alpha compositing.
    placements: list[tuple[Image.Image, Image.Image | None, int, int]] = []
    for fg in fgs[:n]:
        new_sz = _fit_size(fg.size, (cw, ch), rng)
        placed = fg.resize(new_sz, Image.LANCZOS)
        gm = _get_ground_mask(fg)
        gm_placed = gm.resize(new_sz, Image.NEAREST) if gm is not None else None
        if rng.random() < 0.5:
            angle = rng.uniform(-8, 8)
            placed = placed.rotate(angle, expand=True, resample=Image.BICUBIC)
            if gm_placed is not None:
                gm_placed = gm_placed.rotate(angle, expand=True, resample=Image.NEAREST)
        ox = rng.randint(0, max(0, cw - placed.width))
        oy = rng.randint(0, max(0, ch - placed.height))
        placements.append((placed, gm_placed, ox, oy))

    base = hex_to_rgb01(bg_hex)
    drift = np.array([rng.uniform(-1, 1) for _ in range(3)], np.float32)
    drift = drift / (np.linalg.norm(drift) + 1e-6) * rng.uniform(0.0, cfg.max_tint_drift)
    ground_flat = np.clip(base + drift, 0, 1)[None, None, :]
    shade_ss = _low_freq_shading(ch, cw, cfg.shade_strength, rng)
    ground_ss = np.clip(ground_flat * shade_ss, 0, 1)
    ground_ss = np.broadcast_to(ground_ss, (ch, cw, 3)).copy()
    ground_ss_u8 = (ground_ss * 255).round().astype(np.uint8)

    for placed, gm_placed, ox, oy in placements:
        ph, pw = placed.height, placed.width
        x1, y1 = min(cw, ox + pw), min(ch, oy + ph)
        if x1 <= ox or y1 <= oy:
            continue
        if (x1 - ox) < pw or (y1 - oy) < ph:
            placed = placed.crop((0, 0, x1 - ox, y1 - oy))
            if gm_placed is not None:
                gm_placed = gm_placed.crop((0, 0, x1 - ox, y1 - oy))
        patch_u8 = ground_ss_u8[oy:y1, ox:x1]
        placed = _apply_layer_ground(
            placed, gm_placed, patch_u8, base, match_unmarked_interior=match_unmarked_interior
        )
        art.alpha_composite(placed, (ox, oy))

    art_np = np.asarray(art.resize((w, h), Image.LANCZOS), np.float32) / 255.0
    fg_rgb, fg_a = art_np[:, :, :3], art_np[:, :, 3:4]
    ground = ground_ss.reshape(h, ss, w, ss, 3).mean(axis=(1, 3))
    if rng.random() < cfg.shadow_prob:
        off = rng.randint(2, 8)
        sh = np.asarray(
            Image.fromarray((fg_a[:, :, 0] * 255).astype(np.uint8)).filter(
                ImageFilter.GaussianBlur(rng.uniform(3, 9))
            ),
            np.float32,
        ) / 255.0
        shifted = np.zeros_like(sh)
        shifted[off:, off:] = sh[:-off, :-off]
        ground *= (1.0 - 0.35 * shifted[:, :, None])

    noise = _np_rng(rng).normal(0.0, cfg.noise_sigma, (h, w, 3)).astype(np.float32)
    comp = np.clip(fg_rgb * fg_a + ground * (1 - fg_a) + noise, 0, 1)
    inp = Image.fromarray((comp * 255).round().astype(np.uint8), "RGB")
    if rng.random() < 0.4:
        inp = inp.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.0)))
    inp = _jpeg(inp, rng.randint(*cfg.jpeg_quality))

    alpha = Image.fromarray(np.where(fg_a[:, :, 0] >= 0.5, 255, 0).astype(np.uint8), "L")
    return inp, alpha, n


def load_foreground(path: Path, max_side: int) -> Image.Image | None:
    try:
        with Image.open(path) as opened:
            im = opened.convert("RGBA")
    except Exception:
        return None
    frac = float((np.asarray(im.getchannel("A")) > 16).mean())
    if not (0.02 <= frac <= 0.95):
        return None
    if max(im.size) > max_side * 2:
        s = max_side * 2 / max(im.size)
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    return im


def _check_safe_out_dir(out_dir: Path, fg_dir: Path, fgs: list[Path]) -> Path:
    """Validate out_dir is not a symlink, never overlaps fg_dir/sources, and is empty or owned."""
    if out_dir.is_symlink():
        raise ValueError(f"refusing to write composites into symlinked out_dir: {out_dir}")
    fg_res = fg_dir.resolve()
    out_res = out_dir.resolve()
    if out_res.is_symlink():
        raise ValueError(f"refusing to write composites into symlinked target: {out_res}")
    if out_res == fg_res or out_res in fg_res.parents or fg_res in out_res.parents:
        raise ValueError(f"out_dir {out_dir} overlaps foreground source dir {fg_dir}")
    for fp in fgs:
        fp_res = fp.resolve()
        if fp_res == out_res or out_res in fp_res.parents:
            raise ValueError(f"foreground source {fp} resolves inside out_dir {out_dir}")
    # Check ownership on the RESOLVED target path (not just literal out_dir, which can return
    # False for `missing/../existing_unowned` on Linux before resolving to `existing_unowned`).
    for candidate in (out_res, out_dir):
        if not candidate.exists():
            continue
        if not stat.S_ISDIR(os.lstat(candidate).st_mode):
            raise ValueError(f"out_dir exists and is not a directory: {candidate}")
        if any(candidate.iterdir()):
            marker = candidate / SYNTH_MARKER
            if marker.is_symlink():
                raise ValueError(f"refusing to trust symlink marker: {marker}")
            try:
                mst = os.lstat(marker)
            except OSError as exc:
                raise ValueError(
                    f"refusing to overwrite non-empty unowned directory {candidate} (missing {SYNTH_MARKER})"
                ) from exc
            if not stat.S_ISREG(mst.st_mode) or marker.read_text(encoding="utf-8") != _SYNTH_MARKER_BODY:
                raise ValueError(f"refusing to overwrite directory with invalid marker: {marker}")
    return out_res


def build(fg_dir: Path, out_dir: Path, n_samples: int, seed: int, max_side: int = 512) -> int:
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    cfg = DriftConfig(max_side=max_side)
    rng = random.Random(seed)
    fgs = sorted(fg_dir.rglob("*.png"))
    if not fgs:
        raise SystemExit(f"no PNG foregrounds under {fg_dir}")

    out_res = _check_safe_out_dir(out_dir, fg_dir, fgs)
    out_res.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{out_res.name}_build_", dir=out_res.parent))
    try:
        (tmp_dir / "input").mkdir(parents=True, exist_ok=True)
        (tmp_dir / "alpha").mkdir(parents=True, exist_ok=True)
        written, attempts = 0, 0
        with (tmp_dir / "manifest.jsonl").open("w") as manifest:
            while written < n_samples and attempts < n_samples * 20:
                attempts += 1
                if rng.random() < cfg.dense_prob:
                    target_n = rng.randint(3, cfg.dense_max)
                else:
                    target_n = 1 + (1 if rng.random() < cfg.multi_element_prob else 0)
                picks: list[tuple[Image.Image, str]] = []
                for _ in range(target_n * 2):
                    if len(picks) >= target_n:
                        break
                    src_path = rng.choice(fgs)
                    fg = load_foreground(src_path, cfg.max_side)
                    if fg is not None:
                        # Record canonical resolved filename so staging aliases don't hide source identity.
                        picks.append((fg, src_path.resolve().name))
                if not picks:
                    continue
                # Ground first, from the RAW art (a ring would pollute the dominant color), then
                # ops with colors guaranteed to contrast with that ground.
                collision = rng.random() < cfg.collision_prob
                if collision:
                    base = hex_to_rgb01(dominant_color_hex(picks[0][0]))
                    bg_hex = _nudge_collision_hex(base, rng)
                    sample_cfg = replace(cfg, max_tint_drift=cfg.collision_drift)
                else:
                    bg_hex = sample_base_hex(rng)
                    sample_cfg = cfg
                bg01 = hex_to_rgb01(bg_hex)
                ops: list[str] = []
                inline_idx: int | None = None
                if rng.random() < cfg.inline_prob:
                    inline = make_inline_lettering(rng, bg01, cfg.inline_near_fill_prob)
                    if collision:
                        if len(picks) > 1:
                            inline_idx = len(picks) - 1
                            picks[inline_idx] = (inline, "<inline>")
                        else:
                            inline_idx = len(picks)
                            picks.append((inline, "<inline>"))
                    else:
                        inline_idx = 0
                        picks[0] = (inline, "<inline>")
                    ops.append("inline")

                processed: list[Image.Image] = []
                sources: list[str] = []
                for idx, (p, name) in enumerate(picks):
                    el_ops: list[str] = []
                    # Never distress the synthetic inline element so its bands stay intact.
                    if idx != inline_idx and rng.random() < cfg.distress_prob:
                        p = add_distress(p, rng)
                        el_ops.append("distress")
                    if idx != inline_idx and rng.random() < cfg.pocket_prob:
                        p = add_interior_pocket(p, rng, bg01)
                        if p.info.get("pocket_added"):
                            el_ops.append("pocket")
                    roll = rng.random()
                    if roll < cfg.scene_prob:
                        p = wrap_in_scene_block(p, rng, bg01)
                        el_ops.append("scene")
                    elif roll < cfg.scene_prob + cfg.badge_prob:
                        p = wrap_in_badge(p, rng, bg01)
                        el_ops.append("badge")
                    elif roll < cfg.scene_prob + cfg.badge_prob + cfg.outline_prob:
                        p = add_outline(p, rng, bg01)
                        el_ops.append("outline")
                    # Drop elements whose alpha completely vanished (e.g. heavy distress on thin art).
                    if int((np.asarray(p.getchannel("A")) >= 128).sum()) < 16:
                        continue
                    processed.append(p)
                    sources.append(name)
                    ops.extend(el_ops)
                if not processed:
                    continue

                inp, alpha, n = compose_sample(
                    processed,
                    bg_hex,
                    sample_cfg,
                    rng,
                    n_elements=len(processed),
                    match_unmarked_interior=not collision,
                )
                alpha_u8 = np.asarray(alpha)
                fg_m = alpha_u8 >= 128
                fg_frac = float(fg_m.mean())
                if not (0.005 <= fg_frac <= 0.98):
                    continue
                if collision:
                    # Verify realized visual separation against the LOCAL background ring around
                    # the foreground AFTER drift, clipping, shading, blur & JPEG so invisible
                    # collision artwork is never emitted with positive supervision.
                    inp_f = np.asarray(inp, np.float32) / 255.0
                    ring_bg = ndimage.binary_dilation(fg_m, iterations=6) & ~ndimage.binary_dilation(fg_m, iterations=2)
                    bg_ref_mask = ring_bg if int(ring_bg.sum()) >= 32 else ~fg_m
                    local_bg_med = np.median(inp_f[bg_ref_mask], axis=0)
                    fg_dists = np.linalg.norm(inp_f[fg_m] - local_bg_med[None, :], axis=-1) / np.sqrt(3.0)
                    if float(np.median(fg_dists)) < 0.02 or float((fg_dists >= 0.015).mean()) < 0.70:
                        continue
                sid = f"{written:07d}"
                inp.save(tmp_dir / "input" / f"{sid}.png")
                alpha.save(tmp_dir / "alpha" / f"{sid}.png")
                manifest.write(json.dumps({
                    "id": sid,
                    "input": f"input/{sid}.png",
                    "alpha": f"alpha/{sid}.png",
                    "bg_hex": bg_hex,
                    "n_elements": n,
                    "collision": collision,
                    "ops": ops,
                    "sources": sources,
                    "fg_frac": round(fg_frac, 4),
                }) + "\n")
                written += 1
        if written < n_samples:
            raise RuntimeError(f"only built {written}/{n_samples} valid composites after {attempts} attempts")
        fd = os.open(tmp_dir / SYNTH_MARKER, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
        with os.fdopen(fd, "w", encoding="utf-8") as mfp:
            mfp.write(_SYNTH_MARKER_BODY)
        os.chmod(tmp_dir, 0o755)
        # Re-verify destination ownership immediately before swapping.
        _check_safe_out_dir(out_dir, fg_dir, fgs)
        backup = None
        if out_res.exists():
            backup = Path(tempfile.mkdtemp(prefix=f".{out_res.name}_old_", dir=out_res.parent))
            backup.rmdir()
            out_res.rename(backup)
        try:
            tmp_dir.rename(out_res)
        except BaseException:
            if backup is not None and backup.exists() and not out_res.exists():
                backup.rename(out_res)
            raise
        if backup is not None and backup.exists():
            shutil.rmtree(backup)
        return written
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fg-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-side", type=int, default=512)
    args = p.parse_args()
    n = build(args.fg_dir, args.out_dir, args.n, args.seed, args.max_side)
    print(f"wrote {n} samples to {args.out_dir}")


if __name__ == "__main__":
    main()
