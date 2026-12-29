"""Upstream gate: knockout, full-bleed, or reject?

Run this *before* the matting model. It sorts an incoming image into one of three verdicts:

  knockout    art on a removable garment-color ground -> call the knockout model
  full_bleed  design owns the canvas edge-to-edge with no removable ground -> print as-is, no model
  reject      a garment mockup (a photo of a design ON a shirt), not a flat design -> drop or review

Two axes, not three peers. First: is this a flat design or a mockup photo (reject)? Then, given a
design: is there a removable ground (knockout) or not (full_bleed)? `ground_frac` is the primary
discriminator — full_bleed *requires* little removable ground, so a die-cut subject that reaches
the frame on a large removable ground is still a knockout. When unsure, default to knockout: the
damaging error is printing a knockout's garment-color background as a solid block, so full_bleed
and reject each demand positive evidence.

The strongest signal is not in the image — it's the **product/placement type**. If the pipeline
knows the order is all-over-print, never knock out; a standard DTG placement almost always does.
Pass `product_is_aop` when you have it; this module is the fallback. Reject needs three fabric cues
to co-fire (texture + monochrome + photographic) so busy digital art is not mistaken for a garment.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from .metrics import hex_to_rgb01

# Border uniform below this std => a solid ground is present (a background to remove).
BORDER_UNIFORM_STD = 0.05
# More than this fraction of the border band being artwork => the design bleeds to the edges.
EDGE_COVER_FULLBLEED = 0.12
# Full-bleed requires removable ground below this fraction. Above it there IS a background to
# remove, so the design routes knockout however its art meets the edges (a die-cut subject that
# reaches the frame is still a knockout). Validated separator on real designs: genuine full-bleed
# clusters near 0.04, edge-touching knockouts near 0.47.
GROUND_FRAC_FULLBLEED = 0.15
# A garment mockup (a photo of a design ON a shirt) is caught only when ALL THREE fabric cues
# co-fire in the corners: high-freq weave texture, a plain *colored-fabric* saturation band, and
# soft photographic shading. The saturation BAND is the key: a design on pure black or white has
# ~0 corner saturation, so an upper-only bound wrongly caught dark ornate art; a real colored
# garment (navy, olive, sage) sits in a mid band. White/black-garment mockups fall through to
# knockout — safe, the downstream gate handles them.
FABRIC_TEXTURE = 2.0        # native-res corner high-freq energy (weave)
FABRIC_SAT_MIN = 0.04       # below this = a design's own black/white ground, not colored fabric
FABRIC_SAT_MAX = 0.15       # above this = saturated art, not a plain garment
FABRIC_PHOTO_MIN = 0.45     # soft-gradient fraction above this = photographic, not flat art

# Common chroma-key knockout backdrops (green/blue screen, magenta). A design die-cut on one of
# these reaches the edges but is still a knockout, not full-bleed.
CHROMA_KEYS = [(0, 177, 64), (0, 255, 0), (0, 71, 187), (0, 0, 255), (255, 0, 255)]
CHROMA_TOL = 0.22
# Matches production's drift-aware ground selector (model_knockout._DRIFT_RADIUS): observed
# border color is trusted as a drifted ground only when within this distance of known_bg_hex.
DRIFT_RADIUS = 0.20


@dataclass
class RouteDecision:
    """One routing decision: verdict, confidence, reason, and the measured signals."""

    verdict: str          # "knockout" | "full_bleed" | "reject"
    confidence: float     # 0..1
    reason: str
    signals: dict

    @property
    def remove(self) -> bool:
        """Backward-compatible: True only for a clean knockout."""
        return self.verdict == "knockout"


def _hex_to_rgb01(h: str) -> np.ndarray:
    return hex_to_rgb01(h)


def corner_texture(im: Image.Image, frac: float = 0.14) -> float:
    """Median high-frequency energy across the 4 corner patches, at NATIVE resolution.

    Flat/digital backgrounds score ~0; knit-fabric corners score clearly higher. Measured on the
    full-res image on purpose — downsampling blurs the weave away.
    """
    g = im.convert("L")
    w, h = g.size
    cw, ch = max(8, int(w * frac)), max(8, int(h * frac))
    boxes = [(0, 0, cw, ch), (w - cw, 0, w, ch), (0, h - ch, cw, h), (w - cw, h - ch, w, h)]
    vals = []
    for b in boxes:
        c = g.crop(b)
        hp = np.asarray(c, np.float32) - np.asarray(c.filter(ImageFilter.BoxBlur(3)), np.float32)
        vals.append(float(hp.std()))
    return float(np.median(vals))


def _mockup_signals(im: Image.Image, frac: float = 0.14) -> tuple[float, float]:
    """(corner_saturation, photo_score): the two cues that separate a fabric photo from art.

    Corner saturation ~0 on a plain (gray/white/black) garment; high on colorful art. photo_score
    is the fraction of the image with soft photographic shading — high on a photo, low on flat art.
    """
    a = np.asarray(im.convert("RGB"), np.float32) / 255.0
    h, w = a.shape[:2]
    cw, ch = max(8, int(w * frac)), max(8, int(h * frac))
    corners = [a[:ch, :cw], a[:ch, w - cw:], a[h - ch:, :cw], a[h - ch:, w - cw:]]
    sat = float(np.median([(c.max(2) - c.min(2)).mean() for c in corners]))
    lum = a @ np.array([0.299, 0.587, 0.114], np.float32)
    gy, gx = np.gradient(lum)
    g = np.hypot(gx, gy)
    photo = float(((g > 0.004) & (g < 0.05)).mean())
    return sat, photo


def _is_chroma(rgb01: np.ndarray) -> bool:
    return any(
        float(np.linalg.norm(rgb01 - np.array(c, np.float32) / 255.0)) < CHROMA_TOL
        for c in CHROMA_KEYS
    )


def _chroma_ring_stats(pixels: np.ndarray) -> tuple[float, float]:
    """Return (max_chroma_support, matching_pixel_std) across CHROMA_KEYS."""
    best_frac = 0.0
    best_std = 1.0
    for c in CHROMA_KEYS:
        key = np.array(c, np.float32) / 255.0
        m = np.linalg.norm(pixels - key[None, :], axis=-1) < CHROMA_TOL
        frac = float(m.mean())
        if frac > best_frac:
            best_frac = frac
            best_std = float(pixels[m].std(0).mean()) if m.any() else 1.0
    return best_frac, best_std


def should_remove_background(
    image: Image.Image | str | Path,
    known_bg_hex: str | None = None,
    product_is_aop: bool | None = None,
    size: int = 256,
) -> RouteDecision:
    """Route an image to knockout / full_bleed / reject.

    `product_is_aop=True` always routes `full_bleed`; `product_is_aop=False` shortcuts to
    `knockout` only when `known_bg_hex` is omitted (pass `known_bg_hex` to keep geometry and
    mockup checks active). Geometry (border uniformity, edge coverage) is measured on a
    `size`-px thumbnail, while fabric texture is measured on the full-res image.
    """
    if product_is_aop is True:
        return RouteDecision("full_bleed", 1.0, "product is all-over-print", {})
    if product_is_aop is False and known_bg_hex is None:
        # Trusts the caller outright — skips mockup detection. Pass known_bg_hex as well if the
        # input might be a garment photo rather than a flat design.
        return RouteDecision("knockout", 1.0, "product is a standard placement", {})

    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            im = opened.convert("RGB")
    else:
        im = image.convert("RGB")
    tex = corner_texture(im)  # native resolution — before any downsample
    r = np.asarray(im.resize((size, size)), np.float32) / 255.0

    b = 4
    ring = np.concatenate(
        [r[:b].reshape(-1, 3), r[-b:].reshape(-1, 3), r[:, :b].reshape(-1, 3), r[:, -b:].reshape(-1, 3)]
    )
    b2 = 2
    ring2 = np.concatenate(
        [r[:b2].reshape(-1, 3), r[-b2:].reshape(-1, 3), r[:, :b2].reshape(-1, 3), r[:, -b2:].reshape(-1, 3)]
    )
    border_rgb = np.median(ring, 0)
    border_std = float(ring.std(0).mean())
    border_support = float((np.linalg.norm(ring - border_rgb[None, :], axis=-1) / np.sqrt(3.0) < 0.06).mean())

    known_rgb = hex_to_rgb01(known_bg_hex) if known_bg_hex is not None else None
    border_drift = (
        float(np.linalg.norm(border_rgb - known_rgb) / np.sqrt(3.0))
        if known_rgb is not None
        else 0.0
    )
    # Match production's drift rule: observed border_rgb is authorized as a drifted ground only
    # when known_bg_hex is omitted OR border_rgb stays within DRIFT_RADIUS of known_rgb.
    # Retaining known_ground alongside authorized obs_ground prevents decorative colored edge
    # strokes from hiding a large requested ground, and prevents edge-to-edge dark posters on
    # light garments from hijacking ref and flipping full_bleed -> knockout.
    obs_ground = (np.linalg.norm(r - border_rgb[None, None], axis=-1) / np.sqrt(3.0)) < 0.10
    if known_rgb is None:
        border_authorized = True
        ground = obs_ground
    else:
        known_ground = (np.linalg.norm(r - known_rgb[None, None], axis=-1) / np.sqrt(3.0)) < 0.10
        border_authorized = border_drift < DRIFT_RADIUS
        ground = (known_ground | obs_ground) if border_authorized else known_ground
    ground_frac = float(ground.mean())

    band = np.zeros((size, size), bool)
    m = max(4, size // 16)
    band[:m] = band[-m:] = band[:, :m] = band[:, -m:] = True
    edge_cover = float((~ground)[band].mean())

    chroma4, chroma4_std = _chroma_ring_stats(ring)
    chroma2, chroma2_std = _chroma_ring_stats(ring2)
    is_chroma_backdrop = (
        (chroma4 >= 0.70 and chroma4_std < 0.08)
        or (chroma2 >= 0.85 and chroma2_std < 0.08)
    )

    signals = dict(
        corner_texture=round(tex, 2),
        border_std=round(border_std, 3),
        border_support=round(border_support, 3),
        edge_cover=round(edge_cover, 3),
        ground_frac=round(ground_frac, 3),
    )
    if known_rgb is not None:
        signals["bg_match"] = round(border_drift, 3)

    # Flat chroma-key backdrop => knockout regardless of edge coverage, narrow width, edge
    # contacts, or textured artwork interiors (chroma keys have high saturation and low pixel
    # std, never matching muted knit fabric mockups).
    if is_chroma_backdrop:
        return RouteDecision("knockout", 0.9, "chroma-key backdrop", signals)

    # Check photographic fabric mockup cues lazily only when corner_texture triggers, and
    # evaluate mockup rejection BEFORE full_bleed so a garment photo never ships opaque.
    is_mockup = False
    if tex >= FABRIC_TEXTURE:
        sat, photo = _mockup_signals(im)
        signals["corner_sat"] = round(sat, 3)
        signals["photo"] = round(photo, 3)
        is_mockup = (FABRIC_SAT_MIN <= sat <= FABRIC_SAT_MAX) and (photo >= FABRIC_PHOTO_MIN)
    if is_mockup:
        return RouteDecision(
            "reject", round(min(1.0, 0.5 + 0.1 * (tex - FABRIC_TEXTURE)), 2),
            "monochrome, photographic, textured corners — a garment mockup, not flat art",
            signals,
        )

    # A continuous, perfectly uniform exterior margin matching the authorized ground is a thin
    # solid frame around a scene -> knockout, even when global ground_frac is below 0.15.
    uniform_margin = (
        border_authorized
        and border_std < BORDER_UNIFORM_STD
        and border_support >= 0.95
    )

    # Full-bleed requires little removable ground and no continuous matching exterior frame.
    low_ground = ground_frac < GROUND_FRAC_FULLBLEED and not uniform_margin
    if low_ground and border_std >= BORDER_UNIFORM_STD:
        conf = min(1.0, 0.5 + 5 * (border_std - BORDER_UNIFORM_STD))
        return RouteDecision("full_bleed", round(conf, 2), "patterned border, no removable ground", signals)
    if low_ground and edge_cover >= EDGE_COVER_FULLBLEED:
        return RouteDecision("full_bleed", 0.7, "artwork reaches the edges, no removable ground", signals)

    # Clean inset artwork on a solid garment-color ground => knockout.
    if known_rgb is not None:
        if border_drift > 0.25:
            return RouteDecision(
                "knockout", 0.55,
                "substantial known ground present, but border color differs from known garment — review",
                signals,
            )
        return RouteDecision("knockout", 0.9, "inset artwork on the known garment-color ground", signals)
    return RouteDecision("knockout", 0.75, "inset artwork on a solid garment-color ground", signals)
