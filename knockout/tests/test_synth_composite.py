"""Ground-coloured artwork must be indistinguishable from the open ground beside it: an inline
band, a pocket or a plate interior comes out of the same render pass as the field around it. A
tint gap there is a shortcut the model learns instead of enclosure."""

import json
import random

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

from knockout.metrics import hex_to_rgb01
from knockout.synth_composite import (
    DriftConfig,
    _apply_layer_ground,
    add_interior_pocket,
    add_outline,
    build,
    compose_sample,
    dominant_color_hex,
    make_inline_lettering,
    wrap_in_scene_block,
)

_CFG = DriftConfig(max_side=512, multi_element_prob=0.0, dense_prob=0.0, inline_prob=0.0,
                   pocket_prob=0.0, distress_prob=0.0, badge_prob=0.0, scene_prob=0.0,
                   outline_prob=0.0, collision_prob=0.0)


def _band_vs_ground(seed: int, bg_hex: str) -> tuple[float, float] | None:
    """Compose one inline element twice from the same rng state — once as is, once with its
    ground-coloured band tagged magenta — so the band can be located exactly in the output.
    Band pixels ≥2.5 px from any neighbour and per-channel medians keep anti-aliasing out."""
    base = hex_to_rgb01(bg_hex)
    rng = random.Random(seed)
    fg = make_inline_lettering(rng, base, near_fill_prob=0.0)
    state = rng.getstate()
    fgn = np.asarray(fg, np.float32) / 255.0
    band0 = (fgn[:, :, 3] > 0.99) & (np.linalg.norm(fgn[:, :, :3] - base, axis=-1) / np.sqrt(3.0) < 0.01)
    tagged = np.asarray(fg).copy()
    tagged[band0] = [255, 0, 255, 255]
    r1, r2 = random.Random(), random.Random()
    r1.setstate(state); r2.setstate(state)
    inp, alpha, _ = compose_sample([fg], bg_hex, _CFG, r1)
    tinp, _, _ = compose_sample([Image.fromarray(tagged, "RGBA")], bg_hex, _CFG, r2)
    img = np.asarray(inp.convert("RGB"), np.float32) / 255.0
    timg = np.asarray(tinp.convert("RGB"), np.float32) / 255.0
    band = (timg[:, :, 0] > 0.8) & (timg[:, :, 1] < 0.25) & (timg[:, :, 2] > 0.8)
    core = ndimage.distance_transform_edt(band) >= 2.5
    kept = np.asarray(alpha) > 127
    ring = ndimage.binary_dilation(band, iterations=10) & ~ndimage.binary_dilation(kept, iterations=3)
    if core.sum() < 50 or ring.sum() < 50:
        return None
    b, r = np.median(img[core], 0), np.median(img[ring], 0)
    return float(np.linalg.norm(b - r) / np.sqrt(3.0)), float(np.linalg.norm(r - base) / np.sqrt(3.0))


def test_inline_band_matches_the_ground_beside_it() -> None:
    pairs = [p for seed in range(12) for bg in ("#ffffff", "#141313", "#9eab96")
             if (p := _band_vs_ground(seed, bg)) is not None]
    assert len(pairs) >= 8
    gaps, drifts = np.array(pairs).T
    assert drifts.max() > 0.02          # the field really drifts off the nominal colour…
    assert np.median(gaps) < 0.015      # …and the band drifts with it


def test_collision_artwork_is_not_erased_to_ground() -> None:
    """Collision-class foregrounds sit within 0.03..0.08 Euclidean of bg_hex; ground-mask
    drifting must leave their foreground color separation intact instead of wiping them."""
    fg_arr = np.zeros((128, 128, 4), np.uint8)
    fg_arr[20:108, 20:108] = [40, 90, 180, 255]
    fg = Image.fromarray(fg_arr, "RGBA")
    rng = random.Random(42)
    base = hex_to_rgb01(dominant_color_hex(fg))
    off = np.array([0.05, -0.04, 0.03], np.float32)
    bg_hex = "#%02x%02x%02x" % tuple((np.clip(base + off, 0, 1) * 255).round().astype(int))
    cfg = DriftConfig(max_side=256, max_tint_drift=0.0, noise_sigma=0.0,
                      shade_strength=0.0, jpeg_quality=(100, 100))
    inp, alpha_im, _ = compose_sample([fg], bg_hex, cfg, rng)
    inp_np = np.asarray(inp, np.float32) / 255.0
    a_np = np.asarray(alpha_im) > 127
    fg_med = np.median(inp_np[a_np], 0)
    bg_med = np.median(inp_np[~a_np], 0)
    assert float(np.linalg.norm(fg_med - bg_med)) > 0.04


def test_inline_near_fill_separates_on_white_and_black() -> None:
    for bg_hex in ("#ffffff", "#000000"):
        base = hex_to_rgb01(bg_hex)
        for seed in range(20):
            fg = make_inline_lettering(random.Random(seed), base, near_fill_prob=1.0)
            arr = np.asarray(fg, np.float32) / 255.0
            gm = np.asarray(fg.info["ground_mask"]) >= 128
            # non-ground opaque pixels include keyline and fill; verify fill isn't collapsed to ground
            non_ground = (arr[:, :, 3] > 0.9) & ~gm
            assert non_ground.any()
            dists = np.linalg.norm(arr[non_ground][:, :3] - base, axis=-1) / np.sqrt(3.0)
            assert float(dists.min()) >= 0.05


def test_build_composites_inline_and_rejects_empty_and_zero_collision(tmp_path) -> None:
    """Black square foreground exercises boundary-clamped collision nudges and distress."""
    fg_dir = tmp_path / "fgs"
    fg_dir.mkdir()
    arr = np.zeros((128, 128, 4), np.uint8)
    arr[24:104, 24:104] = [0, 0, 0, 255]
    Image.fromarray(arr, "RGBA").save(fg_dir / "black_sq.png")

    out_dir = tmp_path / "out"
    n = build(fg_dir, out_dir, n_samples=60, seed=7, max_side=96)
    assert n == 60
    rows = [json.loads(line) for line in (out_dir / "manifest.jsonl").open()]
    assert any("inline" in r["ops"] for r in rows), "expected inline samples in manifest"
    for r in rows:
        a = np.asarray(Image.open(out_dir / r["alpha"]))
        assert (a >= 128).mean() >= 0.005, f"empty alpha emitted: {r}"
        if r["collision"]:
            assert r["bg_hex"] != "#000000", f"zero-separation collision sample: {r}"


def test_interior_pocket_stays_strictly_interior_on_diagonal_shape() -> None:
    for s in (128, 256, 512):
        yy, xx = np.indices((s, s))
        diamond = (np.abs(yy - s / 2) + np.abs(xx - s / 2)) <= (s * 0.42)
        arr = np.zeros((s, s, 4), np.uint8)
        arr[diamond] = [200, 30, 30, 255]
        fg = Image.fromarray(arr, "RGBA")
        pocketed = add_interior_pocket(fg, random.Random(3), hex_to_rgb01("#ffffff"))
        assert pocketed.info.get("pocket_added") is True
        gm = np.asarray(pocketed.info["ground_mask"]) >= 128
        # Every pocket pixel must be strictly interior with >= 3px clearance from exterior
        edt = ndimage.distance_transform_edt(diamond)
        assert float(edt[gm].min()) >= 3.0, (s, float(edt[gm].min()))


def test_add_outline_pads_before_dilating_on_tight_crop() -> None:
    """A tightly cropped opaque square must receive a visible outline ring with un-attenuated RGB."""
    fg = Image.new("RGBA", (32, 32), (200, 30, 30, 255))
    outlined = add_outline(fg, random.Random(0), hex_to_rgb01("#141313"))
    arr = np.asarray(outlined)
    assert outlined.size[0] > 32
    # Ring pixels immediately outside the 32x32 red square must be opaque (not 0 pixels!)
    pad = (outlined.width - 32) // 2
    ring_px = arr[pad - 1, pad : pad + 32]
    assert (ring_px[:, 3] == 255).all()
    assert not np.array_equal(ring_px[0, :3], [200, 30, 30])


def test_fractional_overlap_over_marked_ground_is_not_erased() -> None:
    """A semi-transparent (alpha=127) red layer over a marked ground layer must blend smoothly."""
    bottom = Image.new("RGBA", (32, 32), (255, 255, 255, 255))
    gm = Image.new("L", (32, 32), 255)
    drifted = np.full((32, 32, 3), [240, 220, 210], np.uint8)
    bottom_drifted = _apply_layer_ground(
        bottom, gm, drifted, hex_to_rgb01("#ffffff"), match_unmarked_interior=False
    )
    top = Image.new("RGBA", (32, 32), (200, 0, 0, 127))
    canvas = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    canvas.alpha_composite(bottom_drifted)
    canvas.alpha_composite(top)
    px = np.asarray(canvas)[16, 16]
    # Red channel blends ~220 while green/blue drop significantly (~110) — never reset to 240/255
    assert px[0] > 200 and px[1] < 130 and px[2] < 130


def test_unmarked_enclosed_interior_tracks_drifted_ground() -> None:
    """An imported red ring with an unmarked white interior on drifted white must drift with ground."""
    arr = np.zeros((128, 128, 4), np.uint8)
    arr[16:112, 16:112] = [200, 20, 20, 255]
    arr[36:92, 36:92] = [255, 255, 255, 255]  # unmarked white interior
    fg = Image.fromarray(arr, "RGBA")
    drifted = np.full((128, 128, 3), [240, 210, 200], np.uint8)
    out = _apply_layer_ground(
        fg, None, drifted, hex_to_rgb01("#ffffff"), match_unmarked_interior=True
    )
    out_arr = np.asarray(out)
    assert np.array_equal(out_arr[64, 64, :3], [240, 210, 200])
    assert np.array_equal(out_arr[24, 24, :3], [200, 20, 20])


def test_compose_sample_is_deterministic_per_rng() -> None:
    arr = np.zeros((128, 128, 4), np.uint8)
    arr[20:108, 20:108] = [200, 30, 30, 255]
    fg = Image.fromarray(arr, "RGBA")
    cfg = DriftConfig(max_side=128)
    i1, a1, _ = compose_sample([fg], "#ffffff", cfg, random.Random(123))
    i2, a2, _ = compose_sample([fg], "#ffffff", cfg, random.Random(123))
    assert np.array_equal(np.asarray(i1), np.asarray(i2))
    assert np.array_equal(np.asarray(a1), np.asarray(a2))


def test_build_refuses_source_overlap_unowned_dir_symlinks_and_nonpositive_n(tmp_path) -> None:
    fg_dir = tmp_path / "fgs"
    fg_dir.mkdir()
    arr = np.zeros((64, 64, 4), np.uint8)
    arr[16:48, 16:48] = [200, 30, 30, 255]
    Image.fromarray(arr, "RGBA").save(fg_dir / "fg.png")

    with pytest.raises(ValueError):
        build(fg_dir, fg_dir, n_samples=1, seed=0, max_side=64)
    assert (fg_dir / "fg.png").exists()

    unowned = tmp_path / "valuable"
    unowned.mkdir()
    (unowned / "keep.txt").write_text("precious")
    with pytest.raises(ValueError):
        build(fg_dir, unowned, n_samples=0, seed=0, max_side=64)
    with pytest.raises(ValueError):
        build(fg_dir, unowned, n_samples=1, seed=0, max_side=64)
    assert (unowned / "keep.txt").read_text() == "precious"

    link_out = tmp_path / "link_out"
    link_out.symlink_to(unowned)
    with pytest.raises(ValueError):
        build(fg_dir, link_out, n_samples=1, seed=0, max_side=64)
    assert (unowned / "keep.txt").read_text() == "precious"

    # Lexical non-existent parent traversal (`missing/../valuable`) must also refuse to wipe unowned dir
    with pytest.raises(ValueError):
        build(fg_dir, tmp_path / "missing" / ".." / "valuable", n_samples=1, seed=0, max_side=64)
    assert (unowned / "keep.txt").read_text() == "precious"


def test_scene_block_near_ground_tracks_drifted_ground() -> None:
    """Generated scene blocks must carry their own near-ground mask so edge-reaching near-ground
    patches drift with the exterior ground instead of leaking a nominal-bg tint shortcut."""
    arr = np.zeros((64, 64, 4), np.uint8)
    arr[16:48, 16:48] = [200, 40, 40, 255]
    fg = Image.fromarray(arr, "RGBA")
    base = hex_to_rgb01("#ffffff")
    block = wrap_in_scene_block(fg, random.Random(2), base)
    gm = np.asarray(block.info["ground_mask"])
    assert (gm > 0).sum() > 200
    drifted = np.full((block.height, block.width, 3), [250, 195, 245], np.uint8)
    out = _apply_layer_ground(block, block.info["ground_mask"], drifted, base, match_unmarked_interior=True)
    # Near-ground scene pixels must shift toward the drifted pink-tinted white, not stay ~255 green
    near_mask = gm >= 200
    assert float(np.median(np.asarray(out)[near_mask, 1])) < 215.0


def test_smooth_ramp_has_no_threshold_banding() -> None:
    """An enclosed smooth gradient ramp shifted by _apply_layer_ground must not develop a large
    step discontinuity at the blending threshold."""
    arr = np.zeros((128, 128, 4), np.uint8)
    arr[10:118, 10:118] = [200, 20, 20, 255]
    ramp = np.linspace(220, 255, 76).round().astype(np.uint8)
    arr[26:102, 26:102, :3] = ramp[None, :, None]
    arr[26:102, 26:102, 3] = 255
    fg = Image.fromarray(arr, "RGBA")
    drifted = np.full((128, 128, 3), [245, 225, 225], np.uint8)
    out = np.asarray(_apply_layer_ground(fg, None, drifted, hex_to_rgb01("#ffffff"), match_unmarked_interior=True))
    row = out[64, 26:102, 1].astype(int)
    assert int(np.abs(np.diff(row)).max()) <= 3


def test_interior_pocket_respects_canvas_edges() -> None:
    """A foreground opaque all the way to top/bottom canvas edges must never get a pocket painted
    touching the canvas boundary."""
    arr = np.zeros((128, 128, 4), np.uint8)
    arr[:, 10:110] = [200, 30, 30, 255]
    fg = Image.fromarray(arr, "RGBA")
    for seed in range(10):
        pocketed = add_interior_pocket(fg, random.Random(seed), hex_to_rgb01("#ffffff"))
        if pocketed.info.get("pocket_added"):
            gm = np.asarray(pocketed.info["ground_mask"]) >= 128
            assert not gm[0, :].any() and not gm[-1, :].any()
            assert not gm[:, 0].any() and not gm[:, -1].any()
