"""Regression guards for post-ops (refine, cleanup, metrics), corpus_filter, sharding, and import hygiene."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from knockout.cleanup import cleanup_alpha
from knockout.corpus_filter import damage_score
from knockout.metrics import boundary_ground_residue, hex_to_rgb01, visible_bad_frac
from knockout.refine import refine_alpha
from knockout.shard_composites import shard_pool


def test_hex_to_rgb01_validates_input() -> None:
    np.testing.assert_allclose(hex_to_rgb01("#ffffff"), [1.0, 1.0, 1.0])
    np.testing.assert_allclose(hex_to_rgb01("141313"), [20 / 255, 19 / 255, 19 / 255])
    for bad in ("#fff", "#zzzzzz", "#-1+2ff", ""):
        with pytest.raises(ValueError):
            hex_to_rgb01(bad)


def test_visible_bad_frac_handles_zero_slack_and_missing_thin_components() -> None:
    bg = hex_to_rgb01("#000000")
    rgb = np.zeros((128, 128, 3), np.float32)
    gt = np.zeros((128, 128), np.float32)
    pred = np.zeros((128, 128), np.float32)
    rgb[20:60, 20:100] = 1.0
    gt[20:60, 20:100] = 1.0
    pred[20:60, 20:100] = 1.0
    # 3px thin caption completely dropped from pred
    rgb[90:93, 10:118] = 1.0
    gt[90:93, 10:118] = 1.0

    # Must be nonzero even with edge_slack_px=2 (missing component is never excused)
    assert visible_bad_frac(pred, gt, rgb, bg, edge_slack_px=2) > 0.015
    # Retaining 1 pixel of a dropped 324px stroke must NOT zero out the other 323 missing pixels
    pred_1px = pred.copy()
    pred_1px[90, 10] = 1.0
    assert visible_bad_frac(pred_1px, gt, rgb, bg, edge_slack_px=2) > 0.015
    # A missing line 1 row away from a surviving block must NOT be masked by the block's slack
    rgb_adj = np.zeros((128, 128, 3), np.float32)
    gt_adj = np.zeros((128, 128), np.float32)
    pred_adj = np.zeros((128, 128), np.float32)
    rgb_adj[20:60, 20:100] = 1.0
    gt_adj[20:60, 20:100] = 1.0
    pred_adj[20:60, 20:100] = 1.0
    rgb_adj[61:63, 20:100] = 1.0
    gt_adj[61:63, 20:100] = 1.0
    assert visible_bad_frac(pred_adj, gt_adj, rgb_adj, bg, edge_slack_px=2) > 0.005
    # edge_slack_px=0 must NOT dilate to convergence (must report full missing area)
    assert visible_bad_frac(np.zeros_like(gt), gt, rgb, bg, edge_slack_px=0) > 0.20
    # 1-2px AA edge shift on a kept solid block is still excused (0.0)
    pred_aa = np.zeros((128, 128), np.float32)
    pred_aa[21:59, 21:99] = 1.0
    gt_aa = np.zeros((128, 128), np.float32)
    gt_aa[20:60, 20:100] = 1.0
    assert visible_bad_frac(pred_aa, gt_aa, rgb, bg, edge_slack_px=2) == 0.0
    # Dropping 48% of two thin rules must NEVER score 0.0
    rgb_r = np.zeros((128, 128, 3), np.float32)
    gt_r = np.zeros((128, 128), np.float32)
    pred_r = np.zeros((128, 128), np.float32)
    for y in (40, 80):
        rgb_r[y:y + 2, 10:110] = 1.0
        gt_r[y:y + 2, 10:110] = 1.0
        pred_r[y:y + 2, 10:62] = 1.0  # 52% kept, 48% dropped
    assert visible_bad_frac(pred_r, gt_r, rgb_r, bg, edge_slack_px=2) > 0.01
    # 16 completely lost thin lines joined to a kept block must exceed the 0.002 usable limit
    rgb_j = np.zeros((256, 256, 3), np.float32)
    gt_j = np.zeros((256, 256), np.float32)
    pred_j = np.zeros((256, 256), np.float32)
    rgb_j[40:200, 20:100] = 1.0
    gt_j[40:200, 20:100] = 1.0
    pred_j[40:200, 20:100] = 1.0
    for k in range(16):
        y = 44 + k * 10
        rgb_j[y:y + 2, 100:220] = 1.0
        gt_j[y:y + 2, 100:220] = 1.0
    assert visible_bad_frac(pred_j, gt_j, rgb_j, bg, edge_slack_px=2) > 0.04
    with pytest.raises(ValueError):
        visible_bad_frac(pred, gt, rgb, bg, edge_slack_px=-1)


def test_refine_and_residue_have_no_toroidal_wraparound() -> None:
    """Artwork touching y=0 must not be treated as adjacent to transparency at y=H-1."""
    bg = hex_to_rgb01("#141313")
    rgb = np.full((64, 64, 3), bg, np.float32)
    alpha = np.zeros((64, 64), np.float32)
    alpha[:32, :] = 1.0
    rgb[3:32, :] = [0.9, 0.2, 0.2]  # real contour at y=31 is bright red; only y=0..2 matches bg

    ar = refine_alpha(alpha, rgb, bg)
    assert ar[0].sum() == 64.0
    assert boundary_ground_residue(alpha, rgb, bg) == 0.0


def test_cleanup_color_repairs_and_visibility_guard() -> None:
    bg = hex_to_rgb01("#ffffff")
    rgb = np.ones((64, 64, 3), np.float32)
    alpha = np.zeros((64, 64), np.float32)
    rgb[12:52, 12:52] = [0.8, 0.1, 0.1]
    alpha[12:52, 12:52] = 1.0
    alpha[28:33, 28:33] = 0.0  # 5x5 wrong ink hole
    alpha[4:6, 4:6] = 1.0  # 2x2 white ground chip

    cleaned = cleanup_alpha(alpha, rgb, bg, min_hole_area=0, min_island_area=0, ground_area_frac=0.005)
    assert cleaned[30, 30] == 1.0, "wrong ink hole should be filled even with min_hole_area=0"
    assert cleaned[4, 4] == 0.0, "ground chip should be dropped even with min_island_area=0"

    # A visibly different 80%-gray 4x4 island on white (flat dist=0.20 > VIS_TOL=0.12) must survive
    rgb2 = np.ones((256, 256, 3), np.float32)
    a2 = np.zeros((256, 256), np.float32)
    rgb2[40:44, 40:44] = 0.80
    a2[40:44, 40:44] = 1.0
    cleaned2 = cleanup_alpha(a2, rgb2, bg, ground_area_frac=0.001, garment01=bg)
    assert cleaned2[41, 41] == 1.0, "visibly contrasting shaded artwork must not be dropped as lossless ground"

    # A 7x7 island containing a visible 5x5 80%-gray core surrounded by white rim must also survive
    rgb3 = np.ones((768, 768, 3), np.float32)
    a3 = np.zeros((768, 768), np.float32)
    rgb3[101:106, 101:106] = 0.80
    a3[100:107, 100:107] = 1.0
    cleaned3 = cleanup_alpha(a3, rgb3, bg, garment01=bg)
    assert cleaned3[103, 103] == 1.0


def test_damage_score_constancy_holds_at_large_resolutions() -> None:
    """Wiping transparent pixels to constant navy must return -2.0 at 128, 384, AND 768px,
    even with semi-transparent anti-aliased edges; nonconstant hidden RGB must not suffer
    bilinear foreground bleed during downsampling."""
    for s in (128, 384, 768):
        navy_wiped = np.full((s, s, 4), [29, 80, 164, 0], np.uint8)
        navy_wiped[s // 4 : 3 * s // 4, s // 4 : 3 * s // 4] = [220, 40, 40, 255]
        navy_wiped[s // 4 - 1, s // 4 : 3 * s // 4] = [220, 40, 40, 80]  # AA fringe
        assert damage_score(Image.fromarray(navy_wiped, "RGBA")) == -2.0, s

    # Clean 768px PNG with 1 slightly differing hidden pixel + opaque black square -> ~0 damage
    clean_768 = np.full((768, 768, 4), [250, 250, 250, 0], np.uint8)
    clean_768[0, 0, :3] = [245, 245, 245]
    clean_768[250:500, 250:500] = [0, 0, 0, 255]
    assert damage_score(Image.fromarray(clean_768, "RGBA")) < 0.01

    # Noisy near-white background with RGB preserved is evaluable and clean (~0 damage)
    rng = np.random.default_rng(0)
    clean = np.full((512, 512, 4), [250, 250, 250, 0], np.uint8)
    noise = rng.integers(-3, 4, (512, 512, 3))
    clean[:, :, :3] = np.clip(clean[:, :, :3].astype(int) + noise, 0, 255).astype(np.uint8)
    clean[128:384, 128:384] = [220, 40, 40, 255]
    score = damage_score(Image.fromarray(clean, "RGBA"))
    assert 0.0 <= score < 0.05


def test_shard_pool_protects_source_and_balances_chunks(tmp_path: Path) -> None:
    """Source named comp_train with prefix 'comp' must NEVER be deleted; forged/symlink markers,
    escaped manifest paths, and pixel byte changes must all be handled safely."""
    src = tmp_path / "comp_train"
    (src / "input").mkdir(parents=True)
    (src / "alpha").mkdir(parents=True)
    with (src / "manifest.jsonl").open("w") as f:
        for i in range(10):
            sid = f"{i:04d}"
            Image.new("RGB", (8, 8), (255, 255, 255)).save(src / "input" / f"{sid}.png")
            Image.new("L", (8, 8), 255).save(src / "alpha" / f"{sid}.png")
            f.write(json.dumps({"id": sid, "input": f"input/{sid}.png",
                                "alpha": f"alpha/{sid}.png", "bg_hex": "#ffffff"}) + "\n")

    # Unrelated dir with forged symlink marker + valuable file must NEVER be deleted
    forged = tmp_path / "comp_99"
    forged.mkdir()
    (forged / "precious.txt").write_text("keep me")
    fake_target = tmp_path / "marker_target.txt"
    fake_target.write_text("owned_by=knockout.shard_composites\nsrc=/tmp\nprefix=comp\n")
    (forged / ".knockout_shard").symlink_to(fake_target)

    made = shard_pool(src, tmp_path, "comp", shards=8)
    assert len(made) == 8 and sum(c for _, c in made) == 10
    assert (src / "manifest.jsonl").exists()
    assert (forged / "precious.txt").read_text() == "keep me"
    sha_before = (tmp_path / "comp_00" / ".shard_sha256").read_text()

    # Modifying image pixel bytes must change the content-addressed .shard_sha256
    Image.new("RGB", (8, 8), (10, 20, 30)).save(src / "input" / "0000.png")
    shard_pool(src, tmp_path, "comp", shards=8)
    sha_after = (tmp_path / "comp_00" / ".shard_sha256").read_text()
    assert sha_before != sha_after

    # Manifest path traversal must be rejected
    bad_src = tmp_path / "bad_src"
    (bad_src / "input").mkdir(parents=True)
    (bad_src / "alpha").mkdir(parents=True)
    (bad_src / "manifest.jsonl").write_text(
        json.dumps({"id": "0", "input": "../comp_train/input/0000.png", "alpha": "alpha/0.png", "bg_hex": "#ffffff"}) + "\n"
    )
    with pytest.raises(ValueError):
        shard_pool(bad_src, tmp_path, "esc", shards=1)

    # Colliding unowned directory at target slot must raise rather than overwrite
    unowned_slot = tmp_path / "other_00"
    unowned_slot.mkdir()
    with pytest.raises(ValueError):
        shard_pool(src, tmp_path, "other", shards=2)


def test_pull_openclipart_import_has_no_side_effects() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", "import knockout.pull_openclipart"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
