"""The remnant rule: a garment-toned island in open ground is benched; the same island enclosed
by the art is a pocket and passes; a pocket that would show on the requested garment is a plate."""

import numpy as np

from knockout.gate import gate
from knockout.metrics import hex_to_rgb01


def _scene(blob_inside: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = 256
    bg = hex_to_rgb01("#ffffff")
    rgb = np.ones((s, s, 3), np.float32)
    alpha = np.zeros((s, s), np.float32)
    ring = np.zeros((s, s), bool)
    ring[40:200, 40:200] = True
    ring[52:188, 52:188] = False
    rgb[ring] = [0.1, 0.1, 0.4]
    alpha[ring] = 1.0
    y0, x0 = (100, 100) if blob_inside else (215, 100)
    alpha[y0:y0 + 24, x0:x0 + 24] = 1.0  # a flat, ground-coloured kept blob
    return alpha, rgb, bg


def test_island_in_open_ground_is_a_remnant() -> None:
    alpha, rgb, bg = _scene(blob_inside=False)
    v = gate(alpha, rgb, bg)
    assert not v.accept and v.reason.startswith("remnant")


def test_enclosed_pocket_passes() -> None:
    alpha, rgb, bg = _scene(blob_inside=True)
    v = gate(alpha, rgb, bg)
    assert v.accept, v.reason


def test_pocket_visible_on_another_garment_stays_benched() -> None:
    alpha, rgb, bg = _scene(blob_inside=True)
    v = gate(alpha, rgb, bg, garment01=hex_to_rgb01("#141313"))
    assert not v.accept


def test_dropped_thin_tagline_is_caught() -> None:
    """A completely dropped caption made of disconnected small glyphs (each individually below
    ELEMENT_MIN_FRAC) must still be caught once grouped."""
    bg = hex_to_rgb01("#141313")
    rgb = np.full((768, 768, 3), bg, np.float32)
    alpha = np.zeros((768, 768), np.float32)
    rgb[120:420, 180:580] = [0.9, 0.2, 0.2]
    alpha[120:420, 180:580] = 1.0
    # 18 disconnected 14x18 glyph-like blocks (3px strokes, ~90px each < 295px element cutoff)
    x = 120
    for _ in range(18):
        rgb[560:578, x:x + 3] = [1.0, 1.0, 1.0]
        rgb[560:578, x + 11:x + 14] = [1.0, 1.0, 1.0]
        rgb[560:563, x:x + 14] = [1.0, 1.0, 1.0]
        rgb[575:578, x:x + 14] = [1.0, 1.0, 1.0]
        x += 19
    v = gate(alpha, rgb, bg)
    assert not v.accept and v.reason.startswith("over-crop"), v.reason


def test_minor_contour_shave_does_not_trigger_total_element_drop() -> None:
    """Shaving 4 rows off one side of a large surviving rectangle (~1.3% loss) must NOT report
    worst_elem_drop=1.0."""
    bg = hex_to_rgb01("#141313")
    rgb = np.full((512, 512, 3), bg, np.float32)
    alpha = np.zeros((512, 512), np.float32)
    rgb[100:400, 100:400] = [0.9, 0.2, 0.2]
    alpha[104:400, 100:400] = 1.0  # 4 rows shaved (1.33% of element)
    v = gate(alpha, rgb, bg)
    assert v.accept, v
    assert v.signals["worst_elem_drop"] < 0.05


def test_dropped_intermediate_contrast_visible_element_is_caught() -> None:
    """A large visible gray element (0.28 on black: VIS_TOL < d < INK_TOL) completely dropped
    must fail over-crop."""
    bg = hex_to_rgb01("#000000")
    rgb = np.full((512, 512, 3), bg, np.float32)
    alpha = np.zeros((512, 512), np.float32)
    rgb[60:220, 100:400] = [0.9, 0.2, 0.2]
    alpha[60:220, 100:400] = 1.0
    rgb[300:340, 100:400] = [0.28, 0.28, 0.28]  # completely dropped
    v = gate(alpha, rgb, bg)
    assert not v.accept and v.reason.startswith("over-crop"), v


def test_noisy_opaque_background_plate_is_rejected() -> None:
    """A fully opaque alpha over a noisy near-white ground must be rejected even though pixel
    noise raises local gradient above EDGE_TAU everywhere."""
    rng = np.random.default_rng(0)
    bg = hex_to_rgb01("#ffffff")
    rgb = np.clip(0.95 + rng.normal(0.0, 0.03, (256, 256, 3)).astype(np.float32), 0.0, 1.0)
    rgb[80:176, 80:176] = [0.1, 0.1, 0.4]
    alpha = np.ones((256, 256), np.float32)
    v = gate(alpha, rgb, bg)
    assert not v.accept and v.reason.startswith("remnant/plate"), v


def test_thick_visible_background_remnant_is_rejected() -> None:
    """Thick (24px/45px) flat white retained ground attached to art on a black garment must
    fail halo_visible, not be exempted as a garment-invisible design fill."""
    white = hex_to_rgb01("#ffffff")
    black = hex_to_rgb01("#111111")
    for strip in (12, 24, 45):
        rgb = np.ones((160, 160, 3), np.float32)
        rgb[30:130, 20:60] = [0.8, 0.1, 0.1]
        alpha = np.zeros((160, 160), np.float32)
        alpha[30:130, 20:60 + strip] = 1.0
        v = gate(alpha, rgb, white, garment01=black)
        assert not v.accept and v.reason.startswith("halo"), (strip, v)


def test_enclosed_pocket_passes_near_canvas_edge_and_rejects_visible_subregion() -> None:
    bg = hex_to_rgb01("#ffffff")
    for pad in (0, 1, 2, 3):
        rgb = np.ones((256, 256, 3), np.float32)
        alpha = np.zeros((256, 256), np.float32)
        ring = np.zeros((256, 256), bool)
        ring[pad:pad + 140, 40:180] = True
        ring[pad + 12:pad + 128, 52:168] = False
        rgb[ring] = [0.1, 0.1, 0.4]
        alpha[ring] = 1.0
        alpha[pad + 50:pad + 74, 95:119] = 1.0
        v = gate(alpha, rgb, bg)
        assert v.accept, (pad, v)

    # An enclosed component hiding a visibly contrasting subregion (>=5% of its pixels) stays benched
    rgb = np.ones((256, 256, 3), np.float32)
    alpha = np.zeros((256, 256), np.float32)
    ring = np.zeros((256, 256), bool)
    ring[20:236, 20:236] = True
    ring[32:224, 32:224] = False
    rgb[ring] = [0.1, 0.1, 0.4]
    alpha[ring] = 1.0
    alpha[70:150, 70:150] = 1.0  # 6400px flat component
    rgb[95:125, 95:125] = [0.75, 0.75, 0.75]  # 900px (14%) visibly off white (d=0.25)
    v = gate(alpha, rgb, bg)
    assert not v.accept, v


def test_many_distress_specks_and_pockets_stay_consistent() -> None:
    """Hundreds of tiny kept specks must stay fast and agree with full-frame semantics."""
    bg = hex_to_rgb01("#141313")
    rgb = np.full((512, 512, 3), bg, np.float32)
    alpha = np.zeros((512, 512), np.float32)
    rgb[100:400, 100:400] = [0.9, 0.9, 0.9]
    alpha[100:400, 100:400] = 1.0
    rng = np.random.default_rng(0)
    for _ in range(600):
        y, x = int(rng.integers(5, 505)), int(rng.integers(5, 505))
        if not (95 <= y <= 405 and 95 <= x <= 405):
            rgb[y:y + 2, x:x + 2] = [0.9, 0.9, 0.9]
            alpha[y:y + 2, x:x + 2] = 1.0
    v = gate(alpha, rgb, bg)
    assert v.accept, v.reason


def test_mid_gray_caption_on_white_and_low_contrast_rects_are_caught() -> None:
    """Visible mid-gray strokes on white (where shaded-segment dist is ~0) and low-contrast
    visible rectangles (0.165 on black, 0.78 on white) must fail over-crop when dropped."""
    white = hex_to_rgb01("#ffffff")
    rgb = np.ones((768, 768, 3), np.float32)
    rgb[100:400, 100:400] = [0.1, 0.2, 0.8]
    for x in range(120, 600, 28):
        rgb[520:548, x:x + 3] = 0.80  # #cccccc thin caption
        rgb[520:523, x:x + 16] = 0.80
        rgb[545:548, x:x + 16] = 0.80
    alpha = np.zeros((768, 768), np.float32)
    alpha[100:400, 100:400] = 1.0
    v = gate(alpha, rgb, white, garment01=white)
    assert not v.accept and v.reason.startswith("over-crop"), v

    for bg_val, fg_val in ((0.0, 0.165), (1.0, 0.78)):
        bg = np.full(3, bg_val, np.float32)
        im = np.full((512, 512, 3), bg_val, np.float32)
        im[50:200, 50:200] = [0.9, 0.1, 0.1]
        im[300:340, 100:400] = fg_val
        a = np.zeros((512, 512), np.float32)
        a[50:200, 50:200] = 1.0
        vr = gate(a, im, bg, garment01=bg)
        assert not vr.accept and vr.reason.startswith("over-crop"), (bg_val, fg_val, vr)


def test_wide_tracked_caption_and_protruding_lines_are_caught() -> None:
    """Wide-tracked 24px letters (41px apart at 768px) and thin lines protruding from surviving
    art must both fail over-crop when dropped."""
    black = hex_to_rgb01("#000000")
    rgb = np.zeros((768, 768, 3), np.float32)
    rgb[60:300, 60:300] = [0.9, 0.2, 0.2]
    for k in range(17):
        x = 40 + k * 41
        rgb[500:524, x:x + 3] = 1.0
        rgb[500:503, x:x + 14] = 1.0
    a = np.zeros((768, 768), np.float32)
    a[60:300, 60:300] = 1.0
    v = gate(a, rgb, black)
    assert not v.accept and v.reason.startswith("over-crop"), v

    rgb_l = np.zeros((512, 512, 3), np.float32)
    rgb_l[100:300, 100:300] = [0.9, 0.2, 0.2]
    for k in range(6):
        y = 120 + k * 25
        rgb_l[y:y + 4, 300:440] = [0.9, 0.2, 0.2]
    a_l = np.zeros((512, 512), np.float32)
    a_l[100:300, 100:300] = 1.0
    v_l = gate(a_l, rgb_l, black)
    assert not v_l.accept and v_l.reason.startswith("over-crop"), v_l


def test_rim_shaved_and_edge_contact_noisy_plates_are_rejected() -> None:
    rng = np.random.default_rng(1)
    bg = np.full(3, 0.92, np.float32)
    rgb = np.clip(0.92 + rng.normal(0.0, 0.036, (256, 256, 3)).astype(np.float32), 0.0, 1.0)
    rgb[80:180, 80:180] = 0.1
    a_shaved = np.ones((256, 256), np.float32)
    a_shaved[:3, :] = 0.0
    v1 = gate(a_shaved, rgb, bg)
    assert not v1.accept and v1.reason.startswith("remnant/plate"), v1

    rgb_edge = rgb.copy()
    rgb_edge[:8, 50:165] = 0.1
    v2 = gate(np.ones((256, 256), np.float32), rgb_edge, bg)
    assert not v2.accept and v2.reason.startswith("remnant/plate"), v2


def test_thick_visible_remnant_not_diluted_by_unrelated_bars() -> None:
    """Adding 25 unrelated thin bars must not dilute a 40px visible white remnant strip."""
    white = hex_to_rgb01("#ffffff")
    black = hex_to_rgb01("#000000")
    rgb = np.ones((512, 512, 3), np.float32)
    rgb[50:220, 50:200] = [0.9, 0.1, 0.1]
    a = np.zeros((512, 512), np.float32)
    a[50:220, 50:240] = 1.0  # includes 40px white strip
    for k in range(25):
        y = 260 + k * 9
        rgb[y:y + 3, 20:490] = [0.1, 0.8, 0.2]
        a[y:y + 3, 20:490] = 1.0
    v = gate(a, rgb, white, garment01=black)
    assert not v.accept and v.reason.startswith("halo"), v


def test_pocket_absolute_visible_patch_and_256_island_latency() -> None:
    """A 200x200 pocket hiding a 40x40 visible gray patch (4% < 5%) must reject; 256 qualifying
    unsupported islands must stay well under 1s."""
    import time

    white = hex_to_rgb01("#ffffff")
    rgb = np.ones((512, 512, 3), np.float32)
    rgb[40:472, 40:472] = [0.1, 0.1, 0.9]
    rgb[100:412, 100:412] = 1.0
    rgb[236:276, 236:276] = 0.5  # 40x40 gray patch inside 200x200 pocket
    a = np.zeros((512, 512), np.float32)
    a[40:472, 40:472] = 1.0
    a[100:412, 100:412] = 0.0
    a[156:356, 156:356] = 1.0
    v = gate(a, rgb, white)
    assert not v.accept, v

    rgb_many = np.ones((512, 512, 3), np.float32)
    a_many = np.zeros((512, 512), np.float32)
    for r in range(16):
        for c in range(16):
            y, x = 8 + r * 31, 8 + c * 31
            a_many[y:y + 22, x:x + 22] = 1.0
    t0 = time.process_time()
    v_many = gate(a_many, rgb_many, white)
    assert not v_many.accept and (time.process_time() - t0) < 1.0


def test_drifted_light_gray_caption_vertical_caption_and_2048_mid_solid() -> None:
    """Drifted light-gray field captions on white, vertical captions, and 60x60 mid-gray
    patches at 2048px must all be caught when dropped."""
    white = hex_to_rgb01("#ffffff")
    # Drifted light-gray field (225/255) on requested white with darker gray caption (200/255)
    bg_drift = np.full(3, 225 / 255.0, np.float32)
    rgb = np.full((768, 768, 3), bg_drift, np.float32)
    rgb[100:380, 140:620] = [0.1, 0.2, 0.8]
    for x in range(120, 620, 28):
        rgb[520:548, x:x + 3] = 200 / 255.0
        rgb[520:523, x:x + 16] = 200 / 255.0
        rgb[545:548, x:x + 16] = 200 / 255.0
    a = np.zeros((768, 768), np.float32)
    a[100:380, 140:620] = 1.0
    v_drift = gate(a, rgb, bg_drift, garment01=white)
    assert not v_drift.accept and v_drift.reason.startswith("over-crop"), v_drift

    # Clean cutout on textured drifted gray woven fabric MUST PASS (weave grain is not dropped art)
    rng_tex = np.random.default_rng(42)
    bg_tex = np.full(3, 123 / 255.0, np.float32)
    garment_tex = hex_to_rgb01("#92928f")
    rgb_tex = np.clip(
        bg_tex + rng_tex.normal(0.0, 0.032, (512, 512, 3)).astype(np.float32), 0.0, 1.0
    )
    rgb_tex[160:350, 140:370] = [0.05, 0.05, 0.05]
    a_tex = np.zeros((512, 512), np.float32)
    a_tex[160:350, 140:370] = 1.0
    v_tex = gate(a_tex, rgb_tex, bg_tex, garment01=garment_tex)
    assert v_tex.accept, v_tex

    # Vertically stacked caption on black
    black = hex_to_rgb01("#000000")
    rgb_v = np.zeros((768, 768, 3), np.float32)
    rgb_v[120:600, 100:420] = [0.9, 0.2, 0.2]
    for k in range(14):
        y = 80 + k * 42
        rgb_v[y:y + 18, 560:563] = 1.0
        rgb_v[y:y + 3, 560:574] = 1.0
        rgb_v[y + 15:y + 18, 560:574] = 1.0
    a_v = np.zeros((768, 768), np.float32)
    a_v[120:600, 100:420] = 1.0
    v_vert = gate(a_v, rgb_v, black)
    assert not v_vert.accept and v_vert.reason.startswith("over-crop"), v_vert

    # 60x60 solid gray patch dropped at 2048px
    rgb_2k = np.ones((2048, 2048, 3), np.float32)
    rgb_2k[200:1200, 200:1200] = [0.1, 0.2, 0.8]
    rgb_2k[1500:1560, 800:860] = 0.78
    a_2k = np.zeros((2048, 2048), np.float32)
    a_2k[200:1200, 200:1200] = 1.0
    v_2k = gate(a_2k, rgb_2k, white)
    assert not v_2k.accept and v_2k.reason.startswith("over-crop"), v_2k


def test_trimmed_noisy_plates_and_loose_distress_specks() -> None:
    """Noisy plates with an 8px rim or one full side trimmed must still reject; minor (<4% of
    visible ink) lost distress specks (<24px each) must NOT false-bench, while a massive (>4%)
    speck/starfield wipe must reject."""
    rng = np.random.default_rng(7)
    bg = np.full(3, 0.92, np.float32)
    rgb = np.clip(0.92 + rng.normal(0.0, 0.036, (512, 512, 3)).astype(np.float32), 0.0, 1.0)
    rgb[140:370, 140:370] = 0.1
    a_rim8 = np.ones((512, 512), np.float32)
    a_rim8[:8, :] = a_rim8[-8:, :] = a_rim8[:, :8] = a_rim8[:, -8:] = 0.0
    assert not gate(a_rim8, rgb, bg).accept

    a_side = np.ones((512, 512), np.float32)
    a_side[:, :40] = 0.0
    assert not gate(a_side, rgb, bg).accept

    # 120 tiny 3x3 (9px) distress specks lost (~1080px = 1.1% of 96k visible ink) -> must PASS
    black = hex_to_rgb01("#141313")
    rgb_sp = np.full((768, 768, 3), black, np.float32)
    rgb_sp[120:440, 120:420] = [0.9, 0.9, 0.9]  # 96,000px solid art
    a_sp = np.zeros((768, 768), np.float32)
    a_sp[120:440, 120:420] = 1.0
    for r in range(6):
        for c in range(20):
            y = 480 + r * 12
            x = 120 + c * 22
            rgb_sp[y:y + 3, x:x + 3] = [0.95, 0.95, 0.95]
    v_sp = gate(a_sp, rgb_sp, black)
    assert v_sp.accept, v_sp

    # Massive starfield wipe: 180 tiny 3x3 specks (1620px > 4% of ~11,620px total ink) -> REJECT
    rgb_st = np.full((768, 768, 3), black, np.float32)
    rgb_st[200:300, 200:300] = [0.9, 0.9, 0.9]  # 10,000px solid art
    a_st = np.zeros((768, 768), np.float32)
    a_st[200:300, 200:300] = 1.0
    for r in range(9):
        for c in range(20):
            y = 380 + r * 12
            x = 120 + c * 22
            rgb_st[y:y + 3, x:x + 3] = [0.95, 0.95, 0.95]
    v_st = gate(a_st, rgb_st, black)
    assert not v_st.accept and v_st.reason.startswith("over-crop"), v_st
