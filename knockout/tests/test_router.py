"""Router regression guards — pin the verdicts the ground_frac fix corrected.

Run: python -m knockout.tests.test_router   (no pytest needed)
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from knockout.router import should_remove_background


def _img(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(arr.astype(np.uint8), "RGB")


def die_cut_on_white_touching_edge() -> Image.Image:
    """A subject on a large removable white ground that reaches the frame — the case the old
    router mis-called full_bleed. Lots of white (high ground_frac) + art in the border band."""
    a = np.full((256, 256, 3), 255, np.uint8)
    a[40:230, 40:120] = (20, 30, 200)   # a solid subject, offset, reaching the left/top border
    a[:8, 40:120] = (20, 30, 200)       # bleeds into the top edge band
    return _img(a)


def aop_pattern() -> Image.Image:
    """Edge-to-edge pattern: no removable ground, patterned border -> full_bleed."""
    rng = np.random.default_rng(0)
    return _img(rng.integers(0, 255, (256, 256, 3)))


def solid_inset_art() -> Image.Image:
    """Inset art on a clean solid ground, not touching edges -> knockout."""
    a = np.full((256, 256, 3), 240, np.uint8)
    a[90:166, 90:166] = (200, 40, 40)
    return _img(a)


def check(name: str, img: Image.Image, expected: str, **kw) -> bool:
    d = should_remove_background(img, **kw)
    ok = d.verdict == expected
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {d.verdict} (want {expected})  "
          f"gf={d.signals.get('ground_frac')} ec={d.signals.get('edge_cover')} :: {d.reason[:40]}")
    return ok


def test_die_cut_on_white_touching_edge_routes_knockout() -> None:
    assert should_remove_background(die_cut_on_white_touching_edge()).verdict == "knockout"


def test_aop_pattern_routes_full_bleed() -> None:
    assert should_remove_background(aop_pattern()).verdict == "full_bleed"


def test_solid_inset_art_routes_knockout() -> None:
    assert should_remove_background(solid_inset_art()).verdict == "knockout"


def test_product_is_aop_overrides() -> None:
    assert should_remove_background(solid_inset_art(), product_is_aop=True).verdict == "full_bleed"
    assert should_remove_background(aop_pattern(), product_is_aop=False).verdict == "knockout"
    # With known_bg_hex passed, geometry stays active even when product_is_aop=False.
    assert should_remove_background(
        aop_pattern(), known_bg_hex="#f0f0f0", product_is_aop=False
    ).verdict == "full_bleed"


def test_dark_edge_to_edge_poster_on_light_garment_routes_full_bleed() -> None:
    """An edge-to-edge dark poster on a white or sage garment must stay full_bleed (not flip
    to knockout when border color is outside production's drift radius)."""
    poster = np.full((256, 256, 3), (18, 22, 28), np.uint8)
    poster[40:216, 40:216] = (230, 190, 40)
    for bg in ("#ffffff", "#8fa38b"):
        d = should_remove_background(_img(poster), known_bg_hex=bg, product_is_aop=False)
        assert d.verdict == "full_bleed", (bg, d)


def test_decorative_edge_strokes_do_not_hide_large_known_ground() -> None:
    """A 4px red decorative border on a white canvas with known_bg_hex=#ffffff must retain the
    80% white interior ground and route knockout."""
    a = np.full((256, 256, 3), 255, np.uint8)
    a[78:178, 78:178] = (0, 0, 0)
    a[:4, :] = (200, 30, 30)
    a[-4:, :] = (200, 30, 30)
    a[:, :4] = (200, 30, 30)
    d = should_remove_background(_img(a), known_bg_hex="#ffffff", product_is_aop=False)
    assert d.verdict == "knockout", d
    assert d.signals["ground_frac"] > 0.75


def test_narrow_uniform_known_color_frame_routes_knockout() -> None:
    """A solid red square inset 5px inside a matching white canvas has a continuous matching
    exterior frame and routes knockout."""
    a = np.full((256, 256, 3), 255, np.uint8)
    a[5:-5, 5:-5] = (200, 30, 30)
    d = should_remove_background(_img(a), known_bg_hex="#ffffff", product_is_aop=False)
    assert d.verdict == "knockout", d


def test_path_input_is_accepted(tmp_path) -> None:
    p = tmp_path / "inset.png"
    solid_inset_art().save(p)
    d = should_remove_background(p, known_bg_hex="#f0f0f0")
    assert d.verdict == "knockout"


def test_narrow_chroma_key_border_routes_knockout() -> None:
    """Narrow chroma-key borders (5px, 12px edge contact, 3px, and 4px around textured
    grayscale art) must all route knockout."""
    a5 = np.full((256, 256, 3), (0, 177, 64), np.uint8)
    a5[5:-5, 5:-5] = (200, 30, 30)
    assert should_remove_background(_img(a5), known_bg_hex="#00b140", product_is_aop=False).verdict == "knockout"

    a_touch = a5.copy()
    a_touch[:5, 100:112] = (200, 30, 30)
    assert should_remove_background(_img(a_touch), known_bg_hex="#00b140", product_is_aop=False).verdict == "knockout"

    a3 = np.full((256, 256, 3), (0, 177, 64), np.uint8)
    a3[3:-3, 3:-3] = (200, 30, 30)
    assert should_remove_background(_img(a3), known_bg_hex="#00b140", product_is_aop=False).verdict == "knockout"

    rng = np.random.default_rng(0)
    a4 = np.full((256, 256, 3), (0, 177, 64), np.uint8)
    g = np.clip(128 + rng.normal(0, 12, (248, 248)), 0, 255).astype(np.uint8)
    a4[4:-4, 4:-4] = np.stack([g, g, g], -1)
    assert should_remove_background(_img(a4), known_bg_hex="#00b140", product_is_aop=False).verdict == "knockout"


def test_edge_touch_on_drifted_ground_routes_knockout() -> None:
    """Edge touches on a drifted ground (#dcdcdc vs requested #ffffff, within drift radius)
    must route knockout even when border_support drops below 60%."""
    a = np.full((256, 256, 3), 220, np.uint8)  # #dcdcdc (0.137 from #ffffff)
    a[60:200, 60:200] = (200, 30, 30)
    a[:8, 20:230] = (200, 30, 30)
    a[-8:, 20:230] = (200, 30, 30)
    d = should_remove_background(_img(a), known_bg_hex="#ffffff", product_is_aop=False)
    assert d.verdict == "knockout", d


def main() -> None:
    results = [
        check("die-cut on white, edge-touch -> knockout", die_cut_on_white_touching_edge(), "knockout"),
        check("aop pattern -> full_bleed", aop_pattern(), "full_bleed"),
        check("inset art on solid -> knockout", solid_inset_art(), "knockout"),
        check("product_is_aop=True -> full_bleed", solid_inset_art(), "full_bleed", product_is_aop=True),
        check("product_is_aop=False -> knockout", aop_pattern(), "knockout", product_is_aop=False),
    ]
    assert all(results), "router regression failed"
    print(f"\nall {len(results)} router guards passed")


if __name__ == "__main__":
    main()
