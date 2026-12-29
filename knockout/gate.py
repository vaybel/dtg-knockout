"""Deterministic no-GT quality gate: ship the model's cutout, or fall back to the cascade?

The gate judges in garment-composite space — the only space the customer sees. A knockout is
married to one garment color, so a defect exists only if it is visible ON that garment:
ground-colored halo, remnants, or dropped ground-colored art all print (or expose fabric)
in the garment's own color and are invisible by construction. What can hurt:

- HALO-VISIBLE (under-crop): ground-colored contour off real edges that is ALSO visibly
  off-garment — only possible when the ground drifted away from the requested garment color.
  Raw halo is kept as telemetry; it no longer benches on its own.
- OVER-CROP (dropped art): removed pixels whose color visibly differs from the garment.
  Dropping garment-colored art (white fur on a white tee) is free — fabric substitutes.
- REMNANT / PLATE (kept background): any non-tiny connected component whose own contour has
  little edge support — a floating scrap of garment texture, or the whole canvas kept. This is
  the signal that catches *textured* remnants (photo shading prints as visibly-off-flat ink)
  and it is unchanged. Scored per component so one bad scrap can't be averaged away.
- INK BUDGET: cap on flat garment-colored kept area. Color-invisible, but it prints ink; the
  cap only exists to stop pathological keep-everything alphas that merge into art components.

accept = no visible halo AND little visible ink dropped AND no unsupported component AND
gratuitous ink under budget. Thresholds are calibrated against ground truth on held-out
synthetic data with usability defined in the same composite space, then frozen.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .metrics import color_distance, flat_distance

# Calibrated on held-out synthetic data; frozen for real-data application.
GROUND_TOL = 0.14     # contour pixel this close to the ground segment = ground-colored
EDGE_TAU = 0.045      # per-channel gradient above this = a real image edge
HALO_MAX = 0.06       # max fraction of contour that may be *visible* (off-garment) halo
VIS_TOL = 0.12        # flat distance to garment above this = customer-visible on the garment
BG_CONTRAST_MIN = 0.06  # minimum flat contrast vs drifted ground for crisp/mid-contrast art
INK_TOL = 0.30        # shaded-segment distance above this = unambiguous ink (never the ground)
DROPPED_VIS_MAX = 0.04  # max fraction of visible-ink pixels the model may drop
COMP_MIN_FRAC = 0.0015  # components smaller than this fraction of the frame are ignored
COMP_EDGE_MIN = 0.55    # a scored component needs at least this contour edge-support to be art
INK_BUDGET_MAX = 0.50   # max fraction of frame kept as flat garment-colored (gratuitous) ink
ELEMENT_MIN_FRAC = 0.0005  # visible-ink components this large are design elements in their own right
ELEMENT_DROP_MAX = 0.35    # max fraction of any single element the model may drop
SPECK_MIN_PX = 24       # tiny distress/halftone specks below this area are excluded from text-line chaining


@dataclass
class GateVerdict:
    accept: bool
    reason: str
    signals: dict


def channel_grad(rgb01: np.ndarray, tol_px: int = 7) -> np.ndarray:
    grads = [np.hypot(*np.gradient(rgb01[:, :, c])) for c in range(3)]
    return ndimage.maximum_filter(np.max(grads, axis=0), size=tol_px)


_channel_grad = channel_grad


def _pocket_visible(comp_sub: np.ndarray, vis_sub: np.ndarray, frame_size: int) -> bool:
    """True if a kept pocket would be visibly off-garment (mean, >=5% area, or large patch)."""
    vis_vals = vis_sub[comp_sub]
    if float(vis_vals.mean()) >= VIS_TOL or float((vis_vals >= VIS_TOL).mean()) >= 0.05:
        return True
    vis_mask = comp_sub & (vis_sub >= VIS_TOL)
    if int(vis_mask.sum()) >= ELEMENT_MIN_FRAC * frame_size:
        vlabels, nv = ndimage.label(vis_mask)
        if nv:
            vareas = np.bincount(vlabels.ravel(), minlength=nv + 1)[1:]
            if float(vareas.max()) >= ELEMENT_MIN_FRAC * frame_size:
                return True
    return False


def _enclosed_silhouette(rest: np.ndarray) -> np.ndarray:
    """Compute closed hole-filled silhouette of remaining art once per image.

    Edge-pads before closing so a closed artwork ring touching a canvas edge isn't eroded open
    by zero-padding; crops back before binary_fill_holes so genuinely open-to-border bays stay open.
    """
    if not rest.any():
        return np.zeros_like(rest, dtype=bool)
    pad = 3
    closed = ndimage.binary_closing(np.pad(rest, pad, mode="edge"), iterations=pad)[pad:-pad, pad:-pad]
    return ndimage.binary_fill_holes(closed)


def _filter_min_area(mask: np.ndarray, min_px: int) -> np.ndarray:
    """Keep only connected components of ``mask`` with area >= ``min_px``."""
    if not mask.any():
        return mask
    labels, n = ndimage.label(mask)
    if not n:
        return np.zeros_like(mask, dtype=bool)
    areas = np.bincount(labels.ravel(), minlength=n + 1)
    keep = areas >= min_px
    keep[0] = False
    return keep[labels]


def _group_and_score_lost_strokes(
    candidate_mask: np.ndarray,
    dropped_mask: np.ndarray,
    frame_size: int,
    shape: tuple[int, int],
) -> float:
    """Group nearby horizontal or vertical baseline-aligned strokes and return worst drop fraction."""
    if not dropped_mask.any():
        return 0.0
    h, w = shape
    min_dim = min(h, w)
    # Anisotropic baseline-aligned grouping bridges wide-tracked horizontal captions AND
    # vertically stacked captions without merging unrelated blocks. Each orientation is scored
    # independently via separable maximum_filter (exact rectangular box dilation, ~390x faster
    # than non-separable binary_dilation at 2048px).
    gy = max(3, min_dim // 128)
    gx = max(12, min_dim // 16)
    worst = 0.0
    for kh, kw in ((2 * gy + 1, 2 * gx + 1), (2 * gx + 1, 2 * gy + 1)):
        grouped = ndimage.maximum_filter(
            dropped_mask, size=(kh, kw), mode="constant", cval=False
        )
        glabels, ng = ndimage.label(grouped)
        if not ng:
            continue
        idx = np.arange(1, ng + 1)
        g_drop = ndimage.sum_labels(dropped_mask, glabels, index=idx)
        big = g_drop >= ELEMENT_MIN_FRAC * frame_size
        if not big.any():
            continue
        g_tot = ndimage.sum_labels(candidate_mask, glabels, index=idx)
        fracs = g_drop[big] / np.maximum(g_tot[big], 1.0)
        worst = max(worst, float(fracs.max()))
    return worst


def gate(
    alpha01: np.ndarray, rgb01: np.ndarray, bg01: np.ndarray,
    garment01: np.ndarray | None = None,
) -> GateVerdict:
    """bg01 is the ground actually keyed on (drift-aware); garment01 the requested garment
    color the print will live on. They usually coincide; under drift they differ and the
    visibility signals tighten against the garment, not the drifted ground."""
    if garment01 is None:
        garment01 = bg01
    a = alpha01 >= 0.5
    if not a.any():
        return GateVerdict(False, "empty cutout (total over-crop)",
                           {"halo": 0.0, "halo_visible": 0.0, "worst_comp_halo_vis": 0.0,
                            "vis_remnant_frac": 0.0, "dropped_ink": 1.0,
                            "worst_elem_drop": 1.0, "bad_comp_frac": 0.0,
                            "worst_comp_support": 0.0, "kept_frac": 0.0,
                            "gratuitous_ink": 0.0, "mottle": 0.0,
                            "unremoved_plate": 0.0, "ext_ground_kept": 0.0})
    grad = channel_grad(rgb01)
    dist = color_distance(rgb01, bg01)
    vis = flat_distance(rgb01, garment01)
    bg_flat = flat_distance(rgb01, bg01)

    contour = a & ~ndimage.binary_erosion(a, border_value=0)
    nc = int(contour.sum())
    halo_px = contour & (dist < GROUND_TOL) & (grad < EDGE_TAU)
    # A large SOLID garment-colored region is a design fill (a wide cream stripe, a navy badge
    # ring), not retained ground — its border is the design's own edge, not a halo. Only exempt
    # pixels invisible on the requested garment (vis <= VIS_TOL): a thick retained slice of flat
    # drifted ground that visibly differs from the garment is a visible halo/plate, not a fill.
    kept_ground = a & (dist < GROUND_TOL) & (grad < EDGE_TAU) & (vis <= VIS_TOL)
    design_fill = ndimage.binary_dilation(
        ndimage.binary_erosion(kept_ground, iterations=6, border_value=0), iterations=8)
    halo_px = halo_px & ~design_fill
    halo_vis_px = halo_px & (vis > VIS_TOL)
    halo = float(halo_px.sum()) / max(nc, 1)
    halo_visible = float(halo_vis_px.sum()) / max(nc, 1)

    # Connected flat visible-remnant area guard (immune to global contour dilution by unrelated
    # thin bars/elements). Restrict strictly to flat visible regions that actually border an
    # un-edged visible halo contour (halo_vis_px) — an authored interior shaded fill inside
    # edge-bounded artwork has zero halo_vis_px boundary and is never flagged.
    vis_remnant = a & (dist < GROUND_TOL) & (grad < EDGE_TAU) & (vis > VIS_TOL)
    vis_remnant_frac = 0.0
    if vis_remnant.any() and halo_vis_px.any():
        vr_labels, n_vr = ndimage.label(vis_remnant)
        if n_vr:
            vr_areas = np.bincount(vr_labels.ravel(), minlength=n_vr + 1)
            vr_halo_touch = np.bincount(vr_labels[halo_vis_px].ravel(), minlength=n_vr + 1)
            vr_cand = np.flatnonzero(
                (vr_areas[1:] >= COMP_MIN_FRAC * a.size) & (vr_halo_touch[1:] >= 8)
            ) + 1
            if vr_cand.size:
                # Require non-trivial thickness (survives 1px erosion) and visible halo border
                # along a substantial fraction of the remnant's own contour.
                vr_objs = ndimage.find_objects(vr_labels)
                for vlab in vr_cand:
                    sy0, sx0 = vr_objs[vlab - 1]
                    vsub = vr_labels[sy0, sx0] == vlab
                    vcore = ndimage.binary_erosion(vsub, iterations=1, border_value=0)
                    if not vcore.any():
                        continue
                    vcont = vsub & ~vcore
                    vhalo = halo_vis_px[sy0, sx0] & vcont
                    if vcont.any() and float(vhalo.sum()) / float(vcont.sum()) >= 0.15:
                        vis_remnant_frac = max(vis_remnant_frac, float(vcore.sum()) / a.size)

    # Ink-ness is shaded-segment distance (shaded ground is ground, not ink); visibility is
    # flat distance (it must also differ from the garment to be missed). Erode before scoring:
    # the 1-2px anti-aliased fringe around glyph and art edges is ink-colored but its removal
    # is correct edge behavior, and on large type it adds up to thousands of "dropped" pixels —
    # benching perfect cutouts. A genuinely dropped stroke or region still has interior mass.
    raw_ink = (dist > INK_TOL) & (vis > VIS_TOL)
    ink = ndimage.binary_erosion(raw_ink, iterations=2, border_value=0)
    dropped_ink = float((ink & ~a).sum()) / max(int(ink.sum()), 1)

    # Per-element over-crop: a global fraction lets one destroyed element hide inside a dense
    # design. Every visible-ink component of element scale is scored on its own.
    worst_elem_drop = 0.0
    ilabels, ni = ndimage.label(ink)
    if ni:
        iidx = np.arange(1, ni + 1)
        iareas = np.bincount(ilabels.ravel(), minlength=ni + 1)[1:]
        dropped_areas = ndimage.sum_labels(~a, ilabels, index=iidx)
        big = iareas >= ELEMENT_MIN_FRAC * a.size
        if big.any():
            worst_elem_drop = float((dropped_areas[big] / iareas[big]).max())

    # Thin-stroke elements (<=4px wide), wide-tracked captions, and protruding dropped lines
    # vanish under the 2px erosion above. Exclude AA fringes (3px around kept alpha) for
    # predominantly-dropped components (> ELEMENT_DROP_MAX lost) and exclude 5px contour shaves
    # for lines protruding from surviving art, then group along horizontal/vertical baselines.
    # Tiny (< SPECK_MIN_PX) distress specks / halftone dots are excluded from text-line chaining
    # (so 0.2-2.9% distress loss never false-benches) and checked against a total-ink cap instead.
    lost_speck_px = np.zeros_like(a)
    dil3 = None
    dil5 = None
    if worst_elem_drop <= ELEMENT_DROP_MAX:
        dil3 = ndimage.binary_dilation(a, iterations=3)
        far_dropped = raw_ink & ~dil3
        if far_dropped.any():
            rlabels, nr = ndimage.label(raw_ink)
            lost_px = np.zeros_like(a)
            active_cand = np.zeros_like(a)
            if nr:
                rareas = np.bincount(rlabels.ravel(), minlength=nr + 1)[1:]
                ridx = np.arange(1, nr + 1)
                rdropped = ndimage.sum_labels(~a, rlabels, index=ridx)
                drop_ratio = rdropped / np.maximum(rareas, 1)
                lost_comp = np.zeros(nr + 1, bool)
                lost_comp[1:] = (rareas >= SPECK_MIN_PX) & (drop_ratio > ELEMENT_DROP_MAX)
                lost_px |= far_dropped & lost_comp[rlabels]
                active_cand |= raw_ink & lost_comp[rlabels]
                speck_comp = np.zeros(nr + 1, bool)
                speck_comp[1:] = (rareas < SPECK_MIN_PX) & (drop_ratio > ELEMENT_DROP_MAX)
                lost_speck_px |= far_dropped & speck_comp[rlabels]
            # Protruding thin lines attached to surviving art extend beyond a 5px contour shave.
            dil5 = ndimage.binary_dilation(a, iterations=5)
            far5 = _filter_min_area(raw_ink & ~dil5, SPECK_MIN_PX)
            if far5.any():
                lost_px |= far5
                active_cand |= far5
            if lost_px.any():
                grp_drop = _group_and_score_lost_strokes(active_cand, lost_px, a.size, a.shape)
                if grp_drop > ELEMENT_DROP_MAX:
                    worst_elem_drop = max(worst_elem_drop, grp_drop)

    # Independent removal-progress band on an inset exterior ring: also measures the background's
    # own texture/grain floor so crisp-art detection catches low-contrast captions on smooth
    # drifted grounds without mistaking textured fabric weave in the background for dropped art.
    h_im, w_im = a.shape
    min_dim = min(h_im, w_im)
    inset = max(4, min_dim // 48)
    outer = max(16, min_dim // 16)
    inset_band = np.zeros_like(a)
    if outer > inset and 2 * outer < min_dim:
        inset_band[inset:outer, inset:w_im - inset] = True
        inset_band[h_im - outer:h_im - inset, inset:w_im - inset] = True
        inset_band[inset:h_im - inset, inset:outer] = True
        inset_band[inset:h_im - inset, w_im - outer:w_im - inset] = True
    else:
        b_ring = max(4, min_dim // 64)
        inset_band[:b_ring, :] = inset_band[-b_ring:, :] = True
        inset_band[:, :b_ring] = inset_band[:, -b_ring:] = True

    all_ground = dist < GROUND_TOL
    ext_ground = inset_band & all_ground
    bg_noise_98 = float(np.percentile(bg_flat[ext_ground], 98)) if int(ext_ground.sum()) >= 64 else 0.0
    bg_contrast_floor = max(BG_CONTRAST_MIN, min(0.18, bg_noise_98 + 0.03))

    # Intermediate-contrast visible artwork (including mid-gray text/shapes on white where
    # shaded-segment distance is small because of SHADOW_K_MIN=0.78, and gray captions on
    # slightly drifted light-gray fields). Requiring vis > VIS_TOL AND bg_flat > bg_contrast_floor
    # excludes both smooth drifted grounds and textured fabric grain while catching gray artwork.
    vis_art_cand = (vis > VIS_TOL) & (bg_flat > bg_contrast_floor)
    if worst_elem_drop <= ELEMENT_DROP_MAX:
        # (a) Solid edge-supported regions (surviving 2px erosion).
        mid_solid = ndimage.binary_erosion(vis_art_cand, iterations=2, border_value=0)
        mlabels, nm = ndimage.label(mid_solid)
        if nm:
            mareas = np.bincount(mlabels.ravel(), minlength=nm + 1)
            big_m = np.flatnonzero(mareas[1:] >= ELEMENT_MIN_FRAC * a.size) + 1
            if big_m.size:
                h_m, w_m = a.shape
                mobjs = ndimage.find_objects(mlabels)
                for mlab in big_m:
                    sy0, sx0 = mobjs[mlab - 1]
                    sl = (
                        slice(max(0, sy0.start - 1), min(h_m, sy0.stop + 1)),
                        slice(max(0, sx0.start - 1), min(w_m, sx0.stop + 1)),
                    )
                    comp_m = mlabels[sl] == mlab
                    drop_frac = float((~a[sl][comp_m]).mean())
                    if drop_frac <= ELEMENT_DROP_MAX:
                        continue
                    mc = comp_m & ~ndimage.binary_erosion(comp_m, border_value=0)
                    if mc.any() and float((grad[sl][mc] >= EDGE_TAU).mean()) >= COMP_EDGE_MIN:
                        worst_elem_drop = max(worst_elem_drop, drop_frac)
                        break

    crisp_vis = vis_art_cand & (grad >= EDGE_TAU)
    if worst_elem_drop <= ELEMENT_DROP_MAX and crisp_vis.any():
        # (b) Crisp thin/medium-contrast strokes & typography (grad >= EDGE_TAU excludes soft
        # background shading; bg_flat > bg_contrast_floor excludes drifted/textured grounds).
        # Exclude 3px AA fringes around SOLID kept artwork (eroded core dilated by 5px) so
        # clean AA edges never false-trigger while shredded thin-stroke captions (whose 1-2px
        # surviving scraps vanish under 2px erosion) remain fully visible to the check.
        a_core = ndimage.binary_erosion(a, iterations=2, border_value=0)
        solid_aa_band = ndimage.binary_dilation(a_core, iterations=5) if a_core.any() else np.zeros_like(a)
        crisp_drop_far = crisp_vis & ~a & ~solid_aa_band
        if crisp_drop_far.any():
            clabels, ncr = ndimage.label(crisp_vis)
            clost_px = np.zeros_like(a)
            cactive_cand = np.zeros_like(a)
            if ncr:
                careas = np.bincount(clabels.ravel(), minlength=ncr + 1)[1:]
                cidx = np.arange(1, ncr + 1)
                cdrop = ndimage.sum_labels(~a, clabels, index=cidx)
                cdrop_ratio = cdrop / np.maximum(careas, 1)
                clost = np.zeros(ncr + 1, bool)
                clost[1:] = (careas >= SPECK_MIN_PX) & (cdrop_ratio > ELEMENT_DROP_MAX)
                clost_px |= crisp_drop_far & clost[clabels]
                cactive_cand |= crisp_vis & clost[clabels]
                cspeck = np.zeros(ncr + 1, bool)
                cspeck[1:] = (careas < SPECK_MIN_PX) & (cdrop_ratio > ELEMENT_DROP_MAX)
                lost_speck_px |= crisp_drop_far & cspeck[clabels]
            # Protruding dropped crisp strokes attached to surviving art.
            if dil5 is None:
                dil5 = ndimage.binary_dilation(a, iterations=5)
            far5_c = _filter_min_area(crisp_vis & ~dil5, SPECK_MIN_PX)
            if far5_c.any():
                clost_px |= far5_c
                cactive_cand |= far5_c
            if clost_px.any():
                grp_c = _group_and_score_lost_strokes(cactive_cand, clost_px, a.size, a.shape)
                if grp_c > ELEMENT_DROP_MAX:
                    worst_elem_drop = max(worst_elem_drop, grp_c)

    # Massive wipe of small (< SPECK_MIN_PX) specks (e.g. a dropped starfield/dotted pattern)
    # still benches if the lost specks exceed DROPPED_VIS_MAX of total visible ink AND element scale.
    if worst_elem_drop <= ELEMENT_DROP_MAX and lost_speck_px.any():
        speck_lost_n = int(lost_speck_px.sum())
        if speck_lost_n >= ELEMENT_MIN_FRAC * a.size:
            total_vis_ink = max(int((raw_ink | crisp_vis | vis_art_cand).sum()), 1)
            if speck_lost_n / total_vis_ink > DROPPED_VIS_MAX:
                worst_elem_drop = max(worst_elem_drop, 1.0)

    gratuitous = float((a & (vis < VIS_TOL) & (grad < EDGE_TAU)).sum()) / a.size

    ext_ground_frac = float(ext_ground.sum()) / max(int(inset_band.sum()), 1)
    ext_ground_kept = float(a[ext_ground].mean()) if ext_ground.any() else 0.0
    all_ground_kept = float(a[all_ground].mean()) if all_ground.any() else 0.0
    unremoved_plate = (
        ext_ground_frac >= 0.65
        and float(all_ground.mean()) >= 0.25
        and ext_ground_kept >= 0.70
        and all_ground_kept >= 0.80
    )

    # Mottle telemetry: density of alpha transitions inside the garment-toned flat zone
    # (garment-colored pixels off any real edge). High = a salt-and-pepper keep/drop mix that
    # prints ink and bare fabric interleaved in one region. It does NOT bench: intentional
    # distress texture is geometrically identical, so the defect-vs-intent split needs the
    # model, not a threshold. Logged for telemetry and training supervision.
    flat_ground = (dist < GROUND_TOL) & (grad < EDGE_TAU)
    zone_area = int(flat_ground.sum())
    if zone_area >= 64:
        trans = ndimage.binary_dilation(a) & ~ndimage.binary_erosion(a, border_value=0)
        mottle = float((trans & flat_ground).sum()) / zone_area
    else:
        mottle = 0.0

    labels, n = ndimage.label(a)
    min_area = COMP_MIN_FRAC * a.size
    worst_comp = 1.0
    worst_comp_halo_vis = 0.0
    bad_comp_frac = 0.0
    if n:
        areas = np.bincount(labels.ravel(), minlength=n + 1)
        big_labs = np.flatnonzero(areas[1:] >= min_area) + 1
        if big_labs.size:
            h, w = a.shape
            objs = ndimage.find_objects(labels)
            # First pass: score edge support and per-component visible halo; collect unsupported
            # interior pocket candidates so silhouette closing/fill runs at most ONCE per image.
            pocket_cands: list[tuple[int, float, np.ndarray, tuple[slice, slice]]] = []
            for lab in big_labs:
                sy0, sx0 = objs[lab - 1]
                sl = (
                    slice(max(0, sy0.start - 1), min(h, sy0.stop + 1)),
                    slice(max(0, sx0.start - 1), min(w, sx0.stop + 1)),
                )
                comp_sub = labels[sl] == lab
                cc = comp_sub & ~ndimage.binary_erosion(comp_sub, border_value=0)
                cc_n = int(cc.sum())
                sup = float((grad[sl][cc] >= EDGE_TAU).mean()) if cc_n else 0.0
                if cc_n:
                    chv = float((halo_vis_px[sl] & cc).sum()) / cc_n
                    worst_comp_halo_vis = max(worst_comp_halo_vis, chv)
                touches_frame = sy0.start == 0 or sy0.stop == h or sx0.start == 0 or sx0.stop == w
                if sup < COMP_EDGE_MIN and not touches_frame and not _pocket_visible(comp_sub, vis[sl], a.size):
                    pocket_cands.append((int(lab), sup, comp_sub, sl))
                else:
                    worst_comp = min(worst_comp, sup)
                    if sup < COMP_EDGE_MIN:
                        bad_comp_frac += int(areas[lab]) / a.size

            if pocket_cands:
                cand_mask = np.zeros(n + 1, dtype=bool)
                for lab, _, _, _ in pocket_cands:
                    cand_mask[lab] = True
                silhouette = _enclosed_silhouette(a & ~cand_mask[labels])
                for lab, sup, comp_sub, sl in pocket_cands:
                    if float(silhouette[sl][comp_sub].mean()) >= 0.9:
                        continue
                    worst_comp = min(worst_comp, sup)
                    bad_comp_frac += int(areas[lab]) / a.size

    signals = {"halo": round(halo, 4), "halo_visible": round(halo_visible, 4),
               "worst_comp_halo_vis": round(worst_comp_halo_vis, 4),
               "vis_remnant_frac": round(vis_remnant_frac, 4),
               "dropped_ink": round(dropped_ink, 4),
               "worst_elem_drop": round(worst_elem_drop, 4),
               "worst_comp_support": round(worst_comp, 4),
               "bad_comp_frac": round(bad_comp_frac, 4),
               "kept_frac": round(float(a.mean()), 4),
               "gratuitous_ink": round(gratuitous, 4),
               "mottle": round(mottle, 4),
               "unremoved_plate": 1.0 if unremoved_plate else 0.0,
               "ext_ground_kept": round(ext_ground_kept, 4)}

    if unremoved_plate:
        return GateVerdict(False, "remnant/plate: background border unremoved", signals)
    if halo_visible > HALO_MAX or worst_comp_halo_vis > HALO_MAX or vis_remnant_frac >= COMP_MIN_FRAC:
        return GateVerdict(False, "halo: ground-colored contour visible on garment", signals)
    if dropped_ink > DROPPED_VIS_MAX:
        return GateVerdict(False, "over-crop: dropped garment-visible ink", signals)
    if worst_elem_drop > ELEMENT_DROP_MAX:
        return GateVerdict(False, "over-crop: design element destroyed", signals)
    if bad_comp_frac > 0.0:
        return GateVerdict(False, "remnant/plate: kept component without edge support", signals)
    if gratuitous > INK_BUDGET_MAX:
        return GateVerdict(False, "ink budget: gratuitous garment-colored coverage", signals)
    return GateVerdict(True, "clean", signals)
