"""Evaluate a checkpoint on the padded square training view (GT scores + post-ops + gate).

Three stages are reported at the training square resolution ``--size``: raw model output,
refined output, and the training-view post-op chain (refine -> confidence-guarded cleanup ->
``knockout.gate.gate``). Note: production runs post-ops and gating after upsampling back to
native image resolution with drift-aware ground selection, so read training-view numbers only
against other training-view runs at the same ``--size``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .cleanup import cleanup_alpha
from .dataset import MatteDataset
from .gate import gate
from .metrics import boundary_ground_residue, gt_scores
from .model import KnockoutMatte
from .refine import refine_alpha
from .train import pick_device

RESIDUE_ACCEPT = 0.02  # legacy halo-only contour residue threshold


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--size", type=int, default=320)
    p.add_argument("--device", default="auto")
    p.add_argument("--threshold", type=float, default=0.5)
    args = p.parse_args()

    device = pick_device(args.device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    model = KnockoutMatte(
        in_ch=ckpt.get("in_ch", 4), width=ckpt.get("width", 32), depth=ckpt.get("depth", 4)
    ).to(device).eval()
    model.load_state_dict(ckpt["model"])

    ds = MatteDataset(args.data, size=args.size)
    if len(ds) == 0:
        raise SystemExit(f"empty dataset: {args.data}")
    loader = DataLoader(ds, batch_size=8)
    agg = {"iou": 0.0, "over_crop": 0.0, "under_crop": 0.0, "sad": 0.0}
    agg_ref = dict.fromkeys(agg, 0.0)
    agg_prod = dict.fromkeys(agg, 0.0)
    res_raw, res_ref, res_prod = [], [], []
    acc_raw = acc_ref = acc_prod = 0
    gate_raw = gate_ref = gate_prod = 0
    n = 0
    for x, y, bg in loader:
        pred = torch.sigmoid(model(x.to(device))).cpu().numpy()
        y_np = y.numpy()
        bg_np = bg.numpy()
        for b in range(pred.shape[0]):
            a = (pred[b, 0] >= args.threshold).astype(np.float32)
            gt = y_np[b, 0]
            for k, v in gt_scores(a, gt).items():
                agg[k] += v
            rgb01 = x[b, :3].permute(1, 2, 0).numpy()
            bg01 = bg_np[b]
            ar = refine_alpha(a, rgb01, bg01)
            for k, v in gt_scores(ar, gt).items():
                agg_ref[k] += v
            # the shipped alpha: cleanup sees the soft prediction, and the garment is the ground
            ap = cleanup_alpha(ar, rgb01, bg01, conf01=pred[b, 0], garment01=bg01)
            for k, v in gt_scores(ap, gt).items():
                agg_prod[k] += v
            r = boundary_ground_residue(a, rgb01, bg01)
            rr = boundary_ground_residue(ar, rgb01, bg01)
            rp = boundary_ground_residue(ap, rgb01, bg01)
            res_raw.append(r)
            res_ref.append(rr)
            res_prod.append(rp)
            acc_raw += int(r <= RESIDUE_ACCEPT)
            acc_ref += int(rr <= RESIDUE_ACCEPT)
            acc_prod += int(rp <= RESIDUE_ACCEPT)
            gate_raw += int(gate(a, rgb01, bg01, garment01=bg01).accept)
            gate_ref += int(gate(ar, rgb01, bg01, garment01=bg01).accept)
            gate_prod += int(gate(ap, rgb01, bg01, garment01=bg01).accept)
            n += 1

    def report(
        tag: str, scores: dict[str, float], residues: list[float],
        residue_acc: int, gate_acc: int,
    ) -> None:
        print(tag)
        for k, v in scores.items():
            print(f"  {k}: {v / n:.4f}")
        print(f"  boundary_residue mean={np.mean(residues):.4f} p90={np.percentile(residues, 90):.4f}")
        print(f"  residue accept-rate (<={RESIDUE_ACCEPT}): {residue_acc / n:.3f}")
        print(f"  gate accept-rate (knockout.gate): {gate_acc / n:.3f}")

    print(f"N={n}")
    report("raw model output:", agg, res_raw, acc_raw, gate_raw)
    report("refined (refine -> gate):", agg_ref, res_ref, acc_ref, gate_ref)
    report("training-view chain (refine -> cleanup -> gate):", agg_prod, res_prod, acc_prod, gate_prod)


if __name__ == "__main__":
    main()
