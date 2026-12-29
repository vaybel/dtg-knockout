"""Export a training checkpoint to ONNX for torch-free deployment.

The deployment target only needs onnxruntime + numpy/scipy: the model becomes a .onnx graph
and the deterministic post-ops (refine/cleanup/gate) are already numpy. Includes a parity
check — the exported graph must match the torch model before it is written to the destination.

    python -m knockout.export_onnx --ckpt checkpoints/best.pt --out weights/knockout.onnx
"""

from __future__ import annotations

import argparse
import inspect
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from .cleanup import HYGIENE_CONF_KEEP, cleanup_alpha
from .gate import gate
from .metrics import color_distance, hex_to_rgb01
from .model import KnockoutMatte
from .refine import refine_alpha

# Production converts sigmoid(logits) to uint8 via truncation `(prob * 255).astype(np.uint8)`
# before resizing and thresholding at 0.5 (128/255) and HYGIENE_CONF_KEEP (192/255).
_U8_BIN_THRESH = int(math.ceil(0.5 * 255.0))       # 128
_U8_HYG_THRESH = int(math.ceil(HYGIENE_CONF_KEEP * 255.0))  # 192


def _prod_conf_u8(logits: np.ndarray) -> np.ndarray:
    """Exact uint8 probability quantization matching production model_knockout._infer."""
    prob = 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -60.0, 60.0)))
    return (prob.astype(np.float32) * 255.0).astype(np.uint8)


def _parity_metrics(ref: np.ndarray, got: np.ndarray) -> tuple[float, int, int]:
    """Compare torch vs ONNX logits using production's uint8 quantized decision boundaries."""
    if not (np.isfinite(ref).all() and np.isfinite(got).all()):
        raise SystemExit("parity check FAILED: non-finite logits detected — do not ship")
    max_diff = float(np.abs(ref - got).max())
    ref_u8 = _prod_conf_u8(ref)
    got_u8 = _prod_conf_u8(got)
    flips_05 = int(((ref_u8 >= _U8_BIN_THRESH) != (got_u8 >= _U8_BIN_THRESH)).sum())
    flips_hyg = int(((ref_u8 >= _U8_HYG_THRESH) != (got_u8 >= _U8_HYG_THRESH)).sum())
    return max_diff, flips_05, flips_hyg


def export(
    ckpt_path: str | Path,
    out_path: str | Path,
    size: int = 768,
    opset: int = 17,
    parity_data: Path | None = None,
) -> None:
    if size < 16 or size % 16 != 0:
        raise ValueError(f"export size must be a positive multiple of 16, got {size}")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = KnockoutMatte(
        in_ch=ck.get("in_ch", 4), width=ck.get("width", 32), depth=ck.get("depth", 4)
    ).eval()
    model.load_state_dict(ck["model"])

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp", dir=out.parent)
    os.close(fd)
    tmp = Path(tmp_str)

    try:
        dummy = torch.zeros(1, model.in_ch, size, size)
        export_kw: dict = {
            "input_names": ["input"],
            "output_names": ["logits"],
            "dynamic_axes": {
                "input": {0: "batch", 2: "height", 3: "width"},
                "logits": {0: "batch", 2: "height", 3: "width"},
            },
            "opset_version": opset,
        }
        sig = inspect.signature(torch.onnx.export)
        if "dynamo" in sig.parameters:
            export_kw["dynamo"] = False
        if "external_data" in sig.parameters and export_kw.get("dynamo") is not False:
            export_kw["external_data"] = False

        torch.onnx.export(model, (dummy,), str(tmp), **export_kw)

        import onnxruntime as ort

        sess = ort.InferenceSession(str(tmp), providers=["CPUExecutionProvider"])

        def parity(x: np.ndarray) -> tuple[float, int, int, np.ndarray, np.ndarray]:
            with torch.no_grad():
                ref = model(torch.from_numpy(x)).numpy()
            got = sess.run(None, {"input": x})[0]
            max_diff, flips_05, flips_hyg = _parity_metrics(ref, got)
            return max_diff, flips_05, flips_hyg, ref, got

        # Check both production uint8 decision boundaries (128/255 and 192/255) plus logit diff.
        rng = np.random.default_rng(0)
        worst, flips, hflips, total = 0.0, 0, 0, 0
        for _ in range(4):
            d, f, hf, _, _ = parity(rng.random((1, model.in_ch, size, size), dtype=np.float32))
            worst, flips, hflips, total = max(worst, d), flips + f, hflips + hf, total + size * size
        print(
            f"exported {out}  noise: max|Δlogit|={worst:.2e} "
            f"flips@u8>=128={flips / total:.1e} flips@u8>=192={hflips / total:.1e}"
        )
        if worst > 5e-3 or flips / total > 1e-4 or hflips / total > 1e-4:
            raise SystemExit("parity check FAILED on random inputs — do not ship this export")
        if parity_data is not None:
            from PIL import Image
            from .dataset import MatteDataset

            ds = MatteDataset(parity_data, size=size)
            if len(ds) == 0:
                raise SystemExit(f"parity_data is empty: {parity_data}")
            worst, flips, hflips, total, gate_mismatches = 0.0, 0, 0, 0, 0
            native_flips, native_total = 0, 0
            for i, it in enumerate(ds.items):
                bg01 = hex_to_rgb01(it["bg_hex"])
                with Image.open(ds.root / it["input"]) as im_rgb:
                    rgb01 = np.asarray(im_rgb.convert("RGB"), np.float32) / 255.0
                h, w = rgb01.shape[:2]
                side = max(h, w)
                canvas = np.broadcast_to(bg01, (side, side, 3)).copy()
                y0, x0 = (side - h) // 2, (side - w) // 2
                canvas[y0 : y0 + h, x0 : x0 + w] = rgb01
                small = (
                    np.asarray(
                        Image.fromarray((canvas * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR),
                        np.float32,
                    )
                    / 255.0
                )
                dist = color_distance(small, bg01).astype(np.float32)
                x = np.concatenate([small, dist[:, :, None]], axis=-1).transpose(2, 0, 1)[None]
                d, f, hf, ref_l, got_l = parity(x)
                worst, flips, hflips, total = max(worst, d), flips + f, hflips + hf, total + size * size

                # Native-resolution uint8 resize + post-op + gate agreement (exact prod path).
                def _prod_post(logits_2d: np.ndarray) -> tuple[np.ndarray, bool]:
                    u8 = _prod_conf_u8(logits_2d)
                    up = (
                        np.asarray(Image.fromarray(u8).resize((side, side), Image.BILINEAR), np.float32)
                        / 255.0
                    )
                    conf = up[y0 : y0 + h, x0 : x0 + w]
                    a0 = (conf >= 0.5).astype(np.float32)
                    a1 = cleanup_alpha(refine_alpha(a0, rgb01, bg01), rgb01, bg01, conf01=conf, garment01=bg01)
                    return a1, gate(a1, rgb01, bg01, garment01=bg01).accept

                a_ref, acc_ref = _prod_post(ref_l[0, 0])
                a_got, acc_got = _prod_post(got_l[0, 0])
                native_flips += int(((a_ref >= 0.5) != (a_got >= 0.5)).sum())
                native_total += a_ref.size
                if acc_ref != acc_got:
                    gate_mismatches += 1
            native_flip_rate = native_flips / max(native_total, 1)
            print(
                f"  real inputs ({len(ds)}): max|Δlogit|={worst:.2e} "
                f"flips@u8>=128={flips / total:.1e} flips@u8>=192={hflips / total:.1e} "
                f"native_alpha_flips={native_flip_rate:.1e} gate_mismatches={gate_mismatches}"
            )
            if (
                worst > 5e-3
                or flips / total > 2e-4
                or hflips / total > 2e-4
                or native_flip_rate > 5e-4
                or gate_mismatches > 0
            ):
                raise SystemExit("parity check FAILED on real inputs — do not ship this export")
        os.chmod(tmp, 0o644)
        os.replace(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, default=768)
    p.add_argument("--parity-data", type=Path, default=None,
                    help="MatteDataset dir for a real-input native-res + gate parity check")
    args = p.parse_args()
    export(args.ckpt, args.out, args.size, parity_data=args.parity_data)


if __name__ == "__main__":
    main()
