"""Load and save knockout weights in the Hugging Face format (config.json + safetensors).

    from knockout.pretrained import from_pretrained
    model = from_pretrained("vaybel/dtg-knockout")      # downloads from the Hub
    model = from_pretrained("weights/model")            # or a local dir

Weights ship as `model.safetensors` (no pickle — safe to load from untrusted sources) plus a
`config.json` carrying the architecture (width/depth). Convert a training checkpoint with:

    python -m knockout.pretrained --ckpt checkpoints/best.pt --out weights/model
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .model import KnockoutMatte


def save_pretrained(
    model: KnockoutMatte,
    out_dir: str | Path,
    *,
    width: int | None = None,
    depth: int | None = None,
    in_ch: int | None = None,
) -> Path:
    actual_w = getattr(model, "width", 32)
    actual_d = getattr(model, "depth", 4)
    actual_c = getattr(model, "in_ch", 4)
    if width is not None and width != actual_w:
        raise ValueError(f"width override {width} does not match model.width={actual_w}")
    if depth is not None and depth != actual_d:
        raise ValueError(f"depth override {depth} does not match model.depth={actual_d}")
    if in_ch is not None and in_ch != actual_c:
        raise ValueError(f"in_ch override {in_ch} does not match model.in_ch={actual_c}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    w_fd, w_tmp = tempfile.mkstemp(prefix=".model.", suffix=".safetensors.tmp", dir=out)
    os.close(w_fd)
    c_fd, c_tmp = tempfile.mkstemp(prefix=".config.", suffix=".json.tmp", dir=out)
    os.close(c_fd)
    try:
        save_file(model.state_dict(), w_tmp)
        os.chmod(w_tmp, 0o644)
        Path(c_tmp).write_text(
            json.dumps({"arch": "KnockoutMatte", "in_ch": actual_c, "width": actual_w, "depth": actual_d}, indent=2)
            + "\n",
            encoding="utf-8",
        )
        os.chmod(c_tmp, 0o644)
        os.replace(w_tmp, out / "model.safetensors")
        os.replace(c_tmp, out / "config.json")
    except BaseException:
        Path(w_tmp).unlink(missing_ok=True)
        Path(c_tmp).unlink(missing_ok=True)
        raise
    return out


def from_pretrained(
    repo_or_path: str | Path,
    device: str = "cpu",
    *,
    local_only: bool = False,
) -> KnockoutMatte:
    """Build a KnockoutMatte and load weights from a local dir or a Hugging Face repo id."""
    is_local_hint = local_only or isinstance(repo_or_path, Path) or str(repo_or_path).startswith((".", "/", "~"))
    p = Path(repo_or_path).expanduser()
    if (p / "config.json").exists():
        cfg = json.loads((p / "config.json").read_text())
        wpath = p / "model.safetensors"
    elif is_local_hint or p.exists():
        raise FileNotFoundError(f"local pretrained dir missing config.json: {p}")
    else:
        from huggingface_hub import hf_hub_download

        cfg = json.loads(Path(hf_hub_download(str(repo_or_path), "config.json")).read_text())
        wpath = hf_hub_download(str(repo_or_path), "model.safetensors")
    model = KnockoutMatte(in_ch=cfg.get("in_ch", 4), width=cfg.get("width", 32), depth=cfg.get("depth", 4))
    model.load_state_dict(load_file(str(wpath)))
    return model.to(device).eval()


def _main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Convert a training checkpoint to the pretrained format.")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    c, w, d = ck.get("in_ch", 4), ck.get("width", 32), ck.get("depth", 4)
    m = KnockoutMatte(in_ch=c, width=w, depth=d)
    m.load_state_dict(ck["model"])
    print("saved pretrained ->", save_pretrained(m, args.out))


if __name__ == "__main__":
    _main()
