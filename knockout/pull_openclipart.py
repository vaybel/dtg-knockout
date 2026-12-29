"""Rasterize CC0 Openclipart SVGs into transparent-PNG foregrounds (perfect alpha labels).

Streams `nyuuzyou/openclipart` (metadata only — no 22GB download), rasterizes each inline
svg_content with cairosvg, keeps renders whose alpha fraction is in a usable band (real
transparent shape, not a full-canvas fill). Vector diversity is the proven OOD lever.

Run:
    python -m knockout.pull_openclipart --n 10000 --out data/fg_openclipart
"""

from __future__ import annotations

import argparse
import os
import signal
import tempfile
from pathlib import Path

import numpy as np


class _Timeout(Exception):
    pass


def _write_cursor(path: Path, seen: int) -> None:
    fd, tmp = tempfile.mkstemp(prefix=".cursor.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(f"{seen}\n")
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _save_png_atomic(im, dst: Path) -> None:
    fd, tmp = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=dst.parent)
    os.close(fd)
    try:
        im.save(tmp, format="PNG")
        os.chmod(tmp, 0o644)
        os.replace(tmp, dst)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _is_valid_png(path: Path) -> bool:
    from PIL import Image

    try:
        with Image.open(path) as im:
            im.load()
        return True
    except Exception:
        return False


def _rasterize(svg: str, size: int, seconds: int) -> bytes:
    """Rasterize with a wall-clock SIGALRM cap (best-effort; C calls may delay signal delivery)."""
    import cairosvg

    def _alarm(_sig, _frame):
        raise _Timeout

    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(seconds)
    try:
        return cairosvg.svg2png(bytestring=svg.encode(), output_width=size, output_height=size)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--out", type=Path, default=Path("data/fg_openclipart"))
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--max-attempts", type=int, default=60000)
    ap.add_argument("--svg-timeout", type=int, default=5, help="seconds per SVG before skip")
    ap.add_argument("--allow-short", action="store_true",
                    help="exit 0 even if fewer than --n valid renders were collected")
    args = ap.parse_args()

    # Fail loudly up front if required runtime dependencies are missing instead of silently
    # skipping every SVG in the stream loop.
    import cairosvg  # noqa: F401
    from datasets import load_dataset
    from PIL import Image

    args.out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("nyuuzyou/openclipart", split="train", streaming=True)
    existing = sorted(args.out.glob("ocal_*.png"))
    valid_existing = 0
    for p in existing:
        if _is_valid_png(p):
            valid_existing += 1
        else:
            p.unlink(missing_ok=True)
    kept = valid_existing
    cursor_path = args.out / "_cursor.txt"
    skip_seen = int(cursor_path.read_text().strip()) if cursor_path.exists() else kept
    seen = attempts = timeouts = errors = 0
    import io

    try:
        for row in ds:
            if kept >= args.n or attempts >= args.max_attempts:
                break
            svg = row.get("svg_content")
            if not svg or "<svg" not in svg:
                continue
            seen += 1
            # Stable source-row identity prevents duplicates or overwrites after a killed run.
            dst = args.out / f"ocal_{seen:07d}.png"
            if seen <= skip_seen or dst.exists():
                continue
            attempts += 1
            try:
                png = _rasterize(svg, args.size, args.svg_timeout)
                with Image.open(io.BytesIO(png)) as opened:
                    im = opened.convert("RGBA")
            except _Timeout:
                timeouts += 1
                continue
            except Exception:
                errors += 1
                continue
            frac = float((np.asarray(im.getchannel("A")) > 16).mean())
            if not (0.02 <= frac <= 0.95):
                continue
            _save_png_atomic(im, dst)
            kept += 1
            if kept % 250 == 0:
                _write_cursor(cursor_path, seen)
                print(
                    f"{kept}/{args.n} kept ({attempts} attempts, {timeouts} timed out, {errors} errors)",
                    flush=True,
                )
    finally:
        if seen > skip_seen:
            _write_cursor(cursor_path, seen)

    print(
        f"DONE: {kept}/{args.n} foregrounds -> {args.out} "
        f"({attempts} attempts, {timeouts} timed out, {errors} errors)"
    )
    if kept < args.n and not args.allow_short:
        raise SystemExit(f"FATAL: collected {kept}/{args.n} foregrounds (pass --allow-short to accept)")


if __name__ == "__main__":
    main()
