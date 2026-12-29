"""Model, loss, dataset, training split, and pretrained round-trip tests (requires torch)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from knockout.dataset import MatteDataset  # noqa: E402
from knockout.gate import channel_grad  # noqa: E402
from knockout.losses import _grad_mag, matte_loss  # noqa: E402
from knockout.model import KnockoutMatte  # noqa: E402
from knockout.train import pick_device, split_pools  # noqa: E402


def _make_pool(root: Path, n: int, size: tuple[int, int] = (48, 32)) -> Path:
    (root / "input").mkdir(parents=True)
    (root / "alpha").mkdir(parents=True)
    with (root / "manifest.jsonl").open("w") as f:
        for i in range(n):
            sid = f"{i:04d}"
            img = Image.new("RGB", size, (255, 255, 255))
            # Make each sample's input bytes distinct so content-hash grouping splits them cleanly.
            img.paste(((180 + i * 7) % 256, (30 + i * 11) % 256, (40 + i * 13) % 256), (8, 8, size[0] - 8, size[1] - 8))
            img.save(root / "input" / f"{sid}.png")
            a = Image.new("L", size, 0)
            a.paste(255, (8, 8, size[0] - 8, size[1] - 8))
            a.save(root / "alpha" / f"{sid}.png")
            f.write(json.dumps({"id": sid, "input": f"input/{sid}.png",
                                "alpha": f"alpha/{sid}.png", "bg_hex": "#ffffff",
                                "src": f"src_{i:04d}.png"}) + "\n")
    return root


def test_model_attributes_and_forward() -> None:
    m = KnockoutMatte(in_ch=4, width=8, depth=4)
    assert (m.in_ch, m.width, m.depth) == (4, 8, 4)
    y = m(torch.zeros(1, 4, 32, 32))
    assert y.shape == (1, 1, 32, 32)
    with pytest.raises(ValueError):
        m(torch.zeros(1, 4, 30, 32))


def test_grad_mag_matches_gate_channel_grad_including_borders() -> None:
    rng = np.random.default_rng(0)
    rgb_np = rng.random((32, 32, 3), dtype=np.float32)
    # Sharp step right on row 0 and col 0 to exercise one-sided border derivatives
    rgb_np[0, :, :] = 0.0
    rgb_np[1, :, :] = 0.06
    g_gate = channel_grad(rgb_np)
    g_loss = _grad_mag(torch.from_numpy(rgb_np).permute(2, 0, 1)[None])[0, 0].numpy()
    np.testing.assert_allclose(g_loss, g_gate, atol=1e-5)


def test_matte_loss_continuous_across_threshold_and_small_maps() -> None:
    target = torch.ones(1, 1, 16, 16)
    rgb = torch.ones(1, 3, 16, 16)
    dist = torch.zeros(1, 1, 16, 16)
    garment = torch.ones(1, 3)

    l_neg = matte_loss(torch.full((1, 1, 16, 16), -1e-4), target, rgb=rgb, dist=dist, garment=garment)
    l_pos = matte_loss(torch.full((1, 1, 16, 16), +1e-4), target, rgb=rgb, dist=dist, garment=garment)
    assert abs(float(l_pos - l_neg)) < 1e-3, f"discontinuity across logit=0: {l_neg} vs {l_pos}"

    logits = torch.full((1, 1, 16, 16), -0.5, requires_grad=True)
    loss = matte_loss(logits, target, rgb=rgb, dist=dist, garment=garment)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and (logits.grad < 0).all()  # pushes logits UP toward target=1


def test_dataset_pads_non_square_rgb_and_validates_sizes(tmp_path: Path) -> None:
    pool = _make_pool(tmp_path / "p", 1, size=(64, 32))
    ds = MatteDataset(pool, size=64, pad_to_square=True)
    x, y, bg = ds[0]
    assert x.shape == (4, 64, 64) and y.shape == (1, 64, 64) and bg.shape == (3,)
    # top/bottom 16px pad rows are white ground with alpha=0; center is red artwork
    assert y[0, :16, :].sum().item() == 0.0
    assert y[0, 48:, :].sum().item() == 0.0
    assert x[0, 32, 32].item() > 0.7 and x[1, 32, 32].item() < 0.2

    # Mismatched RGB/alpha sizes must fail explicitly
    Image.new("L", (16, 16), 255).save(pool / "alpha" / "0000.png")
    with pytest.raises(ValueError):
        _ = ds[0]

    # A 1px horizontal stroke downsampled from 64px to 32px must not vanish under binarization
    thin = tmp_path / "thin"
    (thin / "input").mkdir(parents=True)
    (thin / "alpha").mkdir(parents=True)
    Image.new("RGB", (64, 64), (0, 0, 0)).save(thin / "input" / "0.png")
    a_arr = np.zeros((64, 64), np.uint8)
    a_arr[31, 8:56] = 255
    Image.fromarray(a_arr, "L").save(thin / "alpha" / "0.png")
    (thin / "manifest.jsonl").write_text(
        json.dumps({"id": "0", "input": "input/0.png", "alpha": "alpha/0.png", "bg_hex": "#000000"}) + "\n"
    )
    _, y_thin, _ = MatteDataset(thin, size=32)[0]
    assert float(y_thin.sum().item()) >= 20.0


def test_split_pools_prevents_leakage_and_rejects_invalid(tmp_path: Path) -> None:
    pool = _make_pool(tmp_path / "teacher", 10, size=(32, 32))
    # Duplicate row 0's exact input bytes into row 1: both must stay on the same side of the split.
    (pool / "input" / "0001.png").write_bytes((pool / "input" / "0000.png").read_bytes())
    train_ds, val_ds, summary = split_pools([pool, pool, pool], size=32, val_frac=0.2)
    assert summary == [(pool.resolve(), 10, 3)]
    val_indices = set(val_ds.indices)
    assert (0 in val_indices) == (1 in val_indices), "duplicate byte inputs straddled train/val"
    for sub in train_ds.datasets:
        assert val_indices.isdisjoint(set(sub.indices))

    # Out-of-range val_frac must raise instead of silently clamping
    for bad_vf in (0.0, -0.1, 1.0, 1.5):
        with pytest.raises(ValueError):
            split_pools([pool], size=32, val_frac=bad_vf)

    # Cross-shard (multi-pool) global foreground-source disjointness: 4 shards sharing 20
    # foreground sources across single- and multi-element rows must have ZERO source overlap.
    shard_dirs: list[Path] = []
    rng_s = np.random.default_rng(123)
    for si in range(4):
        sp = tmp_path / f"shard_{si:02d}"
        (sp / "input").mkdir(parents=True)
        (sp / "alpha").mkdir(parents=True)
        with (sp / "manifest.jsonl").open("w") as mf:
            for ri in range(15):
                sid = f"{si}_{ri:03d}"
                img = Image.new("RGB", (32, 32), (255, 255, 255))
                img.paste(((20 + si * 40 + ri * 7) % 256, (50 + ri * 9) % 256, 120), (6, 6, 26, 26))
                img.save(sp / "input" / f"{sid}.png")
                a = Image.new("L", (32, 32), 0)
                a.paste(255, (6, 6, 26, 26))
                a.save(sp / "alpha" / f"{sid}.png")
                n_el = 1 if ri < 10 else 2
                srcs = [f"fg_{int(k):02d}.png" for k in rng_s.choice(20, size=n_el, replace=False)]
                mf.write(json.dumps({
                    "id": sid, "input": f"input/{sid}.png", "alpha": f"alpha/{sid}.png",
                    "bg_hex": "#ffffff", "sources": srcs,
                }) + "\n")
        shard_dirs.append(sp)
    tr_s, va_s, _ = split_pools(shard_dirs, size=32, val_frac=0.25, seed=7)
    tr_parts = tr_s.datasets if hasattr(tr_s, "datasets") else [tr_s]
    va_parts = va_s.datasets if hasattr(va_s, "datasets") else [va_s]
    tr_srcs = {s for sub in tr_parts for i in sub.indices for s in sub.dataset.items[i]["sources"]}
    va_srcs = {s for sub in va_parts for i in sub.indices for s in sub.dataset.items[i]["sources"]}
    assert tr_srcs and va_srcs and tr_srcs.isdisjoint(va_srcs)

    # Singleton pool alone cannot form an independent validation split
    single = _make_pool(tmp_path / "single", 1, size=(32, 32))
    with pytest.raises(ValueError):
        split_pools([single, single], size=32, val_frac=0.2)

    # Device validation rejects unknown names
    with pytest.raises(ValueError):
        pick_device("tpu")


def test_pretrained_roundtrip_and_strict_checks(tmp_path: Path) -> None:
    pytest.importorskip("safetensors")
    from knockout.pretrained import from_pretrained, save_pretrained

    m = KnockoutMatte(in_ch=4, width=8, depth=4).eval()
    with pytest.raises(ValueError):
        save_pretrained(m, tmp_path / "bad", width=16)
    out = save_pretrained(m, tmp_path / "weights")
    m2 = from_pretrained(out)
    assert (m2.in_ch, m2.width, m2.depth) == (4, 8, 4)
    x = torch.randn(1, 4, 32, 32)
    with torch.no_grad():
        torch.testing.assert_close(m(x), m2(x))
    with pytest.raises(FileNotFoundError):
        from_pretrained(tmp_path / "missing_local_dir")


def test_export_onnx_parity_and_preserves_existing_on_failure(tmp_path: Path) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from knockout.export_onnx import _parity_metrics, export

    # Production uint8 boundary flips (127->128 and 191->192) must be detected even with tiny Δlogit
    _, f05, _ = _parity_metrics(np.full((1, 1, 4, 4), 0.0078, np.float32), np.full((1, 1, 4, 4), 0.0079, np.float32))
    _, _, fhyg = _parity_metrics(np.full((1, 1, 4, 4), 1.114, np.float32), np.full((1, 1, 4, 4), 1.115, np.float32))
    assert f05 == 16 and fhyg == 16

    m = KnockoutMatte(in_ch=4, width=8, depth=4).eval()
    ckpt = tmp_path / "best.pt"
    torch.save({"model": m.state_dict(), "in_ch": 4, "width": 8, "depth": 4}, ckpt)
    pool = _make_pool(tmp_path / "val", 2, size=(32, 32))
    out = tmp_path / "nested" / "model.onnx"
    export(ckpt, out, size=32, parity_data=pool)
    assert out.exists() and out.stat().st_size > 0
    assert (out.stat().st_mode & 0o777) == 0o644
    assert not list(out.parent.glob(".*.tmp"))

    # NaN weights must fail parity and leave the existing valid .onnx intact
    orig_bytes = out.read_bytes()
    bad_sd = {k: v.clone() for k, v in m.state_dict().items()}
    bad_sd["outc.bias"].fill_(float("nan"))
    bad_ckpt = tmp_path / "nan.pt"
    torch.save({"model": bad_sd, "in_ch": 4, "width": 8, "depth": 4}, bad_ckpt)
    with pytest.raises(SystemExit):
        export(bad_ckpt, out, size=32)
    assert out.read_bytes() == orig_bytes
    assert not list(out.parent.glob(".*.tmp"))

    # Native-resolution post-op alpha divergence must fail parity even when logits match closely
    import knockout.export_onnx as eo

    orig_cleanup = eo.cleanup_alpha
    call_n = {"i": 0}

    def _divergent_cleanup(a, *args, **kwargs):
        call_n["i"] += 1
        res = orig_cleanup(a, *args, **kwargs)
        if call_n["i"] % 2 == 0:
            res = res.copy()
            res[:8, :8] = 1.0 - res[:8, :8]  # flip 64/1024 px (>5e-4)
        return res

    eo.cleanup_alpha = _divergent_cleanup
    try:
        with pytest.raises(SystemExit):
            export(ckpt, out, size=32, parity_data=pool)
    finally:
        eo.cleanup_alpha = orig_cleanup
    assert out.read_bytes() == orig_bytes
