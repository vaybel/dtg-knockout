"""Training loop for the known-background matting model (MPS / CUDA / CPU)."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from tqdm import tqdm

from .dataset import MatteDataset
from .losses import matte_loss
from .metrics import gt_scores
from .model import KnockoutMatte, param_count


def pick_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cpu":
        return torch.device("cpu")
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("requested device 'mps' is not available")
        return torch.device("mps")
    if name == "cuda" or name.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise ValueError(f"requested device {name!r} is not available")
        return torch.device(name)
    raise ValueError(f"unsupported device {name!r}; expected auto, cpu, mps, or cuda[:N]")


def _input_sha256(ds: MatteDataset, idx: int) -> str:
    p = ds.root / ds.items[idx]["input"]
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _item_sources(it: dict) -> list[str]:
    srcs = it.get("sources")
    if isinstance(srcs, list):
        real = [s for s in srcs if isinstance(s, str) and s and s != "<inline>"]
        if real:
            return real
    src = it.get("src")
    if isinstance(src, str) and src:
        return [src]
    return []


def split_pools(
    paths: list[Path], size: int, val_frac: float, seed: int = 0
) -> tuple[Dataset, Dataset, list[tuple[Path, int, int]]]:
    """Split pools into globally source- and content-disjoint train/val BEFORE oversampling.

    Pools that share foreground sources or identical input bytes (e.g. multiple shards of one
    composite pool) are partitioned jointly: every unique foreground source is assigned to
    train or validation ONCE across all pools, and mixed multi-element composites that combine
    train and validation sources are excluded from both splits so validation never shares a
    foreground or input hash with training. Repeated pool arguments oversample train only.
    """
    if not paths:
        raise ValueError("at least one dataset path is required")
    if not (0.0 < val_frac < 1.0):
        raise ValueError(f"val_frac must be in (0, 1), got {val_frac}")
    counts = Counter(p.resolve() for p in paths)
    ordered = list(dict.fromkeys(p.resolve() for p in paths))
    rng = random.Random(seed)

    datasets: list[MatteDataset] = []
    pool_hashes: list[list[str]] = []
    pool_sources: list[list[list[str]]] = []
    summary: list[tuple[Path, int, int]] = []
    for p in ordered:
        ds = MatteDataset(p, size=size)
        if len(ds) == 0:
            raise ValueError(f"empty dataset pool: {p}")
        datasets.append(ds)
        pool_hashes.append([_input_sha256(ds, i) for i in range(len(ds))])
        pool_sources.append([_item_sources(it) for it in ds.items])
        summary.append((p, len(ds), counts[p]))

    # Group pools that share any content hash or any foreground source into joint super-pools
    # (so e.g. 8 composite shards split as one global pool while a disjoint teacher pool keeps
    # its own stratified val fraction).
    n_pools = len(ordered)
    p_parent = list(range(n_pools))

    def _pfind(i: int) -> int:
        while p_parent[i] != i:
            p_parent[i] = p_parent[p_parent[i]]
            i = p_parent[i]
        return i

    def _punion(a: int, b: int) -> None:
        ra, rb = _pfind(a), _pfind(b)
        if ra != rb:
            p_parent[rb] = ra

    hash_owner: dict[str, int] = {}
    src_owner: dict[str, int] = {}
    for pi in range(n_pools):
        for h in pool_hashes[pi]:
            if h in hash_owner:
                _punion(hash_owner[h], pi)
            else:
                hash_owner[h] = pi
        for srcs in pool_sources[pi]:
            for s in srcs:
                if s in src_owner:
                    _punion(src_owner[s], pi)
                else:
                    src_owner[s] = pi

    super_pools: dict[int, list[int]] = defaultdict(list)
    for pi in range(n_pools):
        super_pools[_pfind(pi)].append(pi)

    tr_by_pool: list[list[int]] = [[] for _ in range(n_pools)]
    val_by_pool: list[list[int]] = [[] for _ in range(n_pools)]

    for root_pi in sorted(super_pools):
        pis = super_pools[root_pi]
        # Collect all rows (pool_idx, row_idx) in this super-pool.
        all_rows = [(pi, i) for pi in pis for i in range(len(datasets[pi]))]

        # Fuse sources that co-occur on byte-identical inputs so identical inputs never straddle.
        by_hash: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for pi, i in all_rows:
            by_hash[pool_hashes[pi][i]].append((pi, i))

        all_srcs_ordered = list(
            dict.fromkeys(s for pi, i in all_rows for s in pool_sources[pi][i])
        )
        src_to_id = {s: idx for idx, s in enumerate(all_srcs_ordered)}
        s_parent = list(range(len(all_srcs_ordered)))

        def _sfind(i: int) -> int:
            while s_parent[i] != i:
                s_parent[i] = s_parent[s_parent[i]]
                i = s_parent[i]
            return i

        def _sunion(a: int, b: int) -> None:
            ra, rb = _sfind(a), _sfind(b)
            if ra != rb:
                s_parent[rb] = ra

        for h_rows in by_hash.values():
            h_srcs = [src_to_id[s] for pi, i in h_rows for s in pool_sources[pi][i]]
            for sid in h_srcs[1:]:
                _sunion(h_srcs[0], sid)

        src_groups_map: dict[int, list[str]] = defaultdict(list)
        for s, sid in src_to_id.items():
            src_groups_map[_sfind(sid)].append(s)
        src_groups = [src_groups_map[k] for k in sorted(src_groups_map)]

        val_src_set: set[str] = set()
        tr_src_set: set[str] = set()
        if len(src_groups) >= 2:
            shuffled_groups = list(src_groups)
            rng.shuffle(shuffled_groups)
            k_val = max(1, min(len(shuffled_groups) - 1, round(len(shuffled_groups) * val_frac)))
            val_src_set = {s for g in shuffled_groups[:k_val] for s in g}
            tr_src_set = {s for g in shuffled_groups[k_val:] for s in g}

            def _classify_sourced(v_set: set[str], t_set: set[str]) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
                t_out: list[tuple[int, int]] = []
                v_out: list[tuple[int, int]] = []
                for pi, i in all_rows:
                    srcs = pool_sources[pi][i]
                    if not srcs:
                        continue
                    ss = set(srcs)
                    if ss <= v_set:
                        v_out.append((pi, i))
                    elif ss <= t_set:
                        t_out.append((pi, i))
                    # Mixed rows (spanning both train and val sources) are dropped from both
                    # splits so zero foreground identities leak across splits.
                return t_out, v_out

            s_tr, s_va = _classify_sourced(val_src_set, tr_src_set)
            # If random source assignment yielded no pure-val (or no pure-train) rows on a
            # small multi-element super-pool, pick one minimal-arity row's source groups for val.
            if not s_va or not s_tr:
                sourced_rows = [(pi, i) for pi, i in all_rows if pool_sources[pi][i]]
                rng.shuffle(sourced_rows)
                sourced_rows.sort(key=lambda r: len(set(pool_sources[r[0]][r[1]])))
                found = False
                for pi_c, i_c in sourced_rows:
                    seed_gids = {_sfind(src_to_id[s]) for s in pool_sources[pi_c][i_c]}
                    cand_v = {s for gid in seed_gids for s in src_groups_map[gid]}
                    cand_t = set(all_srcs_ordered) - cand_v
                    if not cand_t:
                        continue
                    ct, cv = _classify_sourced(cand_v, cand_t)
                    if ct and cv:
                        val_src_set, tr_src_set = cand_v, cand_t
                        s_tr, s_va = ct, cv
                        found = True
                        break
                if not found:
                    # No source-disjoint split exists for this super-pool: keep in train only.
                    val_src_set = set()
                    tr_src_set = set(all_srcs_ordered)
                    s_tr = [(pi, i) for pi, i in all_rows if pool_sources[pi][i]]
                    s_va = []
        elif len(src_groups) == 1:
            tr_src_set = set(all_srcs_ordered)
            s_tr = [(pi, i) for pi, i in all_rows if pool_sources[pi][i]]
            s_va = []
        else:
            s_tr, s_va = [], []

        for pi, i in s_tr:
            tr_by_pool[pi].append(i)
        for pi, i in s_va:
            val_by_pool[pi].append(i)

        # Assign any rows without source metadata by content-hash cluster, respecting any
        # hash already assigned by sourced rows above.
        assigned_tr_h = {pool_hashes[pi][i] for pi, i in s_tr}
        assigned_va_h = {pool_hashes[pi][i] for pi, i in s_va}
        dropped_h = {
            pool_hashes[pi][i]
            for pi, i in all_rows
            if pool_sources[pi][i] and (pi, i) not in set(s_tr) and (pi, i) not in set(s_va)
        }
        unsourced_by_h: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for pi, i in all_rows:
            if not pool_sources[pi][i]:
                unsourced_by_h[pool_hashes[pi][i]].append((pi, i))

        free_clusters: list[list[tuple[int, int]]] = []
        for h, rows_h in sorted(unsourced_by_h.items()):
            if h in assigned_tr_h:
                for pi, i in rows_h:
                    tr_by_pool[pi].append(i)
            elif h in assigned_va_h:
                for pi, i in rows_h:
                    val_by_pool[pi].append(i)
            elif h in dropped_h:
                continue
            else:
                free_clusters.append(rows_h)

        if len(free_clusters) == 1:
            for pi, i in free_clusters[0]:
                tr_by_pool[pi].append(i)
        elif len(free_clusters) >= 2:
            rng.shuffle(free_clusters)
            total_free = sum(len(cl) for cl in free_clusters)
            target_val = max(1, min(total_free - 1, round(total_free * val_frac)))
            u_va: list[tuple[int, int]] = []
            u_tr: list[tuple[int, int]] = []
            for cl in free_clusters:
                if len(u_va) < target_val and (u_tr or len(u_va) + len(cl) < total_free):
                    u_va.extend(cl)
                else:
                    u_tr.extend(cl)
            if not u_va:
                moved = free_clusters[-1]
                moved_set = set(moved)
                u_va = list(moved)
                u_tr = [r for r in u_tr if r not in moved_set]
            elif not u_tr:
                moved = free_clusters[-1]
                moved_set = set(moved)
                u_tr = list(moved)
                u_va = [r for r in u_va if r not in moved_set]
            for pi, i in u_tr:
                tr_by_pool[pi].append(i)
            for pi, i in u_va:
                val_by_pool[pi].append(i)

    train_parts: list[Dataset] = []
    val_parts: list[Dataset] = []
    train_hashes: set[str] = set()
    val_hashes: set[str] = set()
    train_sources: set[str] = set()
    val_sources: set[str] = set()

    for pi, p in enumerate(ordered):
        ds = datasets[pi]
        tr_idx = sorted(tr_by_pool[pi])
        va_idx = sorted(val_by_pool[pi])
        if tr_idx:
            train_parts.extend([Subset(ds, tr_idx)] * counts[p])
            train_hashes.update(pool_hashes[pi][i] for i in tr_idx)
            train_sources.update(s for i in tr_idx for s in pool_sources[pi][i])
        if va_idx:
            val_parts.append(Subset(ds, va_idx))
            val_hashes.update(pool_hashes[pi][i] for i in va_idx)
            val_sources.update(s for i in va_idx for s in pool_sources[pi][i])

    if not train_parts or not val_parts:
        raise ValueError("cannot form disjoint train and validation splits from the provided pools")
    hash_overlap = train_hashes & val_hashes
    if hash_overlap:
        raise RuntimeError(f"train/val content-hash leakage detected ({len(hash_overlap)} shared inputs)")
    src_overlap = train_sources & val_sources
    if src_overlap:
        raise RuntimeError(f"train/val foreground-source leakage detected ({len(src_overlap)} shared sources)")
    train_ds = train_parts[0] if len(train_parts) == 1 else ConcatDataset(train_parts)
    val_ds = val_parts[0] if len(val_parts) == 1 else ConcatDataset(val_parts)
    return train_ds, val_ds, summary


def _atomic_torch_save(payload: dict, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_str = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=dst.parent)
    os.close(fd)
    tmp = Path(tmp_str)
    try:
        torch.save(payload, tmp)
        os.chmod(tmp, 0o644)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


@torch.no_grad()
def evaluate(model: KnockoutMatte, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    agg = {"iou": 0.0, "over_crop": 0.0, "under_crop": 0.0, "sad": 0.0}
    n = 0
    for x, y, _bg in loader:
        logits = model(x.to(device))
        if not torch.isfinite(logits).all():
            raise SystemExit("non-finite logits during validation; aborting")
        pred = torch.sigmoid(logits).cpu().numpy()
        yy = y.numpy()
        for b in range(pred.shape[0]):
            scores = gt_scores(pred[b, 0], yy[b, 0])
            for k, v in scores.items():
                if not math.isfinite(v):
                    raise SystemExit(f"non-finite validation metric {k}={v}; aborting")
                agg[k] += v
            n += 1
    return {k: v / max(n, 1) for k, v in agg.items()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, nargs="+", required=True,
                   help="one or more manifest dirs; repeated dirs oversample train only")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--size", type=int, default=320)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--out", type=Path, default=Path("checkpoints"))
    p.add_argument("--depth", type=int, default=None, help="U-Net levels; default 4 (or init-from)")
    p.add_argument("--clip", type=float, default=1.0, help="grad-norm clip; 0 to disable")
    p.add_argument("--workers", type=int, default=0, help="DataLoader workers; 0 avoids MPS deadlock")
    p.add_argument("--max-steps", type=int, default=0, help="smoke cap; 0 = full epochs")
    p.add_argument("--init-from", type=Path, default=None,
                   help="warm-start: load model weights from this checkpoint before training")
    p.add_argument("--doctrine", action="store_true",
                   help="enable visibility/fringe/decisiveness/mottle loss terms")
    p.add_argument("--lam-v", type=float, default=1.0,
                   help="visibility-weight strength; lower to reduce close-color over-crop")
    args = p.parse_args()

    device = pick_device(args.device)
    train_ds, val_ds, summary = split_pools(args.data, size=args.size, val_frac=args.val_frac)
    print("pools: " + ", ".join(
        f"{p.name}={n}" + (f"x{mult}" if mult > 1 else "") for p, n, mult in summary
    ))
    train_ld = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=args.workers, drop_last=len(train_ds) >= args.batch)
    val_ld = DataLoader(val_ds, batch_size=args.batch, num_workers=args.workers)

    ck0 = torch.load(args.init_from, map_location=device, weights_only=True) if args.init_from else None
    ck_c = ck0.get("in_ch", 4) if ck0 else 4
    ck_w = ck0.get("width", 32) if ck0 else 32
    ck_d = ck0.get("depth", 4) if ck0 else 4
    if ck_c != 4:
        raise SystemExit(f"--init-from {args.init_from} has in_ch={ck_c}; training requires 4 channels")
    width = ck_w if args.width is None else args.width
    depth = ck_d if args.depth is None else args.depth
    if ck0 is not None and (width != ck_w or depth != ck_d):
        raise SystemExit(
            f"--init-from {args.init_from} has width={ck_w}, depth={ck_d}, "
            f"which does not match requested width={width}, depth={depth}"
        )
    model = KnockoutMatte(in_ch=4, width=width, depth=depth).to(device)
    if ck0 is not None:
        model.load_state_dict(ck0["model"])
        print(f"warm-started from {args.init_from} (width={width}, depth={depth})")
    print(f"device={device} params={param_count(model)/1e6:.2f}M train={len(train_ds)} val={len(val_ds)}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(args.epochs, 1))

    args.out.mkdir(parents=True, exist_ok=True)
    best_iou = -1.0
    for epoch in range(args.epochs):
        model.train()
        pbar = tqdm(train_ld, desc=f"epoch {epoch}")
        for step, (x, y, bg) in enumerate(pbar):
            x, y, bg = x.to(device), y.to(device), bg.to(device)
            opt.zero_grad()
            if args.doctrine:
                loss = matte_loss(model(x), y, rgb=x[:, :3], dist=x[:, 3:4], garment=bg,
                                  lam_v=args.lam_v)
            else:
                loss = matte_loss(model(x), y)
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss ({loss.item()}) at epoch {epoch} step {step}; aborting")
            loss.backward()
            if args.clip:
                try:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), args.clip, error_if_nonfinite=True
                    )
                except RuntimeError as exc:
                    raise SystemExit(f"non-finite gradient at epoch {epoch} step {step}: {exc}") from exc
            opt.step()
            pbar.set_postfix(loss=float(loss.detach()))
            if args.max_steps and step + 1 >= args.max_steps:
                break
        sched.step()
        if any(not torch.isfinite(param).all() for param in model.parameters()):
            raise SystemExit(f"non-finite model weights after epoch {epoch}; refusing to save checkpoint")
        m = evaluate(model, val_ld, device)
        print(f"epoch {epoch}: iou={m['iou']:.3f} over={m['over_crop']:.3f} "
              f"under={m['under_crop']:.3f} sad={m['sad']:.2f}")
        payload = {"model": model.state_dict(), "in_ch": model.in_ch, "width": width, "depth": depth}
        _atomic_torch_save(payload, args.out / "last.pt")
        if m["iou"] > best_iou:
            best_iou = m["iou"]
            _atomic_torch_save(payload, args.out / "best.pt")
        if args.max_steps:
            break


if __name__ == "__main__":
    main()
