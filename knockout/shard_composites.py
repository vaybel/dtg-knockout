"""Split a composite pool into N symlinked shard pools for resumable uploads.

Each shard is a valid MatteDataset directory (input/ + alpha/ symlinks + its own
manifest.jsonl) pointing back at the parent files at near-zero disk cost.

Run:
    python -m knockout.shard_composites --src data/composites --shards 8 --out-prefix comp
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
MARKER = ".knockout_shard"
_MARKER_OWNER = "owned_by=knockout.shard_composites"
_ALLOWED_TOP = {MARKER, ".shard_sha256", "manifest.jsonl", "input", "alpha"}


def _is_regular_file(path: Path) -> bool:
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return False


def _is_real_dir(path: Path) -> bool:
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except OSError:
        return False


def _parse_marker(marker: Path) -> dict[str, str] | None:
    if not _is_regular_file(marker):
        return None
    try:
        lines = marker.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    kv: dict[str, str] = {}
    for line in lines:
        if "=" not in line:
            return None
        k, v = line.split("=", 1)
        kv[k.strip()] = v.strip()
    return kv


def _is_owned_shard(path: Path, prefix: str) -> bool:
    if not _is_real_dir(path):
        return False
    if re.fullmatch(rf"{re.escape(prefix)}_\d+", path.name) is None:
        return False
    kv = _parse_marker(path / MARKER)
    if kv is None or kv.get("owned_by") != "knockout.shard_composites":
        return False
    if kv.get("prefix") != prefix or not kv.get("src"):
        return False
    # Refuse to treat a directory as an owned shard if it contains any unexpected entry
    # or any regular (non-symlink) file inside input/ or alpha/.
    try:
        for entry in path.iterdir():
            if entry.name not in _ALLOWED_TOP:
                return False
            if entry.name in ("input", "alpha"):
                if not _is_real_dir(entry):
                    return False
                for sub_entry in entry.rglob("*"):
                    st = os.lstat(sub_entry)
                    if not (stat.S_ISLNK(st.st_mode) or stat.S_ISDIR(st.st_mode)):
                        return False
            else:
                if not _is_regular_file(entry):
                    return False
    except OSError:
        return False
    return True


def _validate_rel_entry(rel: object, expected_sub: str) -> Path:
    if not isinstance(rel, str) or not rel or "\\" in rel:
        raise ValueError(f"invalid manifest {expected_sub!r} path: {rel!r}")
    rel_p = Path(rel)
    if rel_p.is_absolute() or ".." in rel_p.parts:
        raise ValueError(f"unsafe manifest {expected_sub!r} path: {rel!r}")
    if len(rel_p.parts) < 2 or rel_p.parts[0] != expected_sub:
        raise ValueError(f"manifest {expected_sub!r} path must live under {expected_sub}/: {rel!r}")
    return rel_p


def _hash_file(digest, path: Path) -> None:
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            digest.update(chunk)


def shard_pool(src: Path, data_dir: Path, out_prefix: str, shards: int) -> list[tuple[str, int]]:
    if shards < 1:
        raise ValueError("--shards must be >= 1")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", out_prefix):
        raise ValueError(f"invalid --out-prefix: {out_prefix!r}")

    src_res = src.resolve()
    if data_dir.is_symlink():
        raise ValueError(f"refusing to write shards into symlinked data_dir: {data_dir}")
    out_root = data_dir.resolve()
    manifest_path = src_res / "manifest.jsonl"
    with manifest_path.open() as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise ValueError(f"empty manifest: {manifest_path}")

    out_root.mkdir(parents=True, exist_ok=True)
    n_shards = min(shards, len(rows))
    target_dirs = [out_root / f"{out_prefix}_{s:02d}" for s in range(n_shards)]
    old_owned = [
        p for p in sorted(out_root.iterdir())
        if p.resolve() != src_res
        and p.resolve() not in src_res.parents
        and _is_owned_shard(p, out_prefix)
    ]

    for td in target_dirs:
        if td.is_symlink():
            raise ValueError(f"refusing to overwrite symlink shard slot: {td}")
        td_res = td.resolve()
        if src_res == td_res or td_res in src_res.parents or src_res in td_res.parents:
            raise ValueError(f"shard path {td} overlaps source pool {src_res}")
        if td.exists() and not _is_owned_shard(td, out_prefix):
            raise ValueError(f"refusing to overwrite non-shard directory {td} (invalid or missing {MARKER})")

    protected_slots = [td.resolve() for td in target_dirs] + [old.resolve() for old in old_owned]

    # Validate every manifest path and resolved source target up front so we never emit
    # escaped paths, broken symlinks, or self-referential links after retiring old shards.
    resolved_pairs: list[tuple[dict, Path, Path, Path, Path]] = []
    for it in rows:
        in_rel = _validate_rel_entry(it.get("input"), "input")
        a_rel = _validate_rel_entry(it.get("alpha"), "alpha")
        in_tgt = (src_res / in_rel).resolve()
        a_tgt = (src_res / a_rel).resolve()
        for rel, tgt in ((in_rel, in_tgt), (a_rel, a_tgt)):
            if not tgt.is_file():
                raise FileNotFoundError(f"missing source file for shard: {src_res / rel}")
            for slot in protected_slots:
                if tgt == slot or slot in tgt.parents:
                    raise ValueError(
                        f"source file {src_res / rel} resolves inside shard directory {slot}"
                    )
        resolved_pairs.append((it, in_rel, in_tgt, a_rel, a_tgt))

    # Build all new shards in an isolated staging dir first so failures leave prior shards intact.
    stage_root = Path(tempfile.mkdtemp(prefix=f".{out_prefix}_build_", dir=out_root))
    retire_root: Path | None = None
    made: list[tuple[str, int]] = []
    staged_dirs: list[tuple[Path, Path]] = []
    try:
        total = len(resolved_pairs)
        for s in range(n_shards):
            lo = (s * total) // n_shards
            hi = ((s + 1) * total) // n_shards
            chunk = resolved_pairs[lo:hi]
            name = f"{out_prefix}_{s:02d}"
            sd = stage_root / name
            (sd / "input").mkdir(parents=True, exist_ok=True)
            (sd / "alpha").mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with (sd / "manifest.jsonl").open("w", encoding="utf-8") as mf:
                for it, in_rel, in_tgt, a_rel, a_tgt in chunk:
                    for sub, rel, tgt in (("input", in_rel, in_tgt), ("alpha", a_rel, a_tgt)):
                        link = sd / rel
                        link.parent.mkdir(parents=True, exist_ok=True)
                        if not link.parent.resolve().is_relative_to((sd / sub).resolve()):
                            raise ValueError(f"manifest path escaped {sub}/: {rel}")
                        link.symlink_to(tgt)
                    line = json.dumps(it, sort_keys=True) + "\n"
                    mf.write(line)
                    digest.update(line.encode("utf-8"))
                    digest.update(b"\x00in\x00")
                    _hash_file(digest, in_tgt)
                    digest.update(b"\x00a\x00")
                    _hash_file(digest, a_tgt)
            (sd / ".shard_sha256").write_text(f"{digest.hexdigest()}  {len(chunk)}\n", encoding="utf-8")
            marker_fd = os.open(
                sd / MARKER, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644
            )
            with os.fdopen(marker_fd, "w", encoding="utf-8") as mfp:
                mfp.write(f"{_MARKER_OWNER}\nsrc={src_res}\nprefix={out_prefix}\n")
            os.chmod(sd, 0o755)
            staged_dirs.append((sd, out_root / name))
            made.append((name, len(chunk)))

        # Re-verify every collision and retired directory immediately prior to swap.
        for _, dst in staged_dirs:
            if dst.is_symlink() or (dst.exists() and not _is_owned_shard(dst, out_prefix)):
                raise ValueError(f"refusing to overwrite non-shard directory {dst} (invalid or missing {MARKER})")

        retire_root = Path(tempfile.mkdtemp(prefix=f".{out_prefix}_retire_", dir=out_root))
        retired: list[tuple[Path, Path]] = []
        moved_new: list[tuple[Path, Path]] = []
        try:
            for old in old_owned:
                if old.exists():
                    if not _is_owned_shard(old, out_prefix):
                        raise ValueError(f"refusing to retire modified non-shard dir {old}")
                    bak = retire_root / old.name
                    old.rename(bak)
                    retired.append((bak, old))
            for sd, dst in staged_dirs:
                sd.rename(dst)
                moved_new.append((dst, sd))
        except BaseException:
            for dst, sd in reversed(moved_new):
                if dst.exists() and not sd.exists():
                    dst.rename(sd)
            for bak, old in reversed(retired):
                if bak.exists() and not old.exists():
                    bak.rename(old)
            raise

        shutil.rmtree(retire_root)
        retire_root = None
    finally:
        if stage_root.exists():
            shutil.rmtree(stage_root, ignore_errors=True)
        if retire_root is not None and retire_root.exists() and not any(retire_root.iterdir()):
            shutil.rmtree(retire_root, ignore_errors=True)
    return made


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards", type=int, default=8)
    ap.add_argument("--src", type=Path, default=DATA / "composites", help="composite pool to shard")
    ap.add_argument("--data-dir", type=Path, default=DATA, help="where the shard dirs are written")
    ap.add_argument("--out-prefix", default="comp", help="shard dir name prefix")
    args = ap.parse_args()
    try:
        made = shard_pool(args.src, args.data_dir, args.out_prefix, args.shards)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc
    print("shards:", ", ".join(f"{n}={c}" for n, c in made))
    print("dirs:", " ".join(str(args.data_dir / n) for n, _ in made))


if __name__ == "__main__":
    main()
