"""Sync root-level summary CSVs into per-Set HDF5 archives, prune removed attrs, remove /fault_log, and regenerate checksums.sha256."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


DEFAULT_DATASET_DIR = (
    "/content/drive/MyDrive/Academic/Research/Wearable Sensing/Wearable Biomechanics/Clean&JerkDataset"
)

# Technical HDF5 /metadata keys preserved even if omitted from sets_summary.csv
_PRESERVED_META_KEYS = {"imu_fs_hz"}


def _h5_scalar(val):
    """Convert pandas/numpy scalar values to h5py-safe native Python types."""
    if pd.isna(val):
        return ""
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        return float(val)
    return str(val)


def regenerate_checksums(dataset_dir: str | Path, dry_run: bool = False) -> int:
    """Recompute SHA-256 for all files under `dataset_dir` and write `checksums.sha256`."""
    root = Path(dataset_dir)
    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.name != "checksums.sha256" and not p.name.startswith(".")
    )
    if dry_run:
        print(f"[DRY-RUN] Would write checksums.sha256 for {len(files)} files.")
        return len(files)

    lines: list[str] = []
    for p in files:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        lines.append(f"{h.hexdigest()}  {p.relative_to(root).as_posix()}")

    (root / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[UPDATED] Regenerated checksums.sha256 ({len(lines)} files).")
    return len(lines)


def sync_dataset_h5(
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    remove_fault_log: bool = True,
    sync_sets: bool = True,
    sync_participants: bool = True,
    prune_stale_attrs: bool = True,
    update_checksums: bool = True,
    dry_run: bool = False,
) -> dict[str, int]:
    """Update `sets/*.h5` from `sets_summary.csv` and `participant_summary.csv`, prune removed columns, and refresh checksums."""
    root = Path(dataset_dir)
    sets_dir = root / "sets"
    if not sets_dir.exists():
        raise FileNotFoundError(f"Sets directory not found: {sets_dir}")

    sets_csv = root / "sets_summary.csv"
    part_csv = root / "participant_summary.csv"

    sets_cols: set[str] = set()
    sets_map: dict[str, dict] = {}
    if sync_sets and sets_csv.exists():
        s_df = pd.read_csv(sets_csv, encoding="utf-8-sig")
        s_df.columns = [str(c).strip() for c in s_df.columns]
        if "set_id" in s_df.columns:
            sets_cols = set(s_df.columns)
            sets_map = {str(r["set_id"]).strip(): r.to_dict() for _, r in s_df.iterrows()}

    part_cols: set[str] = set()
    part_map: dict[str, dict] = {}
    if sync_participants and part_csv.exists():
        p_df = pd.read_csv(part_csv, encoding="utf-8-sig")
        p_df.columns = [str(c).strip() for c in p_df.columns]
        if "participant_id" in p_df.columns:
            part_cols = set(p_df.columns)
            part_map = {str(r["participant_id"]).strip(): r.to_dict() for _, r in p_df.iterrows()}

    h5_files = sorted(sets_dir.glob("*.h5"))
    stats = {
        "files_scanned": len(h5_files),
        "fault_logs_removed": 0,
        "metadata_synced": 0,
        "participant_metadata_synced": 0,
        "stale_attrs_removed": 0,
        "checksum_files": 0,
    }

    mode = "r" if dry_run else "r+"
    for h5_path in h5_files:
        set_id = h5_path.stem
        with h5py.File(h5_path, mode) as f:
            if remove_fault_log and "fault_log" in f:
                if not dry_run:
                    del f["fault_log"]
                stats["fault_logs_removed"] += 1

            # Resolve participant_id before pruning
            pid = ""
            if set_id in sets_map and sets_map[set_id].get("participant_id"):
                pid = str(sets_map[set_id]["participant_id"]).strip()
            elif "metadata" in f and "participant_id" in f["metadata"].attrs:
                pid = str(f["metadata"].attrs["participant_id"]).strip()
            elif "participant_metadata" in f and "participant_id" in f["participant_metadata"].attrs:
                pid = str(f["participant_metadata"].attrs["participant_id"]).strip()

            if sync_sets and set_id in sets_map:
                g_meta = f["metadata"] if "metadata" in f else (f.create_group("metadata") if not dry_run else None)
                if g_meta is not None:
                    if prune_stale_attrs:
                        keep_keys = sets_cols | _PRESERVED_META_KEYS
                        for old_k in list(g_meta.attrs.keys()):
                            if old_k not in keep_keys:
                                if not dry_run:
                                    del g_meta.attrs[old_k]
                                stats["stale_attrs_removed"] += 1
                    if not dry_run:
                        for k, v in sets_map[set_id].items():
                            g_meta.attrs[str(k)] = _h5_scalar(v)
                    stats["metadata_synced"] += 1

            if sync_participants and pid and pid in part_map:
                g_pmeta = (
                    f["participant_metadata"]
                    if "participant_metadata" in f
                    else (f.create_group("participant_metadata") if not dry_run else None)
                )
                if g_pmeta is not None:
                    if prune_stale_attrs:
                        for old_k in list(g_pmeta.attrs.keys()):
                            if old_k not in part_cols:
                                if not dry_run:
                                    del g_pmeta.attrs[old_k]
                                stats["stale_attrs_removed"] += 1
                    if not dry_run:
                        for k, v in part_map[pid].items():
                            g_pmeta.attrs[str(k)] = _h5_scalar(v)
                    stats["participant_metadata_synced"] += 1

    action = "DRY-RUN" if dry_run else "UPDATED"
    print(
        f"[{action}] Scanned {stats['files_scanned']} .h5 files | "
        f"/fault_log removed: {stats['fault_logs_removed']} | "
        f"/metadata synced: {stats['metadata_synced']} | "
        f"/participant_metadata synced: {stats['participant_metadata_synced']} | "
        f"stale attrs removed: {stats['stale_attrs_removed']}"
    )

    if update_checksums:
        stats["checksum_files"] = regenerate_checksums(root, dry_run=dry_run)

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync summary CSVs into sets/*.h5, prune removed cols, and update checksums.sha256.")
    parser.add_argument("--dataset-dir", default=DEFAULT_DATASET_DIR, help="Path to Clean&JerkDataset root.")
    parser.add_argument("--keep-fault-log", action="store_true", help="Do not delete /fault_log from .h5 files.")
    parser.add_argument("--keep-stale-attrs", action="store_true", help="Do not delete removed CSV columns from .h5 attrs.")
    parser.add_argument("--no-checksums", action="store_true", help="Skip regenerating checksums.sha256.")
    parser.add_argument("--dry-run", action="store_true", help="Preview counts without modifying files.")
    args = parser.parse_args()

    sync_dataset_h5(
        dataset_dir=args.dataset_dir,
        remove_fault_log=not args.keep_fault_log,
        prune_stale_attrs=not args.keep_stale_attrs,
        update_checksums=not args.no_checksums,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
