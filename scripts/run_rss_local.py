#!/usr/bin/env python3
"""Local lift-by-lift RSS batch runner (zero SSA, zero TE, zero Poincare, zero server).

Saves each processed lift as a minimal 7-file CSV+JSON bundle at:
  dataset/rss/<set_id>_lift_<lift_id:02d>/
and keeps `dataset/rss/index.csv` + `dataset/rss/viewer.html` updated automatically.

Examples:
  # Single lift
  python3 scripts/run_rss_local.py --set set_0016 --lifts 1

  # All lifts in one set
  python3 scripts/run_rss_local.py --set set_0016

  # Batch: all Tier 1 lifts (86 lifts)
  python3 scripts/run_rss_local.py --tier 1

  # Batch: ALL available lifts across all 54 sets (246 lifts)
  python3 scripts/run_rss_local.py --all
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

import wearlab as wl


def rebuild_index(rss_root: Path) -> Path:
    """Scan all `dataset/rss/*/metadata.json` folders and write `dataset/rss/index.csv`."""
    rows = []
    for d in sorted(rss_root.iterdir()):
        meta_fp = d / "metadata.json"
        if not d.is_dir() or not meta_fp.exists():
            continue
        m = json.loads(meta_fp.read_text(encoding="utf-8"))
        s = m.get("set", {})
        p = m.get("participant", {})
        w = m.get("export_window", {})
        rows.append(
            {
                "folder": d.name,
                "set_id": s.get("set_id", ""),
                "lift_id": m.get("lift_id", ""),
                "tier": s.get("tier", ""),
                "participant_id": s.get("participant_id", ""),
                "name": p.get("name", ""),
                "sex": p.get("sex", ""),
                "load_kg": s.get("load_kg", ""),
                "rows": w.get("rows", ""),
                "duration_s": w.get("duration_s", ""),
                "missing_segments": len(m.get("missing_segments", [])),
            }
        )
    idx_path = rss_root / "index.csv"
    pd.DataFrame(rows).to_csv(idx_path, index=False)
    return idx_path


def main() -> None:
    p = argparse.ArgumentParser(description="Run local zero-SSA RSS lift-by-lift and save to dataset/rss/.")
    scope = p.add_mutually_exclusive_group(required=True)
    scope.add_argument("--set", dest="set_id", help="Process one Set ID, e.g. set_0016")
    scope.add_argument("--tier", type=int, nargs="+", help="Process all sets in Tier(s), e.g. --tier 1 or --tier 1 2")
    scope.add_argument("--all", action="store_true", help="Process ALL available lifts across all 54 sets")

    p.add_argument("--lifts", default=None, help="Lift filter when using --set, e.g. '1' or '1-3'")
    p.add_argument("--start-marker", default="start", help="Lift start marker (default: start)")
    p.add_argument("--end-marker", default="end", help="Lift end marker (default: end)")
    p.add_argument("--pad-mode", choices=["fixed", "adaptive", "none"], default="fixed")
    p.add_argument("--buffer-ms", type=float, default=500.0, help="Front & back buffer in ms (default: 500)")
    p.add_argument("--epochs", type=int, default=250, help="RSS optimization epochs (default: 250)")
    p.add_argument("--device", choices=["cpu", "auto", "cuda"], default="cpu")
    p.add_argument("--data-dir", default="dataset", help="Dataset root folder (default: dataset)")
    p.add_argument("--rss-dir", default="dataset/rss", help="Output folder (default: dataset/rss)")
    p.add_argument("--force", action="store_true", help="Re-run lifts even if folder already exists")
    args = p.parse_args()

    bundle = wl.data.load_metadata(args.data_dir)
    rss_root = Path(args.rss_dir)
    rss_root.mkdir(parents=True, exist_ok=True)

    if args.set_id:
        target_sets = [args.set_id]
    elif args.tier:
        target_sets = wl.data.list_sets(data_dir=args.data_dir, tier=args.tier)["set_id"].tolist()
    else:
        target_sets = bundle.sets["set_id"].tolist()

    # Build complete lift job list
    jobs: list[tuple[str, int]] = []
    for sid in target_sets:
        pms = bundle.phase_markers[bundle.phase_markers["set_id"] == sid]
        piv = pms.pivot_table(index="lift_id", columns="marker_name", values="imu_idx", aggfunc="first")
        avail = [
            int(lid)
            for lid in sorted(piv.index.tolist())
            if args.start_marker in piv.columns
            and args.end_marker in piv.columns
            and pd.notna(piv.loc[lid, args.start_marker])
            and pd.notna(piv.loc[lid, args.end_marker])
        ]
        sel = wl.data.parse_lifts_arg(args.lifts, avail) if (args.set_id and args.lifts) else avail
        for lid in sel:
            jobs.append((sid, lid))

    print(f"Local RSS Batch | Sets: {len(target_sets)} | Lifts: {len(jobs)} | Epochs: {args.epochs} | Output: {rss_root}/", flush=True)
    wl.visualize.build_master_viewer(rss_root)
    t_start_all = time.time()
    rec_cache: dict[str, wl.data.SetRecording] = {}
    done = skipped = failed = 0

    for j_idx, (sid, lid) in enumerate(jobs, start=1):
        folder = f"{sid}_lift_{lid:02d}"
        out_dir = rss_root / folder
        if not args.force and (out_dir / "metadata.json").exists():
            skipped += 1
            continue

        if sid not in rec_cache:
            rec_cache.clear()
            rec_cache[sid] = wl.data.load_set(sid, data_dir=args.data_dir)

        t0 = time.time()
        try:
            wl.rss.run_rss_for_lift(
                sid,
                lid,
                out_dir,
                bundle=bundle,
                rec=rec_cache[sid],
                data_dir=args.data_dir,
                start_marker=args.start_marker,
                end_marker=args.end_marker,
                pad_mode=args.pad_mode,
                buffer_ms=args.buffer_ms,
                epochs=args.epochs,
                device=args.device,
            )
            dt = time.time() - t0
            done += 1
            rebuild_index(rss_root)
            print(f"[{j_idx:3d}/{len(jobs)}] {folder} OK ({dt:.1f}s)", flush=True)
        except Exception as exc:
            failed += 1
            print(f"[{j_idx:3d}/{len(jobs)}] {folder} FAILED: {exc}", flush=True)

    idx_path = rebuild_index(rss_root)
    viewer_path = wl.visualize.build_master_viewer(rss_root)
    elapsed = time.time() - t_start_all
    print(f"\nFinished in {elapsed:.1f}s | done={done} skipped={skipped} failed={failed}")
    print(f"Index  -> {idx_path}")
    print(f"Viewer -> {viewer_path}  (launch with: python3 scripts/view_rss.py)")


if __name__ == "__main__":
    main()
