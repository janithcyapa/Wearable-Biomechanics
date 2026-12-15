#!/usr/bin/env python3
"""Local lift-by-lift RSS batch runner (zero SSA, zero TE, zero Poincare, zero server).

Saves each processed lift as a minimal 7-file CSV+JSON bundle at:
  dataset/rss/<set_id>_lift_<lift_id:02d>/
and keeps `dataset/rss/index.csv` + `dataset/rss/viewer.html` updated automatically.

Supports `--workers N` multiprocessing for massive speedup on multi-core CPUs and Colab GPUs
(each tiny 3xN RSS job uses ~0.3 GB VRAM, so 6-8 parallel workers saturate the machine cleanly).

Examples:
  # Single lift
  python3 scripts/run_rss_local.py --set set_0016 --lifts 1

  # Parallel batch on Colab / multi-core machine (recommended!)
  python3 scripts/run_rss_local.py --all --workers 8 --device cpu
  python3 scripts/run_rss_local.py --all --workers 6 --device cuda --data-dir "$DATA_DIR" --rss-dir "$RSS_OUT_DIR"
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import pandas as pd
import torch

import wearlab as wl


def rebuild_index(rss_root: Path) -> Path:
    """Scan all `<rss_root>/*/metadata.json` folders and write `<rss_root>/index.csv`."""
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


def _worker_run_lift(task: dict) -> tuple[str, bool, float, str]:
    """Process one lift inside a worker process with 1 CPU thread to avoid thread contention."""
    torch.set_num_threads(1)
    folder = task["folder"]
    t0 = time.time()
    try:
        wl.rss.run_rss_for_lift(
            task["set_id"],
            task["lift_id"],
            task["out_dir"],
            data_dir=task["data_dir"],
            start_marker=task["start_marker"],
            end_marker=task["end_marker"],
            pad_mode=task["pad_mode"],
            buffer_ms=task["buffer_ms"],
            epochs=task["epochs"],
            device=task["device"],
        )
        return folder, True, time.time() - t0, ""
    except Exception as exc:
        return folder, False, time.time() - t0, str(exc)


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
    p.add_argument("--workers", default="auto", help="Parallel workers: 'auto' (max for hardware) or integer (e.g. 8)")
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

    pending: list[dict] = []
    skipped = 0
    total_jobs = 0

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
            total_jobs += 1
            folder = f"{sid}_lift_{lid:02d}"
            out_dir = rss_root / folder
            if not args.force and (out_dir / "metadata.json").exists():
                skipped += 1
                continue
            pending.append(
                {
                    "folder": folder,
                    "set_id": sid,
                    "lift_id": lid,
                    "out_dir": str(out_dir),
                    "data_dir": str(args.data_dir),
                    "start_marker": args.start_marker,
                    "end_marker": args.end_marker,
                    "pad_mode": args.pad_mode,
                    "buffer_ms": args.buffer_ms,
                    "epochs": args.epochs,
                    "device": args.device,
                }
            )

    if str(args.workers).lower() == "auto":
        n_cpu = os.cpu_count() or 2
        if args.device in ("cuda", "auto") and torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            workers = max(1, min(n_cpu, int(vram_gb // 0.8)))
        else:
            workers = max(1, n_cpu)
    else:
        workers = max(1, int(args.workers))
    print(
        f"Local RSS Batch | Sets: {len(target_sets)} | Total Lifts: {total_jobs} | "
        f"Pending: {len(pending)} (Skipped: {skipped}) | Workers: {workers} | Device: {args.device} | Epochs: {args.epochs}",
        flush=True,
    )
    wl.visualize.build_master_viewer(rss_root)
    t_start_all = time.time()
    done = failed = 0

    if workers == 1:
        rec_cache: dict[str, wl.data.SetRecording] = {}
        for idx, task in enumerate(pending, start=1):
            sid = task["set_id"]
            if sid not in rec_cache:
                rec_cache.clear()
                rec_cache[sid] = wl.data.load_set(sid, data_dir=args.data_dir)
            t0 = time.time()
            try:
                wl.rss.run_rss_for_lift(
                    sid,
                    task["lift_id"],
                    task["out_dir"],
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
                done += 1
                rebuild_index(rss_root)
                print(f"[{skipped + idx:3d}/{total_jobs}] {task['folder']} OK ({time.time() - t0:.1f}s)", flush=True)
            except Exception as exc:
                failed += 1
                print(f"[{skipped + idx:3d}/{total_jobs}] {task['folder']} FAILED: {exc}", flush=True)
    else:
        # Use 'spawn' so CUDA contexts initialize cleanly in each worker process
        ctx = mp.get_context("spawn")
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        completed_count = 0
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            futures = [ex.submit(_worker_run_lift, t) for t in pending]
            for fut in as_completed(futures):
                completed_count += 1
                folder, ok, dt, err = fut.result()
                if ok:
                    done += 1
                    rebuild_index(rss_root)
                    print(f"[{skipped + completed_count:3d}/{total_jobs}] {folder} OK ({dt:.1f}s)", flush=True)
                else:
                    failed += 1
                    print(f"[{skipped + completed_count:3d}/{total_jobs}] {folder} FAILED: {err}", flush=True)

    idx_path = rebuild_index(rss_root)
    viewer_path = wl.visualize.build_master_viewer(rss_root)
    elapsed = time.time() - t_start_all
    print(f"\nFinished in {elapsed:.1f}s | done={done} skipped={skipped} failed={failed}", flush=True)
    print(f"Index  -> {idx_path}", flush=True)
    print(f"Viewer -> {viewer_path}  (launch with: python3 scripts/view_rss.py)", flush=True)


if __name__ == "__main__":
    main()
