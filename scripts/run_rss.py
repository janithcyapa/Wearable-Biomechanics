#!/usr/bin/env python3
"""Interactive lift-by-lift RSS pipeline runner.

Workflow per lift:
  1. Prompt for Set ID and Lift(s) (press Enter for ALL lifts in the set)
  2. Extract lift-by-lift from dataset/sets/<set_id>.h5 with front & back time buffer
  3. Upload to RSS backend, wait for completion, download export ZIP
  4. Structure into minimal 7-file CSV+JSON bundle at dataset/rss/<set_id>_L<lift_id>/
  5. Generate interactive pastel Left vs. Right HTML plot at dataset/rss/<set_id>_L<lift_id>/plot.html

Usage:
  python3 scripts/run_rss.py
  python3 scripts/run_rss.py --set set_0016 --lifts 1-3 --buffer-ms 500
  python3 scripts/run_rss.py --url http://192.168.1.120:8000 --epochs 250
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import pandas as pd

import wearlab as wl


def process_single_lift(
    client: wl.external.rss.RSSClient,
    rec: wl.data.SetRecording,
    orbix_map: list[tuple[str, str]],
    piv_idx: pd.DataFrame,
    piv_sd: pd.DataFrame,
    lift_id: int,
    rss_root: Path,
    args: argparse.Namespace,
) -> Path | None:
    start_m, end_m = args.start_marker, args.end_marker
    if start_m not in piv_idx.columns or end_m not in piv_idx.columns:
        raise ValueError(f"Markers '{start_m}' / '{end_m}' not found for {rec.set_id}.")
    if pd.isna(piv_idx.loc[lift_id, start_m]) or pd.isna(piv_idx.loc[lift_id, end_m]):
        print(f"  [SKIP] {rec.set_id} L{lift_id}: missing '{start_m}' or '{end_m}' marker.")
        return None

    raw_i0 = int(piv_idx.loc[lift_id, start_m])
    raw_i1 = int(piv_idx.loc[lift_id, end_m])
    sd0 = float(piv_sd.loc[lift_id, start_m]) if pd.notna(piv_sd.loc[lift_id, start_m]) else None
    sd1 = float(piv_sd.loc[lift_id, end_m]) if pd.notna(piv_sd.loc[lift_id, end_m]) else None

    pad0_n, pad0_ms = wl.data.compute_pad_samples(sd0, rec.fs_hz, args.pad_mode, args.buffer_ms)
    pad1_n, pad1_ms = wl.data.compute_pad_samples(sd1, rec.fs_hz, args.pad_mode, args.buffer_ms)
    exp_i0 = max(0, raw_i0 - pad0_n)
    exp_i1 = min(rec.n_samples, raw_i1 + pad1_n)

    tag = f"{rec.set_id}_L{lift_id}"
    session_name = f"Biomech_{tag}"
    out_bundle_dir = rss_root / tag

    export_window = {
        "set_id": rec.set_id,
        "lifts": [lift_id],
        "start_marker": start_m,
        "end_marker": end_m,
        "pad_mode": args.pad_mode,
        "pad_before_ms": pad0_ms,
        "pad_after_ms": pad1_ms,
        "raw_start_idx": raw_i0,
        "raw_end_idx": raw_i1,
        "exported_start_idx": exp_i0,
        "exported_end_idx": exp_i1,
        "rows": exp_i1 - exp_i0,
        "duration_s": round((exp_i1 - exp_i0) / rec.fs_hz, 3),
    }

    print(
        f"\n--- [{tag}] frames {exp_i0}..{exp_i1} ({export_window['rows']} rows = {export_window['duration_s']:.2f}s, "
        f"buf=-{pad0_ms:.0f}ms/+{pad1_ms:.0f}ms) ---"
    )
    if args.dry_run:
        print(f"  [DRY RUN] Would upload '{session_name}' -> {client.api_base} and save to {out_bundle_dir}/")
        return out_bundle_dir

    rss_cfg = {
        **wl.external.rss.DEFAULT_RSS_CONFIG,
        "role": args.role,
        "activity": args.activity,
        "athlete_name": args.athlete,
        "n_reps_expected": 1,
        "rss_epochs": args.epochs,
        "compute_device": args.device,
        "mapping_profile_id": args.mapping,
        "mounting_profile_id": args.mounting,
        "sample_rate_hz": rec.fs_hz,
        "ssa_mode": args.ssa_mode,
        "ssa_enabled": not args.no_ssa,
        "ssa_window_length": args.ssa_window,
        "ssa_reconstruction_components": None if str(args.ssa_components).lower() in ("none", "null", "") else int(args.ssa_components),
        "ssa_drift_zero_crossing_limit": args.ssa_zero_crossings,
        "ssa_drift_turning_point_limit": args.ssa_turning_points,
    }

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        tmp_csv = tmp_path / f"{tag}.csv"
        wl.data.export_slice_to_orbix_csv(rec, orbix_map, exp_i0, exp_i1, tmp_csv, export_window)

        print(f"  Uploading {tmp_csv.name} ({tmp_csv.stat().st_size / 1e6:.2f} MB) -> {client.api_base}")
        session, run = client.upload_and_queue(
            tmp_csv,
            session_name=session_name,
            config=rss_cfg,
            on_chunk=lambda i, n: print(f"    chunk {i}/{n}"),
        )
        run_id = run["id"]
        print(f"  Queued session={session['id'][:8]} run={run_id[:8]} — waiting for RSS...")

        final_run = client.poll_run(
            run_id,
            poll_s=3.0,
            on_status=lambda r: print(
                f"    [{r.get('status')}] {r.get('stage')} ({100 * float(r.get('progress') or 0):.0f}%)"
            ),
        )
        if final_run.get("status") != "completed":
            print(f"  [ERROR] Run {run_id} ended with status={final_run.get('status')}: {final_run.get('message')}")
            return None

        tmp_zip = tmp_path / f"{tag}.zip"
        client.download_export_zip(run_id, tmp_zip)
        wl.data.build_clean_bundle(tmp_zip, export_window, out_bundle_dir)

    plot_path = wl.visualize.plot_bundle_timeseries(
        out_bundle_dir,
        out_html=out_bundle_dir / "plot.html",
        open_browser=args.open_browser,
    )
    print(f"  Saved clean 7-file bundle -> {out_bundle_dir}/")
    print(f"  Generated plot            -> {plot_path}")
    return out_bundle_dir


def main() -> None:
    p = argparse.ArgumentParser(description="Interactive lift-by-lift RSS pipeline runner.")
    p.add_argument("--url", default="http://192.168.1.120:8000", help="RSS backend URL")
    p.add_argument("--set", dest="set_id", default=None, help="Set ID (prompted if omitted)")
    p.add_argument("--lifts", default=None, help="Lift(s), e.g. '1', '1-3' (prompted; blank = all lifts)")
    p.add_argument("--start-marker", default="start", help="Lift start marker (default: start)")
    p.add_argument("--end-marker", default="end", help="Lift end marker (default: end)")
    p.add_argument("--pad-mode", choices=["fixed", "adaptive", "none"], default="fixed")
    p.add_argument("--buffer-ms", type=float, default=500.0, help="Front & back buffer in ms (default: 500 ms)")
    p.add_argument("--rss-dir", default="dataset/rss", help="Output root folder (default: dataset/rss)")

    # RSS settings (defaults match UI screenshot)
    p.add_argument("--role", choices=["professional", "amateur"], default="professional")
    p.add_argument("--activity", choices=["gait", "posture", "lift", "sport", "other"], default="sport")
    p.add_argument("--athlete", default="")
    p.add_argument("--epochs", type=int, default=250)
    p.add_argument("--device", choices=["cpu", "auto", "cuda"], default="cpu")
    p.add_argument("--mapping", default="rss-human-v2")
    p.add_argument("--mounting", default="rss-x-up-v1")
    p.add_argument("--ssa-mode", choices=["manual", "automatic"], default="manual")
    p.add_argument("--no-ssa", action="store_true")
    p.add_argument("--ssa-window", type=int, default=500)
    p.add_argument("--ssa-components", default="25")
    p.add_argument("--ssa-zero-crossings", type=int, default=5)
    p.add_argument("--ssa-turning-points", type=int, default=5)

    p.add_argument("--open-browser", action="store_true", help="Auto-open each generated plot.html in browser")
    p.add_argument("--dry-run", action="store_true", help="Preview lift slices without uploading")
    args = p.parse_args()

    meta = wl.data.load_metadata()
    set_id = args.set_id
    if not set_id:
        set_id = input("Enter Set ID (e.g. set_0016): ").strip()
    if not set_id:
        raise SystemExit("No Set ID provided.")

    pms = meta.phase_markers[meta.phase_markers["set_id"] == set_id]
    piv_idx = pms.pivot_table(index="lift_id", columns="marker_name", values="imu_idx", aggfunc="first")
    piv_sd = pms.pivot_table(index="lift_id", columns="marker_name", values="sd_ms", aggfunc="first")
    avail_lifts = sorted(int(x) for x in piv_idx.index.tolist())

    lifts_input = args.lifts
    if lifts_input is None and args.set_id is None:
        lifts_input = input(f"Enter Lift(s) from {avail_lifts} (e.g. 1, 1-3, or Enter for ALL): ").strip()

    sel_lifts = wl.data.parse_lifts_arg(lifts_input, avail_lifts) if lifts_input else avail_lifts

    rec = wl.data.load_set(set_id)
    orbix_map = wl.data.build_orbix_column_map(meta.devices)
    client = wl.external.rss.RSSClient(args.url)
    rss_root = Path(args.rss_dir)

    print(f"\nRunning RSS pipeline for {set_id} | Lifts: {sel_lifts} | Output: {rss_root}/")
    completed = []
    for lid in sel_lifts:
        out = process_single_lift(client, rec, orbix_map, piv_idx, piv_sd, lid, rss_root, args)
        if out is not None:
            completed.append(out)

    print(f"\nDone! Processed {len(completed)}/{len(sel_lifts)} lift(s).")


if __name__ == "__main__":
    main()
