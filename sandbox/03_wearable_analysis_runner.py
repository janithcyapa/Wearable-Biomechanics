"""Wearable Analysis Runner — Export H5 slice (set/lifts/phases) & upload to RSS backend queue.

Defaults match the production RSS UI settings:
  - athlete_name: "" (empty)
  - role: professional | activity: sport | n_reps_expected: 5 (or selected lift count)
  - rss_epochs: 250 | compute_device: cpu | sample_rate_hz: 100
  - mapping_profile_id: rss-human-v2 | mounting_profile_id: rss-x-up-v1
  - SSA: manual, enabled=True, window=500, components=25, zero_crossings=5, turning_points=5

Examples:
  # Dry-run (export CSV + preview payload without uploading)
  python3 sandbox/03_wearable_analysis_runner.py --url http://192.168.1.120:8000 --set set_0016 --lifts 1-3 --dry-run

  # Upload full set & queue RSS
  python3 sandbox/03_wearable_analysis_runner.py --url http://192.168.1.120:8000 --set set_0016 --name "Biomech_Set_0016"

  # Upload padded phase range, override epochs & wait + download ZIP
  python3 sandbox/03_wearable_analysis_runner.py --url http://192.168.1.120:8000 --set set_0016 --lifts 1 --phases first_pull:clean --epochs 500 --wait --download-zip
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import pandas as pd
import requests

import wearlab as wl

CHUNK_SIZE = 1_000_000


def _load_exporter_module():
    exp_path = Path(__file__).resolve().parent / "02_export_h5_to_orbix_csv.py"
    spec = importlib.util.spec_from_file_location("orbix_exporter", exp_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def normalize_api_base(domain_url: str) -> str:
    base = domain_url.strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        base = "http://" + base
    return base if base.endswith("/api") else f"{base}/api"


def prepare_csv(args: argparse.Namespace) -> tuple[Path, int, str]:
    """Return (csv_path, default_reps, default_session_name)."""
    if args.csv:
        p = Path(args.csv)
        if not p.exists():
            raise FileNotFoundError(f"CSV not found: {p}")
        return p, 5, p.stem

    exp = _load_exporter_module()
    meta = wl.io.load_metadata()
    rec = wl.io.load_set(args.set_id)
    orbix_map = exp.build_orbix_column_map(meta.devices)
    out_dir = Path(args.out_dir)

    pms = meta.phase_markers[meta.phase_markers["set_id"] == args.set_id]
    piv_idx = pms.pivot_table(index="lift_id", columns="marker_name", values="imu_idx", aggfunc="first")
    piv_sd = pms.pivot_table(index="lift_id", columns="marker_name", values="sd_ms", aggfunc="first")
    avail_lifts = sorted(int(x) for x in piv_idx.index.tolist())

    # Full set
    if args.lifts is None and args.phases is None:
        out_csv = out_dir / f"{args.set_id}_full.csv"
        info = {
            "set_id": args.set_id,
            "mode": "full_set",
            "rows": rec.n_samples,
            "duration_s": round(rec.n_samples / rec.fs_hz, 3),
            "raw_start_idx": 0,
            "raw_end_idx": rec.n_samples,
            "exported_start_idx": 0,
            "exported_end_idx": rec.n_samples,
        }
        exp.export_slice_to_csv(rec, orbix_map, 0, rec.n_samples, out_csv, info)
        set_row = meta.sets[meta.sets["set_id"] == args.set_id].iloc[0]
        return out_csv, int(set_row["lifts_total"]), f"Biomech_{args.set_id}"

    # Selected lift(s) and/or phase(s)
    sel_lifts = exp.parse_lifts_arg(args.lifts, avail_lifts) if args.lifts else avail_lifts
    start_m, end_m = exp.parse_phases_arg(args.phases) if args.phases else ("start", "end")
    phase_tag = args.phases.replace(":", "_to_").replace(",", "_") if args.phases else "full_lift"

    l_start, l_end = sel_lifts[0], sel_lifts[-1]
    raw_i0 = int(piv_idx.loc[l_start, start_m])
    raw_i1 = int(piv_idx.loc[l_end, end_m])
    sd0 = float(piv_sd.loc[l_start, start_m]) if pd.notna(piv_sd.loc[l_start, start_m]) else None
    sd1 = float(piv_sd.loc[l_end, end_m]) if pd.notna(piv_sd.loc[l_end, end_m]) else None

    pad0_n, pad0_ms = exp.compute_pad_samples(
        sd0, rec.fs_hz, args.pad_mode, args.pad_ms, args.k_sigma, args.min_pad_ms, args.max_pad_ms
    )
    pad1_n, pad1_ms = exp.compute_pad_samples(
        sd1, rec.fs_hz, args.pad_mode, args.pad_ms, args.k_sigma, args.min_pad_ms, args.max_pad_ms
    )
    preroll_n = int(round(args.preroll_ms * rec.fs_hz / 1000.0))

    exp_i0 = max(0, raw_i0 - pad0_n - preroll_n)
    exp_i1 = min(rec.n_samples, raw_i1 + pad1_n)

    lift_tag = f"L{l_start}" if l_start == l_end else f"L{l_start}-{l_end}"
    out_csv = out_dir / f"{args.set_id}_{lift_tag}_{phase_tag}.csv"
    info = {
        "set_id": args.set_id,
        "lifts": sel_lifts,
        "start_marker": start_m,
        "end_marker": end_m,
        "pad_mode": args.pad_mode,
        "pad_before_ms": pad0_ms,
        "preroll_ms": args.preroll_ms,
        "pad_after_ms": pad1_ms,
        "raw_start_idx": raw_i0,
        "raw_end_idx": raw_i1,
        "exported_start_idx": exp_i0,
        "exported_end_idx": exp_i1,
        "marker_start_row_in_csv": (raw_i0 - exp_i0) + 1,
        "marker_end_row_in_csv": (raw_i1 - exp_i0) + 1,
        "rows": exp_i1 - exp_i0,
        "duration_s": round((exp_i1 - exp_i0) / rec.fs_hz, 3),
    }
    exp.export_slice_to_csv(rec, orbix_map, exp_i0, exp_i1, out_csv, info)
    return out_csv, len(sel_lifts), f"Biomech_{args.set_id}_{lift_tag}_{phase_tag}"


def upload_and_queue(api_base: str, csv_path: Path, init_payload: dict) -> tuple[dict, dict | None]:
    """Chunk-upload CSV and queue RSS analysis. Returns (session, latest_run)."""
    r_init = requests.post(f"{api_base}/sessions/upload/init", data=init_payload, timeout=30)
    if not r_init.ok:
        raise RuntimeError(f"upload/init failed ({r_init.status_code}): {r_init.text}")
    upload_id = r_init.json()["upload_id"]

    raw = csv_path.read_bytes()
    total_chunks = max(1, (len(raw) + CHUNK_SIZE - 1) // CHUNK_SIZE)
    for idx in range(total_chunks):
        chunk = raw[idx * CHUNK_SIZE : (idx + 1) * CHUNK_SIZE]
        r_ch = requests.post(
            f"{api_base}/sessions/upload/chunk",
            data={"upload_id": upload_id, "chunk_index": idx},
            files={"chunk": (f"{csv_path.name}.part{idx}", chunk, "application/octet-stream")},
            timeout=60,
        )
        if not r_ch.ok:
            raise RuntimeError(f"upload/chunk {idx} failed ({r_ch.status_code}): {r_ch.text}")
        print(f"  Uploaded chunk {idx + 1}/{total_chunks} ({len(chunk) / 1e6:.2f} MB)")

    r_done = requests.post(f"{api_base}/sessions/upload/complete", data={"upload_id": upload_id}, timeout=60)
    if not r_done.ok:
        raise RuntimeError(f"upload/complete failed ({r_done.status_code}): {r_done.text}")
    session = r_done.json()

    r_run = requests.get(f"{api_base}/sessions/{session['id']}/analysis-runs/latest", timeout=30)
    latest_run = r_run.json() if r_run.ok else None
    return session, latest_run


def poll_run(api_base: str, run_id: str, poll_s: float = 3.0) -> dict:
    while True:
        r = requests.get(f"{api_base}/analysis-runs/{run_id}", timeout=30)
        r.raise_for_status()
        run = r.json()
        status = run.get("status")
        pct = 100.0 * float(run.get("progress") or 0.0)
        print(f"  [{status}] stage={run.get('stage')} progress={pct:.0f}% {run.get('message') or ''}")
        if status not in ("queued", "running"):
            return run
        time.sleep(poll_s)


def main() -> None:
    p = argparse.ArgumentParser(description="Export H5 slice and upload to RSS backend queue.")
    p.add_argument("--url", default="http://192.168.1.120:8000", help="Backend domain URL (default: http://192.168.1.120:8000)")

    # Input source: either --set (with optional --lifts / --phases) or existing --csv
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--set", dest="set_id", help="Set ID to export from dataset/sets/, e.g. set_0016")
    src.add_argument("--csv", help="Path to an existing OrbiX-format CSV to upload directly")

    # Slicing & padding options (used with --set)
    p.add_argument("--lifts", default=None, help="Lift selection: e.g. '1', '1-3', '2,4' (omit for full set)")
    p.add_argument("--phases", default=None, help="Phase selection: e.g. 'first_pull', 'first_pull:clean'")
    p.add_argument("--pad-mode", choices=["fixed", "adaptive", "none"], default="fixed")
    p.add_argument("--pad-ms", type=float, default=300.0)
    p.add_argument("--k-sigma", type=float, default=2.0)
    p.add_argument("--min-pad-ms", type=float, default=200.0)
    p.add_argument("--max-pad-ms", type=float, default=500.0)
    p.add_argument("--preroll-ms", type=float, default=0.0)
    p.add_argument("--out-dir", default="sandbox/exports", help="Folder for exported CSVs & downloaded ZIPs")

    # Session & RSS settings (exact defaults from UI screenshot)
    p.add_argument("--name", default=None, help="Session name (auto-generated if omitted)")
    p.add_argument("--athlete", default="", help="Athlete name (default: empty)")
    p.add_argument("--role", choices=["professional", "amateur"], default="professional")
    p.add_argument("--activity", choices=["gait", "posture", "lift", "sport", "other"], default="sport")
    p.add_argument("--reps", type=int, default=None, help="Expected repetitions (default: 5 or selected lift count)")
    p.add_argument("--epochs", type=int, default=250, help="RSS epochs (default: 250)")
    p.add_argument("--mapping", default="rss-human-v2", help="Mapping profile ID (default: rss-human-v2)")
    p.add_argument("--mounting", default="rss-x-up-v1", help="Mounting profile ID (default: rss-x-up-v1)")
    p.add_argument("--device", choices=["cpu", "auto", "cuda"], default="cpu", help="Compute device (default: cpu)")
    p.add_argument("--fs", type=float, default=100.0, help="Sampling rate Hz (default: 100)")

    # SSA filter settings (exact defaults from UI screenshot)
    p.add_argument("--ssa-mode", choices=["manual", "automatic"], default="manual")
    p.add_argument("--no-ssa", action="store_true", help="Disable SSA filtering (sets ssa_enabled=false)")
    p.add_argument("--ssa-window", type=int, default=500, help="SSA window in samples (default: 500)")
    p.add_argument("--ssa-components", default="25", help="SSA reconstruction components (default: 25; use 'none' to omit)")
    p.add_argument("--ssa-zero-crossings", type=int, default=5, help="Drift zero-crossing limit (default: 5)")
    p.add_argument("--ssa-turning-points", type=int, default=5, help="Drift turning-point limit (default: 5)")

    # Execution controls
    p.add_argument("--dry-run", action="store_true", help="Export CSV and print payload without uploading")
    p.add_argument("--wait", action="store_true", help="Poll run until completed/failed")
    p.add_argument("--download-zip", action="store_true", help="Download export ZIP after completion (implies --wait)")
    args = p.parse_args()

    api_base = normalize_api_base(args.url)
    csv_path, inferred_reps, inferred_name = prepare_csv(args)

    session_name = args.name or inferred_name
    n_reps = args.reps if args.reps is not None else inferred_reps
    ssa_enabled = not args.no_ssa

    init_payload: dict[str, object] = {
        "name": session_name,
        "filename": csv_path.name,
        "role": args.role,
        "n_reps_expected": n_reps,
        "athlete_name": args.athlete,
        "activity": args.activity,
        "mapping_profile_id": args.mapping,
        "mounting_profile_id": args.mounting,
        "rss_epochs": args.epochs,
        "compute_device": args.device,
        "sample_rate_hz": args.fs,
        "ssa_mode": args.ssa_mode,
        "ssa_enabled": "true" if ssa_enabled else "false",
        "ssa_window_length": args.ssa_window,
        "ssa_drift_zero_crossing_limit": args.ssa_zero_crossings,
        "ssa_drift_turning_point_limit": args.ssa_turning_points,
    }
    if str(args.ssa_components).lower() not in ("none", "null", ""):
        init_payload["ssa_reconstruction_components"] = int(args.ssa_components)

    size_mb = csv_path.stat().st_size / 1e6
    print(f"\n=== Wearable Analysis Runner ===")
    print(f"API Base : {api_base}")
    print(f"CSV File : {csv_path} ({size_mb:.2f} MB)")
    print("Payload  :", json.dumps(init_payload, indent=2))

    if args.dry_run:
        print("\n[DRY RUN] Skipped upload. Remove --dry-run to submit to queue.")
        return

    print("\nUploading & queueing RSS analysis...")
    session, run = upload_and_queue(api_base, csv_path, init_payload)
    print(f"Queued! session_id={session['id']} | name={session.get('name')}")
    if run:
        print(f"  run_id={run['id']} | status={run.get('status')} | stage={run.get('stage')}")

    if (args.wait or args.download_zip) and run:
        print("\nPolling RSS run...")
        final_run = poll_run(api_base, run["id"])
        print(f"Finished with status={final_run.get('status')}")
        if args.download_zip and final_run.get("status") == "completed":
            r_zip = requests.get(f"{api_base}/analysis-runs/{run['id']}/export", timeout=120)
            r_zip.raise_for_status()
            zip_out = Path(args.out_dir) / f"{session_name}_{run['id'][:8]}_export.zip"
            zip_out.write_bytes(r_zip.content)
            print(f"Saved export ZIP -> {zip_out} ({len(r_zip.content) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
