"""Export H5 set data to OrbiX-format CSV (157 columns: Timestamp + 26 IMUs x 6 axes).

Supports exporting:
  1. Full set:              --set set_0016
  2. Single / range lifts:  --set set_0016 --lifts 1-3
  3. Phase(s) in lift(s):   --set set_0016 --lifts 1 --phases first_pull
                            --set set_0016 --lifts 1-3 --phases first_pull:clean

Boundary Padding (handles 200-300 ms annotator SD uncertainty):
  - fixed (default):  uniform +-300 ms guard band around start/end markers
  - adaptive:         clip(k_sigma * marker_sd_ms, min_pad_ms, max_pad_ms) per boundary
  - none:             exact consensus marker indices (0 ms padding)
  - --preroll-ms:     optional extra pre-start buffer (e.g. 500-1000 ms) for filter settling
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import wearlab as wl

# Canonical ordered markers & phase end mapping (each phase spans marker_i -> marker_{i+1})
MARKER_ORDER = [
    "start",
    "setup",
    "first_pull",
    "second_pull",
    "clean",
    "intermediate_rest",
    "jerk_split",
    "jerk_recovery",
    "overhead_hold",
    "descend",
    "post_rest",
    "end",
]

PHASE_SPANS: dict[str, tuple[str, str]] = {
    MARKER_ORDER[i]: (MARKER_ORDER[i], MARKER_ORDER[i + 1])
    for i in range(len(MARKER_ORDER) - 1)
}

AX_ORDER = ["AX", "AY", "AZ", "GX", "GY", "GZ"]


def build_orbix_column_map(devices_df: pd.DataFrame) -> list[tuple[str, str]]:
    """Return ordered list of (short_code, orbix_prefix) matching OrbiX CSV column order.

    Matches exact lexicographic node order:
      OrbiX-Node-1, OrbiX-Node-10, OrbiX-Node-2, ..., OrbiX-Node-9
    """
    entries = []
    for _, row in devices_df.iterrows():
        raw_id = str(row["device_id"]).strip()
        # Handle '05/11' -> Node 5 (integer without leading zero)
        node_num = int(raw_id.split("/")[0])
        imu_idx = int(row["imu_index"])
        prefix = f"OrbiX-Node-{node_num}_IMU{imu_idx}"
        entries.append((str(row["short_code"]).strip(), prefix, str(node_num), imu_idx))

    # Sort by string node number then IMU index: Node-1, Node-10, Node-2, ..., Node-9
    entries.sort(key=lambda item: (item[2], item[3]))
    return [(sc, pref) for sc, pref, _, _ in entries]


def parse_lifts_arg(lifts_str: str, available_lifts: list[int]) -> list[int]:
    """Parse '2', '1-3', or '1,3,5' into sorted unique lift IDs."""
    selected: set[int] = set()
    for part in lifts_str.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            selected.update(range(int(a), int(b) + 1))
        else:
            selected.add(int(part))
    valid = sorted(l for l in selected if l in available_lifts)
    if not valid:
        raise ValueError(f"No requested lifts {sorted(selected)} found in available {available_lifts}.")
    return valid


def parse_phases_arg(phases_str: str) -> tuple[str, str]:
    """Parse phase spec into (start_marker, end_marker).

    Examples:
      'first_pull'        -> ('first_pull', 'second_pull')
      'first_pull:clean'  -> ('first_pull', 'intermediate_rest')  (inclusive of clean phase)
      'first_pull,clean'  -> ('first_pull', 'intermediate_rest')
    """
    if ":" in phases_str:
        p0, p1 = [p.strip() for p in phases_str.split(":", 1)]
        if p0 not in PHASE_SPANS or p1 not in PHASE_SPANS:
            raise ValueError(f"Unknown phase in '{phases_str}'. Valid: {list(PHASE_SPANS.keys())}")
        return PHASE_SPANS[p0][0], PHASE_SPANS[p1][1]

    parts = [p.strip() for p in phases_str.split(",") if p.strip()]
    for p in parts:
        if p not in PHASE_SPANS:
            raise ValueError(f"Unknown phase '{p}'. Valid: {list(PHASE_SPANS.keys())}")
    start_m = min((PHASE_SPANS[p][0] for p in parts), key=lambda m: MARKER_ORDER.index(m))
    end_m = max((PHASE_SPANS[p][1] for p in parts), key=lambda m: MARKER_ORDER.index(m))
    return start_m, end_m


def compute_pad_samples(
    sd_ms: float | None,
    fs_hz: float,
    pad_mode: str,
    pad_ms: float,
    k_sigma: float,
    min_pad_ms: float,
    max_pad_ms: float,
) -> tuple[int, float]:
    """Return (pad_samples, pad_ms_applied) for a boundary marker."""
    if pad_mode == "none":
        return 0, 0.0
    if pad_mode == "fixed":
        ms = float(pad_ms)
    elif pad_mode == "adaptive":
        if sd_ms is None or np.isnan(sd_ms):
            ms = float(pad_ms)
        else:
            ms = float(np.clip(k_sigma * sd_ms, min_pad_ms, max_pad_ms))
    else:
        raise ValueError(f"Unknown pad_mode '{pad_mode}'.")
    return int(round(ms * fs_hz / 1000.0)), round(ms, 1)


def export_slice_to_csv(
    rec: wl.io.SetRecording,
    orbix_map: list[tuple[str, str]],
    i0: int,
    i1: int,
    out_csv: Path,
    meta_info: dict,
    write_meta: bool = True,
) -> Path:
    """Write [i0:i1] slice of SetRecording to OrbiX-format 157-column CSV."""
    n_rows = i1 - i0
    data: dict[str, np.ndarray] = {"Timestamp": np.arange(1, n_rows + 1, dtype=np.int64)}

    for short_code, prefix in orbix_map:
        s_idx = rec.sensor_index(short_code)
        acc = rec.accel[i0:i1, s_idx, :]  # (N, 3)
        gyr = rec.gyro[i0:i1, s_idx, :]   # (N, 3)
        vals = np.hstack([acc, gyr])      # (N, 6) -> AX, AY, AZ, GX, GY, GZ
        for c_i, ax in enumerate(AX_ORDER):
            data[f"{prefix}_{ax}"] = vals[:, c_i]

    df_out = pd.DataFrame(data)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv, index=False, float_format="%.3f")

    if write_meta:
        meta_path = out_csv.with_suffix(".meta.json")
        meta_path.write_text(json.dumps(meta_info, indent=2), encoding="utf-8")
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Export H5 set/lift/phase slice to OrbiX 157-column CSV.")
    parser.add_argument("--set", dest="set_id", required=True, help="Set ID, e.g. set_0016")
    parser.add_argument("--lifts", default=None, help="Lift selection: e.g. '1', '1-3', '2,4' (omit for full set)")
    parser.add_argument("--phases", default=None, help="Phase selection: e.g. 'first_pull', 'first_pull:clean', 'jerk_split:jerk_recovery'")
    parser.add_argument("--separate-lifts", action="store_true", help="Export one CSV per lift instead of one combined slice")
    parser.add_argument("--pad-mode", choices=["fixed", "adaptive", "none"], default="fixed", help="Boundary padding strategy (default: fixed)")
    parser.add_argument("--pad-ms", type=float, default=300.0, help="Fixed padding in ms on each side (default: 300 ms)")
    parser.add_argument("--k-sigma", type=float, default=2.0, help="Multiplier for marker SD in adaptive mode (default: 2.0)")
    parser.add_argument("--min-pad-ms", type=float, default=200.0, help="Minimum adaptive pad in ms (default: 200 ms)")
    parser.add_argument("--max-pad-ms", type=float, default=500.0, help="Maximum adaptive pad in ms (default: 500 ms)")
    parser.add_argument("--preroll-ms", type=float, default=0.0, help="Extra pre-start buffer in ms for orientation filter settling")
    parser.add_argument("--out-dir", default="sandbox/exports", help="Output folder (default: sandbox/exports)")
    args = parser.parse_args()

    meta = wl.io.load_metadata()
    rec = wl.io.load_set(args.set_id)
    orbix_map = build_orbix_column_map(meta.devices)
    out_dir = Path(args.out_dir)

    pms = meta.phase_markers[meta.phase_markers["set_id"] == args.set_id]
    piv_idx = pms.pivot_table(index="lift_id", columns="marker_name", values="imu_idx", aggfunc="first")
    piv_sd = pms.pivot_table(index="lift_id", columns="marker_name", values="sd_ms", aggfunc="first")
    avail_lifts = sorted(int(x) for x in piv_idx.index.tolist())

    preroll_n = int(round(args.preroll_ms * rec.fs_hz / 1000.0))

    # Case 1: Full Set Export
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
        export_slice_to_csv(rec, orbix_map, 0, rec.n_samples, out_csv, info)
        print(f"Exported FULL SET -> {out_csv} ({rec.n_samples} rows, {rec.n_samples/rec.fs_hz:.2f} s, 157 cols)")
        return

    # Determine lifts & markers
    sel_lifts = parse_lifts_arg(args.lifts, avail_lifts) if args.lifts else avail_lifts
    start_m, end_m = parse_phases_arg(args.phases) if args.phases else ("start", "end")
    phase_tag = args.phases.replace(":", "_to_").replace(",", "_") if args.phases else "full_lift"

    # Build export jobs: either one per lift, or one continuous range from first selected lift to last
    if args.separate_lifts or (args.phases is not None and len(sel_lifts) > 1):
        jobs = [(lid, lid) for lid in sel_lifts]
    else:
        jobs = [(sel_lifts[0], sel_lifts[-1])]

    for l_start, l_end in jobs:
        raw_i0 = int(piv_idx.loc[l_start, start_m])
        raw_i1 = int(piv_idx.loc[l_end, end_m])
        sd0 = float(piv_sd.loc[l_start, start_m]) if pd.notna(piv_sd.loc[l_start, start_m]) else None
        sd1 = float(piv_sd.loc[l_end, end_m]) if pd.notna(piv_sd.loc[l_end, end_m]) else None

        pad0_n, pad0_ms = compute_pad_samples(
            sd0, rec.fs_hz, args.pad_mode, args.pad_ms, args.k_sigma, args.min_pad_ms, args.max_pad_ms
        )
        pad1_n, pad1_ms = compute_pad_samples(
            sd1, rec.fs_hz, args.pad_mode, args.pad_ms, args.k_sigma, args.min_pad_ms, args.max_pad_ms
        )

        exp_i0 = max(0, raw_i0 - pad0_n - preroll_n)
        exp_i1 = min(rec.n_samples, raw_i1 + pad1_n)

        lift_tag = f"L{l_start}" if l_start == l_end else f"L{l_start}-{l_end}"
        out_csv = out_dir / f"{args.set_id}_{lift_tag}_{phase_tag}.csv"

        info = {
            "set_id": args.set_id,
            "lifts": [l_start] if l_start == l_end else list(range(l_start, l_end + 1)),
            "start_marker": start_m,
            "end_marker": end_m,
            "start_marker_sd_ms": round(sd0, 1) if sd0 is not None else None,
            "end_marker_sd_ms": round(sd1, 1) if sd1 is not None else None,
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
        export_slice_to_csv(rec, orbix_map, exp_i0, exp_i1, out_csv, info)
        print(
            f"Exported {args.set_id} {lift_tag} [{start_m}->{end_m}] -> {out_csv}\n"
            f"  rows={info['rows']} ({info['duration_s']:.2f}s) | "
            f"pad=-{pad0_ms + args.preroll_ms:.0f}ms / +{pad1_ms:.0f}ms (SD={info['start_marker_sd_ms']}/{info['end_marker_sd_ms']}ms) | "
            f"exact marker rows in CSV: {info['marker_start_row_in_csv']}..{info['marker_end_row_in_csv']}"
        )


if __name__ == "__main__":
    main()
