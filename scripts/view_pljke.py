#!/usr/bin/env python3
"""Build & open the unified PL-JKE Controlled Comparison Dashboard."""

from __future__ import annotations

import argparse
from pathlib import Path

from wearlab.visualize import build_pljke_comparison_dashboard

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PLJKE_DIR = REPO_ROOT / "dataset" / "pljke"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & open the WearLab PL-JKE comparison dashboard.")
    parser.add_argument("--pljke-dir", type=Path, default=DEFAULT_PLJKE_DIR, help="Path to dataset/pljke/")
    parser.add_argument("--out", type=Path, default=None, help="Output HTML path (default: <pljke-dir>/comparison_dashboard.html)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open in browser")
    args = parser.parse_args()

    out_html = build_pljke_comparison_dashboard(
        pljke_dir=args.pljke_dir,
        out_html=args.out,
        open_browser=not args.no_browser,
    )
    size_mb = out_html.stat().st_size / (1024 * 1024)
    print(f"Built PL-JKE Comparison Dashboard: {out_html} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
