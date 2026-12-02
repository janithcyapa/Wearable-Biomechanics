"""Headless Python client for the RSS Biomechanics Backend REST API."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import requests

CHUNK_SIZE = 1_000_000

DEFAULT_RSS_CONFIG: dict[str, object] = {
    "role": "professional",
    "activity": "sport",
    "athlete_name": "",
    "n_reps_expected": 1,
    "mapping_profile_id": "rss-human-v2",
    "mounting_profile_id": "rss-x-up-v1",
    "rss_epochs": 250,
    "compute_device": "cpu",
    "sample_rate_hz": 100,
    "ssa_mode": "manual",
    "ssa_enabled": True,
    "ssa_window_length": 500,
    "ssa_reconstruction_components": 25,
    "ssa_drift_zero_crossing_limit": 5,
    "ssa_drift_turning_point_limit": 5,
}


def normalize_api_base(domain_url: str) -> str:
    base = domain_url.strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        base = "http://" + base
    return base if base.endswith("/api") else f"{base}/api"


class RSSClient:
    """Thin client for uploading CSVs, polling RSS runs, and downloading export ZIPs."""

    def __init__(self, base_url: str = "http://192.168.1.120:8000", timeout: int = 60) -> None:
        self.api_base = normalize_api_base(base_url)
        self.timeout = timeout

    def list_sessions(self) -> list[dict]:
        r = requests.get(f"{self.api_base}/sessions", timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def list_profiles(self, kind: str | None = None) -> list[dict]:
        params = {"kind": kind} if kind else {}
        r = requests.get(f"{self.api_base}/analysis/profiles", params=params, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def upload_and_queue(
        self,
        csv_path: str | Path,
        session_name: str,
        config: dict | None = None,
        on_chunk: Callable[[int, int], None] | None = None,
    ) -> tuple[dict, dict]:
        """Chunk-upload an OrbiX CSV and return `(session, latest_run)`."""
        p = Path(csv_path)
        cfg = {**DEFAULT_RSS_CONFIG, **(config or {})}

        init_payload: dict[str, object] = {
            "name": session_name,
            "filename": p.name,
            "role": cfg["role"],
            "n_reps_expected": int(cfg["n_reps_expected"]),
            "athlete_name": cfg.get("athlete_name", ""),
            "activity": cfg["activity"],
            "mapping_profile_id": cfg["mapping_profile_id"],
            "mounting_profile_id": cfg["mounting_profile_id"],
            "rss_epochs": int(cfg["rss_epochs"]),
            "compute_device": cfg["compute_device"],
            "sample_rate_hz": float(cfg["sample_rate_hz"]),
            "ssa_mode": cfg["ssa_mode"],
            "ssa_enabled": "true" if cfg["ssa_enabled"] else "false",
            "ssa_window_length": int(cfg["ssa_window_length"]),
            "ssa_drift_zero_crossing_limit": int(cfg["ssa_drift_zero_crossing_limit"]),
            "ssa_drift_turning_point_limit": int(cfg["ssa_drift_turning_point_limit"]),
        }
        comps = cfg.get("ssa_reconstruction_components")
        if comps is not None and str(comps).lower() not in ("none", "null", ""):
            init_payload["ssa_reconstruction_components"] = int(comps)

        r_init = requests.post(f"{self.api_base}/sessions/upload/init", data=init_payload, timeout=self.timeout)
        if not r_init.ok:
            raise RuntimeError(f"upload/init failed ({r_init.status_code}): {r_init.text}")
        upload_id = r_init.json()["upload_id"]

        raw = p.read_bytes()
        total_chunks = max(1, (len(raw) + CHUNK_SIZE - 1) // CHUNK_SIZE)
        for idx in range(total_chunks):
            chunk = raw[idx * CHUNK_SIZE : (idx + 1) * CHUNK_SIZE]
            r_ch = requests.post(
                f"{self.api_base}/sessions/upload/chunk",
                data={"upload_id": upload_id, "chunk_index": idx},
                files={"chunk": (f"{p.name}.part{idx}", chunk, "application/octet-stream")},
                timeout=self.timeout,
            )
            if not r_ch.ok:
                raise RuntimeError(f"upload/chunk {idx} failed ({r_ch.status_code}): {r_ch.text}")
            if on_chunk:
                on_chunk(idx + 1, total_chunks)

        r_done = requests.post(f"{self.api_base}/sessions/upload/complete", data={"upload_id": upload_id}, timeout=self.timeout)
        if not r_done.ok:
            raise RuntimeError(f"upload/complete failed ({r_done.status_code}): {r_done.text}")
        session = r_done.json()

        r_run = requests.get(f"{self.api_base}/sessions/{session['id']}/analysis-runs/latest", timeout=self.timeout)
        r_run.raise_for_status()
        return session, r_run.json()

    def poll_run(
        self,
        run_id: str,
        poll_s: float = 3.0,
        on_status: Callable[[dict], None] | None = None,
    ) -> dict:
        """Poll `/analysis-runs/{run_id}` until status is no longer `queued` or `running`."""
        while True:
            r = requests.get(f"{self.api_base}/analysis-runs/{run_id}", timeout=self.timeout)
            r.raise_for_status()
            run = r.json()
            if on_status:
                on_status(run)
            if run.get("status") not in ("queued", "running"):
                return run
            time.sleep(poll_s)

    def download_export_zip(self, run_id: str, out_zip: str | Path) -> Path:
        """Download full RSS export ZIP to `out_zip`."""
        r = requests.get(f"{self.api_base}/analysis-runs/{run_id}/export", timeout=max(self.timeout, 120))
        r.raise_for_status()
        p = Path(out_zip)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(r.content)
        return p

    def get_result(self, run_id: str) -> dict:
        r = requests.get(f"{self.api_base}/analysis-runs/{run_id}/result", timeout=self.timeout)
        r.raise_for_status()
        return r.json()
