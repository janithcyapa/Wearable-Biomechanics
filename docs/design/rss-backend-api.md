# RSS Biomechanics Backend API Reference (Headless / Python)

> Reverse-engineered from `sandbox/src/api/client.js`, `SessionUploadDialog.jsx`, `RSSReprocessDialog.jsx`, `SsaControls.jsx`, and `RSSSessionAnalysis.jsx`.
>
> - **Default Base URL:** `http://localhost:8000/api` (no auth token required)
> - **Key Gotcha:** Always use `mapping_profile_id = "rss-human-v2"` (`rss-human-v1` is retired — it swapped L/R limbs).

---

## End-to-End Headless Pipeline

```mermaid
sequenceDiagram
    participant Py as Python Script
    participant API as RSS Backend (/api)
    Py->>API: POST /sessions/upload/init (FormData metadata + SSA + profiles)
    API-->>Py: { upload_id }
    loop 1 MB chunks
        Py->>API: POST /sessions/upload/chunk (upload_id, chunk_index, chunk)
    end
    Py->>API: POST /sessions/upload/complete (upload_id)
    API-->>Py: Session { id } (queues initial RSS run)
    Py->>API: GET /sessions/{id}/analysis-runs/latest
    API-->>Py: Run { id: run_id, status }
    loop Poll until status not in ["queued", "running"]
        Py->>API: GET /analysis-runs/{run_id}
    end
    Py->>API: GET /analysis-runs/{run_id}/result (JSON)
    Py->>API: GET /analysis-runs/{run_id}/export (ZIP of all CSVs + PNGs)
```

---

## 1. Sessions & Upload Endpoints

| Method & Path | Payload / Params | Purpose |
| :--- | :--- | :--- |
| `GET /sessions` | — | List all uploaded sessions |
| `GET /sessions/{id}` | — | Fetch single session metadata |
| `DELETE /sessions/{id}` | — | Delete a session |
| `POST /sessions/upload` | `multipart/form-data` | Single-shot upload (may hit proxy limits on large CSVs) |
| **`POST /sessions/upload/init`** | `multipart/form-data` *(see fields below)* | Start chunked upload → returns `{ "upload_id": "..." }` |
| **`POST /sessions/upload/chunk`** | `multipart/form-data`: `upload_id`, `chunk_index` (0-based), `chunk` (1 MB slice) | Upload one chunk |
| **`POST /sessions/upload/complete`** | `multipart/form-data`: `upload_id` | Finalize upload, validate CSV, and **auto-queue RSS analysis** → returns `Session` (`{ "id": ... }`) |

### Required & Optional Form Fields for `POST /sessions/upload/init`

| Field | Default / Recommended | Notes |
| :--- | :--- | :--- |
| `name` | e.g. `"set_0016 L1-3"` | Required session label |
| `filename` | e.g. `"set_0016_L1-3_full_lift.csv"` | Original CSV filename |
| `role` | `"amateur"` | Athlete role |
| `athlete_name` | e.g. `"Yewin Dissanayake"` | Optional athlete grouping |
| `activity` | **`"lift"`** | One of: `"gait"`, `"posture"`, `"lift"`, `"sport"`, `"other"` |
| `n_reps_expected` | `5` (or `3`) | Expected lift count in CSV |
| `mapping_profile_id` | **`"rss-human-v2"`** | Use `v2` (`v1` swapped L/R limbs) |
| `mounting_profile_id` | **`"rss-x-up-v1"`** | Sensor mounting profile |
| `rss_epochs` | `2000` | Training epochs (`1–20000`) |
| `compute_device` | `"auto"` / `"cuda"` / `"cpu"` | Backend compute device |
| `sample_rate_hz` | `100` | IMU sampling rate (Hz) |
| `ssa_mode` | `"automatic"` or `"manual"` | Automatic is FFT-guided & quality-gated |
| `ssa_enabled` | `true` / `false` | Set `false` in manual mode to bypass SSA |
| `ssa_window_length` | `150` | SSA window (samples) |
| `ssa_drift_zero_crossing_limit` | `2` | Drift filter tuning |
| `ssa_drift_turning_point_limit` | `2` | Drift filter tuning |
| `ssa_reconstruction_components` | *(omit if null)* | Optional integer for manual SSA |

---

## 2. RSS Analysis Runs, Polling & Results

| Method & Path | Payload / Query Params | Purpose |
| :--- | :--- | :--- |
| `GET /analysis/profiles` | `?kind=mapping\|mounting` | List available mapping/mounting profiles |
| `POST /sessions/{id}/analysis-runs` | JSON: `{ activity, mapping_profile_id, mounting_profile_id, epochs, compute_device, sample_rate_hz, ssa: {...} }` | Start a **new** immutable RSS run on an existing session |
| `GET /sessions/{id}/analysis-runs` | — | List all runs for a session |
| **`GET /sessions/{id}/analysis-runs/latest`** | — | Get latest run (`{ id, status, stage, progress }`) |
| **`GET /analysis-runs/{run_id}`** | — | Poll run state; active while `status in ["queued", "running"]` |
| `GET /analysis-runs/{run_id}/progress` | — | Lightweight progress check |
| `GET /analysis-runs/{run_id}/qc` | — | SSA / pipeline QC report |
| `GET /analysis-runs/{run_id}/coverage` | — | Sensor & joint coverage report |
| `GET /analysis-runs/{run_id}/manifest` | — | Output artifact manifest |
| `GET /analysis-runs/{run_id}/log` | `?tail_lines=200` | Worker log tail (debugging failures) |
| **`GET /analysis-runs/{run_id}/result`** | — | Full JSON analysis result (joint angles, segments, modes) |
| `GET /analysis-runs/{run_id}/views` | `?signal=<name>&signal_y=<optional>` | Signal view data for specific joint/segment/mode |
| **`GET /analysis-runs/{run_id}/export`** | `?bins=25&lag_samples=50&signals=...` | **Download ZIP of all CSVs & PNGs for the run** |
| `POST /analysis-runs/{run_id}/transfer-entropy` | JSON: `{ signals, bins, lag_samples }` | Compute transfer entropy matrix (bits) |
| `POST /analysis-runs/{run_id}/cancel` | — | Cancel an active run |
| `POST /analysis-runs/{run_id}/retry` | — | Retry a failed run |

---

## 3. Auxiliary Endpoints

| Method & Path | Purpose |
| :--- | :--- |
| `GET /joints` | Joint metadata catalog |
| `GET /athletes`, `GET /athletes/{name}/sessions` | Athlete list & sessions |
| `GET /comparisons`, `POST /comparisons`, `GET /comparisons/{id}`, `DELETE /comparisons/{id}` | Session-to-session comparisons |
| `GET /settings`, `PUT /settings` | Global backend settings |

---

## 4. Minimal Python Test Client Example

```python
import time, requests
from pathlib import Path

BASE = "http://localhost:8000/api"
CSV_PATH = Path("sandbox/exports/set_0016_L1_first_pull_to_clean.csv")

# 1. Init chunked upload
r = requests.post(f"{BASE}/sessions/upload/init", data={
    "name": CSV_PATH.stem,
    "filename": CSV_PATH.name,
    "role": "amateur",
    "athlete_name": "Yewin Dissanayake",
    "activity": "lift",
    "n_reps_expected": 1,
    "mapping_profile_id": "rss-human-v2",
    "mounting_profile_id": "rss-x-up-v1",
    "rss_epochs": 2000,
    "compute_device": "auto",
    "sample_rate_hz": 100,
    "ssa_mode": "automatic",
    "ssa_enabled": "true",
    "ssa_window_length": 150,
    "ssa_drift_zero_crossing_limit": 2,
    "ssa_drift_turning_point_limit": 2,
})
r.raise_for_status()
upload_id = r.json()["upload_id"]

# 2. Upload 1 MB chunks
raw = CSV_PATH.read_bytes()
chunk_size = 1_000_000
for idx, offset in enumerate(range(0, len(raw), chunk_size)):
    chunk = raw[offset : offset + chunk_size]
    cr = requests.post(
        f"{BASE}/sessions/upload/chunk",
        data={"upload_id": upload_id, "chunk_index": idx},
        files={"chunk": (f"{CSV_PATH.name}.part{idx}", chunk, "application/octet-stream")},
    )
    cr.raise_for_status()

# 3. Complete upload -> queues RSS run
session = requests.post(f"{BASE}/sessions/upload/complete", data={"upload_id": upload_id}).json()
run = requests.get(f"{BASE}/sessions/{session['id']}/analysis-runs/latest").json()
run_id = run["id"]

# 4. Poll until finished
while run["status"] in ("queued", "running"):
    print(f"[{run['status']}] {run.get('stage')} — {100 * float(run.get('progress') or 0):.0f}%")
    time.sleep(3)
    run = requests.get(f"{BASE}/analysis-runs/{run_id}").json()

# 5. Fetch JSON result + download full CSV/PNG ZIP
result = requests.get(f"{BASE}/analysis-runs/{run_id}/result").json()
zip_resp = requests.get(f"{BASE}/analysis-runs/{run_id}/export")
Path(f"sandbox/exports/{run_id}_export.zip").write_bytes(zip_resp.content)
```
