# RSS Biomechanics Backend — Complete REST API Documentation

> Derived from the React frontend (`sandbox/src/api/client.js`, `SessionUploadDialog.jsx`, `RSSReprocessDialog.jsx`, `SsaControls.jsx`, `IntegratedGyroPreview.jsx`, `TransferEntropyPanel.jsx`, `rssUtils.js`).
>
> - **Framework:** FastAPI (Python)
> - **Default Base URL:** `http://localhost:8000/api` *(configurable via `REACT_APP_BACKEND_URL`)*
> - **Authentication:** None (local / internal service; no auth headers required)
> - **Content Types:** `application/json` (JSON endpoints) · `multipart/form-data` (uploads & video offset) · `application/zip` (run export)

---

## Quick Navigation
1. [End-to-End Headless Workflow](#1-end-to-end-headless-workflow)
2. [Sessions & Chunked CSV Upload](#2-sessions--chunked-csv-upload)
3. [Analysis Profiles & Pre-Run Preview](#3-analysis-profiles--pre-run-preview)
4. [RSS Analysis Runs (Lifecycle, Results & ZIP Export)](#4-rss-analysis-runs-lifecycle-results--zip-export)
5. [Signal Naming Conventions & Quality Flags](#5-signal-naming-conventions--quality-flags)
6. [Transfer Entropy & Annotations](#6-transfer-entropy--annotations)
7. [Video Sync, Athletes, Joints, Comparisons & Settings](#7-video-sync-athletes-joints-comparisons--settings)
8. [Error Responses (400 / 422 / 500)](#8-error-responses-400--422--500)
9. [cURL & Python Recipes](#9-curl--python-recipes)

---

## 1. End-to-End Headless Workflow

```mermaid
sequenceDiagram
    participant Client as Python / cURL Client
    participant API as RSS Backend (/api)
    Client->>API: POST /sessions/upload/init (metadata + profiles + SSA)
    API-->>Client: 200 { upload_id }
    loop 1 MB chunks
        Client->>API: POST /sessions/upload/chunk (upload_id, chunk_index, chunk)
    end
    Client->>API: POST /sessions/upload/complete (upload_id)
    API-->>Client: 200 Session { id, name, fs, ... } (auto-queues RSS run)
    Client->>API: GET /sessions/{id}/analysis-runs/latest
    API-->>Client: 200 Run { id: run_id, status: "queued" | "running" }
    loop Poll every 3s while status in ["queued", "running"]
        Client->>API: GET /analysis-runs/{run_id}
    end
    Client->>API: GET /analysis-runs/{run_id}/result
    Client->>API: GET /analysis-runs/{run_id}/export (ZIP of all CSVs + PNGs)
```

---

## 2. Sessions & Chunked CSV Upload

| Method     | Endpoint                    | Content-Type          | Description                                                                            |
| :--------- | :-------------------------- | :-------------------- | :------------------------------------------------------------------------------------- |
| `GET`      | `/sessions`                 | —                     | List all sessions                                                                      |
| `GET`      | `/sessions/{id}`            | —                     | Get single session metadata (`id`, `name`, `fs`, `analysis_mode`, etc.)                |
| `DELETE`   | `/sessions/{id}`            | —                     | Delete a session and its associated data                                               |
| `GET`      | `/sessions/{id}/analysis`   | —                     | Fetch session analysis (`?legacy=true` for legacy format)                              |
| `POST`     | `/sessions/upload`          | `multipart/form-data` | Single-shot upload (small CSVs only; prefer chunked upload for multi-MB 157-col files) |
| **`POST`** | `/sessions/upload/init`     | `multipart/form-data` | Initialize chunked upload → `{ "upload_id": "..." }`                                   |
| **`POST`** | `/sessions/upload/chunk`    | `multipart/form-data` | Upload 1 MB chunk (`upload_id`, `chunk_index` 0-based, `chunk` file part)              |
| **`POST`** | `/sessions/upload/complete` | `multipart/form-data` | Finalize upload (`upload_id`), validate CSV, **auto-queue RSS run** → `Session` object |

### `POST /sessions/upload/init` Form Fields

| Field | Type | Default / Recommended | Notes |
| :--- | :--- | :--- | :--- |
| `name` | `string` | *(required)* | Display name, e.g. `"set_0016 L1-3"` |
| `filename` | `string` | *(required)* | Original `.csv` filename |
| `role` | `string` | `"amateur"` | Athlete role |
| `athlete_name` | `string` | `""` | Optional athlete name for grouping |
| `activity` | `string` | **`"lift"`** | Enum: `"gait"`, `"posture"`, `"lift"`, `"sport"`, `"other"` |
| `n_reps_expected` | `int` | `5` | Expected rep count in recording |
| `mapping_profile_id` | `string` | **`"rss-human-v2"`** | **Always use `v2`** (`rss-human-v1` is retired — it swapped L/R limbs) |
| `mounting_profile_id` | `string` | **`"rss-x-up-v1"`** | Sensor mounting orientation profile |
| `rss_epochs` | `int` | `2000` | Training epochs (`1–20000`) |
| `compute_device` | `string` | `"auto"` | Enum: `"cpu"`, `"auto"`, `"cuda"` |
| `sample_rate_hz` | `float` | `100` | IMU sampling rate in Hz |
| `ssa_mode` | `string` | `"automatic"` | `"automatic"` (FFT-guided & quality-gated) or `"manual"` |
| `ssa_enabled` | `bool` | `true` | Set `false` (in `"manual"` mode) to bypass SSA |
| `ssa_window_length` | `int` | `150` | SSA embedding window (samples) |
| `ssa_drift_zero_crossing_limit` | `int` | `2` | Drift rejection threshold |
| `ssa_drift_turning_point_limit` | `int` | `2` | Drift rejection threshold |
| `ssa_reconstruction_components` | `int` | *(omit if null)* | Optional component count for manual SSA |

---

## 3. Analysis Profiles & Pre-Run Preview

| Method | Endpoint | Query / Body | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/analysis/profiles` | `?kind=mapping\|mounting` *(optional)* | List available mapping & mounting profiles (`id`, `name`, `version`, `kind`, `payload`) |
| `POST` | `/analysis/profiles` | JSON profile object | Import a custom mapping/mounting profile |
| `GET` | `/sessions/{id}/integrated-gyro-preview` | `?mapping_profile_id=rss-human-v2&mounting_profile_id=rss-x-up-v1&sample_rate_hz=100` | Fast pre-run preview of integrated gyroscope angles per segment & axis (`response.segments[seg].axes[x|y|z]`) |

---

## 4. RSS Analysis Runs (Lifecycle, Results & ZIP Export)

| Method | Endpoint | Query / Body | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/sessions/{id}/analysis-runs` | JSON *(see schema below)* | Launch a **new** immutable RSS run on an existing session |
| `GET` | `/sessions/{id}/analysis-runs` | — | List all runs for a session (newest first) |
| **`GET`** | `/sessions/{id}/analysis-runs/latest` | — | Get latest run for a session |
| **`GET`** | `/analysis-runs/{run_id}` | — | Poll run status (`id`, `status`, `stage`, `progress` in `0..1`, `message`) |
| `GET` | `/analysis-runs/{run_id}/progress` | — | Lightweight progress snapshot |
| `GET` | `/analysis-runs/{run_id}/qc` | — | SSA & pipeline quality-control metrics |
| `GET` | `/analysis-runs/{run_id}/coverage` | — | Sensor & joint coverage report |
| `GET` | `/analysis-runs/{run_id}/manifest` | — | Output artifact manifest |
| `GET` | `/analysis-runs/{run_id}/log` | `?tail_lines=200` | Worker stdout/stderr tail (for debugging failed runs) |
| **`GET`** | `/analysis-runs/{run_id}/result` | — | Full JSON analysis result (joint angles, segments, modes, summary metrics) |
| `GET` | `/analysis-runs/{run_id}/views` | `?signal=<name>&signal_y=<optional>` | Time-series / FFT / phase-portrait view data for a signal (or signal pair) |
| **`GET`** | `/analysis-runs/{run_id}/export` | `?bins=25&lag_samples=50&signals=sig1&signals=sig2` | **Download ZIP** containing all CSVs & PNGs for the run (`Content-Disposition` filename) |
| `POST` | `/analysis-runs/{run_id}/cancel` | — | Cancel a `queued` or `running` job |
| `POST` | `/analysis-runs/{run_id}/retry` | — | Retry a failed or cancelled run |

### `POST /sessions/{id}/analysis-runs` JSON Payload
```json
{
  "activity": "lift",
  "mapping_profile_id": "rss-human-v2",
  "mounting_profile_id": "rss-x-up-v1",
  "epochs": 2000,
  "compute_device": "auto",
  "sample_rate_hz": 100,
  "ssa": {
    "mode": "automatic",
    "enabled": true,
    "window_length": 150,
    "reconstruction_components": null,
    "drift_zero_crossing_limit": 2,
    "drift_turning_point_limit": 2
  }
}
```

### Run Status Lifecycle
`queued` → `running` *(active — keep polling)* → `completed` | `failed` | `cancelled`

---

## 5. Signal Naming Conventions & Quality Flags

Used in `/analysis-runs/{run_id}/views`, `/transfer-entropy`, `/export?signals=...`, and `/annotations`:

| Signal Family | Pattern | Units |
| :--- | :--- | :---: |
| **Joint Angles** | `{joint}_flexion_extension_deg`, `{joint}_axial_rotation_deg`, `{joint}_abduction_adduction_deg`, `{joint}_magnitude_deg` | `deg` |
| **Segment Modes** | `{segment}_mode_1`, `{segment}_mode_2`, `{segment}_mode_3` | `rad` |
| **Reconstructed Segment** | `{segment}_reconstructed_angle` | `rad` |

- **Quality flags:** `"derived_x_up_unverified"` (derived from mounting profile) · `"approximate_partial"` (partial sensor coverage — treat as approximate).

---

## 6. Transfer Entropy & Annotations

| Method | Endpoint | Body | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/analysis-runs/{run_id}/transfer-entropy` | `{ "signals": ["..."], "bins": 25, "lag_samples": 50 }` | Compute directional Transfer Entropy matrix (`matrix_bits`, `matrix_corrected_bits`, `bias_floor_bits`); requires `>= 2` signals |
| `GET` | `/analysis-runs/{run_id}/annotations` | — | Fetch stored annotations (oldest-first) |
| `POST` | `/analysis-runs/{run_id}/annotations` | `{ "kind": "mode_sign", "target": "<seg>_mode_1", "payload": { "multiplier": -1 } }` | Persist a mode sign flip (`+1` or `-1`) |

---

## 7. Video Sync, Athletes, Joints, Comparisons & Settings

| Group | Method & Path | Payload / Notes |
| :--- | :--- | :--- |
| **Video** | `POST /sessions/{id}/video/upload/init` | FormData: `filename` → `{ upload_id }` |
| **Video** | `POST /sessions/{id}/video/upload/chunk` | FormData: `upload_id`, `chunk_index`, `chunk` |
| **Video** | `POST /sessions/{id}/video/upload/complete` | FormData: `upload_id` |
| **Video** | `GET /sessions/{id}/video` · `DELETE /sessions/{id}/video` | Stream or delete synced video |
| **Video** | `PATCH /sessions/{id}/video-offset` | FormData: `offset_s` (seconds) |
| **Athletes** | `GET /athletes` · `GET /athletes/{name}/sessions` | List athletes & their sessions |
| **Joints** | `GET /joints` | Joint metadata catalog |
| **Comparisons** | `GET /comparisons` · `POST /comparisons` · `GET /comparisons/{id}` · `DELETE /comparisons/{id}` | Session-to-session comparisons |
| **Settings** | `GET /settings` · `PUT /settings` | Global backend settings |

---

## 8. Error Responses (`400` / `422` / `500`)

The backend returns FastAPI-style `{ "detail": ... }` payloads in three forms:

| HTTP Status | `detail` Shape | Meaning |
| :---: | :--- | :--- |
| `400` | `"The recording is unreadable."` | Plain error message string |
| `400` | `{ "message": "...", "validation_report": { "errors": [...], "warnings": [...], "segments": {...} } }` | Structured CSV/sensor validation failure |
| `422` | `[{ "loc": [...], "msg": "field required", "type": "..." }]` | FastAPI request schema validation error |
| `500` | `{ "detail": "..." }` or empty | Internal server error (check `/analysis-runs/{run_id}/log`) |

---

## 9. cURL & Python Recipes

### Quick Health & Profile Check (cURL)
```bash
# Check backend is alive & list mapping/mounting profiles
curl -s http://localhost:8000/api/analysis/profiles | python3 -m json.tool

# List existing sessions
curl -s http://localhost:8000/api/sessions | python3 -m json.tool
```

### Complete Python Upload → Poll → Export ZIP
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
for idx, offset in enumerate(range(0, len(raw), 1_000_000)):
    cr = requests.post(
        f"{BASE}/sessions/upload/chunk",
        data={"upload_id": upload_id, "chunk_index": idx},
        files={"chunk": (f"{CSV_PATH.name}.part{idx}", raw[offset:offset + 1_000_000], "application/octet-stream")},
    )
    cr.raise_for_status()

# 3. Complete upload -> queues initial RSS run
session = requests.post(f"{BASE}/sessions/upload/complete", data={"upload_id": upload_id}).json()
run = requests.get(f"{BASE}/sessions/{session['id']}/analysis-runs/latest").json()
run_id = run["id"]

# 4. Poll until complete
while run["status"] in ("queued", "running"):
    print(f"[{run['status']}] {run.get('stage')} ({100 * float(run.get('progress') or 0):.0f}%)")
    time.sleep(3)
    run = requests.get(f"{BASE}/analysis-runs/{run_id}").json()

assert run["status"] == "completed", f"Run ended with status={run['status']}: {run.get('message')}"

# 5. Fetch JSON result + download full CSV/PNG ZIP
result = requests.get(f"{BASE}/analysis-runs/{run_id}/result").json()
zip_resp = requests.get(f"{BASE}/analysis-runs/{run_id}/export")
zip_resp.raise_for_status()
Path(f"sandbox/exports/{run_id}_export.zip").write_bytes(zip_resp.content)
print("Saved export ZIP:", f"sandbox/exports/{run_id}_export.zip")
```
