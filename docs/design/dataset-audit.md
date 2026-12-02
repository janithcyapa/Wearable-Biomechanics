# Dataset Audit & Best Data Points Selection

> Complete cohort, set, sensor-integrity, and annotation-quality audit across all **54 sets**, **19 participants**, **26 IMU nodes**, and **246 lifts**.

## 1. Cohort & Dataset Snapshot

| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Participants** | `19` (`15 M`, `4 F`) | Age `20–26` yr; Experience `0.0–9.0` yr; PB `30–130 kg` (`4` missing PB) |
| **Skill Tiers** | `6` Novices (`0–0.04 yr`), `5` Recreational (`0.25–1.0 yr`), `8` Competitive (`1.5–9.0 yr`, Provincial/National/International) | — |
| **Total Sets / Lifts** | `54` sets / `246` lifts | Loads: `20 kg` (`39` sets), `30 kg` (`8` sets), `40 kg` (`7` sets) |
| **Clean 26/26 Sensor Sets** | `37 / 54` (`68.5%`) | Zero NaNs, zero flatlines |
| **Clean 26/26 + 12/12 Markers** | `36 / 54` (`66.7%`) | Exact lift count match + 3 annotators per marker |
| **Platinum Sets (26/26 + 12/12 + Video)** | `17 / 54` (`31.5%`) | Best ground-truth subset for visual verification |

```mermaid
flowchart LR
    All["54 Sets (246 Lifts)"] --> Clean["37 Sets: 26/26 Clean Sensors"]
    All --> Flawed["17 Sets: Sensor Issues"]
    Clean --> Gold["36 Sets: + Exact 12/12 Markers"]
    Gold --> Plat["17 Platinum Sets: + Reference Video"]
    Flawed --> M1["11 Sets: 1–4 Missing Sensors"]
    Flawed --> M2["2 Sets: Partial NaNs (set_0008, set_0011)"]
    Flawed --> M3["7 Sets: Flatlined Sensors (overlap with missing)"]
```

---

## 2. Best Participants (Ranked for Step-by-Step Analysis)

| Rank | Participant | Profile | Clean Sets (26/26) | Video Sets | Loads (`% PB`) | Lifts | Mean Annot. SD | Why Start Here |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | **`P0010`** | M, `5.0 yr`, PB `50 kg` | **4 / 4** (`set_0020–0023`) | **4 / 4** | `20, 30, 40 kg` (`40–80%`) | `16` | `75.5 ms` | **#1 Gold Subject:** 100% clean, 100% video, full 3-load progression up to 80% PB. |
| **2** | **`P0008`** | M, `2.0 yr`, **National Winner**, PB `95 kg` | **3 / 3** (`set_0014–0016`) | **3 / 3** | `20, 40 kg` (`21–42%`) | `13` | `77.8 ms` | **Best Elite Male:** 100% clean, 100% video, tight agreement (`65–95 ms`). |
| **3** | **`P0018`** | F, `9.0 yr`, **National/Int'l**, PB `100 kg` | **3 / 3** (`set_0049–0051`) | **2 / 3** | `20, 30 kg` (`20–30%`) | `13` | `86.5 ms` | **Best Elite Female:** Highest experience (`9 yr`), 100% clean, video on both loads. |
| **4** | **`P0009`** | M, `4.0 yr`, PB `55 kg` | **3 / 3** (`set_0017–0019`) | **2 / 3** | `20, 40 kg` (`36–73%`) | `13` | `92.3 ms` | Clean 2-load progression (`36% → 73%` PB), 26/26 sensors. |
| **5** | **`P0019`** | F, `3.25 yr`, **National/Int'l/Jr Rec**, PB `83 kg` | **3 / 3** (`set_0052–0054`) | **1 / 3** | `20, 30 kg` (`24–36%`) | `13` | `108.1 ms` | Second elite female, 100% clean sensors across both loads. |
| **6** | **`P0014`** | M, `2.0 yr`, **National Winner**, PB `92 kg` | **4 / 6** (`set_0035–0038`) | `0 / 4` (clean) | `20, 30, 40 kg` (`22–44%`) | `16` (clean) | `90.6 ms` | High volume across all 3 loads (exclude `set_0033–0034` which have 5 bad sensors). |
| **7** | **`P0015`** | M, `0.67 yr`, **Provincial Winner**, PB `130 kg` | **3 / 4** (`set_0039–0041`) | **2 / 3** (clean) | `20, 30 kg` (`15–23%`) | `13` (clean) | `87.8 ms` | Strongest PB (`130 kg`), clean `20 & 30 kg` (`set_0042` has flat `LEP`). |
| **8** | **`P0003` / `P0007` / `P0011`** | Clean Novice & Light-Load Contrasts | **2 / 2** each | `0 / 1 / 1` | `20 kg` | `10` each | `65–80 ms` | Cleanest baselines for **Elite vs. Novice** comparison (`set_0004` has lowest SD in dataset: `44.1 ms`). |

---

## 3. Top 10 Individual Sets ("Platinum" Starting Points)

All have **26/26 clean sensors**, **0 NaNs**, **0 flatlines**, **12/12 consensus markers** (3 annotators), and **synchronized reference video** (sorted by tightest annotator agreement):

| Set ID | Participant | Experience / Tier | Load (`% PB`) | Lifts | Mean Annot. SD |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`set_0023`** | `P0010` | `5.0 yr` | `40 kg` (`80.0%`) | `3` | **`55.6 ms`** |
| **`set_0013`** | `P0007` | `1.0 yr` | `20 kg` (—) | `5` | **`60.5 ms`** |
| **`set_0016`** | `P0008` | `2.0 yr` (National) | `20 kg` (`21.1%`) | `5` | **`65.4 ms`** |
| **`set_0050`** | `P0018` | `9.0 yr` (Int'l) | `20 kg` (`20.0%`) | `5` | **`67.5 ms`** |
| **`set_0025`** | `P0011` | `0.0 yr` (Novice) | `20 kg` (—) | `5` | **`69.3 ms`** |
| **`set_0015`** | `P0008` | `2.0 yr` (National) | `40 kg` (`42.1%`) | `3` | **`72.6 ms`** |
| **`set_0040`** | `P0015` | `0.67 yr` (Provincial) | `20 kg` (`15.4%`) | `5` | **`77.1 ms`** |
| **`set_0020`** | `P0010` | `5.0 yr` | `20 kg` (`40.0%`) | `5` | **`77.6 ms`** |
| **`set_0018`** | `P0009` | `4.0 yr` | `20 kg` (`36.4%`) | `5` | **`80.5 ms`** |
| **`set_0021`** | `P0010` | `5.0 yr` | `20 kg` (`40.0%`) | `5` | **`82.3 ms`** |

*(Also notable without video: `set_0004` (`P0003`, F, Provincial Winner, 26/26 sensors, lowest SD overall at `44.1 ms`) and `set_0036` (`P0014`, National Winner, `40 kg`, `68.8 ms`).)*

---

## 4. Sets to Exclude or Handle Carefully (`18 / 54` Sets)

| Issue Type | Affected Sets | Details |
| :--- | :--- | :--- |
| **All-26 Partial NaNs** | `set_0008` (`P0005`) | Partial NaNs across all 26 sensors — inspect gap before using. |
| **4 Missing + 1 Flat** | `set_0033`, `set_0034` (`P0014`) | Missing `LHP, RHP, LS, LKD` + flatlined `LWD` (`21/26` ok). |
| **3–4 Missing Sensors** | `set_0001`, `set_0002` (`P0001`) | Missing `RAD, RAP, RKD` (+ `LED` in `set_0002`); `set_0001` has `4/5` complete lifts. |
| **1–2 Missing + Flat** | `set_0043`, `set_0044`, `set_0045` (`P0016`) | Missing `RKD` + flatlined `RHP` (+ `LKP` in `set_0045`). |
| **2 Missing Sensors** | `set_0046`, `set_0047`, `set_0048` (`P0017`) | Missing `LAP, LKD` (`24/26` ok). |
| **1 Missing Sensor** | `set_0030`, `set_0031`, `set_0032` (`P0002`) | Missing `LHD` (`25/26` ok). |
| **Partial NaNs (2 sensors)** | `set_0011` (`P0006`) | Partial NaNs in `RSP, US`. |
| **Flatlined Only** | `set_0027` (`P0012`: `LWD, RSP`), `set_0042` (`P0015`: `LEP`) | Zero-variance stuck sensors (`24–25/26` ok). |
| **Lift Count Mismatch** | `set_0003` (`P0002`) | `26/26` sensors clean, but `sets_summary` says `5` lifts while `phase_markers_summary` has `6` lifts. |
