# Dataset Audit & 3-Stage Stratification

> Complete partition of all **54 sets** (`19` participants, `26` IMU nodes, `246` lifts) into 3 mutually exclusive stages (`18 + 19 + 17 = 54`).

```mermaid
flowchart LR
    All["54 Sets (19 Participants)"] --> S1["Stage 1: Golden (18 sets, 10 lifters)"]
    All --> S2["Stage 2: Numerically Complete Extended Test (19 sets)"]
    All --> S3["Stage 3: Missing / Flatlined Data (17 sets)"]
```

---

## Stage 1 — Golden Dataset (Fundamental Analysis: `18` Sets, `78` Lifts, `10` Lifters)

**Criteria:** `26/26` live sensors (`0` NaNs, `0` flatlines), exact `12/12` consensus markers, tight annotator SD (`< 96 ms`), diverse across **sex** (`3 F`, `7 M`), **experience** (`0.0–9.0 yr`), and **loads** (`20 / 30 / 40 kg`), with `14/18` video-backed.

| Set ID | ID | Name | Sex | Exp (yr) | Tier / Achievement | Load (`% PB`) | Lifts | Video | Mean SD |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`set_0025`** | `P0011` | Nirmal Samarawickrama | M | `0.00` | Novice | `20 kg` (—) | `5` | Yes | `69.3 ms` |
| **`set_0028`** | `P0013` | Dulan Jayasooriya | M | `0.04` | Novice (Powerlifting) | `20 kg` (`28%`) | `5` | No | `78.7 ms` |
| **`set_0040`** | `P0015` | Dulain Basnayake | M | `0.67` | Provincial 1st RU | `20 kg` (`15%`) | `5` | Yes | `77.1 ms` |
| **`set_0041`** | `P0015` | Dulain Basnayake | M | `0.67` | Provincial 1st RU | `30 kg` (`23%`) | `3` | Yes | `89.2 ms` |
| **`set_0013`** | `P0007` | Hivindu Kirulapana | M | `1.00` | Recreational | `20 kg` (—) | `5` | Yes | `60.5 ms` |
| **`set_0004`** | `P0003` | Achalani Royal | F | `1.50` | Provincial 4th | `20 kg` (`36%`) | `5` | No | `44.1 ms` |
| **`set_0005`** | `P0003` | Achalani Royal | F | `1.50` | Provincial 4th | `20 kg` (`36%`) | `5` | No | `86.4 ms` |
| **`set_0014`** | `P0008` | Yewin Dissanayake | M | `2.00` | Interm. Bronze 2025 | `20 kg` (`21%`) | `5` | Yes | `95.5 ms` |
| **`set_0015`** | `P0008` | Yewin Dissanayake | M | `2.00` | Interm. Bronze 2025 | `40 kg` (`42%`) | `3` | Yes | `72.6 ms` |
| **`set_0016`** | `P0008` | Yewin Dissanayake | M | `2.00` | Interm. Bronze 2025 | `20 kg` (`21%`) | `5` | Yes | `65.4 ms` |
| **`set_0054`** | `P0019` | Dinithi Wijekoon | F | `3.25` | National 2nd / Jr Rec | `30 kg` (`36%`) | `3` | No | `88.5 ms` |
| **`set_0018`** | `P0009` | Yasith Dissanayake | M | `4.00` | Experienced | `20 kg` (`36%`) | `5` | Yes | `80.5 ms` |
| **`set_0020`** | `P0010` | J W K Mahasen Jayasundara | M | `5.00` | Experienced | `20 kg` (`40%`) | `5` | Yes | `77.6 ms` |
| **`set_0021`** | `P0010` | J W K Mahasen Jayasundara | M | `5.00` | Experienced | `20 kg` (`40%`) | `5` | Yes | `82.3 ms` |
| **`set_0022`** | `P0010` | J W K Mahasen Jayasundara | M | `5.00` | Experienced | `30 kg` (`60%`) | `3` | Yes | `86.5 ms` |
| **`set_0023`** | `P0010` | J W K Mahasen Jayasundara | M | `5.00` | Experienced | `40 kg` (`80%`) | `3` | Yes | `55.6 ms` |
| **`set_0050`** | `P0018` | Nethmi Udara | F | `9.00` | National 1st RU (Int'l) | `20 kg` (`20%`) | `5` | Yes | `67.5 ms` |
| **`set_0051`** | `P0018` | Nethmi Udara | F | `9.00` | National 1st RU (Int'l) | `30 kg` (`30%`) | `3` | Yes | `89.2 ms` |

---

## Stage 2 — Numerically Complete, Extended Algorithm Testing (`19` Sets)

**Criteria:** `26/26` live sensors (`0` NaNs, `0` flatlines) — runs with zero imputation, held out from Stage 1 due to higher annotator SD (`> 96 ms`), no video, redundant repeats, missing PB, or `set_0003` lift-count mismatch. Ideal for **out-of-sample validation & stress testing**.

| Set ID | ID | Name | Sex | Exp (yr) | Load (`% PB`) | Lifts | Video | Mean SD | Why Stage 2 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `set_0003` | `P0002` | Thevindu Samarasekera | M | `0.25` | `20 kg` (`36%`) | `5` (`6` mk) | No | `84.2 ms` | Lift-count mismatch (`5` vs `6` markers) |
| `set_0006` | `P0004` | Pandula Thennakoon | M | `0.00` | `20 kg` (—) | `5` | No | `84.9 ms` | Novice, no PB, no video |
| `set_0007` | `P0004` | Pandula Thennakoon | M | `0.00` | `20 kg` (—) | `5` | No | `133.9 ms` | Highest annotator SD in dataset |
| `set_0009` | `P0005` | Induwara Liyanage | M | `1.00` | `20 kg` (`40%`) | `5` | No | `76.5 ms` | Held-out subject (no video; `set_0008` in S3) |
| `set_0010` | `P0006` | Duleetha Malshan | M | `0.00` | `20 kg` (`50%`) | `5` | No | `98.2 ms` | Novice, high SD, no video |
| `set_0012` | `P0007` | Hivindu Kirulapana | M | `1.00` | `20 kg` (—) | `5` | No | `99.2 ms` | Duplicate `20 kg`, higher SD, no video |
| `set_0017` | `P0009` | Yasith Dissanayake | M | `4.00` | `20 kg` (`36%`) | `5` | No | `78.3 ms` | Duplicate `20 kg` without video |
| `set_0019` | `P0009` | Yasith Dissanayake | M | `4.00` | `40 kg` (`73%`) | `3` | Yes | `118.1 ms` | High annotator SD (`118.1 ms`) |
| `set_0024` | `P0011` | Nirmal Samarawickrama | M | `0.00` | `20 kg` (—) | `5` | No | `86.6 ms` | Duplicate novice `20 kg`, no video |
| `set_0026` | `P0012` | J. M. Sudeshe Jayasinghe | M | `0.00` | `20 kg` (—) | `5` | Yes | `101.9 ms` | Novice, no PB, high SD (`101.9 ms`) |
| `set_0029` | `P0013` | Dulan Jayasooriya | M | `0.04` | `20 kg` (`28%`) | `5` | No | `104.1 ms` | Duplicate `20 kg`, high SD, no video |
| `set_0035` | `P0014` | Uvindu Piyumika | M | `2.00` | `30 kg` (`33%`) | `3` | No | `112.2 ms` | Held-out elite (`All Island Bronze`), high SD |
| `set_0036` | `P0014` | Uvindu Piyumika | M | `2.00` | `40 kg` (`44%`) | `3` | No | `68.8 ms` | Held-out elite (`All Island Bronze`), no video |
| `set_0037` | `P0014` | Uvindu Piyumika | M | `2.00` | `20 kg` (`22%`) | `5` | No | `104.2 ms` | Held-out elite, high SD, no video |
| `set_0038` | `P0014` | Uvindu Piyumika | M | `2.00` | `20 kg` (`22%`) | `5` | No | `77.0 ms` | Held-out elite, no video |
| `set_0039` | `P0015` | Dulain Basnayake | M | `0.67` | `20 kg` (`15%`) | `5` | No | `97.0 ms` | Duplicate `20 kg`, high SD, no video |
| `set_0049` | `P0018` | Nethmi Udara | F | `9.00` | `20 kg` (`20%`) | `5` | No | `102.8 ms` | Duplicate `20 kg`, high SD, no video |
| `set_0052` | `P0019` | Dinithi Wijekoon | F | `3.25` | `20 kg` (`24%`) | `5` | No | `119.2 ms` | High annotator SD (`119.2 ms`), no video |
| `set_0053` | `P0019` | Dinithi Wijekoon | F | `3.25` | `20 kg` (`24%`) | `5` | Yes | `116.6 ms` | High annotator SD (`116.6 ms`) |

---

## Stage 3 — Numerically Incomplete / Missing & Flatlined Data (`17` Sets)

**Criteria:** `< 26` live sensors (all-NaN missing sensors, partial NaNs, or zero-variance flatlined sensors). Reserved for **imputation & missing-node robustness testing**.

| Set ID | ID | Name | Sex | Exp (yr) | Load | Live Sensors | Exact Sensor / Data Issue |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `set_0001` | `P0001` | Enuka Mendis | M | `0.00` | `20 kg` | `23 / 26` | Missing `RAD, RAP, RKD`; only `4/5` complete lifts |
| `set_0002` | `P0001` | Enuka Mendis | M | `0.00` | `20 kg` | `22 / 26` | Missing `LED, RAD, RAP, RKD` |
| `set_0008` | `P0005` | Induwara Liyanage | M | `1.00` | `20 kg` | `0 / 26` clean | Partial NaNs across all 26 sensors |
| `set_0011` | `P0006` | Duleetha Malshan | M | `0.00` | `20 kg` | `24 / 26` | Partial NaNs on `RSP, US` |
| `set_0027` | `P0012` | J. M. Sudeshe Jayasinghe | M | `0.00` | `20 kg` | `24 / 26` | Flatlined `LWD, RSP` |
| `set_0030` | `P0002` | Thevindu Samarasekera | M | `0.25` | `20 kg` | `25 / 26` | Missing `LHD` |
| `set_0031` | `P0002` | Thevindu Samarasekera | M | `0.25` | `20 kg` | `25 / 26` | Missing `LHD` |
| `set_0032` | `P0002` | Thevindu Samarasekera | M | `0.25` | `30 kg` | `25 / 26` | Missing `LHD` |
| `set_0033` | `P0014` | Uvindu Piyumika | M | `2.00` | `20 kg` | `21 / 26` | Missing `LHP, RHP, LS, LKD` + flatlined `LWD` |
| `set_0034` | `P0014` | Uvindu Piyumika | M | `2.00` | `20 kg` | `21 / 26` | Missing `LHP, RHP, LS, LKD` + flatlined `LWD` |
| `set_0042` | `P0015` | Dulain Basnayake | M | `0.67` | `40 kg` | `25 / 26` | Flatlined `LEP` |
| `set_0043` | `P0016` | Thisaree Senanayake | F | `0.50` | `20 kg` | `24 / 26` | Missing `RKD` + flatlined `RHP` |
| `set_0044` | `P0016` | Thisaree Senanayake | F | `0.50` | `20 kg` | `24 / 26` | Missing `RKD` + flatlined `RHP` |
| `set_0045` | `P0016` | Thisaree Senanayake | F | `0.50` | `20 kg` | `23 / 26` | Missing `RKD` + flatlined `LKP, RHP` |
| `set_0046` | `P0017` | Chamalki Weebadde | M | `3.00` | `20 kg` | `24 / 26` | Missing `LAP, LKD` |
| `set_0047` | `P0017` | Chamalki Weebadde | M | `3.00` | `20 kg` | `24 / 26` | Missing `LAP, LKD` |
| `set_0048` | `P0017` | Chamalki Weebadde | M | `3.00` | `30 kg` | `24 / 26` | Missing `LAP, LKD` |
