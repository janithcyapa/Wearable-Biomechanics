# Dataset Audit & Final 3-Tier Stratification (All 54 Sets)

> Machine-readable lookup: [`dataset_tiers.csv`](./dataset_tiers.csv) (`19 + 18 + 17 = 54` sets, `246` lifts).

```mermaid
flowchart LR
    All["54 Sets (246 Lifts, 19 Lifters)"] --> T1["Tier 1: Golden Core (19 sets, 81 lifts, 6 lifters)"]
    All --> T2["Tier 2: Complete Extended Test (18 sets, 86 lifts, 10 unseen lifters)"]
    All --> T3["Tier 3: Missing / Flatlined Data (17 sets, 79 lifts)"]
```

## Tier Definitions & Information Value

| Tier | Count | Criteria | What Special Information It Holds / Role |
| :--- | :--- | :--- | :--- |
| **Tier 1 (Golden)** | `19` sets · `81` lifts · `6` lifters (`4 M, 2 F`) | `26/26` live sensors, `0` NaNs/flatlines, exact `12/12` markers, user-verified top lifting technique | **Fundamental biomechanics & modeling:** Every lifter has **multi-load data (`20/30/40 kg`, `15–80% PB`)**, covers both sexes & `0.67–9.0 yr` competitive experience (Provincial → National → International/Jr Record), `10/19` video-backed. |
| **Tier 2 (Extended Test)** | `18` sets · `86` lifts · `10` lifters (`9 M, 1 F`) | `26/26` live sensors (`0` NaNs/flatlines), **zero subject overlap** with Tier 1 | **Out-of-sample algorithm testing:** True unseen-subject benchmark spanning novices (`0–0.04 yr`), recreational (`0.25–1.0 yr`), an unseen female (`Achalani`), and an unseen 3-load video lifter (`Mahasen`, `40–80% PB`). |
| **Tier 3 (Missing Data)** | `17` sets · `79` lifts · `9` lifters | `< 26` live sensors (all-NaN missing nodes, partial NaNs, or zero-variance flatlines) | **Robustness & imputation testing:** Tests missing-sensor recovery and sensor-subset models (includes good-form lifters `Thisaree` & `Chamalki` with `23–24/26` live upper-body/spine/contralateral nodes). |

---

## Complete 54-Set Master Table

| Set ID | Tier | ID | Participant Name | Sex | Exp (yr) | Load (`% PB`) | Lifts | Video | Sensors | Mean SD | Why Included / Issue |
| :--- | :---: | :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| `set_0001` | T3 | `P0001` | Enuka Mendis | M | `0.00` | `20 kg` (22%) | `5` | No | `23/26` | `72.6 ms` | Missing: RAD,RAP,RKD; Lifts mismatch (5 vs 4 marked) |
| `set_0002` | T3 | `P0001` | Enuka Mendis | M | `0.00` | `20 kg` (22%) | `5` | No | `22/26` | `98.3 ms` | Missing: LED,RAD,RAP,RKD |
| `set_0003` | T2 | `P0002` | Thevindu Samarasekera | M | `0.25` | `20 kg` (36%) | `5` | No | `26/26` | `84.2 ms` | 26/26 clean; Lifts mismatch (5 vs 6 marked) |
| `set_0004` | T2 | `P0003` | Achalani Royal | F | `1.50` | `20 kg` (36%) | `5` | No | `26/26` | `44.1 ms` | 26/26 clean; Unseen female (20 kg only, lowest SD 44.1 ms) |
| `set_0005` | T2 | `P0003` | Achalani Royal | F | `1.50` | `20 kg` (36%) | `5` | No | `26/26` | `86.4 ms` | 26/26 clean; Unseen female (20 kg only, lowest SD 44.1 ms) |
| `set_0006` | T2 | `P0004` | Pandula Thennakoon | M | `0.00` | `20 kg` (—) | `5` | No | `26/26` | `84.9 ms` | 26/26 clean; Novice (20 kg only) — unseen skill generalization |
| `set_0007` | T2 | `P0004` | Pandula Thennakoon | M | `0.00` | `20 kg` (—) | `5` | No | `26/26` | `133.9 ms` | 26/26 clean; Novice (20 kg only) — unseen skill generalization |
| `set_0008` | T3 | `P0005` | Induwara Liyanage | M | `1.00` | `20 kg` (40%) | `5` | No | `0/26` | `87.7 ms` | Partial NaN: all 26 |
| `set_0009` | T2 | `P0005` | Induwara Liyanage | M | `1.00` | `20 kg` (40%) | `5` | No | `26/26` | `76.5 ms` | 26/26 clean; Recreational (20 kg only) — unseen subject test |
| `set_0010` | T2 | `P0006` | Duleetha Malshan | M | `0.00` | `20 kg` (50%) | `5` | No | `26/26` | `98.2 ms` | 26/26 clean; Novice (20 kg only) — unseen skill generalization |
| `set_0011` | T3 | `P0006` | Duleetha Malshan | M | `0.00` | `20 kg` (50%) | `5` | No | `24/26` | `88.1 ms` | Partial NaN: RSP,US |
| `set_0012` | T2 | `P0007` | Hivindu Kirulapana | M | `1.00` | `20 kg` (—) | `5` | No | `26/26` | `99.2 ms` | 26/26 clean; Recreational (20 kg only) — unseen subject test |
| `set_0013` | T2 | `P0007` | Hivindu Kirulapana | M | `1.00` | `20 kg` (—) | `5` | Yes | `26/26` | `60.5 ms` | 26/26 clean; Recreational (20 kg only) — unseen subject test |
| `set_0014` | **T1** | `P0008` | Yewin Dissanayake | M | `2.00` | `20 kg` (21%) | `5` | Yes | `26/26` | `95.5 ms` | Golden core lifter (26/26 clean, multi-load, Intermediate bronze medal 2025) |
| `set_0015` | **T1** | `P0008` | Yewin Dissanayake | M | `2.00` | `40 kg` (42%) | `3` | Yes | `26/26` | `72.6 ms` | Golden core lifter (26/26 clean, multi-load, Intermediate bronze medal 2025) |
| `set_0016` | **T1** | `P0008` | Yewin Dissanayake | M | `2.00` | `20 kg` (21%) | `5` | Yes | `26/26` | `65.4 ms` | Golden core lifter (26/26 clean, multi-load, Intermediate bronze medal 2025) |
| `set_0017` | **T1** | `P0009` | Yasith Dissanayake | M | `4.00` | `20 kg` (36%) | `5` | No | `26/26` | `78.3 ms` | Golden core lifter (26/26 clean, multi-load, 4.0 yr exp) |
| `set_0018` | **T1** | `P0009` | Yasith Dissanayake | M | `4.00` | `20 kg` (36%) | `5` | Yes | `26/26` | `80.5 ms` | Golden core lifter (26/26 clean, multi-load, 4.0 yr exp) |
| `set_0019` | **T1** | `P0009` | Yasith Dissanayake | M | `4.00` | `40 kg` (73%) | `3` | Yes | `26/26` | `118.1 ms` | Golden core lifter (26/26 clean, multi-load, 4.0 yr exp) |
| `set_0020` | T2 | `P0010` | J W K Mahasen Jayasundara | M | `5.00` | `20 kg` (40%) | `5` | Yes | `26/26` | `77.6 ms` | 26/26 clean; Unseen 3-load (20/30/40 kg) video-backed test subject |
| `set_0021` | T2 | `P0010` | J W K Mahasen Jayasundara | M | `5.00` | `20 kg` (40%) | `5` | Yes | `26/26` | `82.3 ms` | 26/26 clean; Unseen 3-load (20/30/40 kg) video-backed test subject |
| `set_0022` | T2 | `P0010` | J W K Mahasen Jayasundara | M | `5.00` | `30 kg` (60%) | `3` | Yes | `26/26` | `86.5 ms` | 26/26 clean; Unseen 3-load (20/30/40 kg) video-backed test subject |
| `set_0023` | T2 | `P0010` | J W K Mahasen Jayasundara | M | `5.00` | `40 kg` (80%) | `3` | Yes | `26/26` | `55.6 ms` | 26/26 clean; Unseen 3-load (20/30/40 kg) video-backed test subject |
| `set_0024` | T2 | `P0011` | Nirmal Samarawickrama | M | `0.00` | `20 kg` (—) | `5` | No | `26/26` | `86.6 ms` | 26/26 clean; Novice (20 kg only) — unseen skill generalization |
| `set_0025` | T2 | `P0011` | Nirmal Samarawickrama | M | `0.00` | `20 kg` (—) | `5` | Yes | `26/26` | `69.3 ms` | 26/26 clean; Novice (20 kg only) — unseen skill generalization |
| `set_0026` | T2 | `P0012` | J. M. Sudeshe Jayasinghe | M | `0.00` | `20 kg` (—) | `5` | Yes | `26/26` | `101.9 ms` | 26/26 clean; Novice (20 kg only) — unseen skill generalization |
| `set_0027` | T3 | `P0012` | J. M. Sudeshe Jayasinghe | M | `0.00` | `20 kg` (—) | `5` | No | `24/26` | `70.8 ms` | Flat: LWD,RSP |
| `set_0028` | T2 | `P0013` | Dulan Jayasooriya | M | `0.04` | `20 kg` (28%) | `5` | No | `26/26` | `78.7 ms` | 26/26 clean; Novice (20 kg only) — unseen skill generalization |
| `set_0029` | T2 | `P0013` | Dulan Jayasooriya | M | `0.04` | `20 kg` (28%) | `5` | No | `26/26` | `104.1 ms` | 26/26 clean; Novice (20 kg only) — unseen skill generalization |
| `set_0030` | T3 | `P0002` | Thevindu Samarasekera | M | `0.25` | `20 kg` (36%) | `5` | Yes | `25/26` | `47.4 ms` | Missing: LHD |
| `set_0031` | T3 | `P0002` | Thevindu Samarasekera | M | `0.25` | `20 kg` (36%) | `5` | Yes | `25/26` | `90.0 ms` | Missing: LHD |
| `set_0032` | T3 | `P0002` | Thevindu Samarasekera | M | `0.25` | `30 kg` (54%) | `3` | Yes | `25/26` | `78.1 ms` | Missing: LHD |
| `set_0033` | T3 | `P0014` | Uvindu Piyumika | M | `2.00` | `20 kg` (22%) | `5` | Yes | `21/26` | `98.6 ms` | Missing: LHP,RHP,LS,LKD; Flat: LWD |
| `set_0034` | T3 | `P0014` | Uvindu Piyumika | M | `2.00` | `20 kg` (22%) | `5` | Yes | `21/26` | `87.4 ms` | Missing: LHP,RHP,LS,LKD; Flat: LWD |
| `set_0035` | **T1** | `P0014` | Uvindu Piyumika | M | `2.00` | `30 kg` (33%) | `3` | No | `26/26` | `112.2 ms` | Golden core lifter (26/26 clean, multi-load, All island bronze medal) |
| `set_0036` | **T1** | `P0014` | Uvindu Piyumika | M | `2.00` | `40 kg` (44%) | `3` | No | `26/26` | `68.8 ms` | Golden core lifter (26/26 clean, multi-load, All island bronze medal) |
| `set_0037` | **T1** | `P0014` | Uvindu Piyumika | M | `2.00` | `20 kg` (22%) | `5` | No | `26/26` | `104.2 ms` | Golden core lifter (26/26 clean, multi-load, All island bronze medal) |
| `set_0038` | **T1** | `P0014` | Uvindu Piyumika | M | `2.00` | `20 kg` (22%) | `5` | No | `26/26` | `77.0 ms` | Golden core lifter (26/26 clean, multi-load, All island bronze medal) |
| `set_0039` | **T1** | `P0015` | Dulain Basnayake | M | `0.67` | `20 kg` (15%) | `5` | No | `26/26` | `97.0 ms` | Golden core lifter (26/26 clean, multi-load, 2026 Central Province Weightlifting Championship 1st runners up (75kg weight class)) |
| `set_0040` | **T1** | `P0015` | Dulain Basnayake | M | `0.67` | `20 kg` (15%) | `5` | Yes | `26/26` | `77.1 ms` | Golden core lifter (26/26 clean, multi-load, 2026 Central Province Weightlifting Championship 1st runners up (75kg weight class)) |
| `set_0041` | **T1** | `P0015` | Dulain Basnayake | M | `0.67` | `30 kg` (23%) | `3` | Yes | `26/26` | `89.2 ms` | Golden core lifter (26/26 clean, multi-load, 2026 Central Province Weightlifting Championship 1st runners up (75kg weight class)) |
| `set_0042` | T3 | `P0015` | Dulain Basnayake | M | `0.67` | `40 kg` (31%) | `3` | Yes | `25/26` | `58.6 ms` | Flat: LEP |
| `set_0043` | T3 | `P0016` | Thisaree Senanayake | F | `0.50` | `20 kg` (67%) | `5` | Yes | `24/26` | `96.3 ms` | Missing: RKD; Flat: RHP |
| `set_0044` | T3 | `P0016` | Thisaree Senanayake | F | `0.50` | `20 kg` (67%) | `5` | No | `24/26` | `85.3 ms` | Missing: RKD; Flat: RHP |
| `set_0045` | T3 | `P0016` | Thisaree Senanayake | F | `0.50` | `20 kg` (67%) | `5` | Yes | `23/26` | `71.8 ms` | Missing: RKD; Flat: LKP,RHP |
| `set_0046` | T3 | `P0017` | Chamalki Weebadde | M | `3.00` | `20 kg` (27%) | `5` | Yes | `24/26` | `76.4 ms` | Missing: LAP,LKD |
| `set_0047` | T3 | `P0017` | Chamalki Weebadde | M | `3.00` | `20 kg` (27%) | `5` | Yes | `24/26` | `97.1 ms` | Missing: LAP,LKD |
| `set_0048` | T3 | `P0017` | Chamalki Weebadde | M | `3.00` | `30 kg` (40%) | `3` | Yes | `24/26` | `83.6 ms` | Missing: LAP,LKD |
| `set_0049` | **T1** | `P0018` | Nethmi Udara | F | `9.00` | `20 kg` (20%) | `5` | No | `26/26` | `102.8 ms` | Golden core lifter (26/26 clean, multi-load, 1st Runner-up - 2026 50th National Sports Festival) |
| `set_0050` | **T1** | `P0018` | Nethmi Udara | F | `9.00` | `20 kg` (20%) | `5` | Yes | `26/26` | `67.5 ms` | Golden core lifter (26/26 clean, multi-load, 1st Runner-up - 2026 50th National Sports Festival) |
| `set_0051` | **T1** | `P0018` | Nethmi Udara | F | `9.00` | `30 kg` (30%) | `3` | Yes | `26/26` | `89.2 ms` | Golden core lifter (26/26 clean, multi-load, 1st Runner-up - 2026 50th National Sports Festival) |
| `set_0052` | **T1** | `P0019` | Dinithi Wijekoon | F | `3.25` | `20 kg` (24%) | `5` | No | `26/26` | `119.2 ms` | Golden core lifter (26/26 clean, multi-load, 2nd place - National Festival 2025 (Open) / 2025 Junior Nationals Clean and Jerk - 1st place with a junior record on clean and jerk) |
| `set_0053` | **T1** | `P0019` | Dinithi Wijekoon | F | `3.25` | `20 kg` (24%) | `5` | Yes | `26/26` | `116.6 ms` | Golden core lifter (26/26 clean, multi-load, 2nd place - National Festival 2025 (Open) / 2025 Junior Nationals Clean and Jerk - 1st place with a junior record on clean and jerk) |
| `set_0054` | **T1** | `P0019` | Dinithi Wijekoon | F | `3.25` | `30 kg` (36%) | `3` | No | `26/26` | `88.5 ms` | Golden core lifter (26/26 clean, multi-load, 2nd place - National Festival 2025 (Open) / 2025 Junior Nationals Clean and Jerk - 1st place with a junior record on clean and jerk) |
