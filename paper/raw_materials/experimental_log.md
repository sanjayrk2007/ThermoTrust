# Experimental Log

## Gate A Computational Feasibility & Scientific Reassessment (Pre-C08)

- **Protocol**: `configs/gate_a_protocol.yaml` (`sha256: d1331d74b3a3e6035c7ce553c1c695f110ae23ce71c34bbd5579446a635a9a3e`)
- **Evidence**: [gate_A_reassessment.md](../gate_A_reassessment.md) · [gate_A_feasibility.md](../evidence/gate_A_feasibility.md) · [literature_gap.md](../evidence/literature_gap.md)
- **Key results** (**115** pytest passed; bitwise reproducible `gate_a_audit_01` vs `02`; `0` calibration/`fresh_reserved` opened):
  - 8-hypothesis intersection (`n=4,560`): `H0` at-least-one `2,384 (52.28%)` vs 8-hyp `2,322 (50.92%, -62 / 1.36 pp, 97.40% retention)`; `low=2,312`, `high=795`, `both=785 (17.21%)`, `neither=2,238`. Zero-support windows: `exp_chi3_17863500`, `exp_chi5_17172300`. Dominant unique vetoer: `H_omit_VolumeFlowRate_cw` (`LOO +41 any / +251 both`).
  - Criterion 4 preserved **`PASS`** (with noted limitations); Criterion 5 **`PARTIAL`** (`omit_one_infrastructure: PASS`, `omit_one_empirical_feasibility: PENDING_C08`).
  - Reproducibility: 7 deterministic artifacts bitwise identical across `gate_a_audit_01` (`6.5975 s`), `gate_a_audit_02` (`6.5374 s`), and `gate_a_manual_01` (`6.5565 s`); `audit_manifest.json` & `gate_a_summary.json` differ only in `runtime_s`. New `hypothesis_support_per_origin.csv` verified across `gate_a_final_01/02`.
  - Calibration shortfall: clean `31` (`9/40`, `k=10>9`), degraded `40` (`0/40`).
  - Status: Gate A **BLOCKED** · `C08` **READY_FOR_EXPLORATORY_IMPLEMENTATION** · Recommended **Route B**.

---

## C07A — Supplementary Physics-Informed Ridge/ARX & Grey-Box Feasibility Audit

- **Classification**: **Exploratory supplementary negative result** (`0` calibration/`fresh_reserved` opened)
- **Predeclared config**: `configs/c07a_physics.yaml` (`sha256: 26b1c90a9b32aa87fac0d1390d3e1288ea99a0ab7298aae71622305c68dbaa6c`)
- **Evidence record**: [paper/evidence/C07A.md](../evidence/C07A.md)
- **Key results** (**96** pytest passed; bitwise reproducible `c07a_real_01` vs `c07a_real_02`):
  - Tune MAE `Tcw_returnPipe`: `M0 0.2292` · `M1 0.2636` · `M2a 0.2744 (0W/8L vs M1)` · `M2b 0.3034 (2W/6L vs M1)` K.
  - 10-fixture degradation `ΔMAE` `Tcw_returnPipe`: `M0 +0.0802` · `M1 +0.1114` · `M2a +0.2271` · `M2b +0.3351` K.
  - `M2b` response (`Tcw_returnPipe`, `285.95 -> 286.15 K`): mean `-0.0719 K`, std `0.0313 K`, `corr(delta_y, Q_chw) = -0.944`.
  - `M3` grey-box verdict: `NOT_FEASIBLE_WITH_CURRENT_OBSERVABLES`.
  - **C08 recommendation**: Retain `M1` (`RidgeActionPredictor`).
  - **Pre-merge audit** ([C07A_diagnostics.md](../evidence/C07A_diagnostics.md)): Fixed config validation, dynamic window count, and independent paired availability (`102` pytest passed). Verified all 3 manual CSVs against raw C04 (`diff = 0.0`). Ablation isolates `Q_chw`/`Q_cw` proxies as primary driver of Q3 MAE and silent-corruption amplification (`constant_offset`/`gradual_drift`/`frozen_stale`), whereas benign missingness showed smaller `ΔMAE` in `M2a`/`M2b` than `M1`. `M4_delta_ridge` (`alpha=1000`) reaches `0.2465 K` `Tcw_returnPipe` MAE (not target-omission compatible). Stable vs transient analysis explains `M0` winning MAE (`0.0866` vs `0.1586 K` on `stable_le_q50`, `n=3,387`) vs `M1` winning RMSE (`1.6658` vs `1.9516 K` on `large_gt_q90`, `n=222`, `82.2%` of `M0` SSE).

---

## C07 — Full-Channel Action-Conditioned Ridge/ARX Predictor (`H0_full`)

- **Classification**: **Exploratory development** (`train` fit / `tune` eval under Q3 shift; `0` calibration/`fresh_reserved` opened)
- **Checkpoint / Branch**: `C07` (`slot-01-sanjay`, base `e3d05f799be5c5ec4a2c01102ea55640e4ed86cf`)
- **Owner / Next**: Sanjay / Sameer (`C08`)
- **Evidence record**: [paper/evidence/C07.md](../evidence/C07.md)
- **Key results** (`alpha=0.1` selected by `Tcw_returnPipe` window-balanced tune MAE; **83** pytest passed; bitwise reproducible `c07_real_01` vs `c07_real_02`):
  - Train MAE: `Tcw_returnPipe` `0.3393` vs persist `0.3773 K`; `Tcw_supply` `0.2361` vs `0.2384 K`; `Tchw_supply` `0.0364` vs `0.0732 K`.
  - Tune MAE (Q3 shift): `Tcw_returnPipe` `0.2636` vs persist `0.2292 K` (`1.150×`) vs ablation `0.2793 K`; `Tcw_supply` `0.2050` vs persist `0.1578 K` (`1.299×`) vs ablation `0.2081 K`; `Tchw_supply` `0.0572` vs persist `0.1082 K` (`0.528×`) vs ablation `0.1099 K`.
  - Candidate swap (`285.95 -> 286.15 K`): constant linear effect `Tchw_supply` `+0.1173 K`, `Tcw_returnPipe` `-0.1106 K`, `Tcw_supply` `-0.0342 K` (mathematical dependence only, not causal).
  - Support (train-only C05): logged `410/4,560` (`8.99%`), common both-candidate `1,060/4,560` (`23.25%`).
  - Quality fixtures (`10` dev-only): `Tcw_returnPipe` `0.3008 -> 0.4122 K`, `Tcw_supply` `0.2317 -> 0.2833 K`, `Tchw_supply` `0.0556 -> 0.0596 K`.

---

## C01 — Exploratory Alpha FMU Replay & Paired Setpoint Pilot

- **Classification**: **Exploratory** (initial harness validation, single machine)
- **Checkpoint / Branch**: `C01` (`slot-01-sanjay`, base `c0daa24aa19a5c93f1a3762c62c7021a6baff68e`, merged as `fb62ece`)
- **Owner / Next Validator / Reviewer**: Sanjay (slot 01) / Sameer (slot 02) / Mukesh
- **Evidence record**: [paper/evidence/C01.md](../evidence/C01.md)

### Status Gates

| Gate | Status |
|---|---|
| Technical validation | **PASS (exploratory)** |
| Independent second-machine replay | **PENDING** |
| Upstream reuse permission | **UNCONFIRMED** |

### Key Results

- **Window**: Warm-up `2743200.0 s` → `2743500.0 s`; measured `2743500.0 s` → `2829900.0 s` (`288` steps × `300.0 s`). Mechanical cooling active `288/288` steps (`CHI01..CHI06` pattern `"001000"`).
- **Solver stability**: All 4 warm-ups and all `1152` measured steps (`4 × 288`) returned `fmi2OK` (`0`). Total wall-clock time: `41.126441 s` (`~0.034 s`/step on Linux x86-64 Docker under Apple Silicon).
- **Nominal replay determinism** (`nominal_1` vs `nominal_2`):
  - `Tchw_supply_max_abs_diff_k`: `0.0`
  - `Tchw_supply_mean_abs_diff_k`: `0.0`
  - `raw_outputs_max_abs_diff` (all `86` raw outputs): `0.0` (`exact_match: true`)
  - Matching SHA-256 digests between `nominal_1` and `nominal_2` for both `observations/*.csv` and `evaluator/*.csv`.
- **Paired setpoint response** (`pair_high_low - pair_low_high`, `Tchw_supply` in K):
  - Window A (steps `60–89`, `286.15 K - 285.95 K`): mean diff `+0.1999985456687644 K`, max abs diff `0.19999860259576963 K`, final step diff `+0.1999985403421647 K`.
  - Window B (steps `144–173`, `285.95 K - 286.15 K`): mean diff `-0.19999853957299177 K`, max abs diff `0.19999858322705677 K`, final step diff `-0.19999854245452298 K`.
  - Overall (`288` steps): max abs diff `0.19999860259576963 K`, mean abs diff `0.041666465418972995 K`.

### Limits & Caveats

- **Exploratory only**: Single-machine validation of the FMU wrapper and deterministic replay; does not evaluate sensor attacks, forecasting models, or recovery controllers.
- **Single operating regime**: Only one chiller pattern (`"001000"`) and one 24-hour window (`288` steps) were tested.
- **Small setpoint perturbation**: Only `±0.20 K` around the nominal setpoint (`285.95 K` vs `286.15 K`) was exercised.
- **Cross-platform replay pending**: Runs were executed under Linux x86-64 Docker (`linux/amd64`) on Apple Silicon; independent replay on a second machine is **PENDING**.
- **Licensing unconfirmed**: `AlphaDataCenterCooling` reuse/redistribution permission is **UNCONFIRMED**; raw upstream files, FMU binary, and output CSVs must remain local and gitignored.
- **No V3.1 handbook in repo**: Check against the V3.1 handbook once available if additional PaperOrchestra fields or conventions are required.

---

## C02 — Second-Machine Replay, Channel Independence Audit & Omit-One Ridge Pilot

- **Classification**: **Exploratory** (second-machine Windows x64 replay + disjoint-episode omit-one forecasting)
- **Checkpoint / Branch**: `C02` (`slot-02-mukesh`, base `622ec035d79651a7d1cbfd67bd12585dfc0cb0d0`)
- **Owner / Next Validator / Reviewer**: Mukesh (covering Slot 02 for Sameer) / Sameer (Slot 03 / Gate A) / Sanjay
- **Evidence record**: [paper/evidence/C02.md](../evidence/C02.md)

### Status Gates

| Gate | Status |
|---|---|
| Independent second-machine replay (`Windows 11 x64`, `win64/CVODE.dll`) | **PASS** |
| Channel-independence inventory (`data/sensors.yaml`) | **PASS** |
| Omit-one Ridge vs persistence pilot (`72` runs across `3` splits) | **PASS (exploratory; weak subsets & target degeneracy flagged)** |
| Upstream reuse permission (`AlphaDataCenterCooling`) | **UNCONFIRMED** (verified no `LICENSE` file in `upstream/alpha`) |

### Key Results

- **Second-machine replay (`win64/CVODE.dll`)**: `38.890241 s` total wall-clock across all `4 × 288` steps, `fmi2OK` (`0`) on all steps, exact `0.0` local nominal determinism, and `5.43e-12 K` (Window A) / `5.46e-11 K` (Window B) absolute agreement with C01 Linux Docker. Requires `git -c core.autocrlf=false` when cloning `upstream/alpha` on Windows so CSV SHA-256 checksums match.
- **Physical channel coupling (`nominal_1.csv`)**:
  - `|Tchw_supply - Tchws_set_CHI_applied|` = `5.32e-5 K` mean (`2.42e-3 K` max, `r = 0.999998`).
  - `corr(Head_required, VolumeFlowRate_cw)` = `0.9973` (correlated proxy excluded when omitting flow).
  - Cross-loop energy balance: `corr(Q_chw, Q_cw) = 0.9857`, `Q_cw / Q_chw = 1.1290 ± 0.0070`.
- **Omit-one Ridge vs persistence (`lags=2`, `alpha=10.0`)**:
  - `Tchw_supply`: `MAE = 0.00131–0.00133 K` on C01 folds (`0.00059–0.00061 K` on unseen `day9_chi4`), ratio `0.011–0.026` vs persistence; identical across all subsets because `Tchws_set_CHI_applied` directly determines `Tchw_supply` in steady mode `"001000"`.
  - `Tcw_returnPipe`: `H0_full` achieves `MAE = 0.348–0.352 K` on C01 folds (ratio `0.819–0.826`) and `0.292 K` on `day9_chi4` (ratio `0.813`); `H_omit_Mchw` flagged weak (`+5.5%` MAE vs `H0` on `pair_low_high` fold).
  - `Tcw_supply`: `H0_full` achieves ratio `0.835–0.896`, with `9` omit-one runs flagged weak on C01 folds (`ratio >= 0.90`), led by `H_omit_Mchw` (`ratio = 0.945–0.948`, `+5.7% to +6.3%` vs `H0`).

### Limits & Caveats

- `Tchw_supply` does not differentiate sensor subsets when candidate `Tchws_set_CHI_applied` is provided and chiller capacity is unsaturated; Gate A (`C03`) must confirm whether condenser-loop outputs or unexposed FMU power channels are needed for sensor-ambiguity tests.
- Unit tests (`tests/test_c02.py`) verify strict exclusion of omitted-channel histories, correlated `Head_required` proxy when omitting flow, and zero access to `evaluator/*.csv`.

---

## C04 — Deterministic Action-Varied Trajectory Generator & Support Diagnostics (`IN_PROGRESS`)

- **Classification**: **Infrastructure & synthetic validation** (NO new Alpha FMU trajectory evidence generated)
- **Checkpoint / Branch**: `C04` (`slot-01-sanjay`)
- **Owner**: Sanjay
- **Evidence record**: [paper/evidence/C04.md](../evidence/C04.md)

### Status Gates

| Gate | Status |
|---|---|
| C04 infrastructure (`experiments/generate.py`, `data/episode_manifest.yaml`, `tests/test_c04.py`) | **PASS** |
| C04 real Alpha FMU pilot (`c04_smoke_01/02`, `c04_real_01/02`, commit `dbcb46f`) | **PASS (exploratory dev data)** |
| C04 same-environment reproducibility | **PASS** (exact SHA-256 match on all `obs` & `eval` CSVs) |
| C04 expanded collection (`data/episode_manifest_expanded.yaml`) | **PLANNED** (not executed) |
| Full pytest suite (`13` baseline + `17` C04 tests) | **PASS (`30 passed`)** |
| Gate A approval | **BLOCKED** |
| Upstream reuse permission (`AlphaDataCenterCooling`) | **UNCONFIRMED** |

### Real FMU Pilot Summary (`dbcb46f`, Linux amd64 Docker)

- `c04_smoke_01` / `c04_smoke_02`: `1/1` ep (`288` `fmi2OK` steps, `0` warn/err), `11.937803 s` / `11.786732 s`, exact SHA-256 match.
- `c04_real_01` / `c04_real_02`: `12/12` ep (`3,456` `fmi2OK` steps, `0` warn/err), `126.563028 s` / `126.347962 s` (`~10.54 s`/ep), exact SHA-256 match. Total batch size: `5.42 MB` (`645,823` B obs + `5,032,556` B eval).
- Flow support: `5/6` full-range pairs overlap, `1/6` disjoint (`dev_chi3_5594700` vs `dev_chi5_3693900`); `3/6` action-conditional `q05–q95` pairs are disjoint under both `285.95 K` and `286.15 K`. C03 blocker remains unresolved.
- Exploratory `Tcw_returnPipe` sensitivity (NOT safety limits): `30°C` `93.14%`, `33°C` `78.76%`, `35°C` `24.97%`, `37°C` `1.39%` (episode-weighted).
- Expanded plan: `71` max mutually non-overlapping single-active-chiller windows (warm-up inclusive); `48`-window stratified manifest proposed (`96` episodes, `~16.9 min`, `~43.3 MB`).
- **Expanded run preliminary partial result (`artifacts/c04_expanded_01`)**: `PARTIAL` `38/96` episodes completed in `399.616942 s` (`0` integrity errors on all `38` obs/eval pairs). Stopped at `exp_chi3_9482700__nominal` (`t = 9506100 s`, step `78`) with `FMICallException: fmi2DoStep failed with status 3 (error)` (`CHI_HEX_02.hex.thrWayVal.res1.port_b.p >= 0.0`, `p = -853010 Pa`, `T = 293.143 K`). No abrupt `Tchws_set_CHI`/`Head_required` spike observed (`Tchws_set_HEX` moved `293.17 -> 293.43 K`).
- **Resumed expanded run audit (`artifacts/c04_expanded_01_resumed`)**: `PARTIAL 89/96` (`38` reused, `7` failed across `5` distinct windows, `0` pending, `703.795 s`; `artifacts/c04_expanded_partial_verify.json` `all_checks_passed: true`). Yields **`43` complete pairs (`86` paired trajectories)** + `3` unpaired trajectories ([eligibility manifest](../../data/episode_eligibility_expanded_01.yaml)). `574/903` (`63.6%`) full-range and `654/903` (`72.4%`) `q05–q95` flow pairs are disjoint; C03 blocker remains unresolved. Full pytest suite: **`40 passed`**.

### Key Findings (Read-Only Upstream CSV Scan & QA Audit)

- Out of `347` disjoint 24h windows aligned to `65100 s mod 86400`: `195` are all-step mechanical cooling, `175` have a constant single chiller pattern, `48` have both `285.95 K` and `286.15 K` present, `45` are constant-pattern with both candidates (`41` non-historical), `34` have `>= 19` steps of each candidate (`30` non-historical), and `27` non-historical windows fall inside the overlapping `Head_required` band `[15.35, 16.15] m` (temporally clustered in days `42–92`).
- Targeted correction (warm-up-inclusive exclusion of both `4` historical and `4` `fresh_reserved` windows + neighbors, separating single- vs multi-active-chiller): out of `175` constant-pattern 24h windows (`offset 65100 s`), `142` are **single-active-chiller** (`131` eligible dev, `39` in `[15.35, 16.15] m`, `25` natural `min19`, `22` in band & `min19` — all `Q1` days `42–83`), and `33` are **multi-active-chiller** (`100100:14`, `001010:10`, `010010:8`, `100010:1`; `0` in band, `0` `min19`). Total constant-pattern dev windows = **`164`** (superseding prior `171`).
- `MIN_ROWS = 19` is row-level `95%` quantile rank resolution (`ceil(0.95 × 20) = 19`) and is distinct from the V3.1 Addendum C planning minimum of `40` independent calibration episodes per reliability group. Seeded overrides verified strictly in `{285.95, 286.15} K`.
- **Shortfall reported honestly**: `40` independent calibration episodes per reliability group (clean and degraded) cannot be achieved from natural recorded disjoint 24h windows alone once fit, tune, and fresh evaluation windows are held out. Calibration contract (`40`, `0.95`) was not relaxed.
- QA audit confirmed and fixed provenance guarding (blocking `historical_reference` / `fresh_reserved` from dev generation), warm-up overlap diagnostics, positive-finite nominal setpoint checks, and explicit non-multivariate-support / correlated-proxy flags in `support_diagnostics.json`. Full pytest suite: **`26 passed`**.
- Historical C01–C03 findings (including `0/285` Day 9 common actions) remain preserved; Day 9 is not used for training.

## C05 · Sameer · grouped development split & official support audit

From C04 main `d0cbe0c`, `python -m experiments.c05_split` verified 26/8/9 windows (`1f66d1d4d15a12d04f132982491c16e680535eaf2f7821345414d5451cc69201`). After fixing pandas 3.x `StringDtype` detection in `tests/test_c05.py:127`, `python -m pytest -q` passed **63 tests** (`8.56 s`). After regenerating `artifacts/c04_expanded_partial_verify.json` with the current `c04_verify` (`partial_accounting_verified: true`; legacy report backed up privately), `python -m experiments.c05_support` **PASSED** and wrote gitignored `artifacts/c05/support.json` (`sha256: b30797d841f211777b2090ee18c89ff55e298bdcb994423d2332cc867c26823b`). All 8 subsets retain 24,510 aligned valid rows. Severe Q3 shift confirmed: all 17/17 held-out windows have unseen regime labels; `H0_full` calibration support is `16/5,130` (`0.31%`), with `12/525` (`2.29%`) at `285.95 K` and `4/444` (`0.90%`) at `286.15 K`. `H_omit_Tchw_r` calibration candidate support rises to `125/525` (`23.81%`) and `62/444` (`13.96%`) as exploratory sensitivity only (no evidence of sensor failure). Calibration deficit and exchangeability remain unresolved; C06 authorized after merge for exploratory forecasting and temporal shift evaluation only. Gate A **BLOCKED**, upstream permission **UNCONFIRMED**, final evaluation **PENDING**. See [C05](../evidence/C05.md) and [support](../evidence/C05_support.md).

---

## C06 · Mukesh · B0 nominal baseline, independent evaluator & observation-quality fixtures (`PASS_SYNTHETIC`)

Synced fast-forward onto C05 merge `8395626` (`slot-02-mukesh`, Windows Python `3.12.5`, LF checkout). Fixed `experiments/c05_split.py` POSIX path key (`p.as_posix()`) so Windows reproduces frozen split SHA-256 `1f66d1d4d15a12d04f132982491c16e680535eaf2f7821345414d5451cc69201`. Under C05 scope reconciliation, kept real Alpha FMU execution pending and verified all deliverables synthetically (`recovery/nominal.py`, `experiments/scoring.py`, `models/quality_fixtures.py`, `data/quality_manifest.yaml`): 288-step (`300 s`, 24h) B0 synthetic replay deterministic with zero truth leakage and `172/288` non-candidate recorded setpoints preserved; offline evaluator reports unavailable limits/energy/recovery/availability as `UNAVAILABLE` (`None`) and exploratory `30/33/35/37 °C` sensitivity separately while preserving C04 `89/96` (`7` failed) accounting; `10` development-only fixtures on C05 `train` (`3` windows) and `tune` (`7` windows) cover all `8` categories with `calibration` and `fresh_reserved` untouched and clean targets preserved via `build_leakage_safe_episode()`. Total regression suite: **69 passed** (see [C06 evidence](../evidence/C06.md)). Gate A **BLOCKED**, upstream permission **UNCONFIRMED**, final evaluation **PENDING**.

### C06 Pre-Merge Corrections (Sanjay reviewer/contributor; Mukesh original owner; PR #6)

Fixed 4 confirmed defects and completed the missing exploratory forecasting diagnostic on `slot-02-mukesh` (reviewed commit `f3a9cf0`): (1) strict adapter/execution-mode validation in `recovery/nominal.py`, (2) `train`/`tune`-only restriction with frozen C05 identity validation in `models/quality_fixtures.py` (preserving clean C05 `models.features.build_episode()`), (3) `INVALID` status and strict clock/excess-row validation in `experiments/scoring.py`, (4) strict clean-reference alignment (`ReferenceAlignmentError`) prior to physical/tracking/degradation scoring, and (5) reusable 300 s persistence diagnostics in `experiments/c06_diagnostics.py`. Total pytest: **74 passed**. Measured real verified C04 dev-only diagnostics (`68` episodes = `52` train + `16` tune, `34` windows, `19,380` rows/target, `0` calibration/`fresh_reserved`/excluded CSVs opened): `Tcw_returnPipe` MAE `0.3425 K` (train `0.3773 K` -> tune `0.2292 K`, target shift `-3.6122 K`, SMD `-1.568`), `Tcw_supply` MAE `0.2194 K` (`0.2384 -> 0.1578 K`, shift `-4.0284 K`, SMD `-1.990`), `Tchw_supply` MAE `0.0814 K` (`0.0732 -> 0.1082 K`, shift `+1.2235 K`, SMD `+1.592`). Real-base synthetic-fixture overlay (`10` episodes, copies only) raised `Tcw_returnPipe` MAE `+0.0802 K` and `Tcw_supply` MAE `+0.0256 K` (`10` unavailable rows). Gate A **BLOCKED**, upstream permission **UNCONFIRMED**, final evaluation **PENDING**, real Alpha FMU B0 **PENDING**, statistical independence verified **FALSE**.

## C08 · Sameer & Sanjay (`REAL_VERIFIED`, PR #7)

Real-data runs `artifacts/c08_real_01` (`31.48 s`) and `artifacts/c08_real_02` (`29.44 s`) verified against original C04 train/tune data (`52`/`16` episodes, `36,480` exported rows, `0` calibration/`fresh_reserved`/excluded CSVs opened; macOS arm64 Python `3.14.6`, pandas `3.1.2`, Matplotlib `3.11.2`). All 32 deterministic outputs match bitwise (excluding `runtime.json`); max independent metric discrepancy `5.551115123125783e-17 K`; exact C07 `H0_full` and Gate A support (`785` both / `2,322` any / `2,238` neither) reproduced. Key findings: own-target omission degrades MAE (`Tcw_returnPipe` `0.263635 -> 0.309817 K`, `+17.52%`; `Tcw_supply` `0.205025 -> 0.286140 K`, `+39.56%`; `Tchw_supply` `0.057163 -> 0.109025 K`, `+90.73%`), dominated by `exp_chi3_17863500`; `Twb_outside` omission slightly lowers `Tcw_returnPipe` MAE (`-0.42%`) while worsening RMSE (`+0.35%`), max error, bias, and `Tcw_supply` MAE (`+5.66%`); `H_omit_VolumeFlowRate_cw` drives `44` LOW / `248` HIGH pure distance-only vetoes via training-side support radius collapse (`-43.4%` LOW / `-38.8%` HIGH) and zeroes `exp_chi5_17172300`; oracle-correct omission improves `5/9` degraded fixtures (`4/7` tune corruptions), with exact invariance (`changed = 0`), while wrong omission spikes error up to `1.0623 K` (`+0.8059 K`). Removed deprecated `float_precision="round_trip"` in `experiments/c08_verify.py` (bitwise identical). Gate A **`BLOCKED`** (`Criterion 5 = PARTIAL`), controller readiness **`BLOCKED`**, calibration readiness **`BLOCKED`**, upstream permission **`UNCONFIRMED`**, final evaluation **`PENDING`**. See [C08 audit](../evidence/C08.md).

---

## C09 · Mukesh (`SOFTWARE_VERIFIED`; real replay verified)

Implemented causal consistency monitor and 8-hypothesis manager ([configs/c09.yaml](../../configs/c09.yaml) SHA-256 `d9a560cfea4eeb2e06255d55d21e07a4cc503032b6fbd9630b79e4a8d1fa89a7`, [models/monitor.py](../../models/monitor.py), [models/hypotheses.py](../../models/hypotheses.py), [experiments/c09_monitor.py](../../experiments/c09_monitor.py), [experiments/c09_verify.py](../../experiments/c09_verify.py), [tests/test_c09.py](../../tests/test_c09.py)). Derived residual scales and persistence rules strictly via 5-fold grouped OOF over the 26 `train` source windows (`rules_sha256: 41a6d184a3f3fbcf8def00ef0952f021a290fc8fb8ad7ad30a16c3aaf1e88ce7` in synthetic validation). Synthetic runs `artifacts/c09_synthetic_01` vs `artifacts/c09_synthetic_02` matched bitwise across 11 deterministic outputs (`mismatches: []`), with `0/14,820` train and `0/4,560` tune false alarms/exclusions, dynamic tune matching static counts (`1,599` both / `3,584` any), `10/10` fixture pre-event equality, and `100%` post-onset true-hypothesis retention (`59.78%` `H0` exclusion on `qf_c06_frozen_tune_05`; out-of-range offsets/drifts flagged `DIAGNOSTIC_ONLY` with `81.94–100%` alarms and `96.53–100%` abstention, logged as `BLK-016`). Gate A, controller readiness, calibration, and Gate B sign-off remain **BLOCKED/PENDING**. See [C09 evidence](../evidence/C09.md) and [Gate B checklist](../gate_B_checklist.md).

Real development replay matched on 11 outputs. H0 alarmed at 65/4,560 clean origins. All eight hypotheses remained retained. Support abstention stayed at 2,238/4,560. BLK-016 stays open pending active-event review.

---

## C09A — Residual Sensitivity & Hypothesis Discrimination Audit (`EXPLORATORY_REAL_DEV`)

Executed two bitwise-identical corrected real-data runs (`artifacts/c09a_corrected_01` vs `artifacts/c09a_corrected_02`, `21/21` files matched, `mismatches: []`, `0` calibration/`fresh_reserved`/excluded CSVs opened) under frozen `configs/c09a_protocol.yaml` (`sha256: ee86e45354327d874149a13f6318256618c511c4f0336fba6f25b43cd6a18a44`). Exact C09 threshold reconstruction (`diff = 0.0`) and independent static vs dynamic verification (`common_low=2,312, common_high=795, common_both=785, common_any=2,322, abstention=2,238, delta=0`). Key findings: C09 uses `median(|r|)` around zero rather than classical MAD (`+11.2%` to `+21.4%` wider); ARX feedback yields median signed `Δŷ/Δy` ratios `0.9919` (`offset_tune_03`) and `0.9221` (`frozen_tune_05`) and mean `|Δr|` reduction `1−mean(|Δr|)/mean(|Δy_obs|)` of **`0.9714`** (`97.14%`) and **`0.5632`** (`56.32%`); pooled cutoff is `1.48×` window-balanced median Q99; diagnostic-only `M2` omit-one cross-prediction achieves `45/4,560` (`0.99%`) clean alarms and `256/509` active incremental alarm origins (`305` predictor-level triggers: `49` supported, `252` unsupported, `4` imputed; `5/7` fixtures detected; missed non-temperature `Mchw` dropout/spike). `M4` CUSUM negative result (`0/4,560` clean, `0/509` active; `Tchw_supply` Bonf cutoff `289.21`). `BLK-016` remains **`OPEN`**. Gate A, controller readiness, and calibration remain **`BLOCKED`**; Gate B **`PENDING`**. See [C09A evidence](../evidence/C09A.md).

## C10 · Calibration feasibility

[Offline API and evidence](../evidence/C10.md). BLK-004 remains open. Nine clean source windows yield rank ten. No degraded calibration windows are available. Sparse groups abstain. The synthetic arithmetic checks establish no empirical coverage.

## C10A · Exploratory hydraulic audit (`COMPLETE`)

[Evidence](../evidence/C10A.md) · [Handoff](../../handoffs/C10A.yaml). `BLK-017` **`OPEN` — divergence confirmed**. Real Linux `amd64` pilot (`c10a_pilot_real_01`/`02`, `24/24` each, `6,912` steps, `0` warn, `0` OOD, bitwise identical `mismatches: []`; batch `270.23 s = 11.26 s/ep` and `273.78 s = 11.41 s/ep` incl. overhead; episode-only `10.37` / `10.51 s/ep`). `AB_nominal` `Tcw_returnPipe` wb MAE **`2.0287 K`** all 6 (`0.5221 K` without `exp_chi5_6804300`, max `21.42 K`). Exhaustive 300 s grid (`experiments/c10a_feasibility.py`, SHA-256 `41835242...`): `13,059` unused starts, `58` variable-offset, `38` tied optimal fixed offsets (`65400 s` & `65700 s`), `18` after-tune, `27` chronological incl. `9` cal (`shortfall 13` clean). Retain `recorded_head` baseline; `C10 software: COMPLETE`, `C10 empirical calibration: BLOCKED`, `Gate A: BLOCKED`, `Gate B: PENDING`, `C11: READY_FOR_SYNTHETIC_IMPLEMENTATION_ONLY`.

## C11 · Synthetic common-action screening

Sameer, base 5661edf. Two seed-42 runs, 16 named plus 1,000 randomized cases each. All 13 deterministic outputs matched. 433 offline recommendations, 583 abstentions and zero authorized commands. Real grouped calibration remains BLOCKED. [Evidence and commands](../evidence/C11.md).

## C12 · Synthetic forecast-to-decision contract validation (`SYNTHETIC_ONLY`)

Mukesh, base `4f4b562` (`main`). Wired frozen C08 + C09 + C10 (40-window synthetic contract bank vs 9-window blocked comparator) + C11 gate (`models/report.py`, `experiments/c12_validate.py`, `experiments/c12_verify.py`, `tests/test_c12.py`, `7` passed). Two `seed=42` replays matched across `27` deterministic files (`mismatches: []`, `freeze_manifest_sha256: d20eabeaadcab39e5a2f3d9308428427abda68cf6d937d3353979316557063ca`, `unauthorized_control_count: 0`): clean tune `870/4,560` recommend (`3,690` abstain, mean `D=0.1637`, `348` matches-logged); C06 fixtures `519/2,850` recommend (`2,331` abstain, mean `D=0.1581`, `229` matches-logged); `100%` blocked-bank `ABSTAIN`; factual evaluation preserved separately (`8/8` tune incomplete windows retained in `c10_joint_all_matched`, `2,784` selected-only `1.0`). Real calibration, Gate A, and controller readiness remain **`BLOCKED`**. [Evidence](../evidence/C12.md).

## C15 · Strong & equivalence comparators (`B5`–`B7` + `Proposed`, `SYNTHETIC_ONLY`)

Mukesh, base `3664fd0` (`main`). Implemented `B5`–`B7` + `Proposed` (`recovery/strong.py`, `configs/c15.yaml`, `paper/baselines.md`, `experiments/c15_validate.py`, `experiments/c15_verify.py`, `tests/test_c15.py`, `9` passed) replaying all 9 policies (`B0`–`B7` + `Proposed`) across clean synthetic tune (`4,560` origins) and C06 fixtures (`2,850` origins) = `59,280` verified active decisions per run (`0` mismatches across 2 replays). `B6 == Proposed` (`0/7,410` mismatches); `B4`/`B7` pooled abstain `100%` (`pooled_quantile = 8.136149`); `B5` favors `H_omit_Tcw_returnPipe` (`2,919/4,560` tune) via `max_t` residual drop and remains **`PENDING`** mentor review. Windows `B1`–`B4` tune counts matched `C14` identically; `M_C15` keeps `BLK-004`/`BLK-017` `OPEN` and real calibration/control **`BLOCKED`**. [Evidence](../evidence/C15.md).
