# PaperOrchestra Evidence Guide (`paper/`)

This directory holds tracked, lightweight research documentation and run-level evidence summaries for **ThermoTrust**. It contains **no** raw trajectories, FMU binaries, upstream clones, or private evaluator CSVs.

## Gate A Reassessment & Blocker Registry (Pre-C08)

[Gate A reassessment](gate_A_reassessment.md), [computational feasibility evidence](evidence/gate_A_feasibility.md), [literature gap map](evidence/literature_gap.md), and the authoritative [blocker registry](blocker_registry.md) ([handoffs/blockers.yaml](../handoffs/blockers.yaml)). Every subsequent checkpoint must review existing blockers, log new blockers, and document evidence-backed status changes across milestones `M_C08`, `M_C10`, `M_C15`, `M_C20`, `M_C25`, and `M_C30`. Gate A remains **BLOCKED**; **Route B** recommended; `C08` is `READY_FOR_EXPLORATORY_IMPLEMENTATION`.

## C07A

[Supplementary physics-informed forecasting & grey-box feasibility audit](evidence/C07A.md) (`configs/c07a_physics.yaml`, `models/physics_features.py`, `models/physics_predictor.py`, `experiments/c07a_physics.py`, **96** pytest passing). Negative result: `M2a`/`M2b` degrade both clean Q3 tune MAE (`0.2744` / `0.3034` vs `M1 0.2636 K`) and sensor-corruption robustness (`+0.2271` / `+0.3351` vs `M1 +0.1114 K`). `M3` grey-box: `NOT_FEASIBLE_WITH_CURRENT_OBSERVABLES`. Recommends retaining `M1` for C08.

## C07

[Full-channel Ridge/ARX action predictor](evidence/C07.md) (`models/predictor.py`, `experiments/c07_train.py`, `tests/test_c07.py`, **83** total pytest passing) trained strictly on verified C04 `train` (`52` eps) and evaluated on `tune` (`16` eps; `0` calibration/`fresh_reserved` files opened). Selected `alpha=0.1` trails persistence MAE on Q3 condenser targets (`+15.0%` / `+29.9%`) and improves `Tchw_supply` (`-47.2%`); bitwise reproducible across two runs. Gate A **BLOCKED**, upstream permission **UNCONFIRMED**, final evaluation **PENDING**.

## C06

[Nominal baseline, evaluator, quality fixtures, and exploratory persistence diagnostics](evidence/C06.md) (`recovery/nominal.py`, `experiments/scoring.py`, `models/quality_fixtures.py`, `experiments/c06_diagnostics.py`, `data/quality_manifest.yaml`) are verified on PR #6 (`slot-02-mukesh`, **74** total pytest passing), including real-data C04 `train`/`tune` persistence and shift diagnostics (`0` calibration/`fresh_reserved` files opened). Real Alpha FMU B0 execution stays pending scope reconciliation; Gate A remains **BLOCKED**, upstream permission **UNCONFIRMED**, and final evaluation **PENDING**.

## C05

[Development features and splits](evidence/C05.md) and [action and regime support](evidence/C05_support.md) record the completed official local support audit (`H0_full` cal support `16/5,130`, severe Q3 shift). Keep raw inputs, verification backups and generated audit JSON outside Git.

## Directory Layout

- `paper/raw_materials/idea_sparse.md` — Research question, proposed method, assumptions, and current implementation status.
- `paper/raw_materials/experimental_log.md` — Concise chronological log of checkpoint results, status gates, and limits.
- `paper/evidence/C01.md` — Detailed evidence record for checkpoint `C01` (**exploratory**).
- `paper/evidence/C02.md` — Detailed evidence record for checkpoint `C02` (**exploratory**).
- `paper/evidence/C03.md` — Detailed evidence record for checkpoint `C03` (**Gate A BLOCKED**).
- `paper/evidence/C04.md` — Detailed evidence record for checkpoint `C04` (**IN_PROGRESS**, infrastructure & synthetic validation).
- `paper/evidence/run_note_template.md` — Reusable template for checkpoint owners adding `C02`, `C03`, etc.

## Rules for Maintaining Paper Evidence

1. **Gitignore boundary**: Keep `upstream/`, `artifacts/`, and virtual environments strictly gitignored in `.gitignore`. Never commit raw simulation trajectories, FMU binaries, console dumps, or `evaluator/*.csv` files.
2. **Observation/evaluator separation**: Clearly state in every evidence record that controllers and forecasting models consume only `observe()` / `observations/*.csv`, never `evaluator_snapshot()` / `evaluator/*.csv`.
3. **Label evidence maturity explicitly**: Mark initial single-machine or harness runs as **exploratory**. Do not upgrade a claim until independent replay passes and gate criteria are met.
4. **Track gate statuses faithfully**:
   - Record **independent second-machine replay** as `PENDING` until a second owner executes it and records matching checksums or documented tolerances.
   - Record **upstream reuse permission** as `UNCONFIRMED` until licensing/redistribution terms for `AlphaDataCenterCooling` are explicitly confirmed.
5. **Verify checksums before reporting**: When local artifacts exist, verify SHA-256 digests and byte sizes against `HANDOFF.md` and `handoffs/<Cxx>.yaml` (for example, `shasum -a 256 <files>` and `wc -c <files>`) and explicitly note which files were verified vs. unavailable locally.
6. **Keep evidence tied to exact commands**: Every new `paper/evidence/<Cxx>.md` (copied from `run_note_template.md`) must include the branch/commit, pinned inputs, exact replay commands, explicit sign/unit conventions for metrics, and outstanding checks.
7. **Sync with handoffs**: Update `paper/raw_materials/experimental_log.md` and `paper/raw_materials/idea_sparse.md` whenever a new checkpoint lands or a gate status changes.

## Current Snapshot

| Item | Status |
|---|---|
| C06 | `74` tests passed (pre-merge fixes 1–5 complete; synthetic B0/evaluator/fixtures + real `train`/`tune` persistence diagnostics); real FMU B0 pending |
| C05 | 63 tests passed, official real support PASS (`H0_full` cal `16/5,130`), final evaluation pending |
| `C02` evidence tier | **Exploratory** |
| `C03` / Gate A | **BLOCKED** (`0/285` Day 9 common actions; see `paper/gate_A.md`) |
| `C04` pilot (`12/12` exact repeat) & expanded audit (`PARTIAL_AUDITED 89/96`, `43` pairs; `42` pytest) | **IN_PROGRESS** (expanded reproducibility `NOT_RUN`) |
| Independent second-machine replay (`Windows x64`, `win64/CVODE.dll`) | **PASS** (matched C01 within `5.5e-11 K`; `core.autocrlf=false` required on Windows) |
| Sensor inventory & omit-one Ridge pilot (`C02`) | **PASS** (`data/sensors.yaml`, `72` runs across `3` splits, `4` unit tests pass) |
| Upstream reuse permission | **UNCONFIRMED** (verified no `LICENSE` file in `upstream/alpha`) |
| V3.1 handbook | Reconciled locally via `Trust_Beyond_Authentication_Sequential_Handbook_V3_1.docx` (not committed to Git) |

## C09A · Residual sensitivity & hypothesis discrimination audit (`EXPLORATORY_REAL_DEV`)

[C09A evidence](evidence/C09A.md) (`configs/c09a_protocol.yaml`, `models/monitor_diagnostics.py`, `experiments/c09a_diagnostics.py`, `experiments/c09a_verify.py`, `tests/test_c09a.py`) compares frozen C09 (`M0`) against diagnostic-only alternatives (`M1`–`M5`) with exact bitwise reproducibility (`21/21` files matched on `c09a_corrected_01/02`). `BLK-016` remains **OPEN**; Gate A/controller/calibration remain **BLOCKED** and Gate B **PENDING**.

## C09 · Consistency monitor & hypothesis manager (`PASS_SYNTHETIC`)

[C09 evidence](evidence/C09.md) and [Gate B checklist](gate_B_checklist.md) cover `configs/c09.yaml`, `models/monitor.py`, `models/hypotheses.py`, `experiments/c09_monitor.py`, `experiments/c09_verify.py`, and `tests/test_c09.py`. Real C04/C08 audit (`artifacts/c09_real_01`) matched across 11 deterministic outputs; Gate A, controller readiness, calibration, and Gate B sign-off remain **BLOCKED/PENDING**.

## C08 · Forecasting audit (`REAL_VERIFIED`)

[C08 evidence](evidence/C08.md) documents the verified real-data eight-member omit-one audit (`32/32` deterministic SHA-256 match, max diff `5.551115123125783e-17 K`), negative findings, radius-contraction flow veto, corruption robustness, and `M_C08` blocker updates. Keep all generated files private under `artifacts/`.

## C10 · Calibration feasibility

[Offline API and evidence](evidence/C10.md). BLK-004 remains open. Nine clean source windows yield rank ten. No degraded calibration windows are available. Sparse groups abstain. The synthetic arithmetic checks establish no empirical coverage.

## C10A · Exploratory hydraulic audit (`COMPLETE`)

[C10A evidence](evidence/C10A.md) (`plant/hydraulic_head.py`, `experiments/c10a_hydraulic_pilot.py`, `experiments/c10a_hydraulic_verify.py`, `experiments/c10a_full_analysis.py`, `experiments/c10a_feasibility.py`, `tests/test_c10a_hydraulic.py`). `BLK-017` **`OPEN`** (divergence confirmed: `Tcw_returnPipe` wb MAE `2.0287 K` all 6, `0.5221 K` excl. `CHI05`). `recorded_head` stays frozen baseline. `C11`: **`READY_FOR_SYNTHETIC_IMPLEMENTATION_ONLY`**.

## C11 · Synthetic common-action screening

[Methods, hand examples and replay](evidence/C11.md) · [Machine-readable record](../handoffs/C11.yaml). The six SVG panels are regenerated under each ignored run directory. Report the grouped-calibration abstention and the synthetic software results separately.

## C12 · Synthetic forecast-to-decision contract

[Freeze manifest, worked gate examples and contract replay](evidence/C12.md) · [Machine-readable record](../handoffs/C12.yaml) (`models/report.py`, `experiments/c12_validate.py`, `experiments/c12_verify.py`, `tests/test_c12.py`, `7 passed`). Verified `27` deterministic files (`SYNTHETIC_ONLY`), `0` silent hypothesis deletions, `0` unauthorized commands, and `100%` `ABSTAIN` on the 9-window sparse comparator while keeping `Gate A = BLOCKED`, `calibration = BLOCKED`, and `BLK-017 = OPEN`.

## C13 · Shadow recovery

[Transition rules, synthetic traces and predecessor drift](evidence/C13.md)
cover software behavior only. The backup remains unapproved.

## C14 · Conventional comparators

[B1–B4 synthetic evidence](evidence/C14.md) includes matched screen and
persistence counts, B4 interval infeasibility and zero tuning trials.

## C15 · Strong & equivalence comparators (`B5`–`B7` + `Proposed`)

[C15 evidence](evidence/C15.md) · [Baseline catalog](baselines.md) · [Machine-readable record](../handoffs/C15.yaml) (`configs/c15.yaml`, `recovery/strong.py`, `experiments/c15_validate.py`, `experiments/c15_verify.py`, `tests/test_c15.py`). Verified `59,280` matched synthetic decisions (`0` `B6` vs `Proposed` mismatches), `100%` pooled `B4`/`B7` abstention, and single-hypothesis `B5` adaptation hazard (`PENDING` mentor review). `M_C15` keeps `BLK-004`, `BLK-017`, and all empirical/control gates **`BLOCKED`**.
