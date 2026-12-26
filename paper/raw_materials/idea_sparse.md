# ThermoTrust — Idea Summary (Sparse Draft)

## Current question · C09A

Why did frozen C09 yield `0/509` active incremental alarms and `0` exclusions across the 7 intentional tuning fixtures? [C09A](../evidence/C09A.md) isolates three mechanisms: (1) autoregressive ARX feedback yields median signed `Δŷ/Δy` ratios of `0.9919` (`offset_tune_03`) and `0.9221` (`frozen_tune_05`) and mean `|Δr|` reduction `1−mean(|Δr|)/mean(|Δy_obs|)` of `97.14%` and `56.32%`; (2) heavy-tailed training regimes inflate pooled OOF thresholds (`1.48×` window-balanced median Q99; `289.21` for CUSUM); and (3) cross-target `max_t` masking lets `Tchw_supply` dominate `80/96` offset origins. Diagnostic-only `M2` omit-one cross-prediction breaks autoregressive cancellation (`256/509` active incremental alarm origins, `305` predictor-level triggers, `5/7` fixtures detected, `45/4,560` clean alarms) without using a suspect sensor to invalidate its own omission hypothesis, though non-temperature sensors (`Mchw`) remain uncovered. Gate A, controller readiness, and calibration remain **`BLOCKED`**.

## Current question · C09

At each five-minute observation `t`, which explanations among `{H0_full, H_omit_*}` remain plausible under frozen training-derived (`5`-fold grouped OOF) residual consistency rules without falsely discarding the true explanation, and which candidate setpoints `{285.95, 286.15} K` retain unanimous support? C09 ([configs/c09.yaml](../../configs/c09.yaml), [models/monitor.py](../../models/monitor.py), [models/hypotheses.py](../../models/hypotheses.py)) implements strictly causal 300 s comparisons, suspect-channel exclusion (including target residuals `t == omitted(h)` and dependent physics checks), observable-only gating (`DIAGNOSTIC_ONLY` when logged actions lack support or history was imputed), four explicit plausibility states, and fail-closed unanimous intersections with explicit abstention (`NO_RETAINED_HYPOTHESIS` / `NO_COMMON_SUPPORTED_ACTION`). Synthetic verification passes deterministically (`0%` false alarms/exclusions on clean train/tune; `100%` post-onset true retention across all 10 C06 fixtures; `BLK-014`/`BLK-015` preserved); real-data execution on `artifacts/c08_real_01` matched on 11 outputs. Zero clean exclusions left support unchanged. Gate A, controller readiness, and calibration remain **BLOCKED**.

## Current status · Pre-C08 Gate A Reassessment

Under the proposed operational refinement (*multi-hypothesis retention vs single fault diagnosis*), the 8-hypothesis conservative tune intersection (`n=4,560`, `0` calibration opened) yields `785` both-supported (`17.21%`) and `2,322` at-least-one-supported (`50.92%`) origins, with `H_omit_VolumeFlowRate_cw` as dominant unique vetoer (`+251` both LOO). Calibration remains infeasible under the 40-window/group minimum (`9/40` clean, `0/40` degraded). Gate A remains **BLOCKED**; **Route B** (restricted decision-support research) is recommended after `C08`.

## Current question · C07A

Do physics-informed thermal proxies (`M2a`, +14 features) or centered candidate-action interactions (`M2b`, +4 interactions) improve upon C07 Ridge (`M1`) under Q3 shift and sensor corruption? **Negative result**: both worsen `Tcw_returnPipe` tune MAE (`M2a 0.2744`, `M2b 0.3034` vs `M1 0.2636 K` and `M0 0.2292 K`) and amplify **silent** sensor corruptions (`constant_offset`, `gradual_drift`, `frozen_stale`) across the tested architectures and fixtures (benign missingness was dampened by mean imputation). Post-hoc audit ([C07A_diagnostics.md](../evidence/C07A_diagnostics.md)) isolates `Q_chw`/`Q_cw` proxies as the main driver and shows `M1` beats `M0` on large transitions (`n=222`, `82.2%` of `M0` SSE) while `M0` wins on stable periods (`n=3,387`). `M3` grey-box is `NOT_FEASIBLE_WITH_CURRENT_OBSERVABLES`. Retain `M1` for C08.

## Current question · C07

Does a full-channel linear Ridge/ARX predictor (`H0_full`, `models/predictor.py`, `alpha=0.1`) trained strictly on Q1/Q2 (`26` windows / `52` eps) generalize across Q3 temporal shift (`8` windows / `16` eps) and depend on the candidate action? On tuning, Ridge beats persistence on `Tchw_supply` (`0.0572` vs `0.1082 K`) and beats the no-action ablation on all three targets, but trails persistence MAE on dynamic condenser targets (`Tcw_returnPipe` `+15.0%`, `Tcw_supply` `+29.9%`). Only `410/4,560` (`8.99%`) tune origins have C05 logged-action support (where condenser error improves: `Tcw_returnPipe` `0.2153` vs `0.2684 K`). Linear action coefficients confirm mathematical dependence only, not causal intervention. Gate A remains **BLOCKED**, upstream permission **UNCONFIRMED**, final evaluation **PENDING**.

## Current question · C06

With B0 nominal baseline (`recovery/nominal.py`), independent offline evaluation (`experiments/scoring.py`), development-only observation-quality fixtures (`models/quality_fixtures.py`, `data/quality_manifest.yaml`), and exploratory 300 s persistence diagnostics (`experiments/c06_diagnostics.py`) hardened and verified (**74** pytest passing; real Alpha FMU B0 pending scope reconciliation), how strongly do temporal regime shifts (`Q1/Q2 -> Q3`) and single-sensor corruptions alter next-step forecasting errors? Real verified C04 `train`/`tune` diagnostics (`68` episodes, `0` calibration/`fresh_reserved` files opened) confirm large target mean shifts across `train -> tune` (`Tcw_returnPipe` `-3.61 K`, `Tcw_supply` `-4.03 K`, `Tchw_supply` `+1.22 K`) and persistence MAE shifts (`0.377 -> 0.229 K`, `0.238 -> 0.158 K`, `0.073 -> 0.108 K`). Gate A remains **BLOCKED**, upstream permission **UNCONFIRMED**, and final evaluation **PENDING**.

## Current question · C05

Can histories of the remaining channels and a candidate command support next-step condenser-return prediction in later regimes? The [grouped design](../evidence/C05.md) separates 43 complete source pairs into 26 training, eight tuning and nine calibration windows. All 17 held-out quarter/chiller combinations are unseen in training. The official [joint support audit](../evidence/C05_support.md) confirms severe Q3 shift (`H0_full` calibration support `16/5,130`, `12/525` at `285.95 K`, `4/444` at `286.15 K`; `H_omit_Tchw_r` exploratory sensitivity `125/525` and `62/444`, with no evidence of sensor failure). No redundancy, calibration, exchangeability or safety claim follows. C06 is scoped to exploratory forecasting and temporal distribution-shift evaluation after merge. Gate A remains **BLOCKED**, upstream permission **UNCONFIRMED**, and final evaluation **PENDING**.

## Historical notes

- **Branch**: `docs/paperorchestra-setup` (base `fb62ece`, merged from `slot-01-sanjay`)
- **Historical checkpoint**: `C02` (**exploratory**, branch `slot-02-mukesh`)
- **Independent replay**: **PASS** (Mukesh covering Slot 02 on Windows 11 x64 native `win64/CVODE.dll`)
- **Upstream reuse permission**: **UNCONFIRMED** (`AlphaDataCenterCooling`; verified no `LICENSE` file in upstream repo)

> Note: Aligned with `Trust_Beyond_Authentication_Sequential_Handbook_V3_1.docx` (kept local outside Git). All numbers below are grounded strictly in verified repo runs and `artifacts/c01/` + `artifacts/c02/` evidence.

## Research Question

How can an autonomous controller safely and reliably recover a data centre chilled-water cooling plant when runtime sensor telemetry may be untrusted or compromised, using only clean runtime observations and without leaking privileged evaluator state into the controller?

## Proposed Method

1. **Separated plant interface (`AlphaFMUAdapter`)**: Wrap the pinned `AlphaDataCenterCooling` FMI 2.0 co-simulation FMU (`CVODE`, `300.0 s` communication interval) behind two strictly separated read paths:
   - `observe()` — exposes only the clean runtime observation subset (`time_s`, `Tchw_supply`, `Tcw_supply`, `Tcw_returnPipe`, `VolumeFlowRate_cw`, `Twb_outside`, `Mchw`, `Tchw_r`).
   - `evaluator_snapshot()` — exposes all `86` raw FMU `Real` outputs and the FMI status strictly for offline verification and evaluation.
2. **Deterministic, hash-verified simulation harness**: Verify SHA-256 checksums of all 5 required upstream inputs (`data/alpha_resources.json`) before extracting or instantiating the FMU, ensuring reproducible baseline replay and traceable counterfactual setpoint sweeps.
3. **Completed & next stages**:
   - `C02` (Mukesh covering slot 02): Completed second-machine Windows x64 replay, sensor/independence inventory (`data/sensors.yaml`), and full vs omit-one Ridge pilot (`models/c02_pilot.py`, `experiments/c02_pilot.py`) using `observations/*.csv` only.
   - `C03` (Sameer, slot 03 / Gate A) and later ambiguity-aware recovery controllers remain unimplemented.

## Assumptions

- **Pinned plant model**: `AlphaDataCenterCooling` commit `1f4a704cd8ff8c3f2679fd88b1d30bdec04275d2` (`version.txt`: `0.1.0-dev`), FMI `2.0` Co-Simulation (`guid: {d25686e7-542d-4b21-be68-f2c54355ed3e}`), Dymola 2023.
- **No neural surrogate loaded**: Recorded `Head_required` (`m`) is read directly from `Resources/Initialization_actions.csv`; `Resources/mlp.pth` is not loaded.
- **Fixed communication interval**: `300.0 s` per step, with a `300.0 s` warm-up step preceding the measured window.
- **Mechanical cooling regime**: The C01 pilot window (`2743500.0 s` → `2829900.0 s`, `288` steps) keeps chiller pattern `"001000"` active for all `288/288` steps.
- **Strict observation/evaluator boundary**: Runtime controllers and future forecasting models must consume only `observe()` / `observations/*.csv`, never `evaluator_snapshot()` / `evaluator/*.csv`.
- **Local-only upstream and raw data**: `upstream/` and `artifacts/` remain local and gitignored while upstream reuse/redistribution permission is unconfirmed.

## Current Implementation Status

| Component / Gate | Status | Notes |
|---|---|---|
| `plant/adapter.py` (`AlphaFMUAdapter`) | Implemented | FMI 2.0 Co-Simulation wrapper with SHA-256 input verification and separated `observe()` / `evaluator_snapshot()` |
| `data/alpha_resources.json` | Implemented | Pinned revision, GUID, schema counts (`104` inputs, `86` outputs), and 5 input SHA-256 checksums |
| `experiments/c01_smoke.py` | Implemented | 300 s warm-up + 3 × 300 s smoke test |
| `experiments/c01_pilot.py` | Implemented | 4 fresh-reset episodes × 288 steps (`nominal_1`, `nominal_2`, `pair_low_high`, `pair_high_low`) |
| `data/sensors.yaml`, `models/c02_pilot.py`, `experiments/c02_pilot.py` | Implemented | C02 channel independence inventory and disjoint omit-one Ridge pilot (`tests/test_c02.py`, `4 passed`) |
| `C01` technical validation | **PASS (exploratory)** | Single-machine run; `fmi2OK` (`0`) on all 4 warm-ups and all `1152` steps; exact nominal replay match |
| Independent second-machine replay | **PASS** | Mukesh covering slot 02 on Windows 11 x64 (`win64/CVODE.dll`, matched C01 within `5.5e-11 K`) |
| Upstream reuse/redistribution permission | **UNCONFIRMED** | Verified no `LICENSE` file in `upstream/alpha`; keep upstream and raw data out of Git |
| Sensor inventory / omit-one forecasting (`C02`) | **PASS (exploratory)** | `Tchw_supply` setpoint-locked (`~5e-5 K`); condenser targets (`Tcw_returnPipe`, `Tcw_supply`) expose weak subsets (`H_omit_Mchw`, `H_omit_VolumeFlowRate_cw`) |
| Gate A (`C03`) & ambiguity-aware recovery controller | **BLOCKED** | See `paper/gate_A.md` and `paper/evidence/C03.md` (`0/285` Day 9 common actions, flow shift, insufficient calibration) |
| C04 deterministic trajectory generation (`experiments/generate.py`, `experiments/c04_verify.py`, `data/episode_manifest.yaml`, `data/episode_manifest_expanded.yaml`, `data/episode_eligibility_expanded_01.yaml`) | **IN_PROGRESS** | Pilot (`12/12`, exact repeat) **PASS**; expanded resumed batch **`PARTIAL 89/96`** (`43` complete pairs, `7` failed across `5` windows, `0` integrity errors); `63.6%` full-range flow pairs disjoint (C03 blocker unresolved); `40` pytest passed |

## C08 · Post-execution outcome (`REAL_VERIFIED`)

Real-data verification confirms multi-hypothesis omission is an honest *diagnostic and abstention trade-off*, not an automated safety or accuracy guarantee. Own-target omission severely degrades MAE (`+17.52%` to `+90.73%`), `H_omit_VolumeFlowRate_cw` collapses both-action support by `25.94%` via distance-only radius contraction (`-43.4%` LOW / `-38.8%` HIGH), oracle-correct omission recovers `5/9` degraded fixtures (`4/7` tune corruptions) while wrong-channel omission spikes error up to `+0.8059 K`, and geometric support alone cannot validate decisions. Gate A, controller readiness, and statistical calibration remain **`BLOCKED`**. [Audit](../evidence/C08.md).

## C10 / C10A closeout

`C10 software: COMPLETE` · `C10 empirical calibration: BLOCKED` · `C10A exploratory hydraulic audit: COMPLETE` · `BLK-017: OPEN — divergence confirmed` · `Gate A: BLOCKED` · `Gate B: PENDING` · `C11: READY_FOR_SYNTHETIC_IMPLEMENTATION_ONLY` · `Final evaluation: PENDING` · `Upstream permission: UNCONFIRMED`. [C10](../evidence/C10.md) · [C10A](../evidence/C10A.md). Retain `recorded_head` as the frozen experimental baseline; do not mix recorded and dynamic evidence indiscriminately.

## C11 · Synthetic common-action screening

An ambiguous sensor diagnosis can still admit a shared box-feasible action in constructed examples. The set agreement ratio needs an evidence-completeness flag. Equivalence to outer-envelope screening follows directly from shared limits. Neither the ratio nor the proxy ranking establishes safety, energy savings or empirical coverage. [Evidence](../evidence/C11.md).

## C12 · Forecast-to-decision contract validation (`SYNTHETIC_ONLY`)

Connecting frozen C08 predictors, C09 8-hypothesis retention, C10 grouped conformal intervals (40-window synthetic contract bank vs 9-window blocked comparator), and C11 unanimous box screening in end-to-end synthetic replay shows `80.92%` clean tune and `81.79%` C06-fixture abstention alongside `100%` abstention on the 9-window blocked comparator, while preserving incomplete windows and logged-action separation without claiming empirical coverage or control authority. [Evidence](../evidence/C12.md).

## C15 · Matched 9-policy comparator synthesis (`SYNTHETIC_ONLY`)

Under identical synthetic conditions (`0` tuning trials, shared `Recovery(2,2,2)` persistence), `B6` outer-envelope screening matches `Proposed` identically (`0/7,410` mismatches), pooled comparators (`B4`, `B7`) abstain throughout under `8.1361 K` half-width inflation, and single-hypothesis `B5` increases apparent selections (`645` vs `76` tune) primarily by picking `H_omit_Tcw_returnPipe` (`64.01%`) without unanimous consensus (`PENDING` mentor review). [Evidence](../evidence/C15.md).
