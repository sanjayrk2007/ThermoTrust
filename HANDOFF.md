## C15 · Strong & equivalence comparators · Mukesh → Sanjay (C16)

[Handoff](handoffs/C15.yaml) · [Evidence](paper/evidence/C15.md) · [Baselines](paper/baselines.md) · [Config](configs/c15.yaml) · [Strong module](recovery/strong.py). **`SYNTHETIC_ONLY`**. Gate A **`BLOCKED`**, Gate B **`PENDING`**, empirical calibration / approved fallback / controller readiness **`BLOCKED`**, `b5_literature_adaptation_review` **`PENDING`**, `BLK-017` **`OPEN`** (`recorded_head` frozen), `C09A M2` **`DIAGNOSTIC_ONLY`**, upstream permission **`UNCONFIRMED`**, final evaluation **`PENDING`**.

From the repository root using verified C12 synthetic runs:

```bash
python -m pytest -q tests/test_c15.py
python -m experiments.c15_validate --synthetic --c12 artifacts/c12_synthetic_01 --out artifacts/c15_synthetic_01
python -m experiments.c15_validate --synthetic --c12 artifacts/c12_synthetic_01 --out artifacts/c15_synthetic_02
python -m experiments.c15_verify --run artifacts/c15_synthetic_01 --c12 artifacts/c12_synthetic_01 --compare artifacts/c15_synthetic_02
```

- Verified **`59,280`** active policy decisions per replay across clean synthetic `tune` (`16` eps / `8` windows / `4,560` origins) and C06 fixtures (`10` eps / `10` windows / `2,850` origins) for **`B0`–`B7` + `Proposed`** (`0` tuning trials, `control_authorized: false`, `mismatches: []`).
- **`B6 == Proposed`** equivalence verified across all `7,410 / 7,410` origins (`0` mismatches; clean tune `76` shadow high / `4,484` backup; fixtures `62` high / `2,788` backup).
- **`B4` & `B7` pooled calibration**: `4,560/4,560` tune and `2,850/2,850` fixture abstentions/escalations (`pooled_quantile = 8.136149`).
- **`B5` single-hypothesis adaptation**: selects `H_omit_Tcw_returnPipe` at `2,919/4,560` (`64.01%`) tune origins and `1,414/2,850` (`49.61%`) fixture origins (`645` tune / `405` fixture shadow selections) — illustrates single-hypothesis residual-masking hazard (`BLK-015`/`BLK-016`); mentor review **`PENDING`**.
- **Predecessor parity**: Clean tune `B1`–`B4` matched C14 handoff counts identically on Windows despite the un-reconciled cross-machine macOS C08 serialization hash difference.

Sanjay (`C16`) may design closed-loop integration (`experiments/run.py`) strictly in `SYNTHETIC_ONLY` until `M_C15` blockers (`BLK-004`, `BLK-017`) and `B5` mentor review are resolved.

## C14 · Conventional comparators · Sameer → Mukesh (C15)

[Handoff](handoffs/C14.yaml) · [Results and limitations](paper/evidence/C14.md) ·
[Policy settings](configs/c14.yaml). **SYNTHETIC_ONLY**. Gate A, empirical
calibration and control remain **BLOCKED**. Gate B and final evaluation
remain **PENDING**. The C13 cross-machine freeze discrepancy remains open.

Use a fresh output path for each run. Reuse verified C12 synthetic directories
if present, or generate both using the C13 instructions below.

```bash
python -m pytest -q
for n in 01 02; do
  python -m experiments.c14_validate --synthetic --c12 "artifacts/c12_synthetic_$n" --out "artifacts/c14_synthetic_$n"
  python -m experiments.c14_verify --run "artifacts/c14_synthetic_$n" --c12 "artifacts/c12_synthetic_$n"
done
diff -rq artifacts/c14_synthetic_01 artifacts/c14_synthetic_02
```

Mukesh should use the same timing, costs, support checks and synthetic boxes
for C15. Keep B4's complete abstention visible and B1/B3's matched behavior
separate from their warning fixtures. Resolve the B5 literature adaptation
with the mentor before claiming a faithful comparison. No real control.

## C13 · Synthetic fallback and re-entry · Sameer covering Sanjay → Sameer (C14)

[Handoff](handoffs/C13.yaml) · [Evidence and drift review](paper/evidence/C13.md).
Gate A, empirical calibration, approved backup and controller readiness remain
**BLOCKED**. Gate B and final evaluation stay **PENDING**. Only synthetic
comparator development may proceed. No shadow candidate is an actuator command.

From the repository root with fresh output paths, run the following.

```bash
python -m pytest -q
for n in 01 02; do
  python -m experiments.c12_validate --synthetic --seed 42 --out "artifacts/c12_synthetic_$n"
  python -m experiments.c13_validate --synthetic --c12 "artifacts/c12_synthetic_$n" --out "artifacts/c13_verified_$n"
done
python -m experiments.c12_verify --run artifacts/c12_synthetic_01 --compare artifacts/c12_synthetic_02
diff -rq artifacts/c13_verified_01 artifacts/c13_verified_02
```

Check summary.json for predecessor hash mismatches. Local C08 bank and
aggregate freeze hashes differed from Mukesh's handoff. Preserve that handoff.
C14 should reuse the same schedule, delay and persistence for matched B1–B4
comparisons. Do not fabricate gate evidence for policies with different inputs.

## C12 · Forecast-to-decision contract validation · Mukesh → Sanjay (C13)

[Handoff](handoffs/C12.yaml) · [Method, freeze manifest and contract audit](paper/evidence/C12.md) · [Report module](models/report.py). Gate A **`BLOCKED`**, Gate B **`PENDING`**, controller readiness and empirical calibration **`BLOCKED`**. `BLK-017` **`OPEN`** (`recorded_head` stays frozen baseline). `C09A M2` remains **`DIAGNOSTIC_ONLY`**. Upstream permission **`UNCONFIRMED`**. Final evaluation **`PENDING`**. Statistical independence **`false`**.

Run from the repository root with fresh output directories (`SYNTHETIC_ONLY`, 0 real FMU calls, 0 calibration/`fresh_reserved` CSVs opened):

```bash
python -m pytest -q tests/test_c12.py
python -m experiments.c12_validate --synthetic --seed 42 --out artifacts/c12_synthetic_01
python -m experiments.c12_validate --synthetic --seed 42 --out artifacts/c12_synthetic_02
python -m experiments.c12_verify --run artifacts/c12_synthetic_01 --compare artifacts/c12_synthetic_02
```

Verified **`27`** deterministic files across two independent runs (`mismatches: []`, `reproducible: true`, `unauthorized_control_count: 0`, `freeze_manifest_sha256: d20eabeaadcab39e5a2f3d9308428427abda68cf6d937d3353979316557063ca`):
- **Clean tune (`8` windows, `4,560` origins)**: `870` `RECOMMEND` (`218` low / `652` high), `3,690` `ABSTAIN` (`80.92%`), `2,961` missing-evidence origins, agreement `D` mean `0.1637` (`623` exact `1.0` / `247` `0.5` / `3,690` `0.0`), `0` silent hypothesis deletions, `348` recommend-matches-logged / `522` differs (`4,560` forecast==applied), and `4,560/4,560` `ABSTAIN` on the 9-window blocked comparator. Factual logged-action `c10_joint_all_matched`: `17,571` evaluated / `429` abstained / `8/8` incomplete windows preserved (`joint_coverage: null`); `c10_joint_selected_only`: `2,784` evaluated / `1.0` coverage.
- **C06 fixtures (`10` windows, `2,850` origins)**: `519` `RECOMMEND` (`128` low / `391` high), `2,331` `ABSTAIN` (`81.79%`), `1,981` missing-evidence origins, agreement `D` mean `0.1581`, `0` silent hypothesis deletions, `229` matches-logged / `290` differs, `2,850/2,850` `ABSTAIN` on the blocked comparator, factual retained coverage `1,143/1,155` (`98.96%`).

Sanjay (`C13`) continues methodology/blocker review under these frozen contracts without unblocking control or claiming empirical coverage until mentor sign-off and `BLK-004`/`BLK-017` resolution.

## C11 · Synthetic common-action optimizer · Sameer → Mukesh (C12)

[Handoff](handoffs/C11.yaml) · [Method, checks and limits](paper/evidence/C11.md) · [Cost proxy](configs/cost.yaml). Gate A BLOCKED, Gate B PENDING, controller and empirical calibration BLOCKED. BLK-017 OPEN. Keep recorded_head frozen. C09A M2 remains diagnostic only. Upstream permission UNCONFIRMED. Final evaluation PENDING.

Use a clean checkout, install the README demo dependencies and run the following from the repository root.

```bash
python -m pytest -q tests/test_c10.py tests/test_c11.py
python -m experiments.c11_optimize --synthetic --seed 42 --out artifacts/c11_synthetic_01
python -m experiments.c11_optimize --synthetic --seed 42 --out artifacts/c11_synthetic_02
python -m experiments.c11_verify --run artifacts/c11_synthetic_01 --compare artifacts/c11_synthetic_02
```

Review all 13 deterministic outputs. Never reuse existing directories. Mukesh should synchronize his existing branch after integration, verify tracked hashes and exercise only synthetic C12 interfaces pending approval and sufficient independent grouped calibration. Record null selections, missing evidence, agreement completeness and actual logged action matching. No plant command or fallback is authorized.

## C10/C10A Final Closeout (`C11: READY_FOR_SYNTHETIC_IMPLEMENTATION_ONLY`)

- **C10 software**: **`COMPLETE`** · **C10 empirical calibration**: **`BLOCKED`** (`ABSTAIN`)
- **C10A exploratory hydraulic audit**: **`COMPLETE`** · **`BLK-017`**: **`OPEN` — divergence confirmed**
- **Gate A**: **`BLOCKED`** · **Gate B**: **`PENDING`** · **Final evaluation**: **`PENDING`** · **Upstream permission**: **`UNCONFIRMED`**
- **Verified pilot (`artifacts/c10a_pilot_real_01` vs `02`, bitwise identical `mismatches: []`)**: `24/24` completed each, `6,912` steps, `0` failed, `0` FMI warn, `0` MLP OOD. Batch time incl. overhead: `270.23 s` (**`11.26 s/ep`**) and `273.78 s` (**`11.41 s/ep`**); episode-only mean: `10.37` / `10.51 s/ep`.
- **LOSWO (`AB_nominal` `Tcw_returnPipe`)**: All 6 windows **`2.0287 K`** (primary) vs **`0.5221 K`** excluding `exp_chi5_6804300`.
- **Baseline policy**: Retain `recorded_head` as the frozen experimental baseline. Do not combine recorded and dynamic evidence indiscriminately; any future `dynamic_head` transition requires independent revalidation and consideration of retraining.
- **Exhaustive 300 s grid (`experiments/c10a_feasibility.py`, SHA-256 `41835242...`)**: `13,059` unused starts, `58` variable-offset, `38` tied optimal fixed offsets (**`65400 s` & `65700 s`**), `18` after-tune, `27` chronological incl. `9` cal (`shortfall 13` clean).
- [Handoff](handoffs/C10A.yaml) · [Evidence](paper/evidence/C10A.md) · [C10 Handoff](handoffs/C10.yaml).

## C10 · Offline implementation available, real calibration blocked

[Handoff](handoffs/C10.yaml) · [Evidence and commands](paper/evidence/C10.md). Keep C09 real review and Gate B sign-off separate. No held-out CSVs required.

## C09A · Residual sensitivity & hypothesis discrimination audit (`EXPLORATORY_REAL_DEV`)

See [C09A handoff](handoffs/C09A.yaml), [C09A evidence](paper/evidence/C09A.md), and [frozen protocol](configs/c09a_protocol.yaml) (`sha256: ee86e45354327d874149a13f6318256618c511c4f0336fba6f25b43cd6a18a44`). Preserves frozen C09 unchanged (`artifacts/c08_real_01`, `artifacts/c09_review_JW3Jt6/`). Two independent corrected real-data executions (`artifacts/c09a_corrected_01` vs `artifacts/c09a_corrected_02`) matched bitwise across all `21` deterministic JSON/CSV/SVG outputs (`mismatches: []`, `0` calibration/`fresh_reserved`/excluded CSVs opened). Key findings: exact C09 threshold reconstruction (`diff = 0.0`); independent static vs dynamic comparison verified (`common_low=2,312, common_high=795, common_both=785, common_any=2,322, abstention=2,238, delta=0`); C09 scale uses `median(|r|)` around zero rather than classical MAD (`+11.2%` to `+21.4%` wider); ARX feedback yields median signed `Δŷ/Δy` ratios `0.9919` (`offset_tune_03`) and `0.9221` (`frozen_tune_05`) and mean `|Δr|` reduction `1−mean(|Δr|)/mean(|Δy_obs|)` of **`0.9714`** (`97.14%`) and **`0.5632`** (`56.32%`); heavy-tailed pooling inflates alarm cutoff `1.48×` window-balanced median Q99; diagnostic-only `M2` omit-one cross-prediction achieves `45/4,560` (`0.99%`) clean alarms and `256/509` active incremental alarm origins (`305` predictor-level triggers: `49` supported, `252` unsupported, `4` imputed; `5/7` fixtures detected), while missing non-temperature `Mchw` dropout/spike. `M4` CUSUM yields `0/4,560` clean and `0/509` detections due to training-window bias drift (`Tchw_supply` Bonf cutoff `289.21`). `BLK-016` remains **`OPEN`**; Gate A **`BLOCKED`**, Gate B **`PENDING`**, controller **`BLOCKED`**, calibration **`BLOCKED`**, upstream **`UNCONFIRMED`**, final eval **`PENDING`**.

---

## C09 · Consistency monitor & hypothesis manager (`SOFTWARE_VERIFIED`; real audit `REAL_REPLAY_VERIFIED`)

See [C09 handoff](handoffs/C09.yaml), [C09 evidence](paper/evidence/C09.md), [Gate B checklist](paper/gate_B_checklist.md), and [blocker registry](paper/blocker_registry.md). Implemented on `slot-02-mukesh` (from `f71ec4d` / PR #7 `88a89a27`):
- [configs/c09.yaml](configs/c09.yaml) (`sha256: d9a560cfea4eeb2e06255d55d21e07a4cc503032b6fbd9630b79e4a8d1fa89a7`), [models/monitor.py](models/monitor.py), and [models/hypotheses.py](models/hypotheses.py): Strictly causal 300 s consistency comparisons (y_obs at t vs t-300 s prediction under actual logged command), 5-fold grouped OOF training rules, suspect-channel exclusion (excluding omitted target residuals and dependent physics checks), observable-only gating (`DIAGNOSTIC_ONLY` on unvalidated imputation or unsupported logged actions; missingness never disproves `H0`), explicit plausibility states (`PLAUSIBLE_SUPPORTED`, `PLAUSIBLE_UNSUPPORTED`, `UNCERTAIN`, `INCOMPATIBLE`), fail-closed unanimous candidate support, and explicit abstention (`NO_RETAINED_HYPOTHESIS` / `NO_COMMON_SUPPORTED_ACTION`) preserving all 8 C08 hypotheses (`control_authorized: false`, `calibrated_bounds_claimed: false`).
- [experiments/c09_monitor.py](experiments/c09_monitor.py) and [experiments/c09_verify.py](experiments/c09_verify.py): Synthetic validation `artifacts/c09_synthetic_01` vs `artifacts/c09_synthetic_02` matched bitwise across 11 outputs (`4,560` tune origins, `2,850` fixture origins, `0/14,820` train and `0/4,560` tune false alarms/exclusions, `100%` post-onset true retention on all 10 C06 fixtures, `BLK-014`/`BLK-015` preserved, `BLK-016` logged). Real C04/C08 artifacts (`artifacts/c08_real_01`) are absent locally on Mukesh's machine.

Sanjay verified two real runs. Review active-event detection before Gate B sign-off. For a fresh replay use

```bash
python -m experiments.c09_monitor --bank artifacts/c08_real_01 --out artifacts/c09_real_01
python -m experiments.c09_monitor --bank artifacts/c08_real_01 --out artifacts/c09_real_02
python -m experiments.c09_verify artifacts/c09_real_01 artifacts/c09_real_02
python -m pytest -q
```

Gate A **`BLOCKED`**, controller readiness **`BLOCKED`**, calibration readiness **`BLOCKED`**, upstream permission **`UNCONFIRMED`**, final evaluation **`PENDING`**, Gate B sign-off **`PENDING`**. Review C09 PR before advancing to C10.

---

## C08 · Real-data audit COMPLETE (`REAL_VERIFIED`; PR #7 awaiting merge review)

See [C08](handoffs/C08.yaml), [post-execution audit](paper/evidence/C08.md), and [blocker registry](paper/blocker_registry.md). Sanjay executed `artifacts/c08_real_01` (`31.48 s`) and `artifacts/c08_real_02` (`29.44 s`) against verified C04 train/tune data (`52`/`16` episodes, `0` calibration/`fresh_reserved`/excluded CSVs opened). All 32 deterministic outputs match bitwise (excluding `runtime.json`); max independent metric diff `5.551115123125783e-17 K`; exact C07 `H0_full` and Gate A support (`785` both / `2,322` any / `2,238` neither) reproduced. Key negative findings: own-target omission degrades MAE (`Tcw_returnPipe` `+17.52%`, `Tcw_supply` `+39.56%`, `Tchw_supply` `+90.73%`), `H_omit_VolumeFlowRate_cw` drives 25.94% both-action support loss via pure distance-only radius collapse (`-43.4%` LOW / `-38.8%` HIGH), oracle-correct omission improves `5/9` degraded fixtures (`4/7` tune corruptions), and wrong omission spikes error up to `+0.8059 K`. Removed deprecated `float_precision="round_trip"` in `experiments/c08_verify.py` (bitwise identical on pandas `3.1.2`, warning test added). Gate A **`BLOCKED`** (`Criterion 5 = PARTIAL`), controller readiness **`BLOCKED`**, calibration readiness **`BLOCKED`**, upstream permission **`UNCONFIRMED`**, final evaluation **`PENDING`**. Note: `requirements.txt` does not list `matplotlib`, `pandas`, `scipy`, `scikit-learn`, `PyYAML`, or `pytest`. Defer Mukesh's `C09` start until PR #7 is reviewed and merged.

# Gate A Reassessment · Pre-C08 feasibility audit (Sanjay → Sameer for C08)

Gate A **BLOCKED**. Upstream permission **UNCONFIRMED**. Mentor signoff **PENDING**. Final evaluation **PENDING**. [Reassessment](paper/gate_A_reassessment.md) · [Feasibility evidence](paper/evidence/gate_A_feasibility.md) · [Literature map](paper/evidence/literature_gap.md) · [Manifest](handoffs/gate_A_reassessment.yaml).

- **C07A checksum fix**: Corrected stale `experiments/c07a_physics.py` hash in `handoffs/C07A.yaml` to verified disk SHA-256 `5d05a91633f35b3f7aa0f82774c114f60594a564d4f62d5076cc9da44457cb25` and updated test count (`102` -> `115` with new Gate A tests).
- **8-hypothesis tune support** (`n = 4,560`, `0` calibration/`fresh_reserved` opened, `H0_full` matches C07 identically): `H0` at-least-one `2,384` (`52.28%`) vs 8-hypothesis intersection `2,322` (`50.92%`, `-62` origins / `1.36 pp`, `97.40%` retention — feature-space support only, not safety); `common_low=2,312`, `common_high=795`, `both=785` (`17.21%`), `neither=2,238`. Zero-support windows: `exp_chi3_17863500`, `exp_chi5_17172300`. Dominant unique vetoer: `H_omit_VolumeFlowRate_cw` (`LOO +41 any / +251 both`; do not drop).
- **Criteria reconciliation**: Criterion 4 preserved **`PASS`** (historical `paper/gate_A.md` + noted limitations); Criterion 5 **`PARTIAL`** (`omit_one_infrastructure: PASS`, `omit_one_empirical_feasibility: PENDING_C08`).
- **Reproducibility**: 7 original deterministic artifacts match bitwise across `gate_a_audit_01` (`6.5975 s`), `gate_a_audit_02` (`6.5374 s`), and `gate_a_manual_01` (`6.5565 s`); `audit_manifest.json` & `gate_a_summary.json` differ only in `runtime_s`. New `hypothesis_support_per_origin.csv` verified across `gate_a_final_01` (`6.40 s`) and `gate_a_final_02` (`6.35 s`).
- **Calibration shortfall**: Clean `9/40` (shortfall `31`, `k=10>9` infeasible); degraded `0/40` (shortfall `40`).
- **Recommended route**: **Route B** (restricted decision-support research after `C08`). **C08 readiness**: `READY_FOR_EXPLORATORY_IMPLEMENTATION` using `models.predictor.RidgeActionPredictor`.
- **Blocker registry & review milestones**: [handoffs/blockers.yaml](handoffs/blockers.yaml) · [paper/blocker_registry.md](paper/blocker_registry.md). Every subsequent checkpoint (`C08+`) must review existing blockers, record newly discovered blockers/findings/defects, and document status changes with verifiable evidence at milestones `M_C08`, `M_C10`, `M_C15`, `M_C20`, `M_C25`, and `M_C30`.

---

# C07A · Supplementary physics-informed forecasting audit (Sanjay → Sameer for C08)

Gate A **BLOCKED**. Upstream permission **UNCONFIRMED**. Final evaluation **PENDING**. Statistical independence verified **FALSE**. [C07A record](handoffs/C07A.yaml) · [C07A evidence](paper/evidence/C07A.md) · [predeclared config](configs/c07a_physics.yaml).

- **Predeclared config SHA-256**: `26b1c90a9b32aa87fac0d1390d3e1288ea99a0ab7298aae71622305c68dbaa6c`.
- **Negative result favoring `M1`**: Under Q3 shift (`8` tune windows), physics-derived features (`M2a`, `alpha=1.0`, `0.2744 K`, `0W/8L` vs `M1`) and action interactions (`M2b`, `alpha=100.0`, `0.3034 K`, `2W/6L` vs `M1`) both underperform original C07 Ridge (`M1`, `alpha=0.1`, `0.2636 K`) and persistence (`M0`, `0.2292 K`) on `Tcw_returnPipe`, and **amplify sensor corruption** on 10 C06 fixtures (`M1: +0.1114 K`, `M2a: +0.2271 K`, `M2b: +0.3351 K`).
- **M3 grey-box**: `NOT_FEASIBLE_WITH_CURRENT_OBSERVABLES` (chiller/fan power and leaving tower temps absent from `observe()`).
- **Reproducibility & tests**: Bitwise SHA-256 match between `artifacts/c07a_real_01` and `artifacts/c07a_real_02`; round-trip diff `0.0 K`; **102 pytest passed** (including pre-merge audit fixes & [C07A diagnostics](paper/evidence/C07A_diagnostics.md)).
- **Pre-merge audit findings** ([paper/evidence/C07A_diagnostics.md](paper/evidence/C07A_diagnostics.md)): Fixed config validation, dynamic window accounting, and independent paired availability in `experiments/c07a_physics.py`. Direct raw C04 check verified all 3 manual CSVs (`max_abs_y_true_diff_k = 0.0`). Feature-family ablation isolates `Q_chw`/`Q_cw` heat proxies (`+0.0246 K` MAE, `+0.3103 K` fixture `ΔMAE`) as the main driver of deterioration; `M0` wins on stable rows (`74.3%` of tune) while `M1` wins on large transitions (`4.9%` of tune, `82.2%` of `M0` SSE). Silent corruptions amplify strongly in tested `M2a`/`M2b`, whereas benign missingness does not (`M1 +0.1042`, `M2a +0.0537`, `M2b +0.0080 K`).
- **Recommendation for C08 (Sameer)**: Retain **`M1` (`models/predictor.py`, `RidgeActionPredictor`)** as the primary omit-one predictor-bank architecture.

---

# C07 · Full-channel action predictor (Sanjay → Sameer for C08)

Gate A **BLOCKED**. Upstream permission **UNCONFIRMED**. Final evaluation **PENDING**. Statistical independence verified **FALSE**. [C07 record](handoffs/C07.yaml) · [C07 evidence](paper/evidence/C07.md).

- **Implemented**: [models/predictor.py](models/predictor.py) (`RidgeActionPredictor`, `PredictorConfig`, JSON+NPZ portable serialization, strict schema/split/integrity guards, reusable for C08 `H_omit_*` subsets), [experiments/c07_train.py](experiments/c07_train.py) (alpha grid, persistence comparison, action-feature ablation, candidate swap, C05 train-only row-level support, C06 fixture robustness, residual exports, 9 SVG figures), and [tests/test_c07.py](tests/test_c07.py) (**83** total pytest passing).
- **Verified real C04 dev-only run** (`artifacts/c07_real_01`, `12.20 s`, `52` train / `16` tune episodes, `0` calibration / `0` `fresh_reserved` / `0` excluded CSVs opened):
  - Selected `alpha = 0.1` (predeclared `Tcw_returnPipe` window-balanced tune MAE criterion; no refit on `train+tune`).
  - **Tune MAE** (Ridge `H0_full` vs Persistence vs No-action ablation): `Tcw_returnPipe` `0.2636` vs `0.2292` (worse, `+15.0%`) vs `0.2793 K`; `Tcw_supply` `0.2050` vs `0.1578` (worse, `+29.9%`) vs `0.2081 K`; `Tchw_supply` `0.0572` vs `0.1082` (better, `-47.2%`) vs `0.1099 K`.
  - **Action-conditional support** (train-only C05 method): logged `410/4,560` (`8.99%`), common both-candidate `1,060/4,560` (`23.25%`).
  - **Reproducibility**: Bitwise SHA-256 match between `c07_real_01` and `c07_real_02` on `arrays.npz`, `metadata.json`, metrics JSONs (excluding timings), and residual CSVs; round-trip reload diff `0.0 K`.
- **Next**: Sameer starts **C08** by extending `models.predictor.RidgeActionPredictor` into the omit-one predictor bank (`H_omit_*`) using `data/sensors.yaml` and C05 `SUBSETS` without rewriting the predictor layer.

```bash
.venv/bin/python -m experiments.c05_split
.venv/bin/python -m models.quality_fixtures --verify-manifest
.venv/bin/python -m experiments.c07_train --out artifacts/c07_real_01
.venv/bin/python -m pytest -q
```

---

# C06 · Pre-merge corrections complete (Mukesh original owner; Sanjay reviewer & contributor)

Gate A **BLOCKED**. Upstream permission **UNCONFIRMED**. Final evaluation **PENDING**. Real Alpha FMU B0 execution **PENDING**. Statistical independence verified **FALSE**. [C06 record](handoffs/C06.yaml) · [C06 evidence](paper/evidence/C06.md) · [quality manifest](data/quality_manifest.yaml).

Pre-merge review corrections applied directly on existing branch `slot-02-mukesh` (PR #6, reviewed commit `f3a9cf0b8c1d478a1d7a69d45095eadd63a28bca`):
- `recovery/nominal.py`: Strict execution-mode validation against actual adapter implementation (`AlphaFMUAdapter` vs `SyntheticPlantAdapter` / explicit synthetic test double) before execution or artifact writes.
- `models/quality_fixtures.py`: Restricted C06 fixtures strictly to `("train", "tune")`, rejecting `calibration`, `fresh_reserved`, `historical_reference`, failed, excluded, and unpaired sources across all entry points including `build_leakage_safe_episode()`; preserves C05's clean `models.features.build_episode()`.
- `experiments/scoring.py`: Enforced strict clock integrity (`INVALID` status distinct from FMU `FAILED` and valid `PARTIAL`, unclipped completion ratios, positive `planned_steps`, explicit `planned_steps`/`steps` in `score_batch_directory()`) and strict clean-reference alignment (`ReferenceAlignmentError` on reversed, shifted, wrong-window, wrong-mode, truncated, mismatched-control, or mismatched-provenance references).
- `experiments/c06_diagnostics.py`: Implemented reusable exploratory 300 s persistence baseline (`y_hat(t+300s) = x(t)`, `285` aligned rows/episode) strictly on `train` and `tune` with observable-flag and omit-one handling, row-weighted and source-window-balanced metrics, per-action results, clean-vs-degraded comparisons, and train-vs-tune temporal shift summaries.
- `tests/test_c06.py`: Added 5 regression test suites covering Fixes 1–5. Total suite passes **74 tests**.
- **Real verified C04 dev-only diagnostics** (`68` episodes: `52` train / `16` tune, `0` calibration / `0` `fresh_reserved` / `0` excluded CSVs opened): `Tcw_returnPipe` MAE `0.377 K -> 0.229 K` (target shift `-3.61 K`, SMD `-1.57`), `Tcw_supply` `0.238 K -> 0.158 K` (`-4.03 K`, SMD `-1.99`), `Tchw_supply` `0.073 K -> 0.108 K` (`+1.22 K`, SMD `+1.59`).

Verify from a clean LF checkout:

```bash
.venv/bin/python -m experiments.c05_split
.venv/bin/python -m models.quality_fixtures --verify-manifest
.venv/bin/python -m recovery.nominal --synthetic --out artifacts/c06_premerge/nominal_demo --overwrite
.venv/bin/python -m experiments.scoring --batch-dir artifacts/c06_premerge/nominal_demo/run_a --out artifacts/c06_premerge/nominal_scored.json
.venv/bin/python -m experiments.c06_diagnostics --synthetic --out artifacts/c06_premerge/diagnostics_synthetic.json
.venv/bin/python -m experiments.c06_diagnostics --real --out artifacts/c06_premerge/diagnostics_real_dev.json
.venv/bin/python -m pytest -q
```

Next: Sanjay reviews C06 before advancing to C07; real Alpha FMU B0 replay awaits Sanjay's scope reconciliation and authorization.

---

# C05 · Sameer → Sanjay for review

Gate A **BLOCKED**. Upstream permission **UNCONFIRMED**. [C05 record](handoffs/C05.yaml) · [method and environment](paper/evidence/C05.md) · [support audit](paper/evidence/C05_support.md).

From a clean LF checkout on slot-03-sameer, run at repository root with the environment in the evidence record.

```bash
python -m experiments.c05_split
python -m pytest -q
# Only with the authorized C04 verification report, runtime and paired observations
python -m experiments.c05_support
```

The first command validates the frozen file without rewriting it. Tests passed (63 passed on Python 3.14.6 / pandas 3.1.2 after fixing `StringDtype` detection in `tests/test_c05.py`). Development train/tune/calibration have 26/8/9 source windows (14,820 / 4,560 / 5,130 aligned rows; 24,510 total across all eight subsets). Three pilots are training only. Do not open fresh_reserved, repurpose failed or unpaired episodes, or count schedules as independent. Official real support audit **PASS (executed locally)** against the regenerated `artifacts/c04_expanded_partial_verify.json` (`partial_accounting_verified: true`), producing gitignored `artifacts/c05/support.json` (`sha256: b30797d841f211777b2090ee18c89ff55e298bdcb994423d2332cc867c26823b`). Severe Q3 distribution shift confirmed: all 17 held-out windows have unseen `quarter × chiller` regime labels; `H0_full` calibration support is `16/5,130` (`0.31%`), with `12/525` (`2.29%`) at `285.95 K` and `4/444` (`0.90%`) at `286.15 K`. Omitting `Tchw_r` raises calibration candidate support to `125/525` (`23.81%`) and `62/444` (`13.96%`) as an exploratory sensitivity observation only (no evidence of sensor failure). Retain all unsupported rows. No calibration claim, exchangeability claim, or final split is authorized.

Mukesh starts C06 (exploratory forecasting and temporal distribution-shift evaluation only) on his existing branch only after Sanjay reviews and merges C05. Sync from main then. Final evaluation remains **PENDING**. The historical C04 notes below describe that checkpoint at submission.

---

# C04 · IN_PROGRESS (Pilot PASS; Expanded Collection PARTIAL_AUDITED 89/96) · Sanjay

**Gate A remains BLOCKED. Upstream reuse permission remains UNCONFIRMED.**

| Component | Status |
|---|---|
| C04 infrastructure | **PASS** |
| C04 real pilot (`c04_real_01/02`, commit `dbcb46f`) | **PASS** (`12/12`, `3,456` `fmi2OK` steps) |
| C04 pilot reproducibility | **PASS** (`100%` exact SHA-256 match) |
| C04 expanded collection (`artifacts/c04_expanded_01_resumed`) | **PARTIAL_AUDITED** (`89` completed + `7` failed + `0` pending = `96`) |
| C04 expanded reproducibility | **NOT_RUN** |
| Complete paired windows / paired / unpaired / failed | `43` / `86` / `3` / `7` |
| Pytest suite | **PASS** (`42 passed`) |
| Gate A / Upstream permission | **BLOCKED** / **UNCONFIRMED** |

- **Provenance**: Pilot runs (`c04_smoke_01/02`, `c04_real_01/02`) executed at commit `dbcb46f`. Expanded initial (`38/96`) and resumed (`89/96`) runs executed from an uncommitted working tree; **no fabricated commit hash is recorded for them**.
- **C05 Handoff Requirements for Sameer** *(do not implement in C04)*:
  1. Start from [data/episode_eligibility_expanded_01.yaml](data/episode_eligibility_expanded_01.yaml).
  2. Group nominal and seeded episodes strictly by `source_window_id`.
  3. Restrict the `3` previously explored C04 pilot windows (`exp_chi3_5594700`, `exp_chi4_6545100`, `exp_chi5_3693900`) to training or exploratory development only.
  4. Preserve the `4` `fresh_reserved` evaluation windows unopened.
  5. Evaluate combined training-set multivariate support (not marginal range overlap alone).
  6. Investigate regime-aware temporal splitting (`63.6%` full-range / `72.4%` `q05–q95` flow pairs are disjoint across the `43` complete pairs).
  7. Never count repeated trajectories/seeds as independent calibration episodes.
  8. Preserve the original `40`-episode calibration proposal pending methodology review.

See [C04 manifest](handoffs/C04.yaml) and [C04 evidence record](paper/evidence/C04.md).

---

# C03 · Gate A blocked · Sameer

Sanjay reviews. Sameer retains C03 until Gate A approval. Only then does
Sanjay take C04. See [decision](paper/gate_A.md), [run record](paper/evidence/C03.md)
and [manifest](handoffs/C03.yaml). No plant safety or recovery claim.

## Reproduce from a fresh checkout on Linux x86-64 or Windows x64

Use Python 3.12 with the venv activated (Windows PowerShell uses
`.\.venv\Scripts\Activate.ps1` instead of the source line). Preserve upstream LF.
Use fresh artifacts because C02 reuses existing disjoint CSVs.

```sh
git clone -c core.autocrlf=false https://github.com/wfzheng/AlphaDataCenterCooling upstream/alpha
git -C upstream/alpha checkout 1f4a704cd8ff8c3f2679fd88b1d30bdec04275d2
python -m venv .venv
source .venv/bin/activate
python -m pip install FMPy==0.3.26 numpy==2.5.5 pandas==3.1.2 scipy==1.18.1 scikit-learn==1.10.0 pyyaml==6.0.5 pytest==9.2.0
python -m experiments.c03_pilot --alpha upstream/alpha --preflight
python -m experiments.c01_smoke --alpha upstream/alpha
python -m experiments.c01_pilot --alpha upstream/alpha --out artifacts/c01
python -m pytest -q
python -m experiments.c02_pilot --c01-dir artifacts/c01 --alpha upstream/alpha --out artifacts/c02
python -m experiments.c03_pilot --alpha upstream/alpha
python -m experiments.c03_support
python -m experiments.c03_limits
```

The 22 December replay found no supported intersection in 285 day-9
decisions. Day-9 condenser flow exceeded the day-7 maximum throughout.
See [measured results](paper/evidence/C03.md) before designing another run.
Retain all vetoes. Obtain an approved operating limit and fallback criteria. Confirm the
calibration plan (one clean day, no degraded days)
and preselect new, disjoint mechanical days with overlapping flow regimes.

Review local `artifacts/c03/metrics.csv` and `shadow.json` for all 48 rows,
paired responses, exclusions, decision and fallback logs. Check the full
command exit status. No files in upstream or artifacts belong in Git.
A successful shadow replay cannot open the gate. See the missing approvals below
in the linked decision. The following C02 instructions are historical.

# HANDOFF — C02 (Slot 02, Mukesh covering for Sameer)

- **Checkpoint**: `C02` (branch `slot-02-mukesh`, base `main` commit `622ec035d79651a7d1cbfd67bd12585dfc0cb0d0`)
- **Owner**: Mukesh (covering Slot 02 for Sameer)
- **Next validator / owner**: Sameer (Slot 03 / Gate A, covering C03 while Mukesh completed C02)
- **Reviewer**: Sanjay
- **Reference evidence (local, gitignored)**:
  - `artifacts/c02/c02_results.json` (`sha256: 01191b676a415e472ca186cbf1f17378ac975648fca9368487c9d70497780e68`, `13261` bytes)
  - `artifacts/c02/per_subset_errors.csv` (`sha256: 84eaa5732e78f2e3bc4cfe6c5632f00fdf9aec23ff49b45af1378230505535aa`, `15389` bytes)
  - `artifacts/c02/per_action_errors.csv` (`sha256: b5ea4139f106c5bbeb184719261d9af34f079c9b8d7512f272984212f02f94e0`, `58399` bytes)
  - `artifacts/c02/c02_console.log` (`sha256: e3168ad93f3c738d054b73aed3115d4c860d72718f8b6cad8535184ec8439aab`, `3498` bytes)
  - `artifacts/c02/c01_smoke_replay.log` (`sha256: c13814a88c45fb614e23a9170633d128e58ebf1682b2a1297cbd69e287137b94`, `596` bytes)
  - `artifacts/c02/c01_pilot_replay.log` (`sha256: e18bad6c125a41e1382d123e7ea92f4eeccca0b01155eed5af6d28cd25429ee8`, `1450` bytes)
  - `artifacts/c01/runtime.json` (`sha256: 487933dd4df0a9471f070808f0c79086164f6640d69001a6f393150116a9261d`, `5421` bytes)

## Status

| Gate / Item | Status |
|---|---|
| C01 second-machine replay (Windows x64 native `win64/CVODE.dll`) | **PASS** |
| Sensor & independence inventory (`data/sensors.yaml`) | **PASS** |
| Omit-one Ridge vs persistence pilot (`models/c02_pilot.py`, `experiments/c02_pilot.py`) | **PASS (exploratory; key Gate A caveats flagged)** |
| Unit tests (`tests/test_c02.py`, `python -m pytest -q`) | **PASS (4 passed)** |
| Upstream reuse/redistribution permission | **UNCONFIRMED** (verified no `LICENSE` file in `upstream/alpha`) |

## Execution Environment & Windows Replay Finding

- **Second machine**: Windows 11 x86-64 (`win64/CVODE.dll` inside `AlphaDataCenterCooling_FMU.fmu`), Python `3.12.5`, `.venv`
- **Installed packages**: `FMPy==0.3.26`, `numpy==2.5.5`, `pandas==3.1.2`, `scipy==1.18.1`, `scikit-learn==1.10.0`, `pyyaml==6.0.5`, `pytest==9.2.0`
- **Important Windows line-ending caveat**: Cloning `AlphaDataCenterCooling` on Windows with default `git config core.autocrlf=true` converts `Resources/Disturbance.csv`, `Initialization_actions.csv`, `Initialization_observation0.csv`, and `version.txt` to CRLF, triggering `ValueError: SHA-256 mismatch` in `verify_resource_hashes()`. Cloning/resetting `upstream/alpha` with `core.autocrlf=false` resolves this cleanly and all 5 pinned input SHA-256 digests match `data/alpha_resources.json`.

## Exact Setup & Replay Commands

```powershell
# 1. Clone pinned AlphaDataCenterCooling locally with LF preserved (do NOT commit upstream/)
git clone -c core.autocrlf=false https://github.com/wfzheng/AlphaDataCenterCooling upstream/alpha
git -C upstream/alpha checkout 1f4a704cd8ff8c3f2679fd88b1d30bdec04275d2

# 2. Create venv and install dependencies
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install FMPy==0.3.26 numpy pandas scipy scikit-learn pyyaml pytest

# 3. Replay C01 smoke & pilot
.\.venv\Scripts\python.exe -m experiments.c01_smoke --alpha upstream/alpha
.\.venv\Scripts\python.exe -m experiments.c01_pilot --alpha upstream/alpha --out artifacts/c01

# 4. Run unit tests and C02 sensor/forecasting audit (reuses C01 + disjoint-day obs)
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m experiments.c02_pilot --c01-dir artifacts/c01 --alpha upstream/alpha --out artifacts/c02
```

*(Note: when `artifacts/c02/disjoint_obs/*.csv` already exist locally, `--alpha` can be omitted.)*

## C01 Second-Machine Replay Summary (`win64/CVODE.dll` vs C01 `linux64/CVODE.so`)

- **Wall-clock time**: `38.890241 s` (vs C01 `41.126441 s`) across 4 episodes (`nominal_1`, `nominal_2`, `pair_low_high`, `pair_high_low`).
- **Solver statuses**: All 4 warm-ups and all `1152` measured steps (`4 x 288`) returned `0` (`fmi2OK`).
- **Local determinism (`nominal_1` vs `nominal_2`)**: `Tchw_supply_max_abs_diff_k = 0.0`, `raw_outputs_max_abs_diff = 0.0`, `exact_match = true`.
- **Cross-OS numerical difference (`pair_high_low - pair_low_high` on `Tchw_supply`)**:
  - Window A (`steps 60–89`): `5.432e-12 K` absolute difference from C01 Linux Docker result (`+0.19999854567419675 K` vs `+0.1999985456687644 K`).
  - Window B (`steps 144–173`): `5.461e-11 K` absolute difference from C01 Linux Docker result (`-0.19999853951838606 K` vs `-0.19999853957299177 K`).
- **CSV SHA-256 note**: Replayed CSV SHA-256 digests differ from C01 Linux Docker due to `win64/CVODE.dll` floating-point tail digits (`~1e-12`) and Windows CSV newline formatting (`\r\n` vs `\n`), while all physical metrics agree within `5.5e-11 K`.

## Channel Independence & Energy-Balance Audit (`data/sensors.yaml`)

- **Runtime observation boundary maintained**: C02 reads only `observations/*.csv` (`AlphaFMUAdapter.observe()`), never `evaluator/*.csv`.
- **Key dependencies verified on `nominal_1.csv`**:
  - `Tchw_supply` is tightly regulated to `Tchws_set_CHI_applied` (`mean |diff| = 5.32e-5 K`, `max = 2.42e-3 K`, Pearson `r = 0.999998`).
  - `VolumeFlowRate_cw` and `Head_required` are near-collinear (`r = 0.997347`). `models/c02_pilot.py` explicitly removes `Head_required` when omitting `VolumeFlowRate_cw`.
  - Cross-loop thermodynamic energy balance holds strongly: `corr(Q_chw, Q_cw) = 0.9857` with `Q_cw / Q_chw = 1.1290 ± 0.0070` (implied chiller COP `~7.75`).
- **Upstream license check**: No `LICENSE` file is present in `upstream/alpha` (`1f4a704cd8ff8c3f2679fd88b1d30bdec04275d2`); `README.md` requests academic citation only (`upstream_reuse_permission` remains `UNCONFIRMED`).

## Omit-One Ridge Forecasts vs Persistence (`lags=2`, `alpha=10.0`)

Evaluated across 3 disjoint splits (2 C01 cross-episode folds + 1 zero-timestamp-overlap cross-day split `day9_chi4` with Chiller 4 `"000100"`), across 3 targets (`Tchw_supply`, `Tcw_returnPipe`, `Tcw_supply`) and per-action regimes (`285.95K_low`, `286.05K_mid`, `286.15K_high`, `other`):

1. **`Tchw_supply` (primary target)**:
   - `H0_full` and all omit-one subsets achieve **`MAE = 0.00131–0.00133 K`** on C01 folds (vs persistence `0.0502–0.0509 K`, ratio `~0.026`) and **`0.00059–0.00061 K`** on `day9_chi4` (vs persistence `0.0551 K`, ratio `~0.011`).
   - **Critical Gate A caveat**: Because `Tchws_set_CHI_applied` is given as the candidate action and the FMU tracks that setpoint within `5e-5 K`, all `H_omit_*` subsets perform almost identically on `Tchw_supply`—it tests action tracking rather than multi-sensor state redundancy.
2. **`Tcw_returnPipe` (dynamic condenser return temp, `std ~ 1.12 K`)**:
   - `H0_full` beats persistence on C01 folds (`MAE = 0.348–0.352 K` vs `0.425 K`, ratio `0.819–0.826`) and on `day9_chi4` (`0.292 K` vs `0.359 K`, ratio `0.813`).
   - **Weak subset flagged**: `H_omit_Mchw` on `c01_fold_test_pair_low_high` degrades by `+5.5%` vs `H0` (`MAE = 0.367 K` vs `0.348 K`; also degrades on `other` transient actions to ratio `1.019`).
3. **`Tcw_supply` (dynamic condenser supply temp, `std ~ 1.03 K`)**:
   - `H0_full` achieves ratio `0.889–0.896` on C01 folds (`MAE = 0.244–0.247 K` vs `0.275 K`) and `0.835` on `day9_chi4` (`0.190 K` vs `0.227 K`).
   - **9 weak subset runs flagged** on C01 folds (`ratio >= 0.90` or `>= 5%` degradation vs `H0`), worst being **`H_omit_Mchw`** (`ratio = 0.945–0.948`, `+5.7% to +6.3%` worse than `H0`), plus `H_omit_VolumeFlowRate_cw` (`0.908–0.914`), `H_omit_Tcw_supply` (`0.903–0.909`), `H_omit_Tcw_returnPipe` (`0.902–0.909`), and `H_omit_Tchw_r` (`0.905` on `pair_high_low`). Under `285.95K_low`, `Tcw_supply` predictions slightly trail persistence (`ratio ~ 1.01–1.07`) due to short-window linear approximation.

## Instructions for Next Owner (`C03` / Gate A — Sameer)

1. Pull `main` after `slot-02-mukesh` is reviewed and merged (or review `slot-02-mukesh` directly).
2. Read [data/sensors.yaml](data/sensors.yaml), [handoffs/C02.yaml](handoffs/C02.yaml), and [paper/evidence/C02.md](paper/evidence/C02.md).
3. In `C03` (`paper/gate_A.md`, `configs/plant.yaml`, `handoffs/C03.yaml`):
   - Address the **Gate A central design choice** uncovered by C02: `Tchw_supply` tracks `Tchws_set_CHI_applied` within `5e-5 K` in steady mechanical cooling (so `H_omit_*` subsets look nearly indistinguishable when the setpoint is known), whereas condenser-loop temperatures (`Tcw_returnPipe`, `Tcw_supply`) exhibit genuine multi-channel thermal dynamics and reveal weak subsets (`H_omit_Mchw`, `H_omit_VolumeFlowRate_cw`).
   - Also check whether exposing `P_Chillers_sum` / `Tlvg_CT*` from the 86 FMU outputs or expanding action regimes (`Tchws_set_CHI` wider range / cooling tower fans `Ffan_CT*`) is warranted for C04, and record the final Gate A decision with Prof. T. S. Pradeep Kumar.
