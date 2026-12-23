# Supplementary Evidence — `C07A` Pre-Merge Scientific Audit & Diagnostics

- **Classification**: Post-hoc exploratory scientific audit (`configs/c07a_diagnostics.yaml`)
- **Reviewed C07A commit**: `3303a7b7c4b19797edacf8e5f290e1bb41193cee`
- **Artifacts preserved untouched**: `artifacts/c07_real_01`, `artifacts/c07_real_02`, `artifacts/c07_manual_01`, `artifacts/c07a_real_01`, `artifacts/c07a_real_02`, `artifacts/c07a_manual_01`
- **New audit outputs (gitignored)**: `artifacts/c07a_corrected_01`, `artifacts/c07a_diagnostics_01`
- **Governance**: Gate A **BLOCKED** · Upstream permission **UNCONFIRMED** · Final evaluation **PENDING** · **`0` calibration / `0` `fresh_reserved` CSVs opened.**

## 1. Three Implementation Defects Fixed in [experiments/c07a_physics.py](../../experiments/c07a_physics.py)

1. **Config integrity**: Added `load_and_validate_c07a_config()` enforcing schema, split hashes, physical constants, `alpha_grid`, `fixed_comparison_alpha`, `selection_criterion`, `tie_breaker`, `refit_on_train_plus_tune: false`, `physics_features`, `action_interactions`, and `candidate_center_k` before fitting. Runtime values now come directly from the validated config.
2. **Dynamic source-window accounting**: Replaced hardcoded `distinct_source_windows = 10` in `_evaluate_robustness()` with dynamically derived `fixture_count`, `unique_fixture_ids`, `unique_source_episodes`, `distinct_source_windows`, `train_source_windows`, `tune_source_windows`, and `repeated_source_window_fixtures`.
3. **Independent availability & strict paired metrics**: Added `_paired_clean_degraded_target_stats()` aligning on unique `(fixture_id,) episode_id, source_window_id, origin_s, target_s, target` keys, rejecting duplicates and mismatched `y_true`, reporting `clean_available_rows`, `degraded_available_rows`, `paired_available_rows`, `clean_only_available_rows`, `degraded_only_available_rows`, `neither_available_rows`, and explicit `UNAVAILABLE` when `paired_available_rows == 0`. Model arrays in `artifacts/c07a_corrected_01` match `artifacts/c07a_real_01` bitwise by SHA-256.

## 2. Independent Ground-Truth Verification

Checked directly against raw approved C04 tune CSVs (`16` episodes, `8` windows, `4,560` rows/target, `13,680` records/model, `0` calibration opened):
- Independent persistence MAE: `Tcw_returnPipe 0.229237 K`, `Tcw_supply 0.157802 K`, `Tchw_supply 0.108239 K`.
- `c07_manual_M1_tune`: **VERIFIED** (`max_abs_y_true_diff_k = 0.0`, `Tcw_ret MAE 0.263635`, `RMSE 0.461128`, `Bias -0.036309`).
- `c07a_manual_M2a_tune`: **VERIFIED** (`max_abs_y_true_diff_k = 0.0`, `Tcw_ret MAE 0.274398`, `RMSE 0.469055`, `Bias -0.061209`).
- `c07a_manual_M2b_tune`: **VERIFIED** (`max_abs_y_true_diff_k = 0.0`, `Tcw_ret MAE 0.303425`, `RMSE 0.493849`, `Bias -0.120043`).

## 3. Diagnostic A — Feature-Family Ablation (fixed `alpha=0.1`)

| Variant | Features (`p`) | Tune MAE `Tcw_returnPipe` (K) | Δ vs `A0` (W/L) | Tune MAE `Tcw_supply` (K) | Tune MAE `Tchw_supply` (K) | 10-Fixture `ΔMAE` `Tcw_ret` (K) |
|---|---:|---:|---|---:|---:|---:|
| `A0_M1_base` | `65` | **`0.263635`** | baseline | `0.205025` | `0.057163` | `+0.1114` |
| `A1_linear_diffs_and_rates` | `73` | `0.263780` | `+0.000145` (`3W/5L`) | `0.205225` | `0.057146` | `+0.1108` |
| `A2_heat_proxies_only` | `67` | `0.288221` | `+0.024586` (`2W/6L`) | `0.216127` | `0.057147` | **`+0.3103`** |
| `A3_Q_diff_and_Q_ratio_only` | `67` | `0.270959` | `+0.007324` (`3W/5L`) | **`0.202913`** | `0.061154` | **`+0.2813`** |
| `A4_M2a_minus_Q_ratio` | `78` | `0.290217` | `+0.026582` (`1W/7L`) | `0.215480` | `0.057199` | `+0.2820` |
| `A5_M2a_minus_Q_ratio_and_Q_diff` | `77` | `0.290062` | `+0.026427` (`1W/7L`) | `0.215244` | `0.057199` | `+0.2911` |
| `A6_M2a_full` | `79` | `0.278050` | `+0.014415` (`0W/8L`) | `0.216372` | `0.059581` | `+0.2244` |
| `A7_M2b_full` | `83` | `0.321043` | `+0.057408` (`0W/8L`) | `0.229194` | `0.078908` | `+0.2415` |

## 4. Diagnostic B — Persistence-Correction Ridge (`M4_delta_ridge`)

- Fixed `alpha=0.1`: `Tcw_returnPipe 0.263498 K` (`RMSE 0.461056 K`), `Tcw_supply 0.204895 K`, `Tchw_supply 0.057148 K` — near-identical to `M1` under weak regularization.
- Selected `alpha=1000.0` (strong shrinkage toward zero delta = persistence): `Tcw_returnPipe 0.246481 K`, `Tcw_supply 0.182487 K`, `Tchw_supply 0.091232 K`.
- **C08 limitation**: `M4` requires the runtime target reading as anchor, so it cannot be applied directly to `H_omit_<target>` hypotheses.

## 5. Diagnostic C — Top Distribution-Shift Features

- `Tchw_r_lag0`: `SMD = +2.110` (`17.5%` outside train range)
- `phys_dT_chw_k`: `SMD = +2.076` (`5.2%` outside)
- `Tcw_supply_lag0`: `SMD = -1.989` (`26.4%` outside)
- `phys_Q_ratio`: `SMD = -1.824` (`30.9%` outside train range)
- `int_u_x_Tchw_sup_z`: `SMD = +1.808` (`0.2%` outside)

## 6. Diagnostic D — Stable vs Transient (`Tcw_returnPipe`, train-only `q50=0.2228 K`, `q90=0.8771 K`)

- **`large_gt_q90` (`n=222`, `8` windows)**: `M1` **beats** `M0` (`MAE 1.4870` vs `1.8291 K`, `RMSE 1.6658` vs `1.9516 K`, `P95 2.7072` vs `3.1058 K`). These `4.9%` of rows account for **`82.2%`** of `M0`'s total SSE (`63.5%` of `M1`'s).
- **`moderate_q50_to_q90` (`n=951`, `8` windows)**: `M1` `MAE 0.3521` vs `M0 0.3636 K` (`RMSE 0.4385` vs `0.3903 K`).
- **`stable_le_q50` (`n=3,387`, `8` windows)**: `M0` **strongly beats** `M1` (`MAE 0.0866` vs `0.1586 K`, `RMSE 0.1060` vs `0.2246 K`).

This directly explains why `M0` wins overall MAE (`0.2292` vs `0.2636 K`) while `M1` wins overall RMSE (`0.4611` vs `0.4749 K`).

## 7. Diagnostic E — Corruption Propagation (Nuanced Per-Fixture Behaviour)

In the tested architectures and fixtures, **silent corruptions** are substantially amplified by `M2a`/`M2b`, whereas **missing observations** are not universally amplified:
- `constant_offset` (`+2.5 K` on `Tcw_returnPipe`, `6` physics features affected): `M1 +0.7737`, `M2a +0.8859`, `M2b +1.7181 K`.
- `gradual_drift` (`-3.0 K` on `Tchw_r`, `5` physics features affected): `M1 +0.0791`, `M2a +0.9620`, `M2b +1.1791 K`.
- `frozen_stale` (`Tcw_supply`, `7` physics features affected): `M1 +0.0309`, `M2a +0.0559`, `M2b +0.2803 K`.
- `missing_observation` (`qf_c06_benign_missing_train_03`, `7` physics features affected): `M1 +0.1042`, `M2a +0.0537`, `M2b +0.0080 K` (mean imputation dampened derived terms in this fixture).

## 8. Regression Suite & C08 Recommendation

- **Regression suite**: **`102 passed`** (`96` predecessor + `6` new audit/diagnostic tests in [tests/test_c07a_diagnostics.py](../../tests/test_c07a_diagnostics.py)).
- **C08 recommendation**: **Retain `M1` (`models/predictor.py`, `RidgeActionPredictor`)** as the primary reproducible C08 omit-one predictor-bank architecture.
