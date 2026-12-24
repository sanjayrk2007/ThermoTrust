"""Checkpoint C09A — Supplementary diagnostic monitors & sensitivity analysis.

Strictly exploratory research module extending frozen C09 without modifying
models/monitor.py or models/hypotheses.py.

Implements:
- Training-only 5-fold source-window-grouped OOF residual bundle (Diagnostic A).
- Threshold decomposition comparing C09's median(|r|) scale against classical
  MAD around the median, quantiles, fold stability, and leave-one-window-out
  sensitivity.
- Alternative diagnostic-only monitors:
    M1: Channel-specific normalized residual monitoring
    M2: Omit-one cross-prediction consistency monitoring (temperature targets)
    M3: Causal two-sided EWMA on signed standardized residuals
    M4: Causal two-sided tabular CUSUM on signed standardized residuals
    M5: Support-stratified diagnostic monitoring
- Residual masking decomposition (offline paired clean vs corrupted analysis).
- Temporal detection analysis (pre-event / active / post-event, censored latency).

All runtime monitors enforce strict causal ordering, reset on episode boundaries,
gaps, and missing readings, exclude suspect-channel invalidation, and never read
evaluator labels, clean references, or fixture metadata.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from experiments.c05_split import digest
from models.features import COMMAND, SUBSETS, TARGETS, build_episode, histories
from models.hypotheses import HYPOTHESES
from models.monitor import (
    ActionSupportModel,
    CausalConsistencyMonitor,
    MonitorConfigError,
    MonitorRuntimeError,
    TrainDerivedRules,
    _vectorized_support_flags,
)
from models.predictor import (
    CANDIDATE_ACTION_COL,
    PredictorConfig,
    RidgeActionPredictor,
)

DEFAULT_C09A_PROTOCOL = Path("configs/c09a_protocol.yaml")

# Map each predicted temperature target to the C08 predictor that omits it completely.
OMIT_ONE_CROSS_PREDICTOR: dict[str, str] = {
    "Tcw_returnPipe": "H_omit_Tcw_returnPipe",
    "Tcw_supply": "H_omit_Tcw_supply",
    "Tchw_supply": "H_omit_Tchw_supply",
}


def load_c09a_protocol(
    path: Path = DEFAULT_C09A_PROTOCOL,
    *,
    contract: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    """Load and validate configs/c09a_protocol.yaml along with its SHA-256 hash."""
    if not path.is_file():
        raise MonitorConfigError(f"C09A protocol file not found: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or cfg.get("checkpoint") != "C09A":
        raise MonitorConfigError(f"Invalid C09A protocol at {path}")
    if cfg.get("hypotheses") != list(HYPOTHESES):
        raise MonitorConfigError("C09A protocol must preserve exact 8 C08 hypotheses.")
    if cfg.get("targets") != list(TARGETS):
        raise MonitorConfigError("C09A protocol targets mismatch.")
    gov = cfg.get("governance", {})
    if gov.get("control_authorized") is not False or gov.get("calibrated_bounds_claimed") is not False:
        raise MonitorConfigError("Control authorization and calibration claims must remain disabled in C09A.")
    if contract is not None:
        fc = cfg.get("frozen_contracts", {})
        if fc.get("split_sha256") != contract["sha256"]:
            raise MonitorConfigError("C09A protocol split_sha256 mismatch against checked C05 split.")
    return cfg, digest(path)


def run_ewma_channel(
    z_signed: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    lam: float = 0.2,
    init_value: float = 0.0,
) -> np.ndarray:
    """Causal two-sided EWMA on signed standardized residuals.

    Resets state explicitly to ``init_value`` whenever a step is invalid or non-finite
    so stale excursions cannot carry across missingness or timestamp gaps.
    """
    if not (0.0 < lam <= 1.0):
        raise ValueError(f"EWMA lambda must be in (0, 1], got {lam}")
    z = np.asarray(z_signed, dtype=float)
    if valid_mask is None:
        ok = np.isfinite(z)
    else:
        ok = np.asarray(valid_mask, dtype=bool) & np.isfinite(z)
    out = np.full(len(z), np.nan, dtype=float)
    state = float(init_value)
    for i in range(len(z)):
        if not ok[i]:
            state = float(init_value)
            out[i] = np.nan
        else:
            state = lam * float(z[i]) + (1.0 - lam) * state
            out[i] = state
    return out


def run_cusum_channel(
    z_signed: np.ndarray,
    valid_mask: np.ndarray | None = None,
    *,
    k_ref: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal two-sided tabular CUSUM (S+, S-, max(S+, S-)) on signed standardized residuals.

    Resets both accumulators explicitly to 0.0 on missing/invalid/non-finite steps.
    """
    if k_ref < 0.0:
        raise ValueError(f"CUSUM reference value k must be >= 0, got {k_ref}")
    z = np.asarray(z_signed, dtype=float)
    if valid_mask is None:
        ok = np.isfinite(z)
    else:
        ok = np.asarray(valid_mask, dtype=bool) & np.isfinite(z)
    s_pos = np.full(len(z), np.nan, dtype=float)
    s_neg = np.full(len(z), np.nan, dtype=float)
    s_max = np.full(len(z), np.nan, dtype=float)
    sp = 0.0
    sn = 0.0
    for i in range(len(z)):
        if not ok[i]:
            sp = 0.0
            sn = 0.0
        else:
            sp = max(0.0, sp + float(z[i]) - k_ref)
            sn = max(0.0, sn - float(z[i]) - k_ref)
            s_pos[i] = sp
            s_neg[i] = sn
            s_max[i] = max(sp, sn)
    return s_pos, s_neg, s_max


@dataclass(frozen=True)
class C09AMethodRules:
    """Training-only derived thresholds and control parameters for M1-M4."""

    protocol_sha256: str
    oof_folds: int
    n_train_windows: int
    familywise_alpha: float
    m1_scales_k: dict[str, dict[str, float]]
    m1_classical_mad_k: dict[str, dict[str, float]]
    m1_thresholds_bonf: dict[str, dict[str, float]]
    m1_thresholds_unadj: dict[str, dict[str, float]]
    m2_scales_k: dict[str, float]
    m2_thresholds_bonf: dict[str, float]
    m2_thresholds_unadj: dict[str, float]
    m3_lambda: float
    m3_thresholds_bonf: dict[str, float]
    m3_thresholds_unadj: dict[str, float]
    m4_k_ref: float
    m4_thresholds_bonf: dict[str, float]
    m4_thresholds_unadj: dict[str, float]
    rules_sha256: str = ""

    def with_hash(self) -> "C09AMethodRules":
        payload = asdict(self)
        payload.pop("rules_sha256", None)
        hval = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return C09AMethodRules(**payload, rules_sha256=hval)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_oof_residual_bundle(
    train_frames: Mapping[str, pd.DataFrame],
    specs: Mapping[str, Mapping[str, Any]],
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute 5-fold source-window-grouped OOF signed residuals on `train` only.

    Also computes OOF predictions for the omitted target t under H_omit_t so M2
    (cross-prediction consistency) thresholds are strictly training-only OOF.
    """
    train_specs = {eid: specs[eid] for eid in sorted(train_frames) if specs[eid]["split"] == "train"}
    if len(train_specs) != len(train_frames) or not train_specs:
        raise MonitorRuntimeError("compute_oof_residual_bundle accepts strictly `train` split frames only.")

    train_windows = sorted({str(sp["source_window_id"]) for sp in train_specs.values()})
    n_folds = int(cfg["training_oof_derivation"]["oof_folds"])
    if n_folds < 2 or len(train_windows) < n_folds:
        raise MonitorConfigError(f"Invalid oof_folds={n_folds} for {len(train_windows)} train windows.")
    win_to_fold = {w: idx % n_folds for idx, w in enumerate(train_windows)}
    alpha = float(cfg["alpha"])
    split_sha = str(cfg["frozen_contracts"]["split_sha256"])

    # residuals[h][episode_id][target] -> 1D float array (observed - predicted)
    residuals: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    ep_windows: dict[str, str] = {eid: str(sp["source_window_id"]) for eid, sp in train_specs.items()}

    for h in HYPOTHESES:
        eps_by_id = {
            eid: build_episode(train_frames[eid], eid, train_specs[eid], subset=h)
            for eid in sorted(train_specs)
        }
        residuals[h] = {}
        for fold in range(n_folds):
            fit_eps = [eps_by_id[eid] for eid, sp in train_specs.items() if win_to_fold[sp["source_window_id"]] != fold]
            val_eps = [eps_by_id[eid] for eid, sp in train_specs.items() if win_to_fold[sp["source_window_id"]] == fold]
            fit_specs = {ep.episode_id: train_specs[ep.episode_id] for ep in fit_eps}
            pred_model = RidgeActionPredictor(PredictorConfig(subset=h, alpha=alpha)).fit(
                fit_eps, fit_specs, split_sha256=split_sha
            )
            for ve in val_eps:
                preds = pred_model.predict(ve.x)
                # Store ALL 3 targets for every hypothesis so M2 can evaluate H_omit_t predicting t
                # while Diagnostic A & C09 restrict each hypothesis strictly to non-suspect targets.
                ep_res: dict[str, np.ndarray] = {}
                for t in TARGETS:
                    ep_res[t] = ve.y[t].to_numpy(dtype=float) - preds[t].to_numpy(dtype=float)
                residuals[h][ve.episode_id] = ep_res

    return {
        "train_windows": train_windows,
        "train_episodes": sorted(train_specs),
        "ep_windows": ep_windows,
        "win_to_fold": win_to_fold,
        "n_folds": n_folds,
        "residuals": residuals,
    }


def analyze_threshold_decomposition(
    oof_bundle: Mapping[str, Any],
    frozen_rules: TrainDerivedRules,
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Diagnostic A — Reconstruct C09 scales & thresholds and decompose heavy tails/windows."""
    rm = cfg["training_oof_derivation"]
    mad_factor = float(rm["mad_to_sigma_factor"])
    min_scale = float(rm["min_scale_k"])
    train_windows: list[str] = list(oof_bundle["train_windows"])
    ep_windows: Mapping[str, str] = oof_bundle["ep_windows"]
    win_to_fold: Mapping[str, int] = oof_bundle["win_to_fold"]
    n_folds = int(oof_bundle["n_folds"])
    residuals = oof_bundle["residuals"]

    by_hyp_target: dict[str, dict[str, Any]] = {}
    summary_by_hyp: dict[str, dict[str, Any]] = {}

    for h in HYPOTHESES:
        omit = SUBSETS[h]
        non_suspect_targets = [t for t in TARGETS if t != omit]
        by_hyp_target[h] = {}

        # Gather signed residuals by window for each non-suspect target
        win_signed: dict[str, dict[str, np.ndarray]] = {}
        for t in non_suspect_targets:
            win_signed[t] = {}
            for w in train_windows:
                chunks = [residuals[h][eid][t] for eid, ew in ep_windows.items() if ew == w]
                win_signed[t][w] = np.concatenate(chunks)

        scales_c09_recon: dict[str, float] = {}
        scales_classical_mad: dict[str, float] = {}
        single_target_q99_z: dict[str, float] = {}

        for t in non_suspect_targets:
            all_signed = np.concatenate([win_signed[t][w] for w in train_windows])
            all_signed = all_signed[np.isfinite(all_signed)]
            all_abs = np.abs(all_signed)

            win_med_abs = []
            win_class_mad = []
            win_q99 = []
            win_max = []
            win_rows: list[dict[str, Any]] = []
            for w in train_windows:
                rs = win_signed[t][w]
                rs = rs[np.isfinite(rs)]
                ra = np.abs(rs)
                med_r = float(np.median(rs))
                m_abs = float(np.median(ra))
                c_mad = float(np.median(np.abs(rs - med_r)))
                win_med_abs.append(mad_factor * m_abs)
                win_class_mad.append(mad_factor * c_mad)
                win_q99.append(float(np.quantile(ra, 0.99)))
                win_max.append(float(np.max(ra)))
                win_rows.append({
                    "source_window_id": w,
                    "fold": int(win_to_fold[w]),
                    "n_obs": int(ra.size),
                    "median_abs_k": m_abs,
                    "classical_mad_k": c_mad,
                    "q95_abs_k": float(np.quantile(ra, 0.95)),
                    "q99_abs_k": float(np.quantile(ra, 0.99)),
                    "max_abs_k": float(np.max(ra)),
                })

            c09_scale_recon = max(min_scale, float(np.median(win_med_abs)))
            class_mad_wb = max(min_scale, float(np.median(win_class_mad)))
            scales_c09_recon[t] = c09_scale_recon
            scales_classical_mad[t] = class_mad_wb
            c09_recorded = float(frozen_rules.scales_k[h][t])
            med_all_r = float(np.median(all_signed))
            pooled_class_mad = float(np.median(np.abs(all_signed - med_all_r)))

            # Sort windows by Q99 absolute residual descending to identify extreme contributors
            top_win = sorted(win_rows, key=lambda r: r["q99_abs_k"], reverse=True)[:5]

            z_abs = all_abs / c09_scale_recon
            single_target_q99_z[t] = float(np.quantile(z_abs, 0.99))

            # Share of pooled top 1% tail contributed by each window
            thr_q99 = float(np.quantile(all_abs, 0.99))
            tail_counts: dict[str, int] = {}
            for w in train_windows:
                ra = np.abs(win_signed[t][w])
                tail_counts[w] = int(np.sum(ra >= thr_q99))
            top_tail_wins = sorted(tail_counts.items(), key=lambda kv: kv[1], reverse=True)[:5]

            by_hyp_target[h][t] = {
                "n_train_obs": int(all_signed.size),
                "n_source_windows": len(train_windows),
                "median_residual_k": med_all_r,
                "median_abs_residual_pooled_k": float(np.median(all_abs)),
                "classical_mad_pooled_k": pooled_class_mad,
                "classical_mad_pooled_scaled_k": mad_factor * pooled_class_mad,
                "c09_scale_reconstructed_k": c09_scale_recon,
                "c09_scale_recorded_k": c09_recorded,
                "c09_scale_abs_diff": abs(c09_scale_recon - c09_recorded),
                "classical_mad_window_balanced_scaled_k": class_mad_wb,
                "scale_ratio_c09_over_classical_mad": c09_scale_recon / class_mad_wb if class_mad_wb > 0 else None,
                "mean_residual_k": float(np.mean(all_signed)),
                "mean_abs_residual_k": float(np.mean(all_abs)),
                "std_residual_k": float(np.std(all_signed, ddof=0)),
                "std_abs_residual_k": float(np.std(all_abs, ddof=0)),
                "quantiles_abs_k": {
                    "q50": float(np.quantile(all_abs, 0.50)),
                    "q90": float(np.quantile(all_abs, 0.90)),
                    "q95": float(np.quantile(all_abs, 0.95)),
                    "q99": float(np.quantile(all_abs, 0.99)),
                    "q995": float(np.quantile(all_abs, 0.995)),
                    "max": float(np.max(all_abs)),
                },
                "window_balanced_quantiles_abs_k": {
                    "median_of_window_q50": float(np.median([r["median_abs_k"] for r in win_rows])),
                    "median_of_window_q95": float(np.median([r["q95_abs_k"] for r in win_rows])),
                    "median_of_window_q99": float(np.median(win_q99)),
                    "max_of_window_q99": float(np.max(win_q99)),
                    "median_of_window_max": float(np.median(win_max)),
                    "max_of_window_max": float(np.max(win_max)),
                },
                "single_target_q99_z": single_target_q99_z[t],
                "top_5_q99_windows": top_win,
                "top_5_pooled_q99_tail_contributors": [
                    {"source_window_id": w, "count": c, "share": c / max(1, sum(tail_counts.values()))}
                    for w, c in top_tail_wins
                ],
                "per_window_summary": win_rows,
            }

        # Reconstruct pooled max_z thresholds and leave-one-window-out stability
        max_z_by_win: dict[str, np.ndarray] = {}
        for w in train_windows:
            mats = [np.abs(win_signed[t][w]) / scales_c09_recon[t] for t in non_suspect_targets]
            max_z_by_win[w] = np.max(np.column_stack(mats), axis=1)

        pooled_max_z = np.concatenate([max_z_by_win[w] for w in train_windows])
        alarm_recon = max(4.0, float(np.quantile(pooled_max_z, 0.99)))
        excl_recon = max(8.0, alarm_recon, float(np.quantile(pooled_max_z, 0.995)) * 2.0)

        # Window-balanced median of per-window Q99 / Q99.5
        win_q99_max_z = [float(np.quantile(max_z_by_win[w], 0.99)) for w in train_windows]
        win_q995_max_z = [float(np.quantile(max_z_by_win[w], 0.995)) for w in train_windows]
        alarm_wb_median = max(4.0, float(np.median(win_q99_max_z)))
        excl_wb_median = max(8.0, alarm_wb_median, float(np.median(win_q995_max_z)) * 2.0)

        # Fold-specific thresholds
        fold_stats: list[dict[str, Any]] = []
        for f in range(n_folds):
            fw = [w for w in train_windows if win_to_fold[w] == f]
            fz = np.concatenate([max_z_by_win[w] for w in fw])
            fold_stats.append({
                "fold": f,
                "n_windows": len(fw),
                "windows": fw,
                "q99_max_z": float(np.quantile(fz, 0.99)),
                "q995_max_z": float(np.quantile(fz, 0.995)),
                "max_z": float(np.max(fz)),
                "excl_rule_z": max(8.0, float(np.quantile(fz, 0.995)) * 2.0),
            })

        # Leave-one-window-out stability
        lowo_alarms: list[tuple[str, float]] = []
        lowo_excls: list[tuple[str, float]] = []
        for w_drop in train_windows:
            kept = np.concatenate([max_z_by_win[w] for w in train_windows if w != w_drop])
            lowo_alarms.append((w_drop, max(4.0, float(np.quantile(kept, 0.99)))))
            lowo_excls.append((w_drop, max(8.0, float(np.quantile(kept, 0.995)) * 2.0)))
        alarm_vals = [v for _, v in lowo_alarms]
        excl_vals = [v for _, v in lowo_excls]
        most_infl_alarm = max(lowo_alarms, key=lambda kv: abs(kv[1] - alarm_recon))
        most_infl_excl = max(lowo_excls, key=lambda kv: abs(kv[1] - excl_recon))

        # Target dominance in top 1% pooled max_z
        dom_counts: dict[str, int] = {t: 0 for t in non_suspect_targets}
        thr_max_q99 = float(np.quantile(pooled_max_z, 0.99))
        for w in train_windows:
            mats = np.column_stack([np.abs(win_signed[t][w]) / scales_c09_recon[t] for t in non_suspect_targets])
            mx = np.max(mats, axis=1)
            argmx = np.argmax(mats, axis=1)
            for idx in np.flatnonzero(mx >= thr_max_q99):
                dom_counts[non_suspect_targets[int(argmx[idx])]] += 1

        summary_by_hyp[h] = {
            "alarm_threshold_reconstructed_z": alarm_recon,
            "alarm_threshold_recorded_z": float(frozen_rules.alarm_threshold_z[h]),
            "alarm_threshold_abs_diff": abs(alarm_recon - float(frozen_rules.alarm_threshold_z[h])),
            "exclusion_threshold_reconstructed_z": excl_recon,
            "exclusion_threshold_recorded_z": float(frozen_rules.exclusion_threshold_z[h]),
            "exclusion_threshold_abs_diff": abs(excl_recon - float(frozen_rules.exclusion_threshold_z[h])),
            "window_balanced_median_alarm_z": alarm_wb_median,
            "window_balanced_median_excl_z": excl_wb_median,
            "pooled_to_window_median_alarm_ratio": alarm_recon / alarm_wb_median,
            "pooled_to_window_median_excl_ratio": excl_recon / excl_wb_median,
            "single_target_q99_z": single_target_q99_z,
            "max_aggregation_vs_median_single_target_ratio": alarm_recon / float(np.median(list(single_target_q99_z.values()))),
            "tail_dominance_counts_at_q99": dom_counts,
            "fold_specific": fold_stats,
            "leave_one_window_out": {
                "alarm_min": float(np.min(alarm_vals)),
                "alarm_median": float(np.median(alarm_vals)),
                "alarm_max": float(np.max(alarm_vals)),
                "alarm_std": float(np.std(alarm_vals, ddof=0)),
                "most_influential_window_alarm": {"window": most_infl_alarm[0], "drop_alarm_z": most_infl_alarm[1], "delta": most_infl_alarm[1] - alarm_recon},
                "excl_min": float(np.min(excl_vals)),
                "excl_median": float(np.median(excl_vals)),
                "excl_max": float(np.max(excl_vals)),
                "excl_std": float(np.std(excl_vals, ddof=0)),
                "most_influential_window_excl": {"window": most_infl_excl[0], "drop_excl_z": most_infl_excl[1], "delta": most_infl_excl[1] - excl_recon},
            },
        }

    return {
        "scale_estimator_finding": {
            "c09_implements": "1.4826 * median_w(median_i(|r_i|)) — median absolute residual around zero, NOT classical MAD around the median.",
            "classical_mad_formula": "1.4826 * median_w(median_i(|r_i - median_w(r)|))",
            "exact_reconstruction_verified": all(
                s["alarm_threshold_abs_diff"] < 1e-10 and s["exclusion_threshold_abs_diff"] < 1e-10
                for s in summary_by_hyp.values()
            ),
        },
        "by_hypothesis_summary": summary_by_hyp,
        "by_hypothesis_target": by_hyp_target,
    }


def derive_c09a_method_rules(
    oof_bundle: Mapping[str, Any],
    cfg: Mapping[str, Any],
    protocol_sha256: str,
) -> C09AMethodRules:
    """Derive training-only OOF rules for M1, M2, M3, M4 using predeclared constants."""
    rm = cfg["training_oof_derivation"]
    mad_factor = float(rm["mad_to_sigma_factor"])
    min_scale = float(rm["min_scale_k"])
    alpha_fw = float(cfg["common_operating_point"]["target_train_oof_alarm_quantile"])
    fw_tail = 1.0 - alpha_fw  # 0.01
    lam = float(cfg["methods"]["M3_ewma_signed"]["lambda_smoothing"])
    k_ref = float(cfg["methods"]["M4_cusum_two_sided"]["reference_value_k"])

    train_windows: list[str] = list(oof_bundle["train_windows"])
    train_eps: list[str] = list(oof_bundle["train_episodes"])
    ep_windows: Mapping[str, str] = oof_bundle["ep_windows"]
    residuals = oof_bundle["residuals"]

    m1_scales: dict[str, dict[str, float]] = {}
    m1_cmad: dict[str, dict[str, float]] = {}
    m1_thr_bonf: dict[str, dict[str, float]] = {}
    m1_thr_unadj: dict[str, dict[str, float]] = {}

    for h in HYPOTHESES:
        omit = SUBSETS[h]
        non_suspect = [t for t in TARGETS if t != omit]
        q_bonf = 1.0 - (fw_tail / len(non_suspect))
        q_unadj = alpha_fw
        m1_scales[h] = {}
        m1_cmad[h] = {}
        m1_thr_bonf[h] = {}
        m1_thr_unadj[h] = {}
        for t in non_suspect:
            win_s = []
            win_c = []
            all_r = []
            for w in train_windows:
                rs = np.concatenate([residuals[h][eid][t] for eid, ew in ep_windows.items() if ew == w])
                rs = rs[np.isfinite(rs)]
                all_r.append(rs)
                win_s.append(mad_factor * float(np.median(np.abs(rs))))
                win_c.append(mad_factor * float(np.median(np.abs(rs - np.median(rs)))))
            scale_t = max(min_scale, float(np.median(win_s)))
            cmad_t = max(min_scale, float(np.median(win_c)))
            z_abs = np.abs(np.concatenate(all_r)) / scale_t
            m1_scales[h][t] = scale_t
            m1_cmad[h][t] = cmad_t
            m1_thr_bonf[h][t] = float(np.quantile(z_abs, q_bonf))
            m1_thr_unadj[h][t] = float(np.quantile(z_abs, q_unadj))

    # M2: Omit-one cross-prediction on temperature targets using H_omit_t predicting t
    q_bonf_3 = 1.0 - (fw_tail / len(TARGETS))
    m2_scales: dict[str, float] = {}
    m2_thr_bonf: dict[str, float] = {}
    m2_thr_unadj: dict[str, float] = {}
    for t in TARGETS:
        h_cross = OMIT_ONE_CROSS_PREDICTOR[t]
        win_s = []
        all_r = []
        for w in train_windows:
            rs = np.concatenate([residuals[h_cross][eid][t] for eid, ew in ep_windows.items() if ew == w])
            rs = rs[np.isfinite(rs)]
            all_r.append(rs)
            win_s.append(mad_factor * float(np.median(np.abs(rs))))
        sc = max(min_scale, float(np.median(win_s)))
        z_abs = np.abs(np.concatenate(all_r)) / sc
        m2_scales[t] = sc
        m2_thr_bonf[t] = float(np.quantile(z_abs, q_bonf_3))
        m2_thr_unadj[t] = float(np.quantile(z_abs, alpha_fw))

    # M3 (EWMA) and M4 (CUSUM) on H0_full signed standardized OOF residuals per episode
    m3_thr_bonf: dict[str, float] = {}
    m3_thr_unadj: dict[str, float] = {}
    m4_thr_bonf: dict[str, float] = {}
    m4_thr_unadj: dict[str, float] = {}
    for t in TARGETS:
        sc = m1_scales["H0_full"][t]
        ewma_all = []
        cusum_all = []
        for eid in train_eps:
            z_signed = residuals["H0_full"][eid][t] / sc
            ew = np.abs(run_ewma_channel(z_signed, lam=lam))
            _, _, sm = run_cusum_channel(z_signed, k_ref=k_ref)
            ewma_all.append(ew[np.isfinite(ew)])
            cusum_all.append(sm[np.isfinite(sm)])
        ew_arr = np.concatenate(ewma_all)
        cs_arr = np.concatenate(cusum_all)
        m3_thr_bonf[t] = float(np.quantile(ew_arr, q_bonf_3))
        m3_thr_unadj[t] = float(np.quantile(ew_arr, alpha_fw))
        m4_thr_bonf[t] = float(np.quantile(cs_arr, q_bonf_3))
        m4_thr_unadj[t] = float(np.quantile(cs_arr, alpha_fw))

    return C09AMethodRules(
        protocol_sha256=protocol_sha256,
        oof_folds=int(oof_bundle["n_folds"]),
        n_train_windows=len(train_windows),
        familywise_alpha=alpha_fw,
        m1_scales_k=m1_scales,
        m1_classical_mad_k=m1_cmad,
        m1_thresholds_bonf=m1_thr_bonf,
        m1_thresholds_unadj=m1_thr_unadj,
        m2_scales_k=m2_scales,
        m2_thresholds_bonf=m2_thr_bonf,
        m2_thresholds_unadj=m2_thr_unadj,
        m3_lambda=lam,
        m3_thresholds_bonf=m3_thr_bonf,
        m3_thresholds_unadj=m3_thr_unadj,
        m4_k_ref=k_ref,
        m4_thresholds_bonf=m4_thr_bonf,
        m4_thresholds_unadj=m4_thr_unadj,
    ).with_hash()


def evaluate_episode_diagnostics(
    obs_frame: pd.DataFrame,
    ep_spec: Mapping[str, Any],
    *,
    bank: Mapping[str, RidgeActionPredictor],
    support_models: Mapping[str, ActionSupportModel],
    frozen_rules: TrainDerivedRules,
    c09a_rules: C09AMethodRules,
    c09_cfg: Mapping[str, Any],
) -> pd.DataFrame:
    """Evaluate M0, M1, M2, M3, M4, M5 causally on one contiguous 288-step episode.

    Uses strictly runtime observation inputs (`obs_frame`) with zero access to
    clean references, fixture metadata, or future observations. Returns 285 rows
    indexed by `origin_step_idx` 2..286 matching C09's origin convention.
    """
    CausalConsistencyMonitor.validate_runtime_row({c: 0 for c in obs_frame.columns})
    eid = str(ep_spec["episode_id"])
    wid = str(ep_spec["source_window_id"])
    n_rows = len(obs_frame)
    if n_rows < 4:
        raise MonitorRuntimeError(f"Episode {eid} too short ({n_rows}) for diagnostic evaluation.")

    step_s = float(c09_cfg["communication_interval_s"])
    dt_tol = float(c09_cfg["residual_monitor"]["clock_tolerance_s"])
    obs_t = obs_frame["obs_time_s"].to_numpy(dtype=float)
    if not (np.isfinite(obs_t).all() and np.allclose(np.diff(obs_t), step_s, rtol=0, atol=dt_tol)):
        raise MonitorRuntimeError(f"Episode {eid} has non-contiguous timestamps.")

    n_origins = n_rows - 3  # 285 for 288-step episode
    logged_actions = obs_frame[COMMAND].iloc[3:].to_numpy(dtype=float)
    origin_times = obs_frame["obs_time_s"].iloc[2:-1].to_numpy(dtype=float)
    target_times = obs_frame["obs_time_s"].iloc[3:].to_numpy(dtype=float)
    origin_step_idx = np.arange(2, n_rows - 1, dtype=int)

    x_base = obs_frame.iloc[:-1]
    cmd_ser = obs_frame[COMMAND].iloc[3:]

    # Predictions for H0_full and the 3 omit-one cross-predictors
    needed_h = ("H0_full",) + tuple(OMIT_ONE_CROSS_PREDICTOR.values())
    preds: dict[str, pd.DataFrame] = {}
    had_imp: dict[str, np.ndarray] = {}
    log_sup: dict[str, np.ndarray] = {}
    log_rsn: dict[str, list[str]] = {}
    for h in needed_h:
        x_h = histories(x_base, cmd_ser, omit=SUBSETS[h])
        non_mask = [c for c in x_h.columns if c != CANDIDATE_ACTION_COL and not c.endswith(("_missing", "_valid"))]
        imp = x_h[non_mask].isna().any(axis=1).to_numpy(dtype=bool)
        had_imp[h] = imp
        preds[h] = bank[h].predict(x_h)
        if h == "H0_full":
            prep = bank[h].preprocessor
            assert prep is not None
            sup_m = support_models[h]
            scaled_phys = prep.transform(x_h)[list(sup_m.phys_columns)].to_numpy(dtype=float)
            log_sup[h], log_rsn[h] = _vectorized_support_flags(sup_m, scaled_phys, ~imp, logged_actions)

    # Observed target values & valid flags at target step k (3..n_rows-1) for pending forecast alignment:
    # NOTE: C09 evaluates residual at origin k (k=2..286) using pending forecast issued at k-1 predicting k!
    # So at origin index o = 0 (k=2), pending residual is PENDING_STARTUP (NaN).
    # For o >= 1 (k = 3..286), pending residual compares obs[k] against pred[p_idx = k-3 = o-1].
    obs_val: dict[str, np.ndarray] = {}
    obs_ok: dict[str, np.ndarray] = {}
    for t in TARGETS:
        v = pd.to_numeric(obs_frame[t], errors="coerce").to_numpy(dtype=float)
        vcol = f"{t}_valid"
        vf = (
            pd.to_numeric(obs_frame[vcol], errors="coerce").to_numpy(dtype=float)
            if vcol in obs_frame.columns
            else np.ones(n_rows, dtype=float)
        )
        obs_val[t] = v
        obs_ok[t] = np.isfinite(v) & np.isfinite(vf) & (vf != 0.0)

    # Allocate arrays indexed by origin_step_idx 2..286 (length n_origins)
    res_h0: dict[str, np.ndarray] = {t: np.full(n_origins, np.nan) for t in TARGETS}
    pred_h0: dict[str, np.ndarray] = {t: np.full(n_origins, np.nan) for t in TARGETS}
    yobs_t: dict[str, np.ndarray] = {t: np.full(n_origins, np.nan) for t in TARGETS}
    z_signed_h0: dict[str, np.ndarray] = {t: np.full(n_origins, np.nan) for t in TARGETS}
    z_abs_h0: dict[str, np.ndarray] = {t: np.full(n_origins, np.nan) for t in TARGETS}

    res_cross: dict[str, np.ndarray] = {t: np.full(n_origins, np.nan) for t in TARGETS}
    pred_cross: dict[str, np.ndarray] = {t: np.full(n_origins, np.nan) for t in TARGETS}
    z_abs_cross: dict[str, np.ndarray] = {t: np.full(n_origins, np.nan) for t in TARGETS}

    stratum = ["UNAVAILABLE"] * n_origins
    m0_avail = ["PENDING_STARTUP"] * n_origins
    m0_logged_sup = np.zeros(n_origins, dtype=bool)
    m0_had_imp = np.zeros(n_origins, dtype=bool)
    m0_log_rsn = ["PENDING_STARTUP"] * n_origins

    for o in range(1, n_origins):
        k = o + 2  # obs step evaluated at origin k
        p_idx = o - 1
        ls = bool(log_sup["H0_full"][p_idx])
        imp = bool(had_imp["H0_full"][p_idx])
        m0_logged_sup[o] = ls
        m0_had_imp[o] = imp
        m0_log_rsn[o] = log_rsn["H0_full"][p_idx]
        any_valid = False
        for t in TARGETS:
            if obs_ok[t][k]:
                any_valid = True
                yv = float(obs_val[t][k])
                yh0 = float(preds["H0_full"][t].iloc[p_idx])
                yobs_t[t][o] = yv
                pred_h0[t][o] = yh0
                r0 = yv - yh0
                res_h0[t][o] = r0
                sc0 = float(frozen_rules.scales_k["H0_full"][t])
                z_signed_h0[t][o] = r0 / sc0
                z_abs_h0[t][o] = abs(r0) / sc0

                hc = OMIT_ONE_CROSS_PREDICTOR[t]
                yhc = float(preds[hc][t].iloc[p_idx])
                pred_cross[t][o] = yhc
                rc = yv - yhc
                res_cross[t][o] = rc
                z_abs_cross[t][o] = abs(rc) / float(c09a_rules.m2_scales_k[t])

        if not any_valid:
            m0_avail[o] = "UNAVAILABLE_MISSING"
            stratum[o] = "UNAVAILABLE"
        elif imp:
            m0_avail[o] = "DIAGNOSTIC_ONLY"
            stratum[o] = "DIAGNOSTIC_ONLY_IMPUTED"
        elif not ls:
            m0_avail[o] = "DIAGNOSTIC_ONLY"
            stratum[o] = "DIAGNOSTIC_ONLY_UNSUPPORTED"
        else:
            m0_avail[o] = "VALID"
            stratum[o] = "VALID_SUPPORTED"

    # M0 frozen H0 alarms & exclusions
    z_stack = np.column_stack([z_abs_h0[t] for t in TARGETS])
    m0_max_z = np.full(n_origins, np.nan, dtype=float)
    has_fin = np.isfinite(z_stack).any(axis=1)
    if has_fin.any():
        m0_max_z[has_fin] = np.nanmax(z_stack[has_fin], axis=1)
    m0_alarm_thr = float(frozen_rules.alarm_threshold_z["H0_full"])
    m0_excl_thr = float(frozen_rules.exclusion_threshold_z["H0_full"])
    m0_alarm = np.isfinite(m0_max_z) & (m0_max_z >= m0_alarm_thr)

    m0_excl_hit = np.array(
        [m0_avail[o] == "VALID" and math.isfinite(m0_max_z[o]) and m0_max_z[o] >= m0_excl_thr for o in range(n_origins)],
        dtype=bool,
    )
    m0_streak = np.zeros(n_origins, dtype=int)
    m0_excluded = np.zeros(n_origins, dtype=bool)
    streak = 0
    excl_flag = False
    for o in range(n_origins):
        if m0_avail[o] == "VALID" and math.isfinite(m0_max_z[o]) and m0_max_z[o] >= m0_excl_thr:
            streak += 1
            if streak >= frozen_rules.persistence_steps:
                excl_flag = True
        else:
            streak = 0
        m0_streak[o] = streak
        m0_excluded[o] = excl_flag

    # M1: Channel-specific normalized residual (Bonferroni primary, unadjusted secondary)
    m1_alarm_bonf = np.zeros(n_origins, dtype=bool)
    m1_alarm_unadj = np.zeros(n_origins, dtype=bool)
    m1_ch_flags: dict[str, np.ndarray] = {}
    for t in TARGETS:
        f_b = np.isfinite(z_abs_h0[t]) & (z_abs_h0[t] >= c09a_rules.m1_thresholds_bonf["H0_full"][t])
        f_u = np.isfinite(z_abs_h0[t]) & (z_abs_h0[t] >= c09a_rules.m1_thresholds_unadj["H0_full"][t])
        m1_ch_flags[t] = f_b
        m1_alarm_bonf |= f_b
        m1_alarm_unadj |= f_u

    # M2: Omit-one cross-prediction consistency (diagnostic only)
    m2_alarm_bonf = np.zeros(n_origins, dtype=bool)
    m2_alarm_unadj = np.zeros(n_origins, dtype=bool)
    m2_ch_flags: dict[str, np.ndarray] = {}
    for t in TARGETS:
        f_b = np.isfinite(z_abs_cross[t]) & (z_abs_cross[t] >= c09a_rules.m2_thresholds_bonf[t])
        f_u = np.isfinite(z_abs_cross[t]) & (z_abs_cross[t] >= c09a_rules.m2_thresholds_unadj[t])
        m2_ch_flags[t] = f_b
        m2_alarm_bonf |= f_b
        m2_alarm_unadj |= f_u

    # M3: Causal two-sided EWMA
    m3_vals: dict[str, np.ndarray] = {}
    m3_alarm_bonf = np.zeros(n_origins, dtype=bool)
    m3_alarm_unadj = np.zeros(n_origins, dtype=bool)
    for t in TARGETS:
        ew = run_ewma_channel(z_signed_h0[t], lam=c09a_rules.m3_lambda)
        m3_vals[t] = ew
        m3_alarm_bonf |= np.isfinite(ew) & (np.abs(ew) >= c09a_rules.m3_thresholds_bonf[t])
        m3_alarm_unadj |= np.isfinite(ew) & (np.abs(ew) >= c09a_rules.m3_thresholds_unadj[t])

    # M4: Causal two-sided CUSUM
    m4_smax: dict[str, np.ndarray] = {}
    m4_alarm_bonf = np.zeros(n_origins, dtype=bool)
    m4_alarm_unadj = np.zeros(n_origins, dtype=bool)
    for t in TARGETS:
        _, _, sm = run_cusum_channel(z_signed_h0[t], k_ref=c09a_rules.m4_k_ref)
        m4_smax[t] = sm
        m4_alarm_bonf |= np.isfinite(sm) & (sm >= c09a_rules.m4_thresholds_bonf[t])
        m4_alarm_unadj |= np.isfinite(sm) & (sm >= c09a_rules.m4_thresholds_unadj[t])

    # Dominant target under H0_full normalized residual
    dom_target: list[str] = []
    for o in range(n_origins):
        row_z = z_stack[o]
        if not np.isfinite(row_z).any():
            dom_target.append("NONE")
        else:
            dom_target.append(TARGETS[int(np.nanargmax(row_z))])

    data: dict[str, Any] = {
        "episode_id": eid,
        "source_window_id": wid,
        "origin_step_idx": origin_step_idx,
        "origin_s": origin_times,
        "target_s": target_times,
        "support_stratum": stratum,
        "m0_evidence_availability": m0_avail,
        "m0_logged_supported": m0_logged_sup,
        "m0_had_imputed_history": m0_had_imp,
        "m0_logged_support_reason": m0_log_rsn,
        "m0_max_z": m0_max_z,
        "m0_dominant_target": dom_target,
        "m0_alarm": m0_alarm,
        "m0_excl_exceed": m0_excl_hit,
        "m0_excl_streak": m0_streak,
        "m0_excluded": m0_excluded,
        "m1_alarm": m1_alarm_bonf,
        "m1_alarm_unadj": m1_alarm_unadj,
        "m2_alarm": m2_alarm_bonf,
        "m2_alarm_unadj": m2_alarm_unadj,
        "m3_alarm": m3_alarm_bonf,
        "m3_alarm_unadj": m3_alarm_unadj,
        "m4_alarm": m4_alarm_bonf,
        "m4_alarm_unadj": m4_alarm_unadj,
    }
    for t in TARGETS:
        data[f"yobs_{t}"] = yobs_t[t]
        data[f"pred_h0_{t}"] = pred_h0[t]
        data[f"res_h0_{t}"] = res_h0[t]
        data[f"z_signed_h0_{t}"] = z_signed_h0[t]
        data[f"z_abs_h0_{t}"] = z_abs_h0[t]
        data[f"pred_cross_{t}"] = pred_cross[t]
        data[f"res_cross_{t}"] = res_cross[t]
        data[f"z_abs_cross_{t}"] = z_abs_cross[t]
        data[f"m1_flag_{t}"] = m1_ch_flags[t]
        data[f"m2_flag_{t}"] = m2_ch_flags[t]
        data[f"m3_ewma_{t}"] = m3_vals[t]
        data[f"m4_cusum_{t}"] = m4_smax[t]

    return pd.DataFrame(data)


def _max_consecutive_true(arr: np.ndarray) -> int:
    best = 0
    cur = 0
    for v in arr:
        if bool(v):
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def analyze_residual_masking_for_fixture(
    clean_diag: pd.DataFrame,
    dirty_diag: pd.DataFrame,
    fx_meta: Mapping[str, Any],
) -> dict[str, Any]:
    """Diagnostic B — Offline decomposition of clean vs corrupted residual changes."""
    start_step = int(fx_meta["start_step"])
    end_step = int(fx_meta["end_step"])
    affected = fx_meta["affected_sensor"]
    is_temp_target = affected in TARGETS

    merged = dirty_diag.merge(
        clean_diag,
        on=["episode_id", "source_window_id", "origin_step_idx", "origin_s", "target_s"],
        suffixes=("", "_clean"),
        validate="1:1",
    )
    active = merged["origin_step_idx"].between(start_step, end_step, inclusive="left")
    pre = merged["origin_step_idx"] < start_step
    post = merged["origin_step_idx"] >= end_step

    per_target: dict[str, Any] = {}
    for t in TARGETS:
        dy_obs = merged[f"yobs_{t}"] - merged[f"yobs_{t}_clean"]
        dy_pred = merged[f"pred_h0_{t}"] - merged[f"pred_h0_{t}_clean"]
        dr = merged[f"res_h0_{t}"] - merged[f"res_h0_{t}_clean"]
        dr_cross = merged[f"res_cross_{t}"] - merged[f"res_cross_{t}_clean"]

        def _slice_stats(mask: pd.Series) -> dict[str, Any]:
            sub_dr = dr.loc[mask].dropna()
            sub_obs = dy_obs.loc[mask].dropna()
            sub_pred = dy_pred.loc[mask].dropna()
            sub_zc = merged.loc[mask, f"z_abs_h0_{t}_clean"].dropna()
            sub_zd = merged.loc[mask, f"z_abs_h0_{t}"].dropna()
            sub_drc = dr_cross.loc[mask].dropna()
            return {
                "n_valid": int(len(sub_dr)),
                "mean_abs_dy_obs_k": float(sub_obs.abs().mean()) if len(sub_obs) else None,
                "max_abs_dy_obs_k": float(sub_obs.abs().max()) if len(sub_obs) else None,
                "mean_abs_dy_pred_k": float(sub_pred.abs().mean()) if len(sub_pred) else None,
                "max_abs_dy_pred_k": float(sub_pred.abs().max()) if len(sub_pred) else None,
                "mean_signed_dr_k": float(sub_dr.mean()) if len(sub_dr) else None,
                "mean_abs_dr_k": float(sub_dr.abs().mean()) if len(sub_dr) else None,
                "max_abs_dr_k": float(sub_dr.abs().max()) if len(sub_dr) else None,
                "mean_abs_dr_cross_k": float(sub_drc.abs().mean()) if len(sub_drc) else None,
                "max_abs_dr_cross_k": float(sub_drc.abs().max()) if len(sub_drc) else None,
                "peak_z_clean": float(sub_zc.max()) if len(sub_zc) else None,
                "peak_z_dirty": float(sub_zd.max()) if len(sub_zd) else None,
            }

        # Signed autoregressive cancellation ratio on active steps where dy_obs != 0
        cancellation_ratio = None
        if t == affected:
            sub_m = merged.loc[active]
            nz = (sub_m[f"yobs_{t}"] - sub_m[f"yobs_{t}_clean"]).abs() > 1e-12
            if nz.any():
                d_obs_nz = (sub_m.loc[nz, f"yobs_{t}"] - sub_m.loc[nz, f"yobs_{t}_clean"]).to_numpy(dtype=float)
                d_pred_nz = (sub_m.loc[nz, f"pred_h0_{t}"] - sub_m.loc[nz, f"pred_h0_{t}_clean"]).to_numpy(dtype=float)
                valid_nz = np.isfinite(d_obs_nz) & np.isfinite(d_pred_nz)
                if valid_nz.any():
                    cancellation_ratio = float(np.median(d_pred_nz[valid_nz] / d_obs_nz[valid_nz]))

        per_target[t] = {
            "pre_event": _slice_stats(pre),
            "active": _slice_stats(active),
            "post_event": _slice_stats(post),
            "median_pred_over_obs_change_ratio": cancellation_ratio,
        }

    # Check target masking: during active event, how often is affected temp target NOT dominant in H0 max_z?
    active_df = merged.loc[active]
    dom_counts_clean = active_df["m0_dominant_target_clean"].value_counts().to_dict()
    dom_counts_dirty = active_df["m0_dominant_target"].value_counts().to_dict()
    masked_origins = None
    if is_temp_target:
        # Origins where affected target residual changed but another target has larger z_abs_h0
        d_aff = (active_df[f"res_h0_{affected}"] - active_df[f"res_h0_{affected}_clean"]).abs() > 1e-10
        not_dom = active_df["m0_dominant_target"] != affected
        masked_origins = int((d_aff & not_dom).sum())

    return {
        "fixture_id": str(fx_meta["fixture_id"]),
        "affected_sensor": affected,
        "transformation_type": str(fx_meta["transformation_type"]),
        "is_predicted_temperature_target": bool(is_temp_target),
        "start_step": start_step,
        "end_step": end_step,
        "active_origins": int(active.sum()),
        "dominant_target_active_clean": dom_counts_clean,
        "dominant_target_active_dirty": dom_counts_dirty,
        "affected_target_masked_by_other_origins": masked_origins,
        "per_target": per_target,
    }


def analyze_temporal_detection_for_fixture(
    clean_diag: pd.DataFrame,
    dirty_diag: pd.DataFrame,
    fx_meta: Mapping[str, Any],
    *,
    communication_interval_s: float = 300.0,
) -> dict[str, Any]:
    """Diagnostic E — Pre-event, active-event, post-event timing with censoring."""
    start_step = int(fx_meta["start_step"])
    end_step = int(fx_meta["end_step"])
    merged = dirty_diag.merge(
        clean_diag,
        on=["episode_id", "source_window_id", "origin_step_idx", "origin_s", "target_s"],
        suffixes=("", "_clean"),
        validate="1:1",
    )
    active = merged["origin_step_idx"].between(start_step, end_step, inclusive="left")
    pre = merged["origin_step_idx"] < start_step
    post = merged["origin_step_idx"] >= end_step

    methods = (
        ("M0_frozen_c09", "m0_alarm"),
        ("M1_channel_specific", "m1_alarm"),
        ("M2_omit_one_cross_pred", "m2_alarm"),
        ("M3_ewma_signed", "m3_alarm"),
        ("M4_cusum_two_sided", "m4_alarm"),
    )
    method_results: dict[str, Any] = {}
    for m_name, col in methods:
        pre_dirty = int(merged.loc[pre, col].sum())
        pre_clean = int(merged.loc[pre, f"{col}_clean"].sum())
        act_clean = int(merged.loc[active, f"{col}_clean"].sum())
        act_dirty = int(merged.loc[active, col].sum())
        act_inc = merged.loc[active, col] & (~merged.loc[active, f"{col}_clean"])
        post_inc = merged.loc[post, col] & (~merged.loc[post, f"{col}_clean"])
        act_inc_count = int(act_inc.sum())
        post_inc_count = int(post_inc.sum())

        first_any_step = None
        any_act_idx = merged.loc[active & merged[col], "origin_step_idx"]
        if len(any_act_idx):
            first_any_step = int(any_act_idx.iloc[0])

        first_inc_step = None
        ttd_s = None
        inc_idx = merged.loc[active & (merged[col] & ~merged[f"{col}_clean"]), "origin_step_idx"]
        if len(inc_idx):
            first_inc_step = int(inc_idx.iloc[0])
            ttd_s = float((first_inc_step - start_step) * communication_interval_s)

        method_results[m_name] = {
            "pre_event_clean_alarms": pre_clean,
            "pre_event_dirty_alarms": pre_dirty,
            "active_clean_alarms": act_clean,
            "active_dirty_alarms": act_dirty,
            "active_incremental_alarms": act_inc_count,
            "active_detected": bool(act_inc_count > 0),
            "post_event_incremental_alarms": post_inc_count,
            "first_active_alarm_step": first_any_step,
            "first_incremental_alarm_step": first_inc_step,
            "time_to_first_incremental_alarm_s": ttd_s,
            "latency_status": "DETECTED" if ttd_s is not None else "CENSORED_UNDETECTED",
            "max_consecutive_active_alarms": _max_consecutive_true(merged.loc[active, col].to_numpy(dtype=bool)),
            "max_consecutive_active_incremental": _max_consecutive_true(act_inc.to_numpy(dtype=bool)),
        }

    # M0 exclusion timing
    act_excl = int(merged.loc[active, "m0_excluded"].sum())
    post_excl = int(merged.loc[post, "m0_excluded"].sum())
    first_excl_step = None
    ex_idx = merged.loc[merged["m0_excluded"], "origin_step_idx"]
    if len(ex_idx):
        first_excl_step = int(ex_idx.iloc[0])

    # For isolated spike fixture, also record the actual corrupted step
    actual_corrupted_steps = None
    if fx_meta["transformation_type"] == "isolated_spike":
        diffs = np.zeros(len(merged), dtype=bool)
        for t in TARGETS:
            diffs |= (merged[f"yobs_{t}"] - merged[f"yobs_{t}_clean"]).abs().fillna(0.0).to_numpy(dtype=float) > 1e-12
        # For non-target spike (Mchw), check where predictions changed
        if not diffs.any():
            for t in TARGETS:
                diffs |= (merged[f"pred_h0_{t}"] - merged[f"pred_h0_{t}_clean"]).abs().fillna(0.0).to_numpy(dtype=float) > 1e-12
        actual_corrupted_steps = [int(s) for s in merged.loc[diffs, "origin_step_idx"].tolist()]

    return {
        "fixture_id": str(fx_meta["fixture_id"]),
        "affected_sensor": fx_meta["affected_sensor"],
        "transformation_type": str(fx_meta["transformation_type"]),
        "start_step": start_step,
        "end_step": end_step,
        "active_origins": int(active.sum()),
        "post_event_origins": int(post.sum()),
        "actual_impacted_origin_steps": actual_corrupted_steps,
        "m0_active_exclusions": act_excl,
        "m0_post_event_exclusions": post_excl,
        "m0_first_exclusion_step": first_excl_step,
        "m0_exclusion_only_after_event": bool(act_excl == 0 and post_excl > 0),
        "methods": method_results,
    }
