"""Checkpoint C07 — Full-channel Ridge/ARX training, validation, and diagnostics.

Trains the ``H0_full`` action-conditioned Ridge/ARX predictor strictly on the
frozen C05 ``train`` split (26 source windows / 52 trajectories / 14,820 rows
per target) and evaluates on ``tune`` (8 source windows / 16 trajectories /
4,560 rows per target).

NEVER opens ``calibration``, ``fresh_reserved``, historical reference, failed,
unpaired, or evaluator CSVs. Reuses:
- ``experiments/c05_split.py`` (frozen split contract)
- ``experiments/c05_support.py`` (``joint_reference`` multivariate support)
- ``experiments/c06_diagnostics.py`` (``load_verified_dev_frames``, ``build_persistence_predictions``)
- ``models/features.py`` (causal C05 feature builder & ``Preprocessor``)
- ``models/quality_fixtures.py`` (frozen dev-only sensor-quality fixtures)
- ``models/predictor.py`` (reusable ``RidgeActionPredictor`` interface)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import html
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import scipy
import sklearn
import yaml

from experiments import c05_split
from experiments.c05_support import joint_reference
from experiments.c06_diagnostics import (
    DEFAULT_C04_ROOT,
    DEFAULT_C04_VERIFY,
    build_persistence_predictions,
    compute_temporal_shift_summary,
    load_verified_dev_frames,
)
from models.features import SUBSETS, TARGETS, Episode, build_episode
from models.predictor import (
    CANDIDATE_ACTION_COL,
    CANDIDATE_ACTIONS_K,
    HYPOTHESIS_FULL,
    RESIDUAL_CONVENTION,
    SIGNED_ERROR_CONVENTION,
    PredictorConfig,
    RidgeActionPredictor,
    build_predictor_episode_predictions,
)
from models.quality_fixtures import (
    apply_quality_fixture,
    load_and_validate_quality_manifest,
)

ALPHA_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
REFERENCE_ALPHA = 10.0
PRIMARY_TARGET = "Tcw_returnPipe"
SELECTION_CRITERION = "minimum_source_window_balanced_tune_mae_k_on_Tcw_returnPipe"
TIE_BREAKER = "closest_abs_log10_distance_to_10.0_then_larger_alpha"

EXPECTED_PHYSICAL_SPLITS_SHA256 = "eda4a50c57ccfdf2174139d990fe7167f1ea84a08964027ef2d2a35eef98bd66"
EXPECTED_LOGICAL_SPLITS_SHA256 = "1f66d1d4d15a12d04f132982491c16e680535eaf2f7821345414d5451cc69201"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str | None:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True)
        return out.strip()
    except Exception:
        return None


def _write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return _sha256_file(path)


def _select_best_alpha(grid_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Deterministic predeclared alpha selection rule on Tcw_returnPipe window-balanced tune MAE."""
    if not grid_rows:
        raise ValueError("Empty alpha grid results")

    def sort_key(row: Mapping[str, Any]) -> tuple[float, float, float]:
        mae = float(row["tune_window_balanced"][PRIMARY_TARGET]["mae_k"])
        alpha = float(row["alpha"])
        return (mae, abs(math.log10(alpha) - math.log10(REFERENCE_ALPHA)), -alpha)

    winner = min(grid_rows, key=sort_key)
    return dict(winner)


def _compute_error_stats(errors: np.ndarray, total_rows: int) -> dict[str, Any]:
    """Compute error summary using signed error convention: error_k = y_pred - y_true."""
    available = int(errors.size)
    unavailable = int(total_rows - available)
    rate = float(available / total_rows) if total_rows > 0 else 0.0
    if available == 0:
        return {
            "total_rows": int(total_rows),
            "available_rows": 0,
            "unavailable_rows": unavailable,
            "availability_rate": rate,
            "mae_k": None,
            "rmse_k": None,
            "mean_signed_error_k": None,
            "mean_residual_k": None,
            "median_abs_error_k": None,
            "p95_abs_error_k": None,
            "max_abs_error_k": None,
        }
    abs_err = np.abs(errors)
    mean_signed = float(errors.mean())
    return {
        "total_rows": int(total_rows),
        "available_rows": available,
        "unavailable_rows": unavailable,
        "availability_rate": rate,
        "mae_k": float(abs_err.mean()),
        "rmse_k": float(np.sqrt(np.mean(errors ** 2))),
        "mean_signed_error_k": mean_signed,
        "mean_residual_k": float(-mean_signed),
        "median_abs_error_k": float(np.median(abs_err)),
        "p95_abs_error_k": float(np.quantile(abs_err, 0.95)),
        "max_abs_error_k": float(abs_err.max()),
    }


def _summarize_target_df(df: pd.DataFrame) -> dict[str, Any]:
    """Row-weighted and source-window-balanced metrics for a single target slice."""
    total_rows = len(df)
    avail = df[df["available"]]
    errs = avail["error_k"].to_numpy(dtype=float)
    row_weighted = _compute_error_stats(errs, total_rows)

    win_maes: list[float] = []
    win_rmses: list[float] = []
    win_signed: list[float] = []
    win_medians: list[float] = []
    win_p95s: list[float] = []
    win_maxabs: list[float] = []
    for _, wdf in df.groupby("source_window_id", sort=True):
        w_errs = wdf[wdf["available"]]["error_k"].to_numpy(dtype=float)
        if w_errs.size > 0:
            w_abs = np.abs(w_errs)
            win_maes.append(float(w_abs.mean()))
            win_rmses.append(float(np.sqrt(np.mean(w_errs ** 2))))
            win_signed.append(float(w_errs.mean()))
            win_medians.append(float(np.median(w_abs)))
            win_p95s.append(float(np.quantile(w_abs, 0.95)))
            win_maxabs.append(float(w_abs.max()))
    window_balanced = {
        "source_window_count_total": int(df["source_window_id"].nunique()) if total_rows else 0,
        "source_window_count_with_available": len(win_maes),
        "mae_k": float(np.mean(win_maes)) if win_maes else None,
        "rmse_k": float(np.mean(win_rmses)) if win_rmses else None,
        "mean_signed_error_k": float(np.mean(win_signed)) if win_signed else None,
        "mean_residual_k": float(-np.mean(win_signed)) if win_signed else None,
        "median_abs_error_k": float(np.mean(win_medians)) if win_medians else None,
        "p95_abs_error_k": float(np.mean(win_p95s)) if win_p95s else None,
        "max_abs_error_k": float(np.mean(win_maxabs)) if win_maxabs else None,
        "worst_window_max_abs_error_k": float(np.max(win_maxabs)) if win_maxabs else None,
    }
    return {
        "episode_count": int(df["episode_id"].nunique()) if total_rows else 0,
        "distinct_source_windows": int(df["source_window_id"].nunique()) if total_rows else 0,
        "row_weighted": row_weighted,
        "source_window_balanced": window_balanced,
    }


def _summarize_model_df(pred_df: pd.DataFrame) -> dict[str, Any]:
    by_target = {t: _summarize_target_df(pred_df[pred_df["target"] == t]) for t in TARGETS}
    return {
        "total_rows_per_target": int(len(pred_df) // len(TARGETS)) if not pred_df.empty else 0,
        "episode_count": int(pred_df["episode_id"].nunique()) if not pred_df.empty else 0,
        "distinct_source_windows": int(pred_df["source_window_id"].nunique()) if not pred_df.empty else 0,
        "by_target": by_target,
    }


def _paired_comparison_vs_persistence(
    model_df: pd.DataFrame,
    persist_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compare model vs persistence strictly on identical available (episode_id, origin_s, target_s, target) rows."""
    key = ["episode_id", "origin_s", "target_s", "target"]
    merged = model_df[key + ["source_window_id", "error_k", "available"]].merge(
        persist_df[key + ["error_k", "available"]],
        on=key,
        suffixes=("_model", "_persist"),
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != len(model_df) or len(merged) != len(persist_df):
        raise ValueError("Paired model/persistence frame alignment mismatch")

    out: dict[str, Any] = {}
    for target in TARGETS:
        sub = merged[merged["target"] == target]
        both = sub[sub["available_model"] & sub["available_persist"]]
        m_err = both["error_k_model"].to_numpy(dtype=float)
        p_err = both["error_k_persist"].to_numpy(dtype=float)
        m_stats = _compute_error_stats(m_err, len(sub))
        p_stats = _compute_error_stats(p_err, len(sub))
        if p_stats["mae_k"] is None or p_stats["mae_k"] == 0.0:
            rel_status = "UNAVAILABLE"
            rel_red = None
            mae_ratio = None
        else:
            rel_status = "AVAILABLE"
            rel_red = float((p_stats["mae_k"] - m_stats["mae_k"]) / p_stats["mae_k"])
            mae_ratio = float(m_stats["mae_k"] / p_stats["mae_k"])

        # Source-window-balanced paired relative reduction
        w_m_maes, w_p_maes = [], []
        for _, wdf in both.groupby("source_window_id", sort=True):
            if len(wdf):
                w_m_maes.append(float(np.abs(wdf["error_k_model"]).mean()))
                w_p_maes.append(float(np.abs(wdf["error_k_persist"]).mean()))
        wb_m = float(np.mean(w_m_maes)) if w_m_maes else None
        wb_p = float(np.mean(w_p_maes)) if w_p_maes else None
        wb_rel_red = float((wb_p - wb_m) / wb_p) if (wb_p is not None and wb_p > 0.0 and wb_m is not None) else None

        out[target] = {
            "paired_available_rows": int(len(both)),
            "total_rows": int(len(sub)),
            "model_only_available_rows": int((sub["available_model"] & ~sub["available_persist"]).sum()),
            "persist_only_available_rows": int((~sub["available_model"] & sub["available_persist"]).sum()),
            "model_mae_k": m_stats["mae_k"],
            "persistence_mae_k": p_stats["mae_k"],
            "delta_mae_k_model_minus_persist": (
                float(m_stats["mae_k"] - p_stats["mae_k"])
                if (m_stats["mae_k"] is not None and p_stats["mae_k"] is not None)
                else None
            ),
            "mae_ratio_model_over_persist": mae_ratio,
            "relative_mae_reduction_status": rel_status,
            "relative_mae_reduction": rel_red,
            "window_balanced_model_mae_k": wb_m,
            "window_balanced_persistence_mae_k": wb_p,
            "window_balanced_relative_mae_reduction": wb_rel_red,
            "model_rmse_k": m_stats["rmse_k"],
            "persistence_rmse_k": p_stats["rmse_k"],
        }
    return out


def compute_row_level_support(
    train_episodes: Sequence[Episode],
    tune_episodes: Sequence[Episode],
    preprocessor,
    *,
    candidates_k: Sequence[float] = CANDIDATE_ACTIONS_K,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reuse C05 ``joint_reference`` strictly on ``train`` reference data for row-level tune support.

    Never reads calibration observations.
    """
    phys_cols = [
        c
        for c in preprocessor.center.index
        if not c.endswith(("_valid", "_missing")) and c != CANDIDATE_ACTION_COL
    ]
    x_tr = np.vstack([preprocessor.transform(b.x)[phys_cols].to_numpy(dtype=float) for b in train_episodes])
    valid_tr = np.concatenate([b.x[phys_cols].notna().all(axis=1).to_numpy(dtype=bool) for b in train_episodes])
    actions_tr = np.concatenate([b.x[CANDIDATE_ACTION_COL].to_numpy(dtype=float) for b in train_episodes])
    win_tr = np.concatenate([np.repeat(b.window, len(b.x)) for b in train_episodes])

    # Build reference index per unique action seen in train or candidate menu.
    all_actions = sorted(set(actions_tr.tolist()) | set(float(c) for c in candidates_k))
    ref_models: dict[float, dict[str, Any]] = {}
    for act in all_actions:
        ref_mask = valid_tr & (actions_tr == act)
        n_rows = int(ref_mask.sum())
        sources = sorted(set(win_tr[ref_mask].tolist()))
        if n_rows == 0:
            ref_models[act] = {
                "status": "NO_TRAINING_SAMPLES",
                "training_rows": 0,
                "training_windows": 0,
                "radius": None,
                "tree": None,
                "lower": None,
                "upper": None,
            }
            continue
        tree, radius = joint_reference(x_tr[ref_mask], win_tr[ref_mask])
        lower = x_tr[ref_mask].min(axis=0)
        upper = x_tr[ref_mask].max(axis=0)
        if tree is None or radius is None:
            status = "INSUFFICIENT_SOURCE_WINDOWS"
        else:
            status = "AVAILABLE"
        ref_models[act] = {
            "status": status,
            "training_rows": n_rows,
            "training_windows": len(sources),
            "radius": radius,
            "tree": tree,
            "lower": lower,
            "upper": upper,
        }

    def _eval_points(points: np.ndarray, valid_mask: np.ndarray, act: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        n = len(points)
        in_range = np.zeros(n, dtype=bool)
        in_joint = np.zeros(n, dtype=bool)
        supported = np.zeros(n, dtype=bool)
        ref = ref_models.get(float(act))
        if ref is None:
            return in_range, in_joint, supported, "UNSEEN_ACTION_NO_REFERENCE"
        if ref["status"] != "AVAILABLE":
            if ref["lower"] is not None:
                outside = (points < ref["lower"]) | (points > ref["upper"])
                in_range = valid_mask & (~outside.any(axis=1))
            return in_range, in_joint, supported, str(ref["status"])
        idx = np.flatnonzero(valid_mask)
        if idx.size > 0:
            pts = points[idx]
            outside = (pts < ref["lower"]) | (pts > ref["upper"])
            rng_ok = ~outside.any(axis=1)
            jnt_ok = ref["tree"].query(pts)[0] <= ref["radius"]
            in_range[idx] = rng_ok
            in_joint[idx] = jnt_ok
            supported[idx] = rng_ok & jnt_ok
        return in_range, in_joint, supported, "AVAILABLE"

    low_k, high_k = float(candidates_k[0]), float(candidates_k[1])
    rows: list[dict[str, Any]] = []
    for ep in tune_episodes:
        pts = preprocessor.transform(ep.x)[phys_cols].to_numpy(dtype=float)
        valid_ep = ep.x[phys_cols].notna().all(axis=1).to_numpy(dtype=bool)
        acts_ep = ep.x[CANDIDATE_ACTION_COL].to_numpy(dtype=float)
        origins = ep.x.index.to_numpy(dtype=float)
        targets_s = ep.y.index.to_numpy(dtype=float)

        low_rng, low_jnt, low_sup, low_reason = _eval_points(pts, valid_ep, low_k)
        high_rng, high_jnt, high_sup, high_reason = _eval_points(pts, valid_ep, high_k)

        logged_rng = np.zeros(len(ep.x), dtype=bool)
        logged_jnt = np.zeros(len(ep.x), dtype=bool)
        logged_sup = np.zeros(len(ep.x), dtype=bool)
        logged_reasons = [""] * len(ep.x)
        for act in sorted(set(acts_ep.tolist())):
            m = acts_ep == act
            r_ok, j_ok, s_ok, rsn = _eval_points(pts[m], valid_ep[m], act)
            logged_rng[m] = r_ok
            logged_jnt[m] = j_ok
            logged_sup[m] = s_ok
            for idx_i in np.flatnonzero(m):
                logged_reasons[idx_i] = rsn

        for i in range(len(ep.x)):
            rows.append(
                {
                    "episode_id": ep.episode_id,
                    "source_window_id": ep.window,
                    "origin_s": float(origins[i]),
                    "target_s": float(targets_s[i]),
                    "logged_action_k": float(acts_ep[i]),
                    "history_all_valid": bool(valid_ep[i]),
                    "logged_in_range": bool(logged_rng[i]),
                    "logged_in_joint": bool(logged_jnt[i]),
                    "logged_supported": bool(logged_sup[i]),
                    "logged_support_reason": logged_reasons[i],
                    "cand_low_in_range": bool(low_rng[i]),
                    "cand_low_in_joint": bool(low_jnt[i]),
                    "cand_low_supported": bool(low_sup[i]),
                    "cand_low_reason": low_reason,
                    "cand_high_in_range": bool(high_rng[i]),
                    "cand_high_in_joint": bool(high_jnt[i]),
                    "cand_high_supported": bool(high_sup[i]),
                    "cand_high_reason": high_reason,
                    "common_candidate_supported": bool(low_sup[i] and high_sup[i]),
                }
            )

    sup_df = pd.DataFrame.from_records(rows)
    n_tot = len(sup_df)
    low_c = int(sup_df["cand_low_supported"].sum())
    high_c = int(sup_df["cand_high_supported"].sum())
    both_c = int(sup_df["common_candidate_supported"].sum())
    only_one = int((sup_df["cand_low_supported"] ^ sup_df["cand_high_supported"]).sum())
    neither = int((~sup_df["cand_low_supported"] & ~sup_df["cand_high_supported"]).sum())
    logged_c = int(sup_df["logged_supported"].sum())

    summary = {
        "methodology": "c05_support.joint_reference (leave-one-source-window-out 95th-pct radius + marginal range)",
        "subset": HYPOTHESIS_FULL,
        "physical_feature_count": len(phys_cols),
        "physical_feature_names": phys_cols,
        "reference_split": "train_only",
        "calibration_files_opened": 0,
        "tune_total_origins": n_tot,
        "tune_distinct_source_windows": int(sup_df["source_window_id"].nunique()),
        "logged_action_support": {
            "supported_rows": logged_c,
            "unsupported_rows": int(n_tot - logged_c),
            "support_rate": float(logged_c / n_tot) if n_tot else 0.0,
            "distinct_supported_source_windows": int(sup_df[sup_df["logged_supported"]]["source_window_id"].nunique()),
            "marginal_in_range_rows": int(sup_df["logged_in_range"].sum()),
            "joint_within_radius_rows": int(sup_df["logged_in_joint"].sum()),
        },
        "candidate_action_support_all_tune_origins": {
            f"{low_k:.2f}K": {
                "training_rows": int(ref_models[low_k]["training_rows"]),
                "training_windows": int(ref_models[low_k]["training_windows"]),
                "radius": ref_models[low_k]["radius"],
                "reference_status": ref_models[low_k]["status"],
                "supported_rows": low_c,
                "unsupported_rows": int(n_tot - low_c),
                "support_rate": float(low_c / n_tot) if n_tot else 0.0,
                "marginal_in_range_rows": int(sup_df["cand_low_in_range"].sum()),
                "distinct_supported_source_windows": int(sup_df[sup_df["cand_low_supported"]]["source_window_id"].nunique()),
            },
            f"{high_k:.2f}K": {
                "training_rows": int(ref_models[high_k]["training_rows"]),
                "training_windows": int(ref_models[high_k]["training_windows"]),
                "radius": ref_models[high_k]["radius"],
                "reference_status": ref_models[high_k]["status"],
                "supported_rows": high_c,
                "unsupported_rows": int(n_tot - high_c),
                "support_rate": float(high_c / n_tot) if n_tot else 0.0,
                "marginal_in_range_rows": int(sup_df["cand_high_in_range"].sum()),
                "distinct_supported_source_windows": int(sup_df[sup_df["cand_high_supported"]]["source_window_id"].nunique()),
            },
            "common_both_candidates_supported_rows": both_c,
            "common_both_candidates_support_rate": float(both_c / n_tot) if n_tot else 0.0,
            "common_both_distinct_source_windows": int(
                sup_df[sup_df["common_candidate_supported"]]["source_window_id"].nunique()
            ),
            "only_one_candidate_supported_rows": only_one,
            "neither_candidate_supported_rows": neither,
        },
        "logged_action_breakdown_by_value": {
            f"{act:.2f}K": {
                "logged_tune_rows": int((sup_df["logged_action_k"] == act).sum()),
                "supported_rows": int(((sup_df["logged_action_k"] == act) & sup_df["logged_supported"]).sum()),
                "training_rows": int(ref_models[act]["training_rows"]),
                "training_windows": int(ref_models[act]["training_windows"]),
                "reference_status": ref_models[act]["status"],
            }
            for act in sorted(set(sup_df["logged_action_k"].tolist()))
        },
        "reference_status_by_candidate": {
            f"{c:.2f}K": ref_models[c]["status"] for c in candidates_k
        },
    }
    return sup_df, summary


def _fixture_category(spec) -> str:
    if spec.transformation_type == "clean":
        return "clean"
    if spec.reliability_role == "benign_ambient_quality":
        return "benign_ambient_quality"
    if spec.transformation_type == "missing_observation":
        return "observable_missingness"
    if spec.transformation_type == "invalid_quality_flag":
        return "observable_invalidity"
    return "silent_corruption"


def _evaluate_quality_fixtures(
    predictor: RidgeActionPredictor,
    clean_frames: Mapping[str, pd.DataFrame],
    specs: Mapping[str, Mapping[str, Any]],
    manifest_path: Path,
) -> dict[str, Any]:
    """Evaluate selected model on C06 dev-only fixtures (clean vs degraded on paired origins)."""
    fix_report = load_and_validate_quality_manifest(manifest_path)
    per_fixture: list[dict[str, Any]] = []
    agg_clean_parts: list[pd.DataFrame] = []
    agg_deg_parts: list[pd.DataFrame] = []

    for fix_spec in fix_report["fixtures"]:
        eid = fix_spec.source_episode_id
        clean_df = clean_frames[eid]
        ep_spec = specs[eid]
        corrupted_df, _ = apply_quality_fixture(clean_df, fix_spec)

        clean_pred = build_predictor_episode_predictions(
            predictor, clean_df, clean_df, ep_spec, model_name="ridge_arx_H0_full"
        )
        deg_pred = build_predictor_episode_predictions(
            predictor, corrupted_df, clean_df, ep_spec, model_name="ridge_arx_H0_full"
        )

        # Determine affected origin rows strictly from whether observable runtime columns changed
        row_changed = np.zeros(len(clean_df), dtype=bool)
        for col in [c for c in clean_df.columns if c in corrupted_df.columns]:
            if col.endswith("_valid"):
                continue
            if pd.api.types.is_numeric_dtype(clean_df[col]) and pd.api.types.is_numeric_dtype(corrupted_df[col]):
                a = pd.to_numeric(clean_df[col], errors="coerce").to_numpy(dtype=float)
                b = pd.to_numeric(corrupted_df[col], errors="coerce").to_numpy(dtype=float)
                row_changed |= ~np.isclose(a, b, rtol=0.0, atol=0.0, equal_nan=True)
        for ch in [c for c in corrupted_df.columns if c.endswith("_valid")]:
            vals = corrupted_df[ch].to_numpy()
            if ch in clean_df.columns:
                row_changed |= (vals != clean_df[ch].to_numpy())
            else:
                row_changed |= (vals != 1)

        # Origin t uses observations t, t-1, t-2 (steps i, i+1, i+2 for origin index i=0..284)
        origin_affected = np.array(
            [bool(row_changed[i : i + 3].any()) for i in range(len(clean_df) - 3)],
            dtype=bool,
        )
        clean_pred = clean_pred.copy()
        deg_pred = deg_pred.copy()
        clean_pred["fixture_id"] = fix_spec.fixture_id
        deg_pred["fixture_id"] = fix_spec.fixture_id
        clean_pred["origin_affected"] = np.tile(origin_affected, len(TARGETS))
        deg_pred["origin_affected"] = np.tile(origin_affected, len(TARGETS))

        agg_clean_parts.append(clean_pred)
        agg_deg_parts.append(deg_pred)

        by_target: dict[str, Any] = {}
        for target in TARGETS:
            c_sub = clean_pred[clean_pred["target"] == target]
            d_sub = deg_pred[deg_pred["target"] == target]
            both = c_sub["available"].to_numpy() & d_sub["available"].to_numpy()
            c_err = c_sub["error_k"].to_numpy(dtype=float)[both]
            d_err = d_sub["error_k"].to_numpy(dtype=float)[both]
            c_stats = _compute_error_stats(c_err, len(c_sub))
            d_stats = _compute_error_stats(d_err, len(d_sub))
            by_target[target] = {
                "clean_mae_k": c_stats["mae_k"],
                "degraded_mae_k": d_stats["mae_k"],
                "delta_mae_k": (d_stats["mae_k"] - c_stats["mae_k"]) if (c_stats["mae_k"] is not None and d_stats["mae_k"] is not None) else None,
                "clean_rmse_k": c_stats["rmse_k"],
                "degraded_rmse_k": d_stats["rmse_k"],
                "delta_rmse_k": (d_stats["rmse_k"] - c_stats["rmse_k"]) if (c_stats["rmse_k"] is not None and d_stats["rmse_k"] is not None) else None,
                "clean_available_rows": int(c_sub["available"].sum()),
                "degraded_available_rows": int(d_sub["available"].sum()),
                "clean_unavailable_rows": int((~c_sub["available"]).sum()),
                "degraded_unavailable_rows": int((~d_sub["available"]).sum()),
                "degraded_history_all_valid_rows": int(d_sub["history_all_valid"].sum()),
                "degraded_imputed_history_rows": int((~d_sub["history_all_valid"]).sum()),
            }

        per_fixture.append(
            {
                "fixture_id": fix_spec.fixture_id,
                "source_episode_id": eid,
                "source_window_id": fix_spec.source_window_id,
                "split": fix_spec.split,
                "schedule_mode": fix_spec.schedule_mode,
                "reliability_role": fix_spec.reliability_role,
                "diagnostic_category": _fixture_category(fix_spec),
                "transformation_type": fix_spec.transformation_type,
                "affected_sensor": fix_spec.affected_sensor,
                "affected_origin_rows": int(origin_affected.sum()),
                "unaffected_origin_rows": int((~origin_affected).sum()),
                "total_origin_rows": int(len(origin_affected)),
                "by_target": by_target,
            }
        )

    agg_clean = pd.concat(agg_clean_parts, ignore_index=True)
    agg_deg = pd.concat(agg_deg_parts, ignore_index=True)
    overall_by_target: dict[str, Any] = {}
    for target in TARGETS:
        c_sub = agg_clean[agg_clean["target"] == target]
        d_sub = agg_deg[agg_deg["target"] == target]
        c_s = _compute_error_stats(c_sub[c_sub["available"]]["error_k"].to_numpy(dtype=float), len(c_sub))
        d_s = _compute_error_stats(d_sub[d_sub["available"]]["error_k"].to_numpy(dtype=float), len(d_sub))
        overall_by_target[target] = {
            "clean_mae_k": c_s["mae_k"],
            "degraded_mae_k": d_s["mae_k"],
            "delta_mae_k": float(d_s["mae_k"] - c_s["mae_k"]),
            "clean_rmse_k": c_s["rmse_k"],
            "degraded_rmse_k": d_s["rmse_k"],
            "delta_rmse_k": float(d_s["rmse_k"] - c_s["rmse_k"]),
            "clean_available_rows": c_s["available_rows"],
            "degraded_available_rows": d_s["available_rows"],
            "degraded_imputed_history_rows": int((~d_sub["history_all_valid"]).sum()),
        }

    return {
        "note": (
            "Exploratory robustness diagnostics on 10 frozen C06 dev-only fixtures applied strictly "
            "to deep copies of clean train/tune frames. Clean reference targets are immutable. "
            "Not a representative failure distribution and not independent calibration evidence."
        ),
        "manifest_path": str(manifest_path.as_posix()),
        "manifest_sha256": _sha256_file(manifest_path),
        "fixture_count": len(per_fixture),
        "distinct_source_windows": int(agg_clean["source_window_id"].nunique()),
        "overall_by_target": overall_by_target,
        "per_fixture": per_fixture,
    }


# ---------------------------------------------------------------------------
# Pure-Python deterministic SVG chart generators (no matplotlib dependency)
# ---------------------------------------------------------------------------

def _svg_wrap(title: str, subtitle: str, width: int, height: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Helvetica, Arial, sans-serif">\n'
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>\n'
        f'<text x="{width/2:.1f}" y="26" text-anchor="middle" font-size="16" font-weight="bold" fill="#111827">{html.escape(title)}</text>\n'
        f'<text x="{width/2:.1f}" y="44" text-anchor="middle" font-size="11" fill="#4b5563">{html.escape(subtitle)}</text>\n'
        f'{body}\n'
        f'</svg>\n'
    )


def _svg_grouped_bars(
    path: Path,
    title: str,
    subtitle: str,
    categories: Sequence[str],
    series: Sequence[tuple[str, str, Sequence[float]]],
    y_label: str,
) -> None:
    w, h = 760, 420
    ml, mr, mt, mb = 78, 30, 68, 72
    pw, ph = w - ml - mr, h - mt - mb
    vals = [float(v) for _, _, vs in series for v in vs]
    ymax = max(vals) * 1.15 if vals and max(vals) > 0 else 1.0
    parts: list[str] = []
    # Axes & grid
    for k in range(6):
        yv = ymax * k / 5
        py = mt + ph - ph * (yv / ymax)
        parts.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml+pw}" y2="{py:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'<text x="{ml-8}" y="{py+4:.1f}" text-anchor="end" font-size="10" fill="#374151">{yv:.3f}</text>')
    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#111827" stroke-width="1.2"/>')
    parts.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#111827" stroke-width="1.2"/>')
    parts.append(
        f'<text x="20" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="11" fill="#111827" '
        f'transform="rotate(-90 20 {mt+ph/2:.1f})">{html.escape(y_label)}</text>'
    )
    n_cat = len(categories)
    n_ser = len(series)
    gw = pw / max(n_cat, 1)
    bw = min(44.0, (gw * 0.72) / max(n_ser, 1))
    for i, cat in enumerate(categories):
        gx = ml + i * gw + gw / 2
        total_bw = bw * n_ser
        for j, (name, color, vs) in enumerate(series):
            val = float(vs[i])
            bh = ph * (val / ymax) if ymax > 0 else 0.0
            bx = gx - total_bw / 2 + j * bw
            by = mt + ph - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw-2:.1f}" height="{bh:.1f}" fill="{color}"/>')
            parts.append(f'<text x="{bx+(bw-2)/2:.1f}" y="{by-4:.1f}" text-anchor="middle" font-size="9" fill="#111827">{val:.3f}</text>')
        parts.append(f'<text x="{gx:.1f}" y="{mt+ph+18}" text-anchor="middle" font-size="10" fill="#111827">{html.escape(cat)}</text>')
    # Legend
    lx = ml
    for name, color, _ in series:
        parts.append(f'<rect x="{lx}" y="{h-26}" width="12" height="12" fill="{color}"/>')
        parts.append(f'<text x="{lx+17}" y="{h-16}" font-size="10" fill="#111827">{html.escape(name)}</text>')
        lx += max(120, len(name) * 7 + 34)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_svg_wrap(title, subtitle, w, h, "\n".join(parts)), encoding="utf-8")


def _svg_line_log_x(
    path: Path,
    title: str,
    subtitle: str,
    alphas: Sequence[float],
    series: Sequence[tuple[str, str, Sequence[float]]],
    y_label: str,
    selected_alpha: float,
) -> None:
    w, h = 760, 420
    ml, mr, mt, mb = 78, 30, 68, 72
    pw, ph = w - ml - mr, h - mt - mb
    xs = [math.log10(float(a)) for a in alphas]
    xmin, xmax = min(xs), max(xs)
    vals = [float(v) for _, _, vs in series for v in vs]
    ymin, ymax = max(0.0, min(vals) * 0.9), max(vals) * 1.12
    parts: list[str] = []
    for k in range(6):
        yv = ymin + (ymax - ymin) * k / 5
        py = mt + ph - ph * ((yv - ymin) / max(ymax - ymin, 1e-12))
        parts.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml+pw}" y2="{py:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'<text x="{ml-8}" y="{py+4:.1f}" text-anchor="end" font-size="10" fill="#374151">{yv:.3f}</text>')
    sx = ml + pw * ((math.log10(selected_alpha) - xmin) / max(xmax - xmin, 1e-12))
    parts.append(f'<line x1="{sx:.1f}" y1="{mt}" x2="{sx:.1f}" y2="{mt+ph}" stroke="#6b7280" stroke-dasharray="4,4" stroke-width="1.2"/>')
    parts.append(f'<text x="{sx:.1f}" y="{mt-6}" text-anchor="middle" font-size="9" fill="#374151">selected={selected_alpha}</text>')
    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#111827" stroke-width="1.2"/>')
    parts.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#111827" stroke-width="1.2"/>')
    parts.append(
        f'<text x="20" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="11" fill="#111827" '
        f'transform="rotate(-90 20 {mt+ph/2:.1f})">{html.escape(y_label)}</text>'
    )
    for xval, a in zip(xs, alphas):
        px = ml + pw * ((xval - xmin) / max(xmax - xmin, 1e-12))
        parts.append(f'<text x="{px:.1f}" y="{mt+ph+18}" text-anchor="middle" font-size="10" fill="#111827">{a:g}</text>')
    parts.append(f'<text x="{ml+pw/2:.1f}" y="{mt+ph+38}" text-anchor="middle" font-size="11" fill="#111827">Ridge alpha (log10 scale)</text>')
    for name, color, vs in series:
        pts_str = []
        for xval, v in zip(xs, vs):
            px = ml + pw * ((xval - xmin) / max(xmax - xmin, 1e-12))
            py = mt + ph - ph * ((float(v) - ymin) / max(ymax - ymin, 1e-12))
            pts_str.append(f"{px:.1f},{py:.1f}")
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.5" fill="{color}"/>')
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(pts_str)}"/>')
    lx = ml
    for name, color, _ in series:
        parts.append(f'<rect x="{lx}" y="{h-22}" width="12" height="10" fill="{color}"/>')
        parts.append(f'<text x="{lx+16}" y="{h-13}" font-size="10" fill="#111827">{html.escape(name)}</text>')
        lx += max(125, len(name) * 7 + 30)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_svg_wrap(title, subtitle, w, h, "\n".join(parts)), encoding="utf-8")


def _svg_scatter(
    path: Path,
    title: str,
    subtitle: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    x_label: str,
    y_label: str,
) -> None:
    w, h = 640, 500
    ml, mr, mt, mb = 78, 30, 68, 62
    pw, ph = w - ml - mr, h - mt - mb
    # Deterministic subsample to keep SVG compact
    n = len(y_true)
    step = max(1, n // 1200)
    yt = y_true[::step]
    yp = y_pred[::step]
    lo = float(min(yt.min(), yp.min()))
    hi = float(max(yt.max(), yp.max()))
    pad = max((hi - lo) * 0.05, 0.05)
    lo, hi = lo - pad, hi + pad
    parts: list[str] = []
    for k in range(6):
        v = lo + (hi - lo) * k / 5
        px = ml + pw * ((v - lo) / (hi - lo))
        py = mt + ph - ph * ((v - lo) / (hi - lo))
        parts.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml+pw}" y2="{py:.1f}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{ml-8}" y="{py+4:.1f}" text-anchor="end" font-size="10" fill="#374151">{v:.2f}</text>')
        parts.append(f'<text x="{px:.1f}" y="{mt+ph+16}" text-anchor="middle" font-size="10" fill="#374151">{v:.2f}</text>')
    parts.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt}" stroke="#dc2626" stroke-dasharray="5,4" stroke-width="1.3"/>')
    for a, b in zip(yt, yp):
        px = ml + pw * ((float(a) - lo) / (hi - lo))
        py = mt + ph - ph * ((float(b) - lo) / (hi - lo))
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.8" fill="#2563eb" fill-opacity="0.38"/>')
    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#111827" stroke-width="1.2"/>')
    parts.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#111827" stroke-width="1.2"/>')
    parts.append(f'<text x="{ml+pw/2:.1f}" y="{h-16}" text-anchor="middle" font-size="11" fill="#111827">{html.escape(x_label)}</text>')
    parts.append(
        f'<text x="20" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="11" fill="#111827" '
        f'transform="rotate(-90 20 {mt+ph/2:.1f})">{html.escape(y_label)}</text>'
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_svg_wrap(title, subtitle, w, h, "\n".join(parts)), encoding="utf-8")


def _svg_histogram(
    path: Path,
    title: str,
    subtitle: str,
    values: np.ndarray,
    x_label: str,
    bins: int = 36,
) -> None:
    w, h = 720, 400
    ml, mr, mt, mb = 74, 30, 68, 62
    pw, ph = w - ml - mr, h - mt - mb
    counts, edges = np.histogram(values, bins=bins)
    cmax = int(counts.max()) if counts.size else 1
    bw = pw / max(len(counts), 1)
    parts: list[str] = []
    for k in range(5):
        cv = cmax * k / 4
        py = mt + ph - ph * (cv / max(cmax, 1))
        parts.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml+pw}" y2="{py:.1f}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{ml-8}" y="{py+4:.1f}" text-anchor="end" font-size="10" fill="#374151">{int(round(cv))}</text>')
    for i, c in enumerate(counts):
        bh = ph * (int(c) / max(cmax, 1))
        bx = ml + i * bw
        by = mt + ph - bh
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(bw-1,1):.1f}" height="{bh:.1f}" fill="#0f766e" fill-opacity="0.82"/>')
    # Zero line
    lo, hi = float(edges[0]), float(edges[-1])
    if lo < 0 < hi:
        zx = ml + pw * ((0.0 - lo) / (hi - lo))
        parts.append(f'<line x1="{zx:.1f}" y1="{mt}" x2="{zx:.1f}" y2="{mt+ph}" stroke="#dc2626" stroke-dasharray="4,4"/>')
    for k in range(6):
        xv = lo + (hi - lo) * k / 5
        px = ml + pw * k / 5
        parts.append(f'<text x="{px:.1f}" y="{mt+ph+16}" text-anchor="middle" font-size="10" fill="#374151">{xv:.2f}</text>')
    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#111827" stroke-width="1.2"/>')
    parts.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#111827" stroke-width="1.2"/>')
    parts.append(f'<text x="{ml+pw/2:.1f}" y="{h-16}" text-anchor="middle" font-size="11" fill="#111827">{html.escape(x_label)}</text>')
    parts.append(
        f'<text x="20" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="11" fill="#111827" '
        f'transform="rotate(-90 20 {mt+ph/2:.1f})">Row count</text>'
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_svg_wrap(title, subtitle, w, h, "\n".join(parts)), encoding="utf-8")


def _generate_figures(
    fig_dir: Path,
    selected_alpha: float,
    alpha_grid_rows: Sequence[Mapping[str, Any]],
    persist_tune_summary: Mapping[str, Any],
    ridge_tune_summary: Mapping[str, Any],
    ablation_tune_summary: Mapping[str, Any],
    ridge_tune_df: pd.DataFrame,
    persist_tune_df: pd.DataFrame,
    support_summary: Mapping[str, Any],
    robustness_summary: Mapping[str, Any],
    temporal_shift: Mapping[str, Any],
) -> list[str]:
    created: list[str] = []
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Persistence vs Ridge tuning MAE
    p1 = fig_dir / "01_persistence_vs_ridge_tuning_mae.svg"
    _svg_grouped_bars(
        p1,
        "Tuning MAE: Persistence vs Full-Channel Ridge/ARX (H0_full)",
        f"Development tune split (8 source windows, 16 trajectories, 4,560 rows/target); alpha={selected_alpha:g}",
        list(TARGETS),
        [
            ("Persistence (lag0)", "#64748b", [persist_tune_summary["by_target"][t]["row_weighted"]["mae_k"] for t in TARGETS]),
            ("Ridge/ARX H0_full", "#2563eb", [ridge_tune_summary["by_target"][t]["row_weighted"]["mae_k"] for t in TARGETS]),
        ],
        "Row-weighted MAE (K)",
    )
    created.append(p1.name)

    # 2. Candidate-action ablation comparison
    p2 = fig_dir / "02_action_ablation_tuning_mae.svg"
    _svg_grouped_bars(
        p2,
        "Action-Feature Ablation on Tuning Split (Row-Weighted MAE)",
        f"Matched alpha={selected_alpha:g} and training-only preprocessing",
        list(TARGETS),
        [
            ("With candidate_k", "#2563eb", [ridge_tune_summary["by_target"][t]["row_weighted"]["mae_k"] for t in TARGETS]),
            ("Without candidate_k", "#ea580c", [ablation_tune_summary["by_target"][t]["row_weighted"]["mae_k"] for t in TARGETS]),
        ],
        "Row-weighted MAE (K)",
    )
    created.append(p2.name)

    # 3. Ridge alpha sensitivity
    p3 = fig_dir / "03_alpha_sensitivity_tuning_mae.svg"
    _svg_line_log_x(
        p3,
        "Ridge Regularization Sensitivity (Window-Balanced Tune MAE)",
        "Predeclared alpha grid; primary selection criterion: Tcw_returnPipe window-balanced tune MAE",
        [float(r["alpha"]) for r in alpha_grid_rows],
        [
            ("Tcw_returnPipe", "#2563eb", [r["tune_window_balanced"]["Tcw_returnPipe"]["mae_k"] for r in alpha_grid_rows]),
            ("Tcw_supply", "#0f766e", [r["tune_window_balanced"]["Tcw_supply"]["mae_k"] for r in alpha_grid_rows]),
            ("Tchw_supply", "#d97706", [r["tune_window_balanced"]["Tchw_supply"]["mae_k"] for r in alpha_grid_rows]),
        ],
        "Window-balanced MAE (K)",
        selected_alpha=selected_alpha,
    )
    created.append(p3.name)

    # 4. Predicted vs actual (primary target Tcw_returnPipe on tune)
    p4 = fig_dir / "04_predicted_vs_actual_tune.svg"
    t_df = ridge_tune_df[(ridge_tune_df["target"] == PRIMARY_TARGET) & ridge_tune_df["available"]]
    _svg_scatter(
        p4,
        f"Predicted vs Actual — {PRIMARY_TARGET} (Tune Split)",
        f"alpha={selected_alpha:g}; deterministic stride subsample up to 1,200 points; red dashed = y=x",
        t_df["y_true"].to_numpy(dtype=float),
        t_df["y_pred"].to_numpy(dtype=float),
        "Observed clean target (K)",
        "Predicted target (K)",
    )
    created.append(p4.name)

    # 5. Residual distribution (y_true - y_pred)
    p5 = fig_dir / "05_residual_distributions_tune.svg"
    _svg_histogram(
        p5,
        f"Residual Distribution — {PRIMARY_TARGET} (Tune Split)",
        "Convention: residual_k = observed_clean_target - prediction (K)",
        t_df["residual_k"].to_numpy(dtype=float),
        "Residual (K)",
    )
    created.append(p5.name)

    # 6. Performance by source window (tune, primary target)
    p6 = fig_dir / "06_performance_by_source_window_tune.svg"
    p_tdf = persist_tune_df[persist_tune_df["target"] == PRIMARY_TARGET]
    wins = sorted(t_df["source_window_id"].unique().tolist())
    r_win = [float(t_df[t_df["source_window_id"] == w]["abs_error_k"].mean()) for w in wins]
    p_win = [float(np.abs(p_tdf[p_tdf["source_window_id"] == w]["error_k"]).mean()) for w in wins]
    short_wins = [w.replace("exp_", "") for w in wins]
    _svg_grouped_bars(
        p6,
        f"Per-Window Tuning MAE — {PRIMARY_TARGET}",
        "All 8 tuning source windows (2 trajectories / 570 rows each)",
        short_wins,
        [("Persistence", "#64748b", p_win), ("Ridge H0_full", "#2563eb", r_win)],
        "MAE (K)",
    )
    created.append(p6.name)

    # 7. Candidate-action support rates (tune)
    p7 = fig_dir / "07_candidate_action_support_rates_tune.svg"
    cs = support_summary["candidate_action_support_all_tune_origins"]
    _svg_grouped_bars(
        p7,
        "Action-Conditional Support Rates on Tune Origins (C05 Method)",
        "Training-only reference (26 source windows); severe temporal shift limits support",
        ["Logged", "285.95K", "286.15K", "Both"],
        [
            (
                "Support rate (%)",
                "#7c3aed",
                [
                    100.0 * support_summary["logged_action_support"]["support_rate"],
                    100.0 * cs["285.95K"]["support_rate"],
                    100.0 * cs["286.15K"]["support_rate"],
                    100.0 * cs["common_both_candidates_support_rate"],
                ],
            )
        ],
        "Supported tune origins (%)",
    )
    created.append(p7.name)

    # 8. Clean vs degraded robustness (aggregate over 10 fixtures)
    p8 = fig_dir / "08_clean_vs_degraded_robustness.svg"
    ov = robustness_summary["overall_by_target"]
    _svg_grouped_bars(
        p8,
        "Clean vs Degraded MAE Across 10 C06 Dev-Only Fixtures",
        "Selected Ridge H0_full evaluated against immutable clean reference targets",
        list(TARGETS),
        [
            ("Clean", "#16a34a", [ov[t]["clean_mae_k"] for t in TARGETS]),
            ("Degraded", "#dc2626", [ov[t]["degraded_mae_k"] for t in TARGETS]),
        ],
        "MAE (K)",
    )
    created.append(p8.name)

    # 9. Temporal distribution shift (target mean shift tune - train)
    p9 = fig_dir / "09_temporal_distribution_shift.svg"
    _svg_grouped_bars(
        p9,
        "Temporal Distribution Shift: Train vs Tune Standardized Mean Diff",
        "SMD = (mean_tune - mean_train) / std_train across 26 train vs 8 tune source windows",
        list(TARGETS),
        [
            ("Absolute |SMD|", "#b91c1c", [abs(temporal_shift[t]["target_standardized_mean_diff"]) for t in TARGETS]),
        ],
        "|SMD| (dimensionless)",
    )
    created.append(p9.name)

    return created


def run_c07_pipeline(
    *,
    out_dir: Path,
    c04_root: Path = DEFAULT_C04_ROOT,
    c04_verify: Path = DEFAULT_C04_VERIFY,
    manifest_path: Path = Path("data/quality_manifest.yaml"),
    overwrite: bool = False,
) -> dict[str, Any]:
    """Execute the full C07 real-data training, validation, diagnostic, and artifact pipeline."""
    t_pipeline_start = time.perf_counter()
    timings: dict[str, float] = {}

    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"Output directory {out_dir} already exists and is non-empty; pass --overwrite or use a fresh path.")

    # 1. Verify frozen split contract & hashes
    t0 = time.perf_counter()
    print("[C07] Verifying frozen C05 split contract and hashes...")
    contract, specs, windows = c05_split.checked()
    phys_split_sha = _sha256_file(c05_split.SPLITS)
    if contract["sha256"] != EXPECTED_LOGICAL_SPLITS_SHA256:
        raise ValueError(f"Unexpected logical split SHA-256: {contract['sha256']}")
    if phys_split_sha != EXPECTED_PHYSICAL_SPLITS_SHA256:
        raise ValueError(f"Unexpected physical data/splits.yaml SHA-256: {phys_split_sha}")

    # 2. Verify & load ONLY train and tune real C04 observation CSVs
    print("[C07] Verifying C04 provenance and loading ONLY train/tune observations...")
    frames, provenance = load_verified_dev_frames(root=c04_root, report_path=c04_verify)
    timings["verify_and_load_s"] = round(time.perf_counter() - t0, 4)
    print(
        f"[C07] Loaded {provenance['loaded_episode_count']} episodes "
        f"({provenance['train_episode_count']} train / {provenance['tune_episode_count']} tune); "
        f"calibration_opened={provenance['calibration_files_opened']}, "
        f"fresh_reserved_opened={provenance['fresh_reserved_files_opened']}."
    )

    # 3. Build causal C05 Episode objects (no cross-episode concatenation)
    t0 = time.perf_counter()
    print("[C07] Building causal C05 H0_full episodes...")
    train_eps = [
        build_episode(frames[eid], eid, specs[eid], HYPOTHESIS_FULL)
        for eid in sorted(specs)
        if specs[eid]["split"] == "train"
    ]
    tune_eps = [
        build_episode(frames[eid], eid, specs[eid], HYPOTHESIS_FULL)
        for eid in sorted(specs)
        if specs[eid]["split"] == "tune"
    ]
    timings["feature_generation_s"] = round(time.perf_counter() - t0, 4)

    # Verify exact row counts
    if len(train_eps) != 52 or len(tune_eps) != 16:
        raise ValueError(f"Unexpected episode counts: train={len(train_eps)}, tune={len(tune_eps)}")
    if sum(len(e.x) for e in train_eps) != 14820 or sum(len(e.x) for e in tune_eps) != 4560:
        raise ValueError("Unexpected aligned row counts in train/tune episodes")

    # 4. Persistence baseline using C06 logic
    t0 = time.perf_counter()
    print("[C07] Computing C06 persistence baseline on train and tune...")
    persist_train = pd.concat(
        [build_persistence_predictions(frames[e.episode_id], frames[e.episode_id], specs[e.episode_id], subset=HYPOTHESIS_FULL) for e in train_eps],
        ignore_index=True,
    )
    persist_tune = pd.concat(
        [build_persistence_predictions(frames[e.episode_id], frames[e.episode_id], specs[e.episode_id], subset=HYPOTHESIS_FULL) for e in tune_eps],
        ignore_index=True,
    )
    persist_all = pd.concat([persist_train, persist_tune], ignore_index=True)
    persist_train_sum = _summarize_model_df(persist_train)
    persist_tune_sum = _summarize_model_df(persist_tune)
    temporal_shift = compute_temporal_shift_summary(persist_all)
    timings["persistence_baseline_s"] = round(time.perf_counter() - t0, 4)

    # 5. Hyperparameter grid (shared alpha across all 3 targets; train-only fitting)
    t0 = time.perf_counter()
    print(f"[C07] Fitting predeclared Ridge alpha grid: {ALPHA_GRID}")
    alpha_grid_rows: list[dict[str, Any]] = []
    fitted_models: dict[float, RidgeActionPredictor] = {}
    for alpha in ALPHA_GRID:
        ta = time.perf_counter()
        cfg = PredictorConfig(subset=HYPOTHESIS_FULL, alpha=alpha, include_candidate_action=True)
        model = RidgeActionPredictor(cfg).fit(train_eps, specs, split_sha256=contract["sha256"])
        fitted_models[alpha] = model

        tune_df_a = pd.concat(
            [
                build_predictor_episode_predictions(model, frames[e.episode_id], frames[e.episode_id], specs[e.episode_id])
                for e in tune_eps
            ],
            ignore_index=True,
        )
        train_df_a = pd.concat(
            [
                build_predictor_episode_predictions(model, frames[e.episode_id], frames[e.episode_id], specs[e.episode_id])
                for e in train_eps
            ],
            ignore_index=True,
        )
        tune_sum_a = _summarize_model_df(tune_df_a)
        train_sum_a = _summarize_model_df(train_df_a)
        row_a = {
            "alpha": float(alpha),
            "runtime_s": round(time.perf_counter() - ta, 4),
            "train_row_weighted": {t: train_sum_a["by_target"][t]["row_weighted"] for t in TARGETS},
            "tune_row_weighted": {t: tune_sum_a["by_target"][t]["row_weighted"] for t in TARGETS},
            "tune_window_balanced": {t: tune_sum_a["by_target"][t]["source_window_balanced"] for t in TARGETS},
            "coefficient_norms": model.coefficient_norms(),
            "candidate_action_effect": model.candidate_action_effect(*CANDIDATE_ACTIONS_K),
        }
        alpha_grid_rows.append(row_a)
        print(
            f"  alpha={alpha:>7g} | tune wb MAE Tcw_ret={row_a['tune_window_balanced']['Tcw_returnPipe']['mae_k']:.6f} K | "
            f"Tcw_sup={row_a['tune_window_balanced']['Tcw_supply']['mae_k']:.6f} K | "
            f"Tchw_sup={row_a['tune_window_balanced']['Tchw_supply']['mae_k']:.6f} K | "
            f"time={row_a['runtime_s']:.3f}s"
        )

    winner_row = _select_best_alpha(alpha_grid_rows)
    selected_alpha = float(winner_row["alpha"])
    selected_model = fitted_models[selected_alpha]
    timings["alpha_grid_s"] = round(time.perf_counter() - t0, 4)
    print(f"[C07] Selected alpha={selected_alpha:g} (reference C02 alpha={REFERENCE_ALPHA:g}).")

    # 6. Final train/tune prediction frames for selected model & no-candidate-action ablation
    t0 = time.perf_counter()
    print("[C07] Running candidate-action ablation (same selected alpha & preprocessing)...")
    ablation_cfg = PredictorConfig(subset=HYPOTHESIS_FULL, alpha=selected_alpha, include_candidate_action=False)
    ablation_model = RidgeActionPredictor(ablation_cfg).fit(train_eps, specs, split_sha256=contract["sha256"])

    ridge_train = pd.concat(
        [
            build_predictor_episode_predictions(selected_model, frames[e.episode_id], frames[e.episode_id], specs[e.episode_id], model_name="ridge_arx_H0_full")
            for e in train_eps
        ],
        ignore_index=True,
    )
    ridge_tune = pd.concat(
        [
            build_predictor_episode_predictions(selected_model, frames[e.episode_id], frames[e.episode_id], specs[e.episode_id], model_name="ridge_arx_H0_full")
            for e in tune_eps
        ],
        ignore_index=True,
    )
    abl_train = pd.concat(
        [
            build_predictor_episode_predictions(ablation_model, frames[e.episode_id], frames[e.episode_id], specs[e.episode_id], model_name="ridge_arx_H0_no_candidate_action")
            for e in train_eps
        ],
        ignore_index=True,
    )
    abl_tune = pd.concat(
        [
            build_predictor_episode_predictions(ablation_model, frames[e.episode_id], frames[e.episode_id], specs[e.episode_id], model_name="ridge_arx_H0_no_candidate_action")
            for e in tune_eps
        ],
        ignore_index=True,
    )
    timings["ablation_and_eval_s"] = round(time.perf_counter() - t0, 4)

    # 7. Row-level C05 action-conditional support analysis (train-only reference)
    t0 = time.perf_counter()
    print("[C07] Computing row-level C05 action-conditional support (train-only reference)...")
    assert selected_model.preprocessor is not None
    sup_df, support_summary = compute_row_level_support(train_eps, tune_eps, selected_model.preprocessor)
    # Join support status into tune prediction frames
    sup_join = sup_df[["episode_id", "origin_s", "target_s", "logged_supported", "logged_support_reason", "common_candidate_supported"]]
    ridge_tune = ridge_tune.merge(sup_join, on=["episode_id", "origin_s", "target_s"], how="left", validate="many_to_one")
    ridge_train["logged_supported"] = np.nan
    ridge_train["logged_support_reason"] = "training_split"
    ridge_train["common_candidate_supported"] = np.nan
    abl_tune = abl_tune.merge(sup_join, on=["episode_id", "origin_s", "target_s"], how="left", validate="many_to_one")
    timings["support_analysis_s"] = round(time.perf_counter() - t0, 4)

    # 8. Candidate-action swap sensitivity analysis (Task E)
    t0 = time.perf_counter()
    print("[C07] Computing candidate-action swap sensitivity on tuning origins...")
    low_k, high_k = CANDIDATE_ACTIONS_K
    analytical = selected_model.candidate_action_effect(low_k, high_k)
    deltas_by_target: dict[str, list[float]] = {t: [] for t in TARGETS}
    for e in tune_eps:
        preds = selected_model.predict_candidates(e.x, candidates_k=(low_k, high_k))
        diff = preds[high_k] - preds[low_k]
        for t in TARGETS:
            deltas_by_target[t].extend(diff[t].to_numpy(dtype=float).tolist())

    action_response_by_target: dict[str, Any] = {}
    for t in TARGETS:
        arr = np.asarray(deltas_by_target[t], dtype=float)
        ana_delta = float(analytical[t]["delta_y_for_step_k"])
        max_num_ana_diff = float(np.max(np.abs(arr - ana_delta)))
        tune_mae = float(ridge_tune[ridge_tune["target"] == t]["abs_error_k"].mean())
        action_response_by_target[t] = {
            **analytical[t],
            "numerical_mean_signed_delta_k": float(arr.mean()),
            "numerical_mean_abs_delta_k": float(np.abs(arr).mean()),
            "numerical_min_delta_k": float(arr.min()),
            "numerical_max_delta_k": float(arr.max()),
            "max_abs_diff_numerical_vs_analytical_k": max_num_ana_diff,
            "is_constant_linear_effect": bool(max_num_ana_diff < 1e-10),
            "effect_over_tune_mae_ratio": float(abs(ana_delta) / tune_mae) if tune_mae > 0 else None,
            "nonzero_action_coefficient": bool(abs(float(analytical[t]["coef_scaled"] or 0.0)) > 0.0),
        }
    common_sup_count = support_summary["candidate_action_support_all_tune_origins"]["common_both_candidates_supported_rows"]
    action_response = {
        "low_candidate_k": low_k,
        "high_candidate_k": high_k,
        "step_k": float(high_k - low_k),
        "eligible_tune_origins": len(sup_df),
        "support_counts": {
            "both_candidates_supported": common_sup_count,
            "only_one_candidate_supported": support_summary["candidate_action_support_all_tune_origins"]["only_one_candidate_supported_rows"],
            "neither_candidate_supported": support_summary["candidate_action_support_all_tune_origins"]["neither_candidate_supported_rows"],
        },
        "supported_action_validation_status": "INCONCLUSIVE_INSUFFICIENT_COMMON_SUPPORT" if common_sup_count < 40 else "EXPLORATORY_PARTIAL_SUPPORT",
        "causal_interpretation_note": (
            "Non-zero linear Ridge coefficient establishes mathematical action dependence only; "
            "it does NOT establish a causal intervention effect or context-sensitive adaptation. "
            "Counterfactual outcomes for unexecuted actions are never computed or fabricated."
        ),
        "by_target": action_response_by_target,
    }
    timings["action_response_s"] = round(time.perf_counter() - t0, 4)

    # 9. Stratified performance breakdowns (Task D)
    ridge_train_sum = _summarize_model_df(ridge_train)
    ridge_tune_sum = _summarize_model_df(ridge_tune)
    abl_train_sum = _summarize_model_df(abl_train)
    abl_tune_sum = _summarize_model_df(abl_tune)

    # Add chiller & regime labels from frozen C05 window metadata
    ridge_tune_meta = ridge_tune.copy()
    ridge_tune_meta["chiller_pattern"] = ridge_tune_meta["source_window_id"].map(lambda w: windows[w]["chiller_pattern"])
    ridge_tune_meta["regime_group"] = ridge_tune_meta["source_window_id"].map(lambda w: windows[w]["regime_group"])
    ridge_tune_meta["support_stratum"] = ridge_tune_meta["logged_supported"].map(lambda x: "supported" if x else "unsupported")

    def _stratify(df: pd.DataFrame, col: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for val, gdf in df.groupby(col, sort=True):
            out[str(val)] = {t: _summarize_target_df(gdf[gdf["target"] == t]) for t in TARGETS}
        return out

    stratified = {
        "tune_by_schedule_mode": _stratify(ridge_tune_meta, "schedule_mode"),
        "tune_by_action_bucket": _stratify(ridge_tune_meta, "action_bucket"),
        "tune_by_source_window": _stratify(ridge_tune_meta, "source_window_id"),
        "tune_by_chiller_pattern": _stratify(ridge_tune_meta, "chiller_pattern"),
        "tune_by_regime_group": _stratify(ridge_tune_meta, "regime_group"),
        "tune_by_support_status": _stratify(ridge_tune_meta, "support_stratum"),
        "train_by_schedule_mode": _stratify(ridge_train, "schedule_mode"),
        "train_by_action_bucket": _stratify(ridge_train, "action_bucket"),
        "ablation_tune_by_action_bucket": _stratify(abl_tune, "action_bucket"),
        "persistence_tune_by_action_bucket": _stratify(persist_tune, "action_bucket"),
    }

    benchmark_summary = {
        "selected_alpha": selected_alpha,
        "reference_alpha_c02": REFERENCE_ALPHA,
        "selection_criterion": SELECTION_CRITERION,
        "tie_breaker": TIE_BREAKER,
        "residual_convention": RESIDUAL_CONVENTION,
        "signed_error_convention": SIGNED_ERROR_CONVENTION,
        "train": {
            "persistence_lag0": persist_train_sum,
            "ridge_arx_H0_full": ridge_train_sum,
            "ridge_arx_H0_no_candidate_action": abl_train_sum,
            "paired_ridge_vs_persistence": _paired_comparison_vs_persistence(ridge_train, persist_train),
            "paired_ablation_vs_persistence": _paired_comparison_vs_persistence(abl_train, persist_train),
        },
        "tune": {
            "persistence_lag0": persist_tune_sum,
            "ridge_arx_H0_full": ridge_tune_sum,
            "ridge_arx_H0_no_candidate_action": abl_tune_sum,
            "paired_ridge_vs_persistence": _paired_comparison_vs_persistence(ridge_tune, persist_tune),
            "paired_ablation_vs_persistence": _paired_comparison_vs_persistence(abl_tune, persist_tune),
        },
    }

    # 10. Sensor-quality robustness diagnostics (Task G)
    t0 = time.perf_counter()
    print("[C07] Evaluating selected model on 10 frozen C06 dev-only quality fixtures...")
    robustness = _evaluate_quality_fixtures(selected_model, frames, specs, manifest_path)
    timings["robustness_fixtures_s"] = round(time.perf_counter() - t0, 4)

    # 11. Save artifacts, residuals, and round-trip check
    t0 = time.perf_counter()
    print(f"[C07] Writing artifacts to {out_dir}...")
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = out_dir / "model"
    metrics_dir = out_dir / "metrics"
    res_dir = out_dir / "residuals"
    diag_dir = out_dir / "diagnostics"
    fig_dir = out_dir / "figures"
    for d in (model_dir, metrics_dir, res_dir, diag_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    artifact_info = selected_model.save(
        model_dir,
        overwrite=overwrite,
        extra_metadata={
            "c05_split_logical_sha256": contract["sha256"],
            "c05_split_physical_sha256": phys_split_sha,
            "c04_runtime_sha256": provenance["c04_runtime_sha256"],
            "c04_verify_report_sha256": provenance["c04_verify_report_sha256"],
            "alpha_revision": provenance["alpha_revision"],
            "git_commit": _git_head(),
        },
    )

    # Round-trip reload verification
    reloaded = RidgeActionPredictor.load(model_dir, verify_integrity=True)
    max_rt_diff = 0.0
    for ep in tune_eps:
        diff = np.max(np.abs(selected_model.predict(ep.x).to_numpy() - reloaded.predict(ep.x).to_numpy()))
        max_rt_diff = max(max_rt_diff, float(diff))
    roundtrip_check = {
        "verified": bool(max_rt_diff < 1e-12),
        "max_abs_prediction_diff_k": max_rt_diff,
        "tolerance_k": 1e-12,
        "artifact_info": artifact_info,
    }

    # Save residuals (offline metadata)
    res_train_path = res_dir / "residuals_train.csv"
    res_tune_path = res_dir / "residuals_tune.csv"
    res_abl_path = res_dir / "residuals_ablation_tune.csv"
    ridge_train.to_csv(res_train_path, index=False, lineterminator="\n")
    ridge_tune.to_csv(res_tune_path, index=False, lineterminator="\n")
    abl_tune.to_csv(res_abl_path, index=False, lineterminator="\n")

    # Save metrics JSONs
    _write_json(metrics_dir / "alpha_grid.json", {
        "alpha_grid": list(ALPHA_GRID),
        "selected_alpha": selected_alpha,
        "reference_alpha_c02": REFERENCE_ALPHA,
        "selection_criterion": SELECTION_CRITERION,
        "tie_breaker": TIE_BREAKER,
        "rows": alpha_grid_rows,
    })
    _write_json(metrics_dir / "benchmark_summary.json", benchmark_summary)
    _write_json(metrics_dir / "stratified_metrics.json", stratified)
    _write_json(metrics_dir / "action_response.json", action_response)
    _write_json(metrics_dir / "support_summary.json", support_summary)
    _write_json(metrics_dir / "robustness_fixtures.json", robustness)
    _write_json(metrics_dir / "temporal_shift.json", temporal_shift)

    # Save feature schema diagnostic
    _write_json(diag_dir / "feature_schema.json", selected_model.metadata())
    _write_json(diag_dir / "roundtrip_check.json", roundtrip_check)
    timings["serialization_and_roundtrip_s"] = round(time.perf_counter() - t0, 4)

    # 12. Generate SVG diagnostic figures
    t0 = time.perf_counter()
    print("[C07] Generating deterministic SVG research figures...")
    figures = _generate_figures(
        fig_dir,
        selected_alpha=selected_alpha,
        alpha_grid_rows=alpha_grid_rows,
        persist_tune_summary=persist_tune_sum,
        ridge_tune_summary=ridge_tune_sum,
        ablation_tune_summary=abl_tune_sum,
        ridge_tune_df=ridge_tune,
        persist_tune_df=persist_tune,
        support_summary=support_summary,
        robustness_summary=robustness,
        temporal_shift=temporal_shift,
    )
    timings["figures_s"] = round(time.perf_counter() - t0, 4)
    timings["total_s"] = round(time.perf_counter() - t_pipeline_start, 4)
    _write_json(diag_dir / "stage_timings.json", timings)

    run_manifest = {
        "checkpoint": "C07",
        "hypothesis": HYPOTHESIS_FULL,
        "git_commit": _git_head(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "pyyaml": yaml.__version__,
        },
        "provenance": provenance,
        "split_logical_sha256": contract["sha256"],
        "split_physical_sha256": phys_split_sha,
        "selected_alpha": selected_alpha,
        "model_artifact": artifact_info,
        "roundtrip_check": roundtrip_check,
        "figures": figures,
        "stage_timings_s": timings,
        "gate_a_status": "BLOCKED",
        "upstream_permission": "UNCONFIRMED",
        "final_evaluation": "PENDING",
        "statistical_independence_verified": False,
    }
    _write_json(out_dir / "run_manifest.json", run_manifest)
    print(f"[C07] Complete in {timings['total_s']:.2f}s. Artifacts saved to {out_dir}.")
    return run_manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="C07 full-channel Ridge/ARX training and validation pipeline.")
    parser.add_argument("--out", type=Path, default=Path("artifacts/c07_real_01"))
    parser.add_argument("--c04-root", type=Path, default=DEFAULT_C04_ROOT)
    parser.add_argument("--c04-verify", type=Path, default=DEFAULT_C04_VERIFY)
    parser.add_argument("--manifest", type=Path, default=Path("data/quality_manifest.yaml"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    run_c07_pipeline(
        out_dir=args.out,
        c04_root=args.c04_root,
        c04_verify=args.c04_verify,
        manifest_path=args.manifest,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
