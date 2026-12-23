"""Checkpoint C07A — Controlled physics-informed forecasting & grey-box feasibility experiment.

Compares on the frozen C05 development partition (26 train / 8 tune windows;
0 calibration / 0 fresh_reserved CSVs opened):
- M0_persistence: C06 300 s lag-0 persistence baseline
- M1_ridge_H0_full: Original C07 65-feature Ridge/ARX (unchanged C05 contract)
- M2a_physics_ridge: C05 + 14 predeclared physics-informed derived features
- M2b_physics_interaction_ridge: M2a + 4 centered candidate-action interactions
- M3_greybox_residual: Feasibility audit on training observables only
"""

from __future__ import annotations

import argparse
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
from experiments.c06_diagnostics import (
    DEFAULT_C04_ROOT,
    DEFAULT_C04_VERIFY,
    build_persistence_predictions,
    load_verified_dev_frames,
)
from experiments.c07_train import (
    ALPHA_GRID,
    EXPECTED_LOGICAL_SPLITS_SHA256,
    EXPECTED_PHYSICAL_SPLITS_SHA256,
    PRIMARY_TARGET,
    REFERENCE_ALPHA,
    SELECTION_CRITERION,
    TIE_BREAKER,
    _compute_error_stats,
    _select_best_alpha,
    _summarize_model_df,
    _summarize_target_df,
    _svg_grouped_bars,
    _svg_histogram,
    _svg_wrap,
    _write_json,
    compute_row_level_support,
)
from models.features import TARGETS, Episode, build_episode
from models.physics_features import (
    CANDIDATE_CENTER_K,
    CP_WATER_J_PER_KG_K,
    Q_RATIO_MIN_DENOM_MW,
    RHO_WATER_KG_PER_M3,
    SCHEMA_VERSION,
    build_dependency_registry,
    compute_physics_features,
)
from models.physics_predictor import (
    PhysicsPredictorConfig,
    PhysicsRidgeActionPredictor,
    build_physics_episode_predictions,
)
from models.predictor import (
    CANDIDATE_ACTIONS_K,
    HYPOTHESIS_FULL,
    PredictorConfig,
    RidgeActionPredictor,
    build_predictor_episode_predictions,
)
from models.quality_fixtures import (
    apply_quality_fixture,
    load_and_validate_quality_manifest,
)

DEFAULT_CONFIG_PATH = Path("configs/c07a_physics.yaml")
FIXED_ALPHA = 0.1


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_head() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def _physical_feasibility_audit(
    train_eps: Sequence[Episode],
    windows: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Audit thermodynamic proxies and M3 grey-box identifiability strictly on training data."""
    phys_blocks = []
    win_blocks = []
    valid_blocks = []
    for ep in train_eps:
        p_df, v_df = compute_physics_features(ep.x, subset=HYPOTHESIS_FULL)
        phys_blocks.append(p_df)
        valid_blocks.append(v_df)
        win_blocks.extend([ep.window] * len(ep.x))
    pdf = pd.concat(phys_blocks, ignore_index=True)
    vdf = pd.concat(valid_blocks, ignore_index=True)
    pdf["chiller_pattern"] = [windows[w]["chiller_pattern"] for w in win_blocks]

    feature_stats: dict[str, Any] = {}
    for col in [c for c in vdf.columns]:
        vals = pd.to_numeric(pdf[col], errors="coerce").dropna().to_numpy(dtype=float)
        n_tot = len(pdf)
        n_val = int(vals.size)
        n_neg = int(np.sum(vals < 0.0)) if n_val else 0
        feature_stats[col] = {
            "total_rows": n_tot,
            "valid_rows": n_val,
            "invalid_or_missing_rows": int(n_tot - n_val),
            "valid_rate": float(n_val / n_tot) if n_tot else 0.0,
            "negative_count": n_neg,
            "mean": float(vals.mean()) if n_val else None,
            "std": float(vals.std(ddof=0)) if n_val else None,
            "min": float(vals.min()) if n_val else None,
            "q05": float(np.quantile(vals, 0.05)) if n_val else None,
            "q50": float(np.quantile(vals, 0.50)) if n_val else None,
            "q95": float(np.quantile(vals, 0.95)) if n_val else None,
            "max": float(vals.max()) if n_val else None,
        }

    both_q = pdf[["phys_Q_chw_mw", "phys_Q_cw_mw"]].dropna()
    corr_q = float(both_q["phys_Q_chw_mw"].corr(both_q["phys_Q_cw_mw"])) if len(both_q) > 1 else None

    per_chiller: dict[str, Any] = {}
    for ch, gdf in pdf.groupby("chiller_pattern", sort=True):
        qr = gdf["phys_Q_ratio"].dropna().to_numpy(dtype=float)
        qd = gdf["phys_Q_diff_mw"].dropna().to_numpy(dtype=float)
        per_chiller[str(ch)] = {
            "rows": int(len(gdf)),
            "q_ratio_mean": float(qr.mean()) if qr.size else None,
            "q_ratio_std": float(qr.std(ddof=0)) if qr.size else None,
            "q_ratio_min": float(qr.min()) if qr.size else None,
            "q_ratio_max": float(qr.max()) if qr.size else None,
            "q_diff_mw_mean": float(qd.mean()) if qd.size else None,
            "q_diff_mw_std": float(qd.std(ddof=0)) if qd.size else None,
            "negative_q_diff_rows": int(np.sum(qd < 0.0)) if qd.size else 0,
        }

    return {
        "split_audited": "train_only",
        "train_episodes": len(train_eps),
        "train_rows": int(len(pdf)),
        "physical_constants_uncalibrated": {
            "cp_water_j_per_kg_k": CP_WATER_J_PER_KG_K,
            "rho_water_kg_per_m3": RHO_WATER_KG_PER_M3,
            "q_ratio_min_denom_mw": Q_RATIO_MIN_DENOM_MW,
        },
        "cross_loop_Q_chw_vs_Q_cw_pearson_r": corr_q,
        "feature_distributions": feature_stats,
        "by_chiller_pattern": per_chiller,
        "m3_greybox_feasibility": {
            "verdict": "NOT_FEASIBLE_WITH_CURRENT_OBSERVABLES",
            "reasons": [
                "Chiller electrical power (P_Chillers_sum) is NOT exposed in runtime observe() (evaluator-only).",
                "Cooling-tower fan speed/power (Ffan_CT*, Pfan_CT*) and leaving tower temperatures (Tlvg_CT*) are NOT exposed in observe().",
                "Q_cw and Q_chw belong to separate hydraulic loops coupled via unobserved compressor work and tower heat rejection; equating Q_cw - Q_chw to storage or measured chiller power is physically invalid.",
                "Fitting an effective lumped capacitance C_eff would confound unobserved compressor/fan heat flows and transient transport delays with thermal storage across unseen chiller regimes.",
                "No independent energy-balance closure or action-conditioned C_eff identifiability holds using only the 7 permitted runtime sensors.",
            ],
            "note": "Per predeclared C07A protocol, M3 is NOT implemented to avoid manufacturing a physically unjustified grey-box model.",
        },
    }


def _paired_model_delta(df_cand: pd.DataFrame, df_ref: pd.DataFrame) -> dict[str, Any]:
    """Paired row-level and per-source-window MAE comparison of candidate vs reference."""
    key = ["episode_id", "origin_s", "target_s", "target"]
    merged = df_cand[key + ["source_window_id", "error_k", "available"]].merge(
        df_ref[key + ["error_k", "available"]],
        on=key,
        suffixes=("_cand", "_ref"),
        how="inner",
        validate="one_to_one",
    )
    out: dict[str, Any] = {}
    for t in TARGETS:
        sub = merged[merged["target"] == t]
        both = sub[sub["available_cand"] & sub["available_ref"]]
        c_abs = np.abs(both["error_k_cand"].to_numpy(dtype=float))
        r_abs = np.abs(both["error_k_ref"].to_numpy(dtype=float))
        c_mae = float(c_abs.mean()) if c_abs.size else None
        r_mae = float(r_abs.mean()) if r_abs.size else None
        rel_red = float((r_mae - c_mae) / r_mae) if (r_mae is not None and r_mae > 0 and c_mae is not None) else None

        win_rows: dict[str, dict[str, Any]] = {}
        improved = 0
        deteriorated = 0
        tied = 0
        for w, wdf in both.groupby("source_window_id", sort=True):
            wc = float(np.abs(wdf["error_k_cand"]).mean())
            wr = float(np.abs(wdf["error_k_ref"]).mean())
            delta = wc - wr
            if delta < -1e-12:
                improved += 1
            elif delta > 1e-12:
                deteriorated += 1
            else:
                tied += 1
            win_rows[str(w)] = {"cand_mae_k": wc, "ref_mae_k": wr, "delta_mae_k": delta}
        out[t] = {
            "paired_available_rows": int(len(both)),
            "cand_mae_k": c_mae,
            "ref_mae_k": r_mae,
            "delta_mae_k_cand_minus_ref": float(c_mae - r_mae) if (c_mae is not None and r_mae is not None) else None,
            "relative_mae_reduction": rel_red,
            "windows_improved": improved,
            "windows_deteriorated": deteriorated,
            "windows_tied": tied,
            "by_source_window": win_rows,
        }
    return out


def _action_response_diagnostics(
    model_name: str,
    model: Any,
    tune_eps: Sequence[Episode],
    sup_df: pd.DataFrame,
    tune_pred_df: pd.DataFrame,
    is_physics_model: bool,
) -> dict[str, Any]:
    low_k, high_k = CANDIDATE_ACTIONS_K
    num_deltas: dict[str, list[float]] = {t: [] for t in TARGETS}
    ana_deltas: dict[str, list[float]] = {t: [] for t in TARGETS}
    mchw_vals: list[float] = []
    qchw_vals: list[float] = []
    win_vals: list[str] = []
    ep_ids: list[str] = []
    origins: list[float] = []

    for ep in tune_eps:
        preds = model.predict_candidates(ep.x, candidates_k=(low_k, high_k))
        diff = preds[high_k] - preds[low_k]
        if is_physics_model:
            ana_df = model.analytical_candidate_response(ep.x, low_k, high_k)
        else:
            ana_dict = model.candidate_action_effect(low_k, high_k)
            ana_df = pd.DataFrame(
                {t: np.full(len(ep.x), float(ana_dict[t]["delta_y_for_step_k"])) for t in TARGETS},
                index=ep.x.index,
            )
        p_df, _ = compute_physics_features(ep.x, subset=HYPOTHESIS_FULL)
        for t in TARGETS:
            num_deltas[t].extend(diff[t].to_numpy(dtype=float).tolist())
            ana_deltas[t].extend(ana_df[t].to_numpy(dtype=float).tolist())
        mchw_vals.extend(pd.to_numeric(ep.x["Mchw_lag0"], errors="coerce").to_numpy(dtype=float).tolist())
        qchw_vals.extend(pd.to_numeric(p_df["phys_Q_chw_mw"], errors="coerce").to_numpy(dtype=float).tolist())
        win_vals.extend([ep.window] * len(ep.x))
        ep_ids.extend([ep.episode_id] * len(ep.x))
        origins.extend(ep.x.index.to_numpy(dtype=float).tolist())

    sup_map = sup_df.set_index(["episode_id", "origin_s"])["common_candidate_supported"].to_dict()
    common_sup = np.array([bool(sup_map[(e, o)]) for e, o in zip(ep_ids, origins)], dtype=bool)
    mchw_arr = np.asarray(mchw_vals, dtype=float)
    qchw_arr = np.asarray(qchw_vals, dtype=float)

    by_target: dict[str, Any] = {}
    raw_arrays: dict[str, np.ndarray] = {}
    for t in TARGETS:
        arr = np.asarray(num_deltas[t], dtype=float)
        ana = np.asarray(ana_deltas[t], dtype=float)
        raw_arrays[t] = arr
        max_diff = float(np.max(np.abs(arr - ana)))
        tune_mae = float(tune_pred_df[tune_pred_df["target"] == t]["abs_error_k"].mean())
        std_val = float(arr.std(ddof=0))
        corr_mchw = float(np.corrcoef(arr, mchw_arr)[0, 1]) if (std_val > 1e-12 and np.isfinite(mchw_arr).all()) else 0.0
        ok_q = np.isfinite(qchw_arr)
        corr_qchw = float(np.corrcoef(arr[ok_q], qchw_arr[ok_q])[0, 1]) if (std_val > 1e-12 and ok_q.sum() > 2) else 0.0
        by_target[t] = {
            "mean_signed_delta_k": float(arr.mean()),
            "mean_abs_delta_k": float(np.abs(arr).mean()),
            "std_delta_k": std_val,
            "min_delta_k": float(arr.min()),
            "q05_delta_k": float(np.quantile(arr, 0.05)),
            "q50_delta_k": float(np.quantile(arr, 0.50)),
            "q95_delta_k": float(np.quantile(arr, 0.95)),
            "max_delta_k": float(arr.max()),
            "frac_positive": float(np.mean(arr > 0.0)),
            "frac_negative": float(np.mean(arr < 0.0)),
            "max_abs_diff_numerical_vs_analytical_k": max_diff,
            "is_context_dependent": bool(std_val > 1e-9),
            "mean_abs_delta_over_tune_mae": float(np.abs(arr).mean() / tune_mae) if tune_mae > 0 else None,
            "corr_with_Mchw": corr_mchw,
            "corr_with_Q_chw": corr_qchw,
            "supported_both_mean_signed_k": float(arr[common_sup].mean()) if common_sup.any() else None,
            "supported_both_mean_abs_k": float(np.abs(arr[common_sup]).mean()) if common_sup.any() else None,
            "unsupported_mean_signed_k": float(arr[~common_sup].mean()) if (~common_sup).any() else None,
            "unsupported_mean_abs_k": float(np.abs(arr[~common_sup]).mean()) if (~common_sup).any() else None,
        }
    return {
        "model_name": model_name,
        "low_candidate_k": low_k,
        "high_candidate_k": high_k,
        "step_k": float(high_k - low_k),
        "eligible_tune_origins": len(ep_ids),
        "by_target": by_target,
        "_plot_data": {
            "Tcw_returnPipe": raw_arrays["Tcw_returnPipe"],
            "mchw": mchw_arr,
            "qchw": qchw_arr,
            "common_sup": common_sup,
        },
    }


def _evaluate_robustness(
    models: Mapping[str, tuple[str, Any]],
    clean_frames: Mapping[str, pd.DataFrame],
    specs: Mapping[str, Mapping[str, Any]],
    manifest_path: Path,
) -> dict[str, Any]:
    fix_report = load_and_validate_quality_manifest(manifest_path)
    results_by_model: dict[str, Any] = {}
    agg_clean: dict[str, list[pd.DataFrame]] = {k: [] for k in models}
    agg_deg: dict[str, list[pd.DataFrame]] = {k: [] for k in models}
    per_fixture_by_model: dict[str, list[dict[str, Any]]] = {k: [] for k in models}

    for fix_spec in fix_report["fixtures"]:
        eid = fix_spec.source_episode_id
        clean_df = clean_frames[eid]
        ep_spec = specs[eid]
        corrupted_df, _ = apply_quality_fixture(clean_df, fix_spec)

        for mname, (mkind, model) in models.items():
            if mkind == "persistence":
                c_pred = build_persistence_predictions(clean_df, clean_df, ep_spec, subset=HYPOTHESIS_FULL)
                d_pred = build_persistence_predictions(corrupted_df, clean_df, ep_spec, subset=HYPOTHESIS_FULL)
            elif mkind == "m1":
                c_pred = build_predictor_episode_predictions(model, clean_df, clean_df, ep_spec, model_name=mname)
                d_pred = build_predictor_episode_predictions(model, corrupted_df, clean_df, ep_spec, model_name=mname)
            else:
                c_pred = build_physics_episode_predictions(model, clean_df, clean_df, ep_spec, model_name=mname)
                d_pred = build_physics_episode_predictions(model, corrupted_df, clean_df, ep_spec, model_name=mname)

            agg_clean[mname].append(c_pred)
            agg_deg[mname].append(d_pred)
            by_t: dict[str, Any] = {}
            for t in TARGETS:
                cs = c_pred[c_pred["target"] == t]
                ds = d_pred[d_pred["target"] == t]
                both = cs["available"].to_numpy() & ds["available"].to_numpy()
                c_err = cs["error_k"].to_numpy(dtype=float)[both]
                d_err = ds["error_k"].to_numpy(dtype=float)[both]
                c_st = _compute_error_stats(c_err, len(cs))
                d_st = _compute_error_stats(d_err, len(ds))
                by_t[t] = {
                    "clean_mae_k": c_st["mae_k"],
                    "degraded_mae_k": d_st["mae_k"],
                    "delta_mae_k": (d_st["mae_k"] - c_st["mae_k"]) if (c_st["mae_k"] is not None and d_st["mae_k"] is not None) else None,
                    "clean_rmse_k": c_st["rmse_k"],
                    "degraded_rmse_k": d_st["rmse_k"],
                    "clean_available_rows": c_st["available_rows"],
                    "degraded_available_rows": d_st["available_rows"],
                    "degraded_derived_invalid_rows": int((~ds["derived_all_valid"]).sum()) if "derived_all_valid" in ds.columns else 0,
                }
            per_fixture_by_model[mname].append(
                {
                    "fixture_id": fix_spec.fixture_id,
                    "split": fix_spec.split,
                    "transformation_type": fix_spec.transformation_type,
                    "affected_sensor": fix_spec.affected_sensor,
                    "by_target": by_t,
                }
            )

    for mname in models:
        ac = pd.concat(agg_clean[mname], ignore_index=True)
        ad = pd.concat(agg_deg[mname], ignore_index=True)
        ov: dict[str, Any] = {}
        for t in TARGETS:
            cs = ac[ac["target"] == t]
            ds = ad[ad["target"] == t]
            both = cs["available"].to_numpy() & ds["available"].to_numpy()
            c_st = _compute_error_stats(cs["error_k"].to_numpy(dtype=float)[both], len(cs))
            d_st = _compute_error_stats(ds["error_k"].to_numpy(dtype=float)[both], len(ds))
            ov[t] = {
                "paired_available_rows": int(both.sum()),
                "clean_mae_k": c_st["mae_k"],
                "degraded_mae_k": d_st["mae_k"],
                "delta_mae_k": float(d_st["mae_k"] - c_st["mae_k"]),
                "clean_rmse_k": c_st["rmse_k"],
                "degraded_rmse_k": d_st["rmse_k"],
                "degraded_available_rows": int(ds["available"].sum()),
                "degraded_unavailable_rows": int((~ds["available"]).sum()),
            }
        results_by_model[mname] = {"overall_by_target": ov, "per_fixture": per_fixture_by_model[mname]}

    # Compute corruption amplification relative to M1_ridge_H0_full
    amp: dict[str, Any] = {}
    m1_ov = results_by_model["M1_ridge_H0_full"]["overall_by_target"]
    for mname in models:
        if mname == "M1_ridge_H0_full":
            continue
        m_ov = results_by_model[mname]["overall_by_target"]
        amp[mname] = {
            t: {
                "delta_mae_k": m_ov[t]["delta_mae_k"],
                "m1_delta_mae_k": m1_ov[t]["delta_mae_k"],
                "amplification_vs_m1_k": float(m_ov[t]["delta_mae_k"] - m1_ov[t]["delta_mae_k"]),
            }
            for t in TARGETS
        }
    return {
        "fixture_count": len(fix_report["fixtures"]),
        "distinct_source_windows": 10,
        "by_model": results_by_model,
        "corruption_amplification_vs_M1": amp,
    }


def _svg_scatter_xy(path: Path, title: str, subtitle: str, x: np.ndarray, y: np.ndarray, x_label: str, y_label: str) -> None:
    w, h = 680, 420
    ml, mr, mt, mb = 78, 30, 66, 62
    pw, ph = w - ml - mr, h - mt - mb
    ok = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[ok], y[ok]
    step = max(1, len(xv) // 1200)
    xv, yv = xv[::step], yv[::step]
    xmin, xmax = float(xv.min()), float(xv.max())
    ymin, ymax = float(yv.min()), float(yv.max())
    xpad = max((xmax - xmin) * 0.05, 1e-4)
    ypad = max((ymax - ymin) * 0.05, 1e-4)
    xmin, xmax = xmin - xpad, xmax + xpad
    ymin, ymax = ymin - ypad, ymax + ypad
    parts: list[str] = []
    for k in range(6):
        vx = xmin + (xmax - xmin) * k / 5
        vy = ymin + (ymax - ymin) * k / 5
        px = ml + pw * k / 5
        py = mt + ph - ph * k / 5
        parts.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml+pw}" y2="{py:.1f}" stroke="#e5e7eb"/>')
        parts.append(f'<text x="{ml-8}" y="{py+4:.1f}" text-anchor="end" font-size="10" fill="#374151">{vy:.3f}</text>')
        parts.append(f'<text x="{px:.1f}" y="{mt+ph+16}" text-anchor="middle" font-size="10" fill="#374151">{vx:.2f}</text>')
    for a, b in zip(xv, yv):
        px = ml + pw * ((float(a) - xmin) / (xmax - xmin))
        py = mt + ph - ph * ((float(b) - ymin) / (ymax - ymin))
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="1.8" fill="#7c3aed" fill-opacity="0.35"/>')
    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#111827" stroke-width="1.2"/>')
    parts.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{ml+pw}" y2="{mt+ph}" stroke="#111827" stroke-width="1.2"/>')
    parts.append(f'<text x="{ml+pw/2:.1f}" y="{h-16}" text-anchor="middle" font-size="11" fill="#111827">{html.escape(x_label)}</text>')
    parts.append(f'<text x="20" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="11" fill="#111827" transform="rotate(-90 20 {mt+ph/2:.1f})">{html.escape(y_label)}</text>')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_svg_wrap(title, subtitle, w, h, "\n".join(parts)), encoding="utf-8")


def run_c07a_pipeline(
    *,
    out_dir: Path,
    config_path: Path = DEFAULT_CONFIG_PATH,
    c04_root: Path = DEFAULT_C04_ROOT,
    c04_verify: Path = DEFAULT_C04_VERIFY,
    manifest_path: Path = Path("data/quality_manifest.yaml"),
    overwrite: bool = False,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    timings: dict[str, float] = {}
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"{out_dir} exists and is non-empty; pass --overwrite or use a fresh path.")

    cfg_sha = _sha256_file(config_path)
    print(f"[C07A] Predeclared config SHA-256: {cfg_sha}")

    t0 = time.perf_counter()
    contract, specs, windows = c05_split.checked()
    phys_sha = _sha256_file(c05_split.SPLITS)
    if contract["sha256"] != EXPECTED_LOGICAL_SPLITS_SHA256 or phys_sha != EXPECTED_PHYSICAL_SPLITS_SHA256:
        raise ValueError("Frozen C05 split hash mismatch.")
    frames, provenance = load_verified_dev_frames(root=c04_root, report_path=c04_verify)
    train_eps = [build_episode(frames[e], e, specs[e], HYPOTHESIS_FULL) for e in sorted(specs) if specs[e]["split"] == "train"]
    tune_eps = [build_episode(frames[e], e, specs[e], HYPOTHESIS_FULL) for e in sorted(specs) if specs[e]["split"] == "tune"]
    timings["load_and_build_s"] = round(time.perf_counter() - t0, 4)
    print(f"[C07A] Loaded {len(train_eps)} train / {len(tune_eps)} tune episodes (0 calibration/reserved opened).")

    # Task A: Physical feasibility & M3 grey-box audit (train-only)
    t0 = time.perf_counter()
    feas_audit = _physical_feasibility_audit(train_eps, windows)
    dep_registry = build_dependency_registry()
    timings["feasibility_audit_s"] = round(time.perf_counter() - t0, 4)
    print(f"[C07A] M3 grey-box verdict: {feas_audit['m3_greybox_feasibility']['verdict']}")

    # M0 persistence
    t0 = time.perf_counter()
    m0_train = pd.concat([build_persistence_predictions(frames[e.episode_id], frames[e.episode_id], specs[e.episode_id], subset=HYPOTHESIS_FULL) for e in train_eps], ignore_index=True)
    m0_tune = pd.concat([build_persistence_predictions(frames[e.episode_id], frames[e.episode_id], specs[e.episode_id], subset=HYPOTHESIS_FULL) for e in tune_eps], ignore_index=True)
    timings["m0_persistence_s"] = round(time.perf_counter() - t0, 4)

    # Alpha grid for M1, M2a, M2b
    t0 = time.perf_counter()
    print(f"[C07A] Running alpha grid {ALPHA_GRID} for M1, M2a, M2b...")
    variant_grids: dict[str, list[dict[str, Any]]] = {"M1_ridge_H0_full": [], "M2a_physics_ridge": [], "M2b_physics_interaction_ridge": []}
    fixed_models: dict[str, Any] = {}
    selected_models: dict[str, Any] = {}
    selected_alphas: dict[str, float] = {}

    for mname, factory in (
        ("M1_ridge_H0_full", lambda a: RidgeActionPredictor(PredictorConfig(subset=HYPOTHESIS_FULL, alpha=a, include_candidate_action=True))),
        ("M2a_physics_ridge", lambda a: PhysicsRidgeActionPredictor(PhysicsPredictorConfig(subset=HYPOTHESIS_FULL, alpha=a, include_physics=True, include_interactions=False, include_candidate_action=True))),
        ("M2b_physics_interaction_ridge", lambda a: PhysicsRidgeActionPredictor(PhysicsPredictorConfig(subset=HYPOTHESIS_FULL, alpha=a, include_physics=True, include_interactions=True, include_candidate_action=True, candidate_center_k=CANDIDATE_CENTER_K))),
    ):
        models_a: dict[float, Any] = {}
        for alpha in ALPHA_GRID:
            ta = time.perf_counter()
            mdl = factory(alpha).fit(train_eps, specs, split_sha256=contract["sha256"])
            models_a[alpha] = mdl
            if mname == "M1_ridge_H0_full":
                tu_df = pd.concat([build_predictor_episode_predictions(mdl, frames[e.episode_id], frames[e.episode_id], specs[e.episode_id], model_name=mname) for e in tune_eps], ignore_index=True)
            else:
                tu_df = pd.concat([build_physics_episode_predictions(mdl, frames[e.episode_id], frames[e.episode_id], specs[e.episode_id], model_name=mname) for e in tune_eps], ignore_index=True)
            tu_sum = _summarize_model_df(tu_df)
            variant_grids[mname].append(
                {
                    "alpha": float(alpha),
                    "runtime_s": round(time.perf_counter() - ta, 4),
                    "tune_row_weighted": {t: tu_sum["by_target"][t]["row_weighted"] for t in TARGETS},
                    "tune_window_balanced": {t: tu_sum["by_target"][t]["source_window_balanced"] for t in TARGETS},
                    "coefficient_norms": mdl.coefficient_norms(),
                }
            )
        win_row = _select_best_alpha(variant_grids[mname])
        best_a = float(win_row["alpha"])
        fixed_models[mname] = models_a[FIXED_ALPHA]
        selected_models[mname] = models_a[best_a]
        selected_alphas[mname] = best_a
        print(
            f"  {mname}: selected_alpha={best_a:g} | tune wb MAE Tcw_ret={win_row['tune_window_balanced'][PRIMARY_TARGET]['mae_k']:.6f} K | "
            f"fixed(0.1)={[r for r in variant_grids[mname] if r['alpha']==FIXED_ALPHA][0]['tune_window_balanced'][PRIMARY_TARGET]['mae_k']:.6f} K"
        )
    timings["alpha_grids_s"] = round(time.perf_counter() - t0, 4)

    # M2b no-candidate-action ablation (at M2b selected alpha)
    m2b_abl = PhysicsRidgeActionPredictor(
        PhysicsPredictorConfig(
            subset=HYPOTHESIS_FULL,
            alpha=selected_alphas["M2b_physics_interaction_ridge"],
            include_physics=True,
            include_interactions=False,
            include_candidate_action=False,
        )
    ).fit(train_eps, specs, split_sha256=contract["sha256"])

    # Full train/tune prediction frames for selected models & fixed alpha=0.1
    def _eval_split(mdl: Any, mname: str, eps: Sequence[Episode], is_m1: bool) -> pd.DataFrame:
        fn = build_predictor_episode_predictions if is_m1 else build_physics_episode_predictions
        return pd.concat([fn(mdl, frames[e.episode_id], frames[e.episode_id], specs[e.episode_id], model_name=mname) for e in eps], ignore_index=True)

    pred_train = {
        "M0_persistence": m0_train,
        "M1_ridge_H0_full": _eval_split(selected_models["M1_ridge_H0_full"], "M1_ridge_H0_full", train_eps, True),
        "M2a_physics_ridge": _eval_split(selected_models["M2a_physics_ridge"], "M2a_physics_ridge", train_eps, False),
        "M2b_physics_interaction_ridge": _eval_split(selected_models["M2b_physics_interaction_ridge"], "M2b_physics_interaction_ridge", train_eps, False),
        "M2b_no_action_ablation": _eval_split(m2b_abl, "M2b_no_action_ablation", train_eps, False),
    }
    pred_tune = {
        "M0_persistence": m0_tune,
        "M1_ridge_H0_full": _eval_split(selected_models["M1_ridge_H0_full"], "M1_ridge_H0_full", tune_eps, True),
        "M2a_physics_ridge": _eval_split(selected_models["M2a_physics_ridge"], "M2a_physics_ridge", tune_eps, False),
        "M2b_physics_interaction_ridge": _eval_split(selected_models["M2b_physics_interaction_ridge"], "M2b_physics_interaction_ridge", tune_eps, False),
        "M2b_no_action_ablation": _eval_split(m2b_abl, "M2b_no_action_ablation", tune_eps, False),
    }

    # Frozen C05/C07 common support (train-only reference)
    t0 = time.perf_counter()
    assert selected_models["M1_ridge_H0_full"].preprocessor is not None
    sup_df, support_summary = compute_row_level_support(train_eps, tune_eps, selected_models["M1_ridge_H0_full"].preprocessor)
    sup_join = sup_df[["episode_id", "origin_s", "target_s", "logged_supported", "common_candidate_supported"]]
    timings["support_s"] = round(time.perf_counter() - t0, 4)

    # Action-response diagnostics
    t0 = time.perf_counter()
    ar_m1 = _action_response_diagnostics("M1_ridge_H0_full", selected_models["M1_ridge_H0_full"], tune_eps, sup_df, pred_tune["M1_ridge_H0_full"], False)
    ar_m2a = _action_response_diagnostics("M2a_physics_ridge", selected_models["M2a_physics_ridge"], tune_eps, sup_df, pred_tune["M2a_physics_ridge"], True)
    ar_m2b = _action_response_diagnostics("M2b_physics_interaction_ridge", selected_models["M2b_physics_interaction_ridge"], tune_eps, sup_df, pred_tune["M2b_physics_interaction_ridge"], True)
    plot_m2b = ar_m2b.pop("_plot_data")
    ar_m1.pop("_plot_data")
    ar_m2a.pop("_plot_data")
    action_responses = {"M1_ridge_H0_full": ar_m1, "M2a_physics_ridge": ar_m2a, "M2b_physics_interaction_ridge": ar_m2b}
    timings["action_response_s"] = round(time.perf_counter() - t0, 4)

    # Model comparisons & paired per-window deltas
    model_summaries = {
        "train": {k: _summarize_model_df(v) for k, v in pred_train.items()},
        "tune": {k: _summarize_model_df(v) for k, v in pred_tune.items()},
    }
    paired_vs_m1 = {k: _paired_model_delta(pred_tune[k], pred_tune["M1_ridge_H0_full"]) for k in ("M0_persistence", "M2a_physics_ridge", "M2b_physics_interaction_ridge", "M2b_no_action_ablation")}
    paired_vs_m0 = {k: _paired_model_delta(pred_tune[k], pred_tune["M0_persistence"]) for k in ("M1_ridge_H0_full", "M2a_physics_ridge", "M2b_physics_interaction_ridge", "M2b_no_action_ablation")}

    # Supported vs unsupported stratification on tune
    sup_strat: dict[str, Any] = {}
    for k in ("M0_persistence", "M1_ridge_H0_full", "M2a_physics_ridge", "M2b_physics_interaction_ridge"):
        df_s = pred_tune[k].merge(sup_join, on=["episode_id", "origin_s", "target_s"], how="left", validate="many_to_one")
        sup_strat[k] = {
            "supported": {t: _summarize_target_df(df_s[(df_s["target"] == t) & df_s["logged_supported"]]) for t in TARGETS},
            "unsupported": {t: _summarize_target_df(df_s[(df_s["target"] == t) & (~df_s["logged_supported"])]) for t in TARGETS},
        }

    # Robustness on 10 frozen C06 dev-only quality fixtures
    t0 = time.perf_counter()
    print("[C07A] Evaluating robustness on 10 frozen C06 dev-only quality fixtures...")
    robustness = _evaluate_robustness(
        {
            "M0_persistence": ("persistence", None),
            "M1_ridge_H0_full": ("m1", selected_models["M1_ridge_H0_full"]),
            "M2a_physics_ridge": ("phys", selected_models["M2a_physics_ridge"]),
            "M2b_physics_interaction_ridge": ("phys", selected_models["M2b_physics_interaction_ridge"]),
        },
        frames,
        specs,
        manifest_path,
    )
    timings["robustness_s"] = round(time.perf_counter() - t0, 4)

    # Save artifacts & round-trip checks
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("model_m2a", "model_m2b", "metrics", "residuals", "diagnostics", "figures"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    art_m2a = selected_models["M2a_physics_ridge"].save(out_dir / "model_m2a", overwrite=overwrite, extra_metadata={"config_sha256": cfg_sha, "split_logical_sha256": contract["sha256"]})
    art_m2b = selected_models["M2b_physics_interaction_ridge"].save(out_dir / "model_m2b", overwrite=overwrite, extra_metadata={"config_sha256": cfg_sha, "split_logical_sha256": contract["sha256"]})

    rt_m2a = PhysicsRidgeActionPredictor.load(out_dir / "model_m2a", verify_integrity=True)
    rt_m2b = PhysicsRidgeActionPredictor.load(out_dir / "model_m2b", verify_integrity=True)
    max_rt_m2a = max(float(np.max(np.abs(selected_models["M2a_physics_ridge"].predict(ep.x).to_numpy() - rt_m2a.predict(ep.x).to_numpy()))) for ep in tune_eps)
    max_rt_m2b = max(float(np.max(np.abs(selected_models["M2b_physics_interaction_ridge"].predict(ep.x).to_numpy() - rt_m2b.predict(ep.x).to_numpy()))) for ep in tune_eps)
    roundtrip = {
        "M2a_max_abs_diff_k": max_rt_m2a,
        "M2b_max_abs_diff_k": max_rt_m2b,
        "verified": bool(max_rt_m2a < 1e-12 and max_rt_m2b < 1e-12),
    }

    for k in ("M2a_physics_ridge", "M2b_physics_interaction_ridge"):
        pred_tune[k].to_csv(out_dir / "residuals" / f"{k}_tune.csv", index=False, lineterminator="\n")

    _write_json(out_dir / "diagnostics" / "dependency_registry.json", dep_registry)
    _write_json(out_dir / "diagnostics" / "physical_feasibility_audit.json", feas_audit)
    _write_json(out_dir / "diagnostics" / "roundtrip_check.json", roundtrip)
    _write_json(out_dir / "metrics" / "alpha_grids.json", {"alpha_grid": list(ALPHA_GRID), "fixed_comparison_alpha": FIXED_ALPHA, "selected_alphas": selected_alphas, "selection_criterion": SELECTION_CRITERION, "tie_breaker": TIE_BREAKER, "grids": variant_grids})
    _write_json(out_dir / "metrics" / "model_comparison.json", {"selected_alphas": selected_alphas, "summaries": model_summaries, "paired_tune_vs_M1": paired_vs_m1, "paired_tune_vs_M0": paired_vs_m0, "support_stratified_tune": sup_strat})
    _write_json(out_dir / "metrics" / "action_responses.json", action_responses)
    _write_json(out_dir / "metrics" / "support_summary.json", support_summary)
    _write_json(out_dir / "metrics" / "robustness_fixtures.json", robustness)
    timings["serialization_s"] = round(time.perf_counter() - t0, 4)

    # Generate 10 deterministic SVG figures
    t0 = time.perf_counter()
    fig_dir = out_dir / "figures"
    figs: list[str] = []
    # 1. Model comparison across 3 targets
    _svg_grouped_bars(
        fig_dir / "01_model_comparison_tune_mae.svg",
        "Tune Row-Weighted MAE Across Models (C07A)",
        "8 tuning source windows (4,560 rows/target); selected alpha per variant",
        list(TARGETS),
        [
            ("M0 Persist", "#64748b", [model_summaries["tune"]["M0_persistence"]["by_target"][t]["row_weighted"]["mae_k"] for t in TARGETS]),
            ("M1 Ridge", "#2563eb", [model_summaries["tune"]["M1_ridge_H0_full"]["by_target"][t]["row_weighted"]["mae_k"] for t in TARGETS]),
            ("M2a Phys", "#0f766e", [model_summaries["tune"]["M2a_physics_ridge"]["by_target"][t]["row_weighted"]["mae_k"] for t in TARGETS]),
            ("M2b Interact", "#7c3aed", [model_summaries["tune"]["M2b_physics_interaction_ridge"]["by_target"][t]["row_weighted"]["mae_k"] for t in TARGETS]),
        ],
        "MAE (K)",
    )
    figs.append("01_model_comparison_tune_mae.svg")

    # 2. Relative improvement vs M1
    _svg_grouped_bars(
        fig_dir / "02_relative_improvement_vs_M1.svg",
        "Relative Tune MAE Reduction vs Original M1 Ridge (%)",
        "Positive = better than M1; negative = worse than M1",
        list(TARGETS),
        [
            ("M0 Persist", "#64748b", [100.0 * paired_vs_m1["M0_persistence"][t]["relative_mae_reduction"] for t in TARGETS]),
            ("M2a Phys", "#0f766e", [100.0 * paired_vs_m1["M2a_physics_ridge"][t]["relative_mae_reduction"] for t in TARGETS]),
            ("M2b Interact", "#7c3aed", [100.0 * paired_vs_m1["M2b_physics_interaction_ridge"][t]["relative_mae_reduction"] for t in TARGETS]),
        ],
        "Relative MAE reduction (%)",
    )
    figs.append("02_relative_improvement_vs_M1.svg")

    # 3. Per-window MAE on Tcw_returnPipe
    wins = sorted(paired_vs_m1["M2a_physics_ridge"]["Tcw_returnPipe"]["by_source_window"].keys())
    _svg_grouped_bars(
        fig_dir / "03_per_window_mae_Tcw_returnPipe.svg",
        "Per-Window Tune MAE — Tcw_returnPipe",
        "All 8 tuning source windows (570 rows each)",
        [w.replace("exp_", "") for w in wins],
        [
            ("M0 Persist", "#64748b", [paired_vs_m0["M1_ridge_H0_full"]["Tcw_returnPipe"]["by_source_window"][w]["ref_mae_k"] for w in wins]),
            ("M1 Ridge", "#2563eb", [paired_vs_m1["M2a_physics_ridge"]["Tcw_returnPipe"]["by_source_window"][w]["ref_mae_k"] for w in wins]),
            ("M2a Phys", "#0f766e", [paired_vs_m1["M2a_physics_ridge"]["Tcw_returnPipe"]["Tcw_returnPipe"]["cand_mae_k"] if False else paired_vs_m1["M2a_physics_ridge"]["Tcw_returnPipe"]["by_source_window"][w]["cand_mae_k"] for w in wins]),
            ("M2b Interact", "#7c3aed", [paired_vs_m1["M2b_physics_interaction_ridge"]["Tcw_returnPipe"]["by_source_window"][w]["cand_mae_k"] for w in wins]),
        ],
        "MAE (K)",
    )
    figs.append("03_per_window_mae_Tcw_returnPipe.svg")

    # 4. M2b action-response distribution
    _svg_histogram(
        fig_dir / "04_m2b_action_response_dist.svg",
        "M2b Context-Dependent Action Response — Tcw_returnPipe",
        "delta_y = y_hat(286.15 K) - y_hat(285.95 K) across 4,560 tune origins",
        plot_m2b["Tcw_returnPipe"],
        "Predicted delta Tcw_returnPipe (K)",
    )
    figs.append("04_m2b_action_response_dist.svg")

    # 5. M2b response vs Q_chw
    _svg_scatter_xy(
        fig_dir / "05_m2b_response_vs_Q_chw.svg",
        "M2b Action Response vs Estimated Cooling Load (Q_chw)",
        "Tcw_returnPipe predicted shift for 285.95 -> 286.15 K",
        plot_m2b["qchw"],
        plot_m2b["Tcw_returnPipe"],
        "phys_Q_chw_mw (MW)",
        "Predicted delta Tcw_returnPipe (K)",
    )
    figs.append("05_m2b_response_vs_Q_chw.svg")

    # 6. M2b response vs Mchw
    _svg_scatter_xy(
        fig_dir / "06_m2b_response_vs_Mchw.svg",
        "M2b Action Response vs Chilled-Water Mass Flow (Mchw)",
        "Tcw_returnPipe predicted shift for 285.95 -> 286.15 K",
        plot_m2b["mchw"],
        plot_m2b["Tcw_returnPipe"],
        "Mchw_lag0 (kg/s)",
        "Predicted delta Tcw_returnPipe (K)",
    )
    figs.append("06_m2b_response_vs_Mchw.svg")

    # 7. Clean vs degraded robustness (Tcw_returnPipe)
    rmodels = ["M0_persistence", "M1_ridge_H0_full", "M2a_physics_ridge", "M2b_physics_interaction_ridge"]
    _svg_grouped_bars(
        fig_dir / "07_clean_vs_degraded_Tcw_returnPipe.svg",
        "Clean vs Degraded MAE — Tcw_returnPipe (10 C06 Fixtures)",
        "Derived physics features recomputed from transformed runtime observations",
        ["M0 Persist", "M1 Ridge", "M2a Phys", "M2b Interact"],
        [
            ("Clean", "#16a34a", [robustness["by_model"][m]["overall_by_target"]["Tcw_returnPipe"]["clean_mae_k"] for m in rmodels]),
            ("Degraded", "#dc2626", [robustness["by_model"][m]["overall_by_target"]["Tcw_returnPipe"]["degraded_mae_k"] for m in rmodels]),
        ],
        "MAE (K)",
    )
    figs.append("07_clean_vs_degraded_Tcw_returnPipe.svg")

    # 8. Corruption amplification vs M1
    _svg_grouped_bars(
        fig_dir / "08_corruption_amplification_vs_M1.svg",
        "Degradation delta_MAE Across Targets (10 C06 Fixtures)",
        "delta_MAE = degraded_MAE - clean_MAE (lower = more robust)",
        list(TARGETS),
        [
            ("M1 Ridge", "#2563eb", [robustness["by_model"]["M1_ridge_H0_full"]["overall_by_target"][t]["delta_mae_k"] for t in TARGETS]),
            ("M2a Phys", "#0f766e", [robustness["by_model"]["M2a_physics_ridge"]["overall_by_target"][t]["delta_mae_k"] for t in TARGETS]),
            ("M2b Interact", "#7c3aed", [robustness["by_model"]["M2b_physics_interaction_ridge"]["overall_by_target"][t]["delta_mae_k"] for t in TARGETS]),
        ],
        "Degradation delta MAE (K)",
    )
    figs.append("08_corruption_amplification_vs_M1.svg")

    # 9. Supported vs unsupported tune MAE (Tcw_returnPipe)
    _svg_grouped_bars(
        fig_dir / "09_supported_vs_unsupported_Tcw_returnPipe.svg",
        "Supported (n=410) vs Unsupported (n=4,150) Tune MAE",
        "Tcw_returnPipe using frozen C05/C07 train-only logged-action support",
        ["M0 Persist", "M1 Ridge", "M2a Phys", "M2b Interact"],
        [
            ("Supported", "#16a34a", [sup_strat[m]["supported"]["Tcw_returnPipe"]["row_weighted"]["mae_k"] for m in rmodels]),
            ("Unsupported", "#ea580c", [sup_strat[m]["unsupported"]["Tcw_returnPipe"]["row_weighted"]["mae_k"] for m in rmodels]),
        ],
        "MAE (K)",
    )
    figs.append("09_supported_vs_unsupported_Tcw_returnPipe.svg")

    # 10. Physical feature validity rates (train)
    fnames = ["phys_dT_chw_k", "phys_dT_cw_k", "phys_Q_chw_mw", "phys_Q_cw_mw", "phys_Q_diff_mw", "phys_Q_ratio"]
    _svg_grouped_bars(
        fig_dir / "10_physical_feature_validity_train.svg",
        "Training Physical-Feature Validity Rates",
        "14,820 aligned training rows; clean Q1/Q2 C04 observations",
        [f.replace("phys_", "") for f in fnames],
        [("Valid (%)", "#0284c7", [100.0 * feas_audit["feature_distributions"][f]["valid_rate"] for f in fnames])],
        "Valid rate (%)",
    )
    figs.append("10_physical_feature_validity_train.svg")
    timings["figures_s"] = round(time.perf_counter() - t0, 4)
    timings["total_s"] = round(time.perf_counter() - t_start, 4)

    manifest = {
        "checkpoint": "C07A",
        "config_path": str(config_path.as_posix()),
        "config_sha256": cfg_sha,
        "schema_version": SCHEMA_VERSION,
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
        "split_physical_sha256": phys_sha,
        "selected_alphas": selected_alphas,
        "m3_greybox_verdict": feas_audit["m3_greybox_feasibility"]["verdict"],
        "artifacts": {"model_m2a": art_m2a, "model_m2b": art_m2b},
        "roundtrip_check": roundtrip,
        "figures": figs,
        "stage_timings_s": timings,
        "gate_a_status": "BLOCKED",
        "upstream_permission": "UNCONFIRMED",
        "final_evaluation": "PENDING",
        "statistical_independence_verified": False,
    }
    _write_json(out_dir / "run_manifest.json", manifest)
    print(f"[C07A] Complete in {timings['total_s']:.2f}s. Artifacts saved to {out_dir}.")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="C07A physics-informed Ridge/ARX experiment pipeline.")
    parser.add_argument("--out", type=Path, default=Path("artifacts/c07a_real_01"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--c04-root", type=Path, default=DEFAULT_C04_ROOT)
    parser.add_argument("--c04-verify", type=Path, default=DEFAULT_C04_VERIFY)
    parser.add_argument("--manifest", type=Path, default=Path("data/quality_manifest.yaml"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    run_c07a_pipeline(
        out_dir=args.out,
        config_path=args.config,
        c04_root=args.c04_root,
        c04_verify=args.c04_verify,
        manifest_path=args.manifest,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
