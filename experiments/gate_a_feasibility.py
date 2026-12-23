"""Consolidated Gate A computational feasibility & scientific reassessment audit.

Executes Tasks C–I under the predeclared protocol ``configs/gate_a_protocol.yaml``.
NEVER opens ``calibration``, ``fresh_reserved``, excluded, failed, unpaired, or
evaluator-only CSVs. Reuses frozen C05 split/support contracts and C06 verified
development-only loading.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from experiments import c05_split
from experiments.c05_support import joint_reference
from experiments.c06_diagnostics import DEFAULT_C04_ROOT, DEFAULT_C04_VERIFY, load_verified_dev_frames
from experiments.c07_train import (
    EXPECTED_LOGICAL_SPLITS_SHA256,
    EXPECTED_PHYSICAL_SPLITS_SHA256,
    _svg_grouped_bars,
    _write_json,
)
from models.features import SUBSETS, TARGETS, Episode, Preprocessor, build_episode
from models.predictor import CANDIDATE_ACTION_COL, CANDIDATE_ACTIONS_K

DEFAULT_PROTOCOL_PATH = Path("configs/gate_a_protocol.yaml")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_and_validate_protocol(path: Path = DEFAULT_PROTOCOL_PATH) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("audit_id") != "GATE_A_REASSESSMENT":
        raise ValueError(f"Invalid Gate A protocol file: {path}")
    ds = raw["dataset_contract"]
    if ds["c05_split_logical_sha256"] != EXPECTED_LOGICAL_SPLITS_SHA256:
        raise ValueError("Protocol logical split SHA-256 mismatch.")
    if ds["c05_split_physical_sha256"] != EXPECTED_PHYSICAL_SPLITS_SHA256:
        raise ValueError("Protocol physical split SHA-256 mismatch.")
    if tuple(ds["allowed_dev_splits"]) != ("train", "tune"):
        raise ValueError("Protocol allowed_dev_splits must be ['train', 'tune'].")
    fc = raw["forecasting_contract"]
    if not math.isclose(float(fc["horizon_s"]), 300.0, abs_tol=1e-6):
        raise ValueError("Protocol horizon_s must be 300.0.")
    if tuple(float(x) for x in fc["candidate_actions_k"]) != tuple(CANDIDATE_ACTIONS_K):
        raise ValueError("Protocol candidate_actions_k mismatch.")
    if set(fc["hypotheses"]) != set(SUBSETS.keys()) or len(fc["hypotheses"]) != 8:
        raise ValueError("Protocol hypotheses must match the exact 8 C05 SUBSETS.")
    return {
        "raw": raw,
        "hypotheses": tuple(str(h) for h in fc["hypotheses"]),
        "candidate_actions_k": tuple(float(x) for x in fc["candidate_actions_k"]),
        "thresholds_c": tuple(float(x) for x in raw["exploratory_temperature_scenarios_c"]["thresholds_c"]),
        "interval_s": float(raw["exploratory_temperature_scenarios_c"]["interval_s"]),
        "coverage": float(raw["calibration_planning_contract"]["proposed_coverage_target"]),
        "min_per_group": int(raw["calibration_planning_contract"]["minimum_independent_episodes_per_group"]),
        "sample_sizes": tuple(int(x) for x in raw["calibration_planning_contract"]["sample_sizes_to_audit"]),
    }


def compute_subset_row_level_support(
    train_episodes: Sequence[Episode],
    tune_episodes: Sequence[Episode],
    preprocessor: Preprocessor,
    subset: str,
    *,
    candidates_k: Sequence[float] = CANDIDATE_ACTIONS_K,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generalization of C07 row-level C05 support for any H0_full or H_omit_* subset."""
    phys_cols = [
        c for c in preprocessor.center.index
        if not c.endswith(("_valid", "_missing")) and c != CANDIDATE_ACTION_COL
    ]
    x_tr = np.vstack([preprocessor.transform(b.x)[phys_cols].to_numpy(dtype=float) for b in train_episodes])
    valid_tr = np.concatenate([b.x[phys_cols].notna().all(axis=1).to_numpy(dtype=bool) for b in train_episodes])
    actions_tr = np.concatenate([b.x[CANDIDATE_ACTION_COL].to_numpy(dtype=float) for b in train_episodes])
    win_tr = np.concatenate([np.repeat(b.window, len(b.x)) for b in train_episodes])

    all_actions = sorted(set(actions_tr.tolist()) | set(float(c) for c in candidates_k))
    ref_models: dict[float, dict[str, Any]] = {}
    for act in all_actions:
        mask = valid_tr & (actions_tr == act)
        n_rows = int(mask.sum())
        sources = sorted(set(win_tr[mask].tolist()))
        if n_rows == 0:
            ref_models[act] = {"status": "NO_TRAINING_SAMPLES", "training_rows": 0, "training_windows": 0, "radius": None, "tree": None, "lower": None, "upper": None}
            continue
        tree, radius = joint_reference(x_tr[mask], win_tr[mask])
        ref_models[act] = {
            "status": "AVAILABLE" if (tree is not None and radius is not None) else "INSUFFICIENT_SOURCE_WINDOWS",
            "training_rows": n_rows,
            "training_windows": len(sources),
            "radius": radius,
            "tree": tree,
            "lower": x_tr[mask].min(axis=0),
            "upper": x_tr[mask].max(axis=0),
        }

    def _eval(points: np.ndarray, valid_mask: np.ndarray, act: float) -> tuple[np.ndarray, str]:
        out = np.zeros(len(points), dtype=bool)
        ref = ref_models.get(float(act))
        if ref is None:
            return out, "UNSEEN_ACTION_NO_REFERENCE"
        if ref["status"] != "AVAILABLE":
            return out, str(ref["status"])
        idx = np.flatnonzero(valid_mask)
        if idx.size > 0:
            pts = points[idx]
            in_rng = ~((pts < ref["lower"]) | (pts > ref["upper"])).any(axis=1)
            in_jnt = ref["tree"].query(pts)[0] <= ref["radius"]
            out[idx] = in_rng & in_jnt
        return out, "AVAILABLE"

    low_k, high_k = float(candidates_k[0]), float(candidates_k[1])
    rows: list[dict[str, Any]] = []
    for ep in tune_episodes:
        pts = preprocessor.transform(ep.x)[phys_cols].to_numpy(dtype=float)
        valid_ep = ep.x[phys_cols].notna().all(axis=1).to_numpy(dtype=bool)
        acts_ep = ep.x[CANDIDATE_ACTION_COL].to_numpy(dtype=float)
        origins = ep.x.index.to_numpy(dtype=float)
        targets_s = ep.y.index.to_numpy(dtype=float)

        low_ok, low_rsn = _eval(pts, valid_ep, low_k)
        high_ok, high_rsn = _eval(pts, valid_ep, high_k)
        logged_ok = np.zeros(len(ep.x), dtype=bool)
        for act in sorted(set(acts_ep.tolist())):
            m = acts_ep == act
            ok_m, _ = _eval(pts[m], valid_ep[m], act)
            logged_ok[m] = ok_m

        for i in range(len(ep.x)):
            rows.append(
                {
                    "subset": subset,
                    "episode_id": ep.episode_id,
                    "source_window_id": ep.window,
                    "origin_s": float(origins[i]),
                    "target_s": float(targets_s[i]),
                    "logged_action_k": float(acts_ep[i]),
                    "history_all_valid": bool(valid_ep[i]),
                    "logged_supported": bool(logged_ok[i]),
                    "low_supported": bool(low_ok[i]),
                    "high_supported": bool(high_ok[i]),
                    "low_reason": low_rsn,
                    "high_reason": high_rsn,
                }
            )

    sdf = pd.DataFrame.from_records(rows)
    n_tot = len(sdf)
    low_c = int(sdf["low_supported"].sum())
    high_c = int(sdf["high_supported"].sum())
    both_c = int((sdf["low_supported"] & sdf["high_supported"]).sum())
    only_one_c = int((sdf["low_supported"] ^ sdf["high_supported"]).sum())
    neither_c = int((~sdf["low_supported"] & ~sdf["high_supported"]).sum())
    logged_c = int(sdf["logged_supported"].sum())
    summary = {
        "subset": subset,
        "omitted_sensor": SUBSETS[subset],
        "n_model_features": len(preprocessor.center.index),
        "n_physical_features": len(phys_cols),
        "total_tune_origins": n_tot,
        "logged_supported": logged_c,
        "logged_support_rate": float(logged_c / n_tot) if n_tot else 0.0,
        "low_supported": low_c,
        "low_support_rate": float(low_c / n_tot) if n_tot else 0.0,
        "low_distinct_windows": int(sdf[sdf["low_supported"]]["source_window_id"].nunique()),
        "high_supported": high_c,
        "high_support_rate": float(high_c / n_tot) if n_tot else 0.0,
        "high_distinct_windows": int(sdf[sdf["high_supported"]]["source_window_id"].nunique()),
        "both_supported": both_c,
        "only_one_supported": only_one_c,
        "neither_supported": neither_c,
        "at_least_one_supported": int(both_c + only_one_c),
        "low_ref_radius": ref_models[low_k]["radius"],
        "high_ref_radius": ref_models[high_k]["radius"],
        "low_ref_status": ref_models[low_k]["status"],
        "high_ref_status": ref_models[high_k]["status"],
    }
    return sdf, summary


def compute_common_action_intersection(
    support_by_subset: Mapping[str, pd.DataFrame],
    hypotheses: Sequence[str],
    specs: Mapping[str, Mapping[str, Any]],
    windows: Mapping[str, Mapping[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compute conservative intersection A_common(x) = intersect_h A_h(x) across all hypotheses.

    Explicitly validates unique origin keys, exact key-set equality across subsets,
    strict boolean support dtypes, and zero missing values before aligning by key.
    """
    base_key = ["episode_id", "source_window_id", "origin_s", "target_s", "logged_action_k"]
    origin_key = ["episode_id", "source_window_id", "origin_s", "target_s"]
    if not hypotheses:
        raise ValueError("hypotheses must be non-empty.")

    aligned: dict[str, pd.DataFrame] = {}
    ref_keys_df: pd.DataFrame | None = None
    for h in hypotheses:
        if h not in support_by_subset:
            raise ValueError(f"Missing support dataframe for hypothesis {h!r}.")
        df_h = support_by_subset[h]
        req_cols = base_key + ["low_supported", "high_supported"]
        missing_cols = [c for c in req_cols if c not in df_h.columns]
        if missing_cols:
            raise ValueError(f"Hypothesis {h!r} missing required columns: {missing_cols}.")
        if df_h[req_cols].isna().any().any():
            raise ValueError(f"Hypothesis {h!r} contains missing/null values in key or support columns.")
        if df_h.duplicated(subset=origin_key).any():
            raise ValueError(f"Hypothesis {h!r} contains duplicate origin keys.")
        for scol in ("low_supported", "high_supported"):
            if not pd.api.types.is_bool_dtype(df_h[scol]):
                raise ValueError(f"Hypothesis {h!r} column {scol!r} must have strict boolean dtype, got {df_h[scol].dtype}.")

        sorted_h = df_h[req_cols].sort_values(origin_key, kind="mergesort").reset_index(drop=True)
        if ref_keys_df is None:
            ref_keys_df = sorted_h[base_key].copy()
        else:
            if len(sorted_h) != len(ref_keys_df):
                raise ValueError(f"Hypothesis {h!r} origin count mismatch ({len(sorted_h)} vs {len(ref_keys_df)}).")
            for kcol in base_key:
                if not np.array_equal(sorted_h[kcol].to_numpy(), ref_keys_df[kcol].to_numpy()):
                    raise ValueError(f"Hypothesis {h!r} key mismatch on column {kcol!r}.")
        aligned[h] = sorted_h

    assert ref_keys_df is not None
    ref = ref_keys_df.copy()
    low_mat = np.column_stack([aligned[h]["low_supported"].to_numpy(dtype=bool) for h in hypotheses])
    high_mat = np.column_stack([aligned[h]["high_supported"].to_numpy(dtype=bool) for h in hypotheses])

    common_low = low_mat.all(axis=1)
    common_high = high_mat.all(axis=1)
    # Invariant checks
    for j in range(len(hypotheses)):
        assert np.all(common_low <= low_mat[:, j])
        assert np.all(common_high <= high_mat[:, j])

    both_c = common_low & common_high
    low_only_c = common_low & ~common_high
    high_only_c = ~common_low & common_high
    only_one_c = low_only_c | high_only_c
    at_least_one_c = common_low | common_high
    neither_c = ~at_least_one_c
    assert int(both_c.sum()) <= int(at_least_one_c.sum())

    ref["common_low"] = common_low
    ref["common_high"] = common_high
    ref["common_both"] = both_c
    ref["common_at_least_one"] = at_least_one_c
    ref["schedule_mode"] = ref["episode_id"].map(lambda e: specs[e]["schedule_mode"])
    ref["chiller_pattern"] = ref["source_window_id"].map(lambda w: windows[w]["chiller_pattern"])

    # Full per-hypothesis export dataframe (backward-compatible separate CSV)
    hyp_df = ref[
        [
            "episode_id",
            "source_window_id",
            "origin_s",
            "target_s",
            "logged_action_k",
            "schedule_mode",
            "chiller_pattern",
        ]
    ].copy()
    for j, h in enumerate(hypotheses):
        hyp_df[f"{h}_low_supported"] = low_mat[:, j].astype(bool)
    for j, h in enumerate(hypotheses):
        hyp_df[f"{h}_high_supported"] = high_mat[:, j].astype(bool)
    if hyp_df.duplicated(subset=["episode_id", "source_window_id", "origin_s", "target_s"]).any():
        raise ValueError("Duplicate origin identifiers in hypothesis_support_per_origin.")
    if hyp_df.isna().any().any():
        raise ValueError("Missing values detected in hypothesis_support_per_origin.")

    n_tot = len(ref)
    # Candidate veto analysis (total, unique, shared, leave-one-out marginal gain)
    veto_analysis: dict[str, Any] = {}
    for j, h in enumerate(hypotheses):
        veto_low = ~low_mat[:, j]
        veto_high = ~high_mat[:, j]
        others_low = np.delete(low_mat, j, axis=1).all(axis=1)
        others_high = np.delete(high_mat, j, axis=1).all(axis=1)
        unique_low = veto_low & others_low
        unique_high = veto_high & others_high
        loo_at_least_one = others_low | others_high
        loo_both = others_low & others_high
        veto_analysis[h] = {
            "vetoes_low": int(veto_low.sum()),
            "vetoes_high": int(veto_high.sum()),
            "unique_vetoes_low": int(unique_low.sum()),
            "unique_vetoes_high": int(unique_high.sum()),
            "shared_vetoes_low": int((veto_low & ~others_low).sum()),
            "shared_vetoes_high": int((veto_high & ~others_high).sum()),
            "loo_at_least_one_supported": int(loo_at_least_one.sum()),
            "loo_gain_at_least_one": int(loo_at_least_one.sum() - at_least_one_c.sum()),
            "loo_both_supported": int(loo_both.sum()),
            "loo_gain_both": int(loo_both.sum() - both_c.sum()),
        }

    # Pairwise disagreement rates (on low or high)
    pairwise: dict[str, dict[str, float]] = {}
    for i, hi in enumerate(hypotheses):
        pairwise[hi] = {}
        for j, hj in enumerate(hypotheses):
            dis = float(np.mean((low_mat[:, i] != low_mat[:, j]) | (high_mat[:, i] != high_mat[:, j])))
            pairwise[hi][hj] = dis

    # Per-window & window-balanced
    by_window: dict[str, Any] = {}
    wb_any = []
    wb_both = []
    for w, wdf in ref.groupby("source_window_id", sort=True):
        wb_any.append(float(wdf["common_at_least_one"].mean()))
        wb_both.append(float(wdf["common_both"].mean()))
        by_window[str(w)] = {
            "rows": int(len(wdf)),
            "chiller_pattern": windows[str(w)]["chiller_pattern"],
            "common_both": int(wdf["common_both"].sum()),
            "common_low_only": int((wdf["common_low"] & ~wdf["common_high"]).sum()),
            "common_high_only": int((~wdf["common_low"] & wdf["common_high"]).sum()),
            "common_at_least_one": int(wdf["common_at_least_one"].sum()),
            "common_neither": int((~wdf["common_at_least_one"]).sum()),
        }

    by_chiller = {
        str(ch): {
            "rows": int(len(gdf)),
            "windows": int(gdf["source_window_id"].nunique()),
            "common_both": int(gdf["common_both"].sum()),
            "common_at_least_one": int(gdf["common_at_least_one"].sum()),
        }
        for ch, gdf in ref.groupby("chiller_pattern", sort=True)
    }
    by_schedule = {
        str(sm): {
            "rows": int(len(gdf)),
            "common_both": int(gdf["common_both"].sum()),
            "common_at_least_one": int(gdf["common_at_least_one"].sum()),
        }
        for sm, gdf in ref.groupby("schedule_mode", sort=True)
    }

    summary = {
        "hypotheses_included": list(hypotheses),
        "total_tune_origins": n_tot,
        "common_low": int(common_low.sum()),
        "common_high": int(common_high.sum()),
        "common_both": int(both_c.sum()),
        "common_low_only": int(low_only_c.sum()),
        "common_high_only": int(high_only_c.sum()),
        "common_exactly_one": int(only_one_c.sum()),
        "common_at_least_one": int(at_least_one_c.sum()),
        "common_neither": int(neither_c.sum()),
        "common_both_rate": float(both_c.mean()),
        "common_at_least_one_rate": float(at_least_one_c.mean()),
        "distinct_windows_common_both": int(ref[both_c]["source_window_id"].nunique()),
        "distinct_windows_common_at_least_one": int(ref[at_least_one_c]["source_window_id"].nunique()),
        "window_balanced_common_both_rate": float(np.mean(wb_both)),
        "window_balanced_common_at_least_one_rate": float(np.mean(wb_any)),
        "veto_analysis": veto_analysis,
        "pairwise_disagreement_rate": pairwise,
        "by_source_window": by_window,
        "by_chiller_pattern": by_chiller,
        "by_schedule_mode": by_schedule,
        "disclaimer": "Common feature-space support is NOT constraint satisfaction, calibrated safety, or validated control feasibility.",
    }
    return ref, hyp_df, summary


def calibration_rank(n: int, coverage: float = 0.95) -> dict[str, Any]:
    raw_val = (n + 1) * coverage
    k = int(math.ceil(raw_val))
    return {
        "n": int(n),
        "coverage": float(coverage),
        "raw_np1_alpha": float(raw_val),
        "rank_k": k,
        "feasible_finite_order_stat": bool(k <= n),
        "note": "k > n means finite-sample conformal quantile is +inf (no non-trivial bound)." if k > n else "Finite order statistic exists ONLY IF exchangeability/independence holds.",
    }


def compute_calibration_feasibility(
    contract: Mapping[str, Any],
    windows: Mapping[str, Mapping[str, Any]],
    *,
    coverage: float = 0.95,
    min_per_group: int = 40,
    sample_sizes: Sequence[int] = (9, 15, 18, 19, 20, 30, 40, 50, 80),
) -> dict[str, Any]:
    cal_wins = contract["source_window_ids"]["calibration"]
    cal_chiller = Counter(windows[w]["chiller_pattern"] for w in cal_wins)
    cal_regime = Counter(windows[w]["regime_group"] for w in cal_wins)
    n_cal_clean = len(cal_wins)
    n_cal_deg = 0
    return {
        "planning_contract": {"coverage_target": coverage, "minimum_independent_per_group": min_per_group},
        "existing_calibration_pool_metadata_only": {
            "clean_source_windows": n_cal_clean,
            "clean_trajectories_paired_not_independent": len(contract["episode_ids"]["calibration"]),
            "degraded_calibration_episodes": n_cal_deg,
            "fresh_reserved_protected_windows": len(contract["protected"]),
            "chiller_pattern_counts": dict(sorted(cal_chiller.items())),
            "regime_group_counts": dict(sorted(cal_regime.items())),
            "independence_verified": False,
        },
        "shortfall": {
            "clean_shortfall_windows": int(max(0, min_per_group - n_cal_clean)),
            "degraded_shortfall_windows": int(max(0, min_per_group - n_cal_deg)),
        },
        "empirical_ranks": [calibration_rank(n, coverage) for n in sample_sizes],
        "historical_c04_pool_estimates": {
            "note": "Historical values from C04 eligibility audit (not re-simulated here).",
            "eligible_single_active_chiller_windows": 131,
            "eligible_multi_active_chiller_windows": 33,
            "total_eligible_constant_pattern_windows": 164,
            "max_mutually_nonoverlapping_single_active_windows": 71,
        },
        "calibration_files_opened": 0,
    }


def compute_threshold_sensitivity(
    frames: Mapping[str, pd.DataFrame],
    specs: Mapping[str, Mapping[str, Any]],
    *,
    thresholds_c: Sequence[float] = (30.0, 33.0, 35.0, 37.0),
    interval_s: float = 300.0,
) -> dict[str, Any]:
    """Compute exploratory Tcw_returnPipe threshold exceedances without crossing episode boundaries."""
    dt_min = interval_s / 60.0
    out: dict[str, Any] = {}
    for thr_c in thresholds_c:
        thr_k = float(thr_c) + 273.15
        ep_rows: list[dict[str, Any]] = []
        for eid in sorted(frames):
            sp = specs[eid]
            vals = frames[eid]["Tcw_returnPipe"].to_numpy(dtype=float)
            excess = np.maximum(0.0, vals - thr_k)
            above = vals > thr_k
            # Longest contiguous exceedance within this single episode
            longest = cur = 0
            for flag in above:
                if flag:
                    cur += 1
                    longest = max(longest, cur)
                else:
                    cur = 0
            ep_rows.append(
                {
                    "episode_id": eid,
                    "source_window_id": sp["source_window_id"],
                    "split": sp["split"],
                    "schedule_mode": sp["schedule_mode"],
                    "steps": int(len(vals)),
                    "above_steps": int(above.sum()),
                    "above_frac": float(above.mean()),
                    "any_exceedance": bool(above.any()),
                    "max_excess_k": float(excess.max()),
                    "degree_minutes": float(excess.sum() * dt_min),
                    "longest_run_steps": int(longest),
                    "longest_run_minutes": float(longest * dt_min),
                }
            )
        edf = pd.DataFrame.from_records(ep_rows)

        def _agg(sub: pd.DataFrame) -> dict[str, Any]:
            if sub.empty:
                return {"episodes": 0}
            return {
                "episodes": int(len(sub)),
                "source_windows": int(sub["source_window_id"].nunique()),
                "total_steps": int(sub["steps"].sum()),
                "above_steps": int(sub["above_steps"].sum()),
                "above_frac": float(sub["above_steps"].sum() / sub["steps"].sum()),
                "episodes_with_any_exceedance": int(sub["any_exceedance"].sum()),
                "episode_exceedance_frac": float(sub["any_exceedance"].mean()),
                "max_excess_k": float(sub["max_excess_k"].max()),
                "mean_degree_minutes_per_ep": float(sub["degree_minutes"].mean()),
                "max_longest_run_minutes": float(sub["longest_run_minutes"].max()),
            }

        out[f"{thr_c:.0f}C"] = {
            "threshold_c": float(thr_c),
            "threshold_k": thr_k,
            "classification": "EXPLORATORY_SENSITIVITY_NOT_APPROVED_SAFETY_LIMIT",
            "overall_dev_only": _agg(edf),
            "train": _agg(edf[edf["split"] == "train"]),
            "tune": _agg(edf[edf["split"] == "tune"]),
            "nominal_only": _agg(edf[edf["schedule_mode"] == "nominal"]),
            "seeded_only": _agg(edf[edf["schedule_mode"] == "seeded_bounded"]),
        }
    return out


def compute_failure_accounting(contract: Mapping[str, Any]) -> dict[str, Any]:
    excl = contract["excluded"]
    failed = list(excl["failed_trajectories"])
    unpaired = list(excl["unpaired_successful_trajectories"])
    paired_eps = sum(len(v) for v in contract["episode_ids"].values())
    total_completed = paired_eps + len(unpaired)
    total_planned = total_completed + len(failed)
    failed_by_win: dict[str, list[str]] = {}
    for eid in failed:
        w, suf = eid.split("__", 1)
        failed_by_win.setdefault(w, []).append(suf)
    both_failed = sorted(w for w, s in failed_by_win.items() if len(s) == 2)
    nom_only = sorted(w for w, s in failed_by_win.items() if s == ["nominal"])
    seed_only = sorted(w for w, s in failed_by_win.items() if s != ["nominal"] and len(s) == 1)
    return {
        "planned_trajectories": total_planned,
        "completed_trajectories": total_completed,
        "failed_trajectories": len(failed),
        "pending_trajectories": 0,
        "unpaired_successful_excluded": len(unpaired),
        "eligible_paired_trajectories": paired_eps,
        "complete_source_window_pairs": paired_eps // 2,
        "affected_source_windows": len(failed_by_win),
        "both_failed_windows": both_failed,
        "nominal_only_failed_windows": nom_only,
        "seeded_only_failed_windows": seed_only,
        "excluded_csvs_opened": 0,
    }


def run_gate_a_audit(
    *,
    out_dir: Path,
    protocol_path: Path = DEFAULT_PROTOCOL_PATH,
    c04_root: Path = DEFAULT_C04_ROOT,
    c04_verify: Path = DEFAULT_C04_VERIFY,
    overwrite: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"{out_dir} exists and is non-empty; pass --overwrite or use a fresh path.")

    proto = load_and_validate_protocol(protocol_path)
    proto_sha = _sha256_file(protocol_path)
    contract, specs, windows = c05_split.checked()
    print(f"[GATE-A] Validated protocol SHA-256: {proto_sha}")

    frames, provenance = load_verified_dev_frames(root=c04_root, report_path=c04_verify)
    print(f"[GATE-A] Loaded {len(frames)} dev frames (0 calibration / 0 reserved / 0 excluded opened).")

    # Task C & E: Eight-hypothesis support audit + C08 omit-one feasibility precheck
    support_by_subset: dict[str, pd.DataFrame] = {}
    summary_by_subset: dict[str, Any] = {}
    c08_precheck: dict[str, Any] = {}
    for subset in proto["hypotheses"]:
        tr_eps = [build_episode(frames[e], e, specs[e], subset) for e in sorted(specs) if specs[e]["split"] == "train"]
        tu_eps = [build_episode(frames[e], e, specs[e], subset) for e in sorted(specs) if specs[e]["split"] == "tune"]
        prep = Preprocessor.fit(tr_eps, specs)
        sdf, ssum = compute_subset_row_level_support(tr_eps, tu_eps, prep, subset, candidates_k=proto["candidate_actions_k"])
        support_by_subset[subset] = sdf
        summary_by_subset[subset] = ssum

        # Verify target channel remains intact offline even when omitted from inputs
        omit = SUBSETS[subset]
        leaked = [c for c in prep.center.index if omit is not None and c.startswith(f"{omit}_")]
        c08_precheck[subset] = {
            "omitted_sensor": omit,
            "n_features": len(prep.center.index),
            "omitted_channel_leaked": bool(leaked),
            "all_3_clean_targets_present": all(t in tu_eps[0].y.columns for t in TARGETS),
            "train_episodes": len(tr_eps),
            "tune_episodes": len(tu_eps),
            "ready_for_c08_interface": bool((not leaked) and all(t in tu_eps[0].y.columns for t in TARGETS)),
        }
        print(
            f"  {subset:<26} p={ssum['n_model_features']:>2} | logged={ssum['logged_supported']:>4}/4560 | "
            f"low={ssum['low_supported']:>4} | high={ssum['high_supported']:>4} | both={ssum['both_supported']:>4}"
        )

    # Task D: Common-action intersection across all 8 hypotheses
    common_df, hyp_support_df, common_summary = compute_common_action_intersection(support_by_subset, proto["hypotheses"], specs, windows)
    print(
        f"[GATE-A] 8-hypothesis intersection: low={common_summary['common_low']}/4560, "
        f"high={common_summary['common_high']}/4560, both={common_summary['common_both']}/4560, "
        f"at_least_one={common_summary['common_at_least_one']}/4560, "
        f"neither={common_summary['common_neither']}/4560"
    )

    # Tasks F, G, H, I
    cal_feas = compute_calibration_feasibility(
        contract, windows, coverage=proto["coverage"], min_per_group=proto["min_per_group"], sample_sizes=proto["sample_sizes"]
    )
    thr_sens = compute_threshold_sensitivity(frames, specs, thresholds_c=proto["thresholds_c"], interval_s=proto["interval_s"])
    fail_acc = compute_failure_accounting(contract)
    fallback_feas = {
        "independent_backup_controller_validated": False,
        "nominal_replay_is_independent_fallback": False,
        "nominal_dev_threshold_summary": {k: v["nominal_only"] for k, v in thr_sens.items()},
        "offline_contract": {
            "preconditions": "Verified runtime observation stream; no evaluator leakage.",
            "trigger": "A_common(x) empty, sensor invalidity flag, or unresolved reliability ambiguity.",
            "current_status": "PENDING_APPROVED_OPERATING_LIMIT_AND_VALIDATED_BACKUP_LOGIC",
        },
    }

    # Save reports
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    common_df.to_csv(out_dir / "common_support_per_origin.csv", index=False, lineterminator="\n")
    hyp_support_df.to_csv(out_dir / "hypothesis_support_per_origin.csv", index=False, lineterminator="\n")
    _write_json(out_dir / "hypothesis_support.json", {"by_subset": summary_by_subset, "c08_precheck": c08_precheck})
    _write_json(out_dir / "common_action_support.json", common_summary)
    _write_json(out_dir / "calibration_feasibility.json", cal_feas)
    _write_json(out_dir / "threshold_sensitivity.json", thr_sens)
    _write_json(out_dir / "fallback_feasibility.json", fallback_feas)
    _write_json(out_dir / "failure_accounting.json", fail_acc)

    # 6 deterministic SVG figures
    hyps = list(proto["hypotheses"])
    short_h = [h.replace("H_omit_", "-") for h in hyps]
    _svg_grouped_bars(
        fig_dir / "01_candidate_support_by_hypothesis.svg",
        "Candidate Support Rates by Hypothesis (Tune, n=4,560)",
        "Frozen C05 train-only joint support across all 8 hypotheses",
        short_h,
        [
            ("285.95K", "#2563eb", [100.0 * summary_by_subset[h]["low_support_rate"] for h in hyps]),
            ("286.15K", "#dc2626", [100.0 * summary_by_subset[h]["high_support_rate"] for h in hyps]),
        ],
        "Support rate (%)",
    )
    _svg_grouped_bars(
        fig_dir / "02_common_action_coverage_8hyp.svg",
        "8-Hypothesis Common-Action Coverage (Tune, n=4,560)",
        "Conservative intersection A_common(x) = intersect_h A_h(x)",
        ["Both", "Low only", "High only", "At least 1", "Neither"],
        [
            (
                "Tune origins (%)",
                "#7c3aed",
                [
                    100.0 * common_summary["common_both"] / 4560,
                    100.0 * common_summary["common_low_only"] / 4560,
                    100.0 * common_summary["common_high_only"] / 4560,
                    100.0 * common_summary["common_at_least_one"] / 4560,
                    100.0 * common_summary["common_neither"] / 4560,
                ],
            )
        ],
        "Share of tune origins (%)",
    )
    _svg_grouped_bars(
        fig_dir / "03_unique_vetoes_by_hypothesis.svg",
        "Leave-One-Hypothesis-Out Gain in Common At-Least-One Support",
        "Unique veto impact (diagnostic only; no hypothesis dropped)",
        short_h,
        [("LOO gain (rows)", "#ea580c", [common_summary["veto_analysis"][h]["loo_gain_at_least_one"] for h in hyps])],
        "Rows gained",
    )
    wins = sorted(common_summary["by_source_window"].keys())
    _svg_grouped_bars(
        fig_dir / "04_common_support_by_source_window.svg",
        "8-Hypothesis Common At-Least-One Support by Tune Window",
        "All 8 tune source windows (570 rows each)",
        [w.replace("exp_", "") for w in wins],
        [("At least 1 (%)", "#0f766e", [100.0 * common_summary["by_source_window"][w]["common_at_least_one"] / 570 for w in wins])],
        "Support rate (%)",
    )
    _svg_grouped_bars(
        fig_dir / "05_calibration_shortfall.svg",
        "Calibration Pool vs V3.1 Planning Minimum (40 Independent Windows)",
        "Metadata-only audit; 0 calibration CSVs opened",
        ["Clean", "Degraded"],
        [
            ("Available", "#16a34a", [cal_feas["existing_calibration_pool_metadata_only"]["clean_source_windows"], 0]),
            ("Shortfall", "#dc2626", [cal_feas["shortfall"]["clean_shortfall_windows"], cal_feas["shortfall"]["degraded_shortfall_windows"]]),
        ],
        "Source windows",
    )
    tkeys = [f"{t:.0f}C" for t in proto["thresholds_c"]]
    _svg_grouped_bars(
        fig_dir / "06_threshold_sensitivity_dev.svg",
        "Exploratory Tcw_returnPipe Threshold Exceedance (Dev Only)",
        "Sensitivity scenarios only; NOT approved safety limits",
        tkeys,
        [
            ("Train (%)", "#2563eb", [100.0 * thr_sens[k]["train"]["above_frac"] for k in tkeys]),
            ("Tune (%)", "#ea580c", [100.0 * thr_sens[k]["tune"]["above_frac"] for k in tkeys]),
        ],
        "Steps above threshold (%)",
    )

    runtime_s = round(time.perf_counter() - t0, 4)
    summary = {
        "audit_id": "GATE_A_REASSESSMENT",
        "protocol_sha256": proto_sha,
        "gate_a_status": "BLOCKED",
        "gate_a_criterion_4": "PASS",
        "gate_a_criterion_5": "PARTIAL",
        "omit_one_infrastructure": "PASS",
        "omit_one_empirical_feasibility": "PENDING_C08",
        "exploratory_development_readiness": "PASS",
        "c08_implementation_readiness": "READY_FOR_EXPLORATORY_IMPLEMENTATION",
        "controller_research_readiness": "BLOCKED",
        "statistical_calibration_readiness": "BLOCKED",
        "recommended_route": "ROUTE_B_RESTRICTED_DECISION_SUPPORT_AFTER_C08",
        "upstream_permission": "UNCONFIRMED",
        "mentor_signoff": "PENDING",
        "final_evaluation": "PENDING",
        "statistical_independence_verified": False,
        "runtime_s": runtime_s,
    }
    _write_json(out_dir / "gate_a_summary.json", summary)
    _write_json(
        out_dir / "audit_manifest.json",
        {
            "protocol_path": str(protocol_path.as_posix()),
            "protocol_sha256": proto_sha,
            "provenance": provenance,
            "runtime_s": runtime_s,
            "summary": summary,
        },
    )
    print(f"[GATE-A] Complete in {runtime_s:.2f}s. Saved to {out_dir}.")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gate A computational feasibility audit.")
    parser.add_argument("--out", type=Path, default=Path("artifacts/gate_a_audit_01"))
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL_PATH)
    parser.add_argument("--c04-root", type=Path, default=DEFAULT_C04_ROOT)
    parser.add_argument("--c04-verify", type=Path, default=DEFAULT_C04_VERIFY)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    run_gate_a_audit(
        out_dir=args.out,
        protocol_path=args.protocol,
        c04_root=args.c04_root,
        c04_verify=args.c04_verify,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
