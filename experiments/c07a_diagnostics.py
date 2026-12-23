"""Checkpoint C07A — Pre-merge scientific audit & controlled diagnostics (A–E + GT check).

Preserves all existing artifact directories untouched. Writes diagnostic outputs
to a fresh gitignored directory (default ``artifacts/c07a_diagnostics_01``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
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
    _select_best_alpha,
    _svg_grouped_bars,
    _write_json,
)
from experiments.c07a_physics import _paired_clean_degraded_target_stats
from models.features import COMMAND, SENSOR_CHANNELS, SUBSETS, TARGETS, Episode, build_episode, histories
from models.physics_features import (
    CANDIDATE_ACTION_COL,
    CANDIDATE_CENTER_K,
    INTERACTION_FEATURES,
    PHYSICS_FEATURES,
    compute_interaction_features,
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
from models.quality_fixtures import apply_quality_fixture, load_and_validate_quality_manifest

DEFAULT_DIAG_CONFIG = Path("configs/c07a_diagnostics.yaml")
FIXED_ALPHA = 0.1


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _indep_stats(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Independent error metric calculator (does NOT call C06/C07/C07A metric helpers)."""
    err = y_pred - y_true
    ae = np.abs(err)
    return {
        "n": int(err.size),
        "mae_k": float(np.mean(ae)),
        "rmse_k": float(np.sqrt(np.mean(err * err))),
        "bias_k": float(np.mean(err)),
        "median_ae_k": float(np.median(ae)),
        "p95_ae_k": float(np.quantile(ae, 0.95)),
        "max_ae_k": float(np.max(ae)),
    }


def verify_predictions_against_raw_c04(
    frames: Mapping[str, pd.DataFrame],
    specs: Mapping[str, Mapping[str, Any]],
    csv_paths: Mapping[str, Path],
) -> dict[str, Any]:
    """Independently cross-check exported tuning prediction CSVs against raw C04 tune observations."""
    tune_eids = sorted(eid for eid, sp in specs.items() if sp["split"] == "tune")
    raw_rows: list[dict[str, Any]] = []
    persist_rows: list[dict[str, Any]] = []

    for eid in tune_eids:
        df = frames[eid]
        sp = specs[eid]
        if len(df) != 288:
            raise ValueError(f"{eid}: expected 288 rows, got {len(df)}")
        # Origin indices 2..286 -> target indices 3..287 (285 aligned rows)
        for i in range(2, 287):
            origin_s = float(df["obs_time_s"].iloc[i])
            target_s = float(df["obs_time_s"].iloc[i + 1])
            if not math.isclose(target_s - origin_s, 300.0, abs_tol=1e-6):
                raise ValueError(f"{eid}: step {i} horizon != 300.0 s")
            cand_k = float(df[COMMAND].iloc[i + 1])
            for t in TARGETS:
                yt = float(df[t].iloc[i + 1])
                yp0 = float(df[t].iloc[i])
                raw_rows.append(
                    {
                        "episode_id": eid,
                        "source_window_id": sp["source_window_id"],
                        "origin_s": origin_s,
                        "target_s": target_s,
                        "target": t,
                        "y_true_raw": yt,
                        "candidate_k_raw": cand_k,
                    }
                )
                persist_rows.append({"target": t, "y_true": yt, "y_pred": yp0})

    raw_df = pd.DataFrame.from_records(raw_rows)
    if len(raw_df) != 13680:
        raise ValueError(f"Expected 13,680 raw tune records, got {len(raw_df)}")

    pdf_raw = pd.DataFrame.from_records(persist_rows)
    indep_persist = {
        t: _indep_stats(
            pdf_raw[pdf_raw["target"] == t]["y_true"].to_numpy(dtype=float),
            pdf_raw[pdf_raw["target"] == t]["y_pred"].to_numpy(dtype=float),
        )
        for t in TARGETS
    }

    checks: dict[str, Any] = {}
    key = ["episode_id", "source_window_id", "origin_s", "target_s", "target"]
    for label, path in csv_paths.items():
        if not path.is_file():
            checks[label] = {"status": "NOT_FOUND", "path": str(path.as_posix())}
            continue
        pred = pd.read_csv(path)
        if pred.duplicated(subset=key).any():
            raise ValueError(f"{label}: duplicate prediction keys found in {path}")
        if len(pred) != 13680:
            raise ValueError(f"{label}: expected 13,680 rows, got {len(pred)}")
        merged = raw_df.merge(pred, on=key, how="inner", validate="one_to_one")
        if len(merged) != 13680:
            raise ValueError(f"{label}: key alignment mismatch ({len(merged)} vs 13680)")
        max_yt_diff = float(np.max(np.abs(merged["y_true_raw"].to_numpy() - merged["y_true"].to_numpy())))
        max_ck_diff = float(np.max(np.abs(merged["candidate_k_raw"].to_numpy() - merged["candidate_k"].to_numpy())))
        if max_yt_diff > 1e-12 or max_ck_diff > 1e-12:
            raise ValueError(f"{label}: raw ground-truth or candidate_k mismatch ({max_yt_diff}, {max_ck_diff})")
        metrics = {
            t: _indep_stats(
                merged[merged["target"] == t]["y_true_raw"].to_numpy(dtype=float),
                merged[merged["target"] == t]["y_pred"].to_numpy(dtype=float),
            )
            for t in TARGETS
        }
        checks[label] = {
            "status": "VERIFIED",
            "path": str(path.as_posix()),
            "rows": int(len(merged)),
            "episodes": int(merged["episode_id"].nunique()),
            "source_windows": int(merged["source_window_id"].nunique()),
            "max_abs_y_true_diff_k": max_yt_diff,
            "max_abs_candidate_k_diff_k": max_ck_diff,
            "metrics_by_target": metrics,
        }

    return {
        "tune_episodes": len(tune_eids),
        "tune_source_windows": int(raw_df["source_window_id"].nunique()),
        "rows_per_target": 4560,
        "total_records_per_model": 13680,
        "calibration_files_opened": 0,
        "independent_persistence": indep_persist,
        "csv_checks": checks,
    }


# ---------------------------------------------------------------------------
# Diagnostic B: Persistence-Correction Ridge (M4_delta_ridge)
# ---------------------------------------------------------------------------

class DeltaRidgePredictor:
    """Fits delta_y(t+1) = y(t+1) - y_runtime(t) on the unchanged C07 65-feature schema.

    Uses the runtime target reading y_runtime(t) as persistence anchor. If the anchor
    is missing or invalid, prediction is NaN (available=False) — never substitutes
    clean reference values.
    """

    def __init__(self, alpha: float = 0.1, include_candidate_action: bool = True) -> None:
        self.alpha = float(alpha)
        self.include_candidate_action = bool(include_candidate_action)
        self.inner = RidgeActionPredictor(
            PredictorConfig(subset=HYPOTHESIS_FULL, alpha=self.alpha, include_candidate_action=self.include_candidate_action)
        )

    def fit(self, train_episodes: Sequence[Episode], specs: Mapping[str, Mapping[str, Any]], *, split_sha256: str | None = None) -> "DeltaRidgePredictor":
        delta_eps: list[Episode] = []
        for ep in train_episodes:
            anchor = pd.DataFrame(
                {t: pd.to_numeric(ep.x[f"{t}_lag0"], errors="coerce").to_numpy(dtype=float) for t in TARGETS},
                index=ep.y.index,
            )
            delta_y = ep.y[list(TARGETS)] - anchor[list(TARGETS)]
            if not np.isfinite(delta_y.to_numpy(dtype=float)).all():
                raise ValueError(f"Non-finite delta target in training episode {ep.episode_id}")
            delta_eps.append(Episode(ep.episode_id, ep.window, ep.subset, ep.x, delta_y))
        self.inner.fit(delta_eps, specs, split_sha256=split_sha256)
        return self

    def predict_frame(
        self,
        runtime_obs_frame: pd.DataFrame,
        clean_reference_frame: pd.DataFrame,
        spec: Mapping[str, Any],
        *,
        model_name: str = "M4_delta_ridge",
    ) -> pd.DataFrame:
        x = histories(runtime_obs_frame.iloc[:-1], runtime_obs_frame[COMMAND].iloc[3:], SUBSETS[HYPOTHESIS_FULL])
        delta_pred = self.inner.predict(x)
        y_clean = clean_reference_frame.iloc[3:][list(TARGETS)].copy()
        origin_s = x.index.to_numpy(dtype=float)
        target_s = clean_reference_frame["obs_time_s"].iloc[3:].to_numpy(dtype=float)
        cand_k = x[CANDIDATE_ACTION_COL].to_numpy(dtype=float)

        rows: list[dict[str, Any]] = []
        for t in TARGETS:
            lag0 = pd.to_numeric(x[f"{t}_lag0"], errors="coerce").to_numpy(dtype=float)
            lag0_valid = x[f"{t}_lag0_valid"].to_numpy(dtype=bool) & np.isfinite(lag0)
            y_pred = np.where(lag0_valid, lag0 + delta_pred[t].to_numpy(dtype=float), np.nan)
            y_true = pd.to_numeric(y_clean[t], errors="coerce").to_numpy(dtype=float)
            avail = lag0_valid & np.isfinite(y_pred) & np.isfinite(y_true)
            err = np.where(avail, y_pred - y_true, np.nan)
            for i in range(len(x)):
                rows.append(
                    {
                        "model_name": model_name,
                        "episode_id": spec["episode_id"],
                        "source_window_id": spec["source_window_id"],
                        "split": spec["split"],
                        "origin_s": float(origin_s[i]),
                        "target_s": float(target_s[i]),
                        "candidate_k": float(cand_k[i]),
                        "target": t,
                        "y_pred": float(y_pred[i]) if np.isfinite(y_pred[i]) else np.nan,
                        "y_true": float(y_true[i]) if np.isfinite(y_true[i]) else np.nan,
                        "error_k": float(err[i]) if np.isfinite(err[i]) else np.nan,
                        "available": bool(avail[i]),
                        "anchor_valid": bool(lag0_valid[i]),
                    }
                )
        return pd.DataFrame.from_records(rows)


# ---------------------------------------------------------------------------
# Diagnostic A: Feature-family ablation at fixed alpha = 0.1
# ---------------------------------------------------------------------------

def _fit_and_eval_feature_subset(
    name: str,
    selected_phys: Sequence[str],
    include_interactions: bool,
    train_eps: Sequence[Episode],
    tune_eps: Sequence[Episode],
    frames: Mapping[str, pd.DataFrame],
    specs: Mapping[str, Mapping[str, Any]],
    fixtures: Sequence[Any],
    alpha: float = FIXED_ALPHA,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    def _build_full(x_base: pd.DataFrame, ctx_mu: dict[str, float] | None = None, ctx_sd: dict[str, float] | None = None) -> pd.DataFrame:
        parts = [x_base]
        if selected_phys:
            p_df, _ = compute_physics_features(x_base, subset=HYPOTHESIS_FULL)
            parts.append(p_df[list(selected_phys)])
        comb = pd.concat(parts, axis=1)
        if include_interactions:
            p_all, _ = compute_physics_features(x_base, subset=HYPOTHESIS_FULL)
            bp = pd.concat([x_base, p_all], axis=1)
            assert ctx_mu is not None and ctx_sd is not None
            int_df, _ = compute_interaction_features(bp, ctx_mu, ctx_sd, subset=HYPOTHESIS_FULL, candidate_center_k=CANDIDATE_CENTER_K)
            comb = pd.concat([comb, int_df], axis=1)
        return comb

    ctx_mu: dict[str, float] = {}
    ctx_sd: dict[str, float] = {}
    if include_interactions:
        bp_tr = pd.concat([pd.concat([ep.x, compute_physics_features(ep.x, subset=HYPOTHESIS_FULL)[0]], axis=1) for ep in train_eps], axis=0)
        for ispec in INTERACTION_FEATURES:
            vals = pd.to_numeric(bp_tr[ispec.context_feature], errors="coerce").dropna().to_numpy(dtype=float)
            ctx_mu[ispec.context_feature] = float(vals.mean())
            sd = float(vals.std(ddof=0))
            ctx_sd[ispec.context_feature] = sd if sd > 0 else 1.0

    x_tr_df = pd.concat([_build_full(ep.x, ctx_mu, ctx_sd) for ep in train_eps], axis=0)
    center = x_tr_df.mean().astype(float)
    scale = x_tr_df.std(ddof=0).astype(float).replace(0.0, 1.0)
    masks = center.index.str.endswith(("_missing", "_valid"))
    center.loc[masks] = 0.0
    scale.loc[masks] = 1.0

    x_tr = ((x_tr_df.astype(float).fillna(center) - center) / scale).to_numpy(dtype=float)
    y_tr = np.vstack([ep.y[list(TARGETS)].to_numpy(dtype=float) for ep in train_eps])
    ridge = Ridge(alpha=float(alpha), fit_intercept=True).fit(x_tr, y_tr)

    def _pred_ep(rt_df: pd.DataFrame, cl_df: pd.DataFrame, sp: Mapping[str, Any]) -> pd.DataFrame:
        xb = histories(rt_df.iloc[:-1], rt_df[COMMAND].iloc[3:], None)
        xf = _build_full(xb, ctx_mu, ctx_sd)
        xs = ((xf.astype(float).fillna(center) - center) / scale).to_numpy(dtype=float)
        yp = xs @ ridge.coef_.T + ridge.intercept_
        yc = cl_df.iloc[3:][list(TARGETS)]
        orig_s = xb.index.to_numpy(dtype=float)
        tgt_s = cl_df["obs_time_s"].iloc[3:].to_numpy(dtype=float)
        rows = []
        for t_idx, t in enumerate(TARGETS):
            yt = pd.to_numeric(yc[t], errors="coerce").to_numpy(dtype=float)
            pr = yp[:, t_idx]
            av = np.isfinite(pr) & np.isfinite(yt)
            for i in range(len(xb)):
                rows.append(
                    {
                        "episode_id": sp["episode_id"],
                        "source_window_id": sp["source_window_id"],
                        "origin_s": float(orig_s[i]),
                        "target_s": float(tgt_s[i]),
                        "target": t,
                        "y_true": float(yt[i]),
                        "y_pred": float(pr[i]),
                        "error_k": float(pr[i] - yt[i]),
                        "available": bool(av[i]),
                    }
                )
        return pd.DataFrame.from_records(rows)

    tune_df = pd.concat([_pred_ep(frames[e.episode_id], frames[e.episode_id], specs[e.episode_id]) for e in tune_eps], ignore_index=True)

    # 10-fixture robustness
    c_parts, d_parts = [], []
    for fx in fixtures:
        cdf = frames[fx.source_episode_id]
        ddf, _ = apply_quality_fixture(cdf, fx)
        c_parts.append(_pred_ep(cdf, cdf, specs[fx.source_episode_id]))
        d_parts.append(_pred_ep(ddf, cdf, specs[fx.source_episode_id]))
    c_all = pd.concat(c_parts, ignore_index=True)
    d_all = pd.concat(d_parts, ignore_index=True)
    rob = {t: _paired_clean_degraded_target_stats(c_all, d_all, t) for t in TARGETS}
    return tune_df, {"n_features": int(x_tr.shape[1]), "alpha": float(alpha), "robustness": rob}


# ---------------------------------------------------------------------------
# Diagnostic C: Distribution shift analysis
# ---------------------------------------------------------------------------

def _distribution_shift_report(train_eps: Sequence[Episode], tune_eps: Sequence[Episode]) -> dict[str, Any]:
    def _assemble(eps: Sequence[Episode], ctx_mu: dict[str, float], ctx_sd: dict[str, float]) -> pd.DataFrame:
        blocks = []
        for ep in eps:
            p, _ = compute_physics_features(ep.x, subset=HYPOTHESIS_FULL)
            bp = pd.concat([ep.x, p], axis=1)
            it, _ = compute_interaction_features(bp, ctx_mu, ctx_sd, subset=HYPOTHESIS_FULL, candidate_center_k=CANDIDATE_CENTER_K)
            blocks.append(pd.concat([bp, it], axis=1))
        return pd.concat(blocks, ignore_index=True)

    bp_tr = pd.concat([pd.concat([ep.x, compute_physics_features(ep.x, subset=HYPOTHESIS_FULL)[0]], axis=1) for ep in train_eps], axis=0)
    ctx_mu = {}
    ctx_sd = {}
    for ispec in INTERACTION_FEATURES:
        v = pd.to_numeric(bp_tr[ispec.context_feature], errors="coerce").dropna().to_numpy(dtype=float)
        ctx_mu[ispec.context_feature] = float(v.mean())
        sd = float(v.std(ddof=0))
        ctx_sd[ispec.context_feature] = sd if sd > 0 else 1.0

    tr_all = _assemble(train_eps, ctx_mu, ctx_sd)
    tu_all = _assemble(tune_eps, ctx_mu, ctx_sd)

    cols = (
        [f"{s}_lag0" for s in SENSOR_CHANNELS]
        + ["previous_applied_k", CANDIDATE_ACTION_COL]
        + [s.name for s in PHYSICS_FEATURES]
        + [s.name for s in INTERACTION_FEATURES]
    )
    out: dict[str, Any] = {}
    for col in cols:
        a = pd.to_numeric(tr_all[col], errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(tu_all[col], errors="coerce").to_numpy(dtype=float)
        av = a[np.isfinite(a)]
        bv = b[np.isfinite(b)]
        a_std = float(av.std(ddof=0)) if av.size else 0.0
        smd = float((bv.mean() - av.mean()) / a_std) if (av.size and bv.size and a_std > 0) else None
        lo, hi = float(av.min()), float(av.max())
        outside_frac = float(np.mean((bv < lo) | (bv > hi))) if bv.size else None
        out[col] = {
            "train_mean": float(av.mean()),
            "train_std": a_std,
            "train_median": float(np.median(av)),
            "train_min": lo,
            "train_max": hi,
            "train_invalid_rate": float(1.0 - av.size / len(a)),
            "tune_mean": float(bv.mean()),
            "tune_std": float(bv.std(ddof=0)),
            "tune_median": float(np.median(bv)),
            "tune_min": float(bv.min()),
            "tune_max": float(bv.max()),
            "tune_invalid_rate": float(1.0 - bv.size / len(b)),
            "smd": smd,
            "tune_outside_train_range_frac": outside_frac,
        }
    return out


# ---------------------------------------------------------------------------
# Diagnostic D: Stable vs transient analysis (train-only quantiles)
# ---------------------------------------------------------------------------

def _transition_analysis(
    train_eps: Sequence[Episode],
    tune_preds: Mapping[str, pd.DataFrame],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for t in TARGETS:
        # Derive thresholds strictly from training data!
        tr_abs_deltas = np.concatenate(
            [
                np.abs(ep.y[t].to_numpy(dtype=float) - pd.to_numeric(ep.x[f"{t}_lag0"], errors="coerce").to_numpy(dtype=float))
                for ep in train_eps
            ]
        )
        q50 = float(np.quantile(tr_abs_deltas, 0.50))
        q90 = float(np.quantile(tr_abs_deltas, 0.90))

        # Use M0 as reference for actual future abs delta on tune
        m0_t = tune_preds["M0_persistence"][tune_preds["M0_persistence"]["target"] == t].copy()
        m0_t["abs_delta_true"] = np.abs(m0_t["error_k"].to_numpy(dtype=float))
        if q50 == q90:
            regime = np.where(m0_t["abs_delta_true"] <= q50, "stable_le_q50", "large_gt_q90")
        else:
            regime = np.where(
                m0_t["abs_delta_true"] <= q50,
                "stable_le_q50",
                np.where(m0_t["abs_delta_true"] <= q90, "moderate_q50_to_q90", "large_gt_q90"),
            )
        m0_t["regime"] = regime
        reg_map = m0_t.set_index(["episode_id", "origin_s", "target_s"])["regime"].to_dict()

        regimes_out: dict[str, Any] = {}
        for rname in sorted(set(regime.tolist())):
            r_dict: dict[str, Any] = {}
            for mname, df in tune_preds.items():
                sub = df[(df["target"] == t) & df["available"]].copy()
                sub["regime"] = [reg_map[(e, o, tg)] for e, o, tg in zip(sub["episode_id"], sub["origin_s"], sub["target_s"])]
                tot_sse = float(np.sum(sub["error_k"].to_numpy(dtype=float) ** 2))
                rsub = sub[sub["regime"] == rname]
                if rsub.empty:
                    continue
                err = rsub["error_k"].to_numpy(dtype=float)
                ae = np.abs(err)
                sse = float(np.sum(err * err))
                r_dict[mname] = {
                    "rows": int(len(rsub)),
                    "source_windows": int(rsub["source_window_id"].nunique()),
                    "mae_k": float(ae.mean()),
                    "rmse_k": float(np.sqrt(np.mean(err * err))),
                    "bias_k": float(err.mean()),
                    "p95_ae_k": float(np.quantile(ae, 0.95)),
                    "sse_k2": sse,
                    "sse_share_of_model_total": float(sse / tot_sse) if tot_sse > 0 else None,
                }
            regimes_out[rname] = r_dict

        out[t] = {
            "train_q50_k": q50,
            "train_q90_k": q90,
            "tied_quantiles": bool(q50 == q90),
            "regimes": regimes_out,
        }
    return out


# ---------------------------------------------------------------------------
# Diagnostic E: Sensor-corruption propagation summary
# ---------------------------------------------------------------------------

def _corruption_propagation_report(
    frames: Mapping[str, pd.DataFrame],
    specs: Mapping[str, Mapping[str, Any]],
    fixtures: Sequence[Any],
    m1_model: RidgeActionPredictor,
    m2a_model: PhysicsRidgeActionPredictor,
    m2b_model: PhysicsRidgeActionPredictor,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fx in fixtures:
        cdf = frames[fx.source_episode_id]
        ddf, _ = apply_quality_fixture(cdf, fx)
        sp = specs[fx.source_episode_id]

        xc = histories(cdf.iloc[:-1], cdf[COMMAND].iloc[3:], None)
        xd = histories(ddf.iloc[:-1], ddf[COMMAND].iloc[3:], None)
        pc, _ = compute_physics_features(xc, subset=HYPOTHESIS_FULL)
        pdg, vdg = compute_physics_features(xd, subset=HYPOTHESIS_FULL)
        changed_phys = [
            col for col in pc.columns
            if not np.allclose(pc[col].to_numpy(dtype=float), pdg[col].to_numpy(dtype=float), rtol=0.0, atol=1e-12, equal_nan=True)
        ]

        pm1_c = build_predictor_episode_predictions(m1_model, cdf, cdf, sp, model_name="M1")
        pm1_d = build_predictor_episode_predictions(m1_model, ddf, cdf, sp, model_name="M1")
        pm2a_c = build_physics_episode_predictions(m2a_model, cdf, cdf, sp, model_name="M2a")
        pm2a_d = build_physics_episode_predictions(m2a_model, ddf, cdf, sp, model_name="M2a")
        pm2b_c = build_physics_episode_predictions(m2b_model, cdf, cdf, sp, model_name="M2b")
        pm2b_d = build_physics_episode_predictions(m2b_model, ddf, cdf, sp, model_name="M2b")

        rows.append(
            {
                "fixture_id": fx.fixture_id,
                "split": fx.split,
                "transformation_type": fx.transformation_type,
                "affected_sensor": fx.affected_sensor,
                "n_affected_physics_features": len(changed_phys),
                "affected_physics_features": changed_phys,
                "m1_Tcw_ret_delta_mae_k": _paired_clean_degraded_target_stats(pm1_c, pm1_d, PRIMARY_TARGET)["delta_mae_k"],
                "m2a_Tcw_ret_delta_mae_k": _paired_clean_degraded_target_stats(pm2a_c, pm2a_d, PRIMARY_TARGET)["delta_mae_k"],
                "m2b_Tcw_ret_delta_mae_k": _paired_clean_degraded_target_stats(pm2b_c, pm2b_d, PRIMARY_TARGET)["delta_mae_k"],
            }
        )
    return rows


def run_diagnostics_pipeline(
    *,
    out_dir: Path,
    c04_root: Path = DEFAULT_C04_ROOT,
    c04_verify: Path = DEFAULT_C04_VERIFY,
    diag_config_path: Path = DEFAULT_DIAG_CONFIG,
    manifest_path: Path = Path("data/quality_manifest.yaml"),
    overwrite: bool = False,
) -> dict[str, Any]:
    t0_all = time.perf_counter()
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"{out_dir} exists and is non-empty; pass --overwrite or use a fresh path.")

    diag_cfg_sha = _sha256_file(diag_config_path)
    diag_cfg = yaml.safe_load(diag_config_path.read_text(encoding="utf-8"))
    contract, specs, _ = c05_split.checked()
    if contract["sha256"] != EXPECTED_LOGICAL_SPLITS_SHA256 or _sha256_file(c05_split.SPLITS) != EXPECTED_PHYSICAL_SPLITS_SHA256:
        raise ValueError("Frozen C05 split hash mismatch.")

    frames, provenance = load_verified_dev_frames(root=c04_root, report_path=c04_verify)
    train_eps = [build_episode(frames[e], e, specs[e], HYPOTHESIS_FULL) for e in sorted(specs) if specs[e]["split"] == "train"]
    tune_eps = [build_episode(frames[e], e, specs[e], HYPOTHESIS_FULL) for e in sorted(specs) if specs[e]["split"] == "tune"]
    fixtures = load_and_validate_quality_manifest(manifest_path)["fixtures"]

    # 1. Direct ground-truth cross-check of manual CSVs
    print("[DIAG] Verifying exported manual prediction CSVs against raw C04 tune observations...")
    gt_check = verify_predictions_against_raw_c04(
        frames,
        specs,
        {
            "c07_manual_M1_tune": Path("artifacts/c07_manual_01/residuals/residuals_tune.csv"),
            "c07a_manual_M2a_tune": Path("artifacts/c07a_manual_01/residuals/M2a_physics_ridge_tune.csv"),
            "c07a_manual_M2b_tune": Path("artifacts/c07a_manual_01/residuals/M2b_physics_interaction_ridge_tune.csv"),
        },
    )

    # 2. Diagnostic A: Feature-family ablation at fixed alpha = 0.1
    print("[DIAG] Running Diagnostic A (feature-family ablation at fixed alpha=0.1)...")
    ablation_defs = diag_cfg["diagnostic_a_feature_family_ablation"]["variants"]
    abl_results: dict[str, Any] = {}
    abl_tune_dfs: dict[str, pd.DataFrame] = {}
    for vname, vspec in ablation_defs.items():
        feats = [s.name for s in PHYSICS_FEATURES] if vspec["include_features"] == "all_physics" else list(vspec["include_features"])
        tdf, meta = _fit_and_eval_feature_subset(
            vname, feats, bool(vspec["include_interactions"]), train_eps, tune_eps, frames, specs, fixtures, alpha=FIXED_ALPHA
        )
        abl_tune_dfs[vname] = tdf
        metrics_t = {
            t: _indep_stats(tdf[tdf["target"] == t]["y_true"].to_numpy(dtype=float), tdf[tdf["target"] == t]["y_pred"].to_numpy(dtype=float))
            for t in TARGETS
        }
        abl_results[vname] = {**meta, "tune_metrics": metrics_t}

    # Add paired windows W/L vs A0_M1_base
    a0_df = abl_tune_dfs["A0_M1_base"]
    for vname, tdf in abl_tune_dfs.items():
        if vname == "A0_M1_base":
            continue
        vs_m1 = {}
        for t in TARGETS:
            sa = tdf[tdf["target"] == t]
            sr = a0_df[a0_df["target"] == t]
            m = sa.merge(sr, on=["episode_id", "source_window_id", "origin_s", "target_s", "target"], suffixes=("_c", "_r"))
            w_imp = w_det = 0
            for _, wdf in m.groupby("source_window_id"):
                dc = float(np.abs(wdf["error_k_c"]).mean())
                dr = float(np.abs(wdf["error_k_r"]).mean())
                if dc - dr < -1e-12:
                    w_imp += 1
                elif dc - dr > 1e-12:
                    w_det += 1
            vs_m1[t] = {
                "delta_mae_k": float(np.abs(m["error_k_c"]).mean() - np.abs(m["error_k_r"]).mean()),
                "windows_improved": w_imp,
                "windows_deteriorated": w_det,
            }
        abl_results[vname]["vs_A0_M1"] = vs_m1

    # 3. Diagnostic B: Persistence-correction Ridge (M4_delta_ridge)
    print("[DIAG] Running Diagnostic B (M4_delta_ridge)...")
    m4_fixed = DeltaRidgePredictor(alpha=FIXED_ALPHA).fit(train_eps, specs, split_sha256=contract["sha256"])
    m4_fixed_tune = pd.concat([m4_fixed.predict_frame(frames[e.episode_id], frames[e.episode_id], specs[e.episode_id]) for e in tune_eps], ignore_index=True)
    m4_grid = []
    m4_models = {}
    for a in ALPHA_GRID:
        mdl = DeltaRidgePredictor(alpha=a).fit(train_eps, specs, split_sha256=contract["sha256"])
        tdf = pd.concat([mdl.predict_frame(frames[e.episode_id], frames[e.episode_id], specs[e.episode_id]) for e in tune_eps], ignore_index=True)
        wb_mae = float(np.mean([np.abs(wdf["error_k"]).mean() for _, wdf in tdf[tdf["target"] == PRIMARY_TARGET].groupby("source_window_id")]))
        m4_grid.append({"alpha": float(a), "tune_window_balanced": {PRIMARY_TARGET: {"mae_k": wb_mae}}})
        m4_models[a] = (mdl, tdf)
    m4_best_a = float(_select_best_alpha(m4_grid)["alpha"])
    m4_best_tune = m4_models[m4_best_a][1]

    m4_report = {
        "fixed_alpha_0_1_tune": {
            t: _indep_stats(
                m4_fixed_tune[(m4_fixed_tune["target"] == t) & m4_fixed_tune["available"]]["y_true"].to_numpy(dtype=float),
                m4_fixed_tune[(m4_fixed_tune["target"] == t) & m4_fixed_tune["available"]]["y_pred"].to_numpy(dtype=float),
            )
            for t in TARGETS
        },
        "selected_alpha": m4_best_a,
        "selected_alpha_tune": {
            t: _indep_stats(
                m4_best_tune[(m4_best_tune["target"] == t) & m4_best_tune["available"]]["y_true"].to_numpy(dtype=float),
                m4_best_tune[(m4_best_tune["target"] == t) & m4_best_tune["available"]]["y_pred"].to_numpy(dtype=float),
            )
            for t in TARGETS
        },
        "alpha_grid": m4_grid,
    }

    # 4. Fit original M0, M1(0.1), M2a(1.0), M2b(100.0) for Diagnostics D & E
    m1_mdl = RidgeActionPredictor(PredictorConfig(alpha=0.1)).fit(train_eps, specs, split_sha256=contract["sha256"])
    m2a_mdl = PhysicsRidgeActionPredictor(PhysicsPredictorConfig(alpha=1.0, include_physics=True, include_interactions=False)).fit(train_eps, specs, split_sha256=contract["sha256"])
    m2b_mdl = PhysicsRidgeActionPredictor(PhysicsPredictorConfig(alpha=100.0, include_physics=True, include_interactions=True)).fit(train_eps, specs, split_sha256=contract["sha256"])

    m0_tune = pd.concat([build_persistence_predictions(frames[e.episode_id], frames[e.episode_id], specs[e.episode_id], subset=HYPOTHESIS_FULL) for e in tune_eps], ignore_index=True)
    m1_tune = pd.concat([build_predictor_episode_predictions(m1_mdl, frames[e.episode_id], frames[e.episode_id], specs[e.episode_id], model_name="M1") for e in tune_eps], ignore_index=True)
    m2a_tune = pd.concat([build_physics_episode_predictions(m2a_mdl, frames[e.episode_id], frames[e.episode_id], specs[e.episode_id], model_name="M2a") for e in tune_eps], ignore_index=True)
    m2b_tune = pd.concat([build_physics_episode_predictions(m2b_mdl, frames[e.episode_id], frames[e.episode_id], specs[e.episode_id], model_name="M2b") for e in tune_eps], ignore_index=True)

    # 5. Diagnostics C, D, E
    print("[DIAG] Running Diagnostics C (shift), D (transitions), and E (corruption propagation)...")
    shift_rep = _distribution_shift_report(train_eps, tune_eps)
    trans_rep = _transition_analysis(
        train_eps,
        {
            "M0_persistence": m0_tune,
            "M1_ridge_0_1": m1_tune,
            "M2a_physics_1_0": m2a_tune,
            "M2b_interact_100": m2b_tune,
            "M4_delta_0_1": m4_fixed_tune,
        },
    )
    prop_rep = _corruption_propagation_report(frames, specs, fixtures, m1_mdl, m2a_mdl, m2b_mdl)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # SVG figures
    vnames = list(abl_results.keys())
    short_v = [v.split("_")[0] for v in vnames]
    _svg_grouped_bars(
        fig_dir / "01_feature_family_ablation_Tcw_ret.svg",
        "Diagnostic A: Feature-Family Ablation (fixed alpha=0.1)",
        "Tune row-weighted MAE on Tcw_returnPipe (K)",
        short_v,
        [("Tune MAE (K)", "#2563eb", [abl_results[v]["tune_metrics"][PRIMARY_TARGET]["mae_k"] for v in vnames])],
        "MAE (K)",
    )
    _svg_grouped_bars(
        fig_dir / "02_feature_family_corruption_delta_mae.svg",
        "Diagnostic A: 10-Fixture Degradation delta MAE (fixed alpha=0.1)",
        "Tcw_returnPipe degradation delta MAE across A0..A7",
        short_v,
        [("delta MAE (K)", "#dc2626", [abl_results[v]["robustness"][PRIMARY_TARGET]["delta_mae_k"] for v in vnames])],
        "delta MAE (K)",
    )
    reg_keys = list(trans_rep[PRIMARY_TARGET]["regimes"].keys())
    _svg_grouped_bars(
        fig_dir / "03_stable_vs_transient_Tcw_ret.svg",
        "Diagnostic D: Stable vs Transient MAE (Tcw_returnPipe)",
        "Train-only transition thresholds (q50/q90); retrospective offline evaluation",
        reg_keys,
        [
            ("M0 Persist", "#64748b", [trans_rep[PRIMARY_TARGET]["regimes"][r]["M0_persistence"]["mae_k"] for r in reg_keys]),
            ("M1 Ridge", "#2563eb", [trans_rep[PRIMARY_TARGET]["regimes"][r]["M1_ridge_0_1"]["mae_k"] for r in reg_keys]),
            ("M4 Delta", "#0f766e", [trans_rep[PRIMARY_TARGET]["regimes"][r]["M4_delta_0_1"]["mae_k"] for r in reg_keys]),
        ],
        "MAE (K)",
    )

    report = {
        "checkpoint": "C07A_DIAGNOSTICS",
        "diag_config_path": str(diag_config_path.as_posix()),
        "diag_config_sha256": diag_cfg_sha,
        "provenance": provenance,
        "ground_truth_verification": gt_check,
        "diagnostic_a_feature_family_ablation": abl_results,
        "diagnostic_b_delta_ridge": m4_report,
        "diagnostic_c_distribution_shift": shift_rep,
        "diagnostic_d_transition_analysis": trans_rep,
        "diagnostic_e_corruption_propagation": prop_rep,
        "runtime_s": round(time.perf_counter() - t0_all, 4),
        "gate_a_status": "BLOCKED",
        "upstream_permission": "UNCONFIRMED",
        "final_evaluation": "PENDING",
    }
    _write_json(out_dir / "diagnostic_report.json", report)
    print(f"[DIAG] Complete in {report['runtime_s']:.2f}s. Saved to {out_dir}/diagnostic_report.json.")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="C07A pre-merge audit & controlled diagnostics.")
    parser.add_argument("--out", type=Path, default=Path("artifacts/c07a_diagnostics_01"))
    parser.add_argument("--c04-root", type=Path, default=DEFAULT_C04_ROOT)
    parser.add_argument("--c04-verify", type=Path, default=DEFAULT_C04_VERIFY)
    parser.add_argument("--config", type=Path, default=DEFAULT_DIAG_CONFIG)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    run_diagnostics_pipeline(
        out_dir=args.out,
        c04_root=args.c04_root,
        c04_verify=args.c04_verify,
        diag_config_path=args.config,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
