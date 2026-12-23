"""Checkpoint C06 — Exploratory 300 s persistence forecasting & temporal shift diagnostics.

Reuses the frozen C05 split contract (``experiments/c05_split.py``) and feature
contract (``models/features.py``) strictly on permitted ``train`` and ``tune``
development splits. Never accesses ``calibration`` or ``fresh_reserved``
observations, never substitutes clean references for missing runtime inputs,
never uses future information or evaluator-only fields, and never selects a
preferred model or sensor subset.

This module implements a lightweight 300 s persistence baseline ONLY:
    y_hat(t + 300 s) = x(t)
for the three target channels (Tcw_returnPipe, Tcw_supply, Tchw_supply).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from experiments import c05_split
from experiments.generate import CANDIDATE_SETPOINTS_K, OBSERVATION_FIELDS
from models.features import COMMAND, SENSOR_CHANNELS, SUBSETS, TARGETS, histories, validate_clock
from models.quality_fixtures import (
    ALLOWED_DEV_SPLITS,
    _synthetic_frame_for_spec,
    apply_quality_fixture,
    load_and_validate_quality_manifest,
)
from plant.adapter import COMMUNICATION_INTERVAL_S

DEFAULT_C04_ROOT = Path("artifacts/c04_expanded_01_resumed")
DEFAULT_C04_VERIFY = Path("artifacts/c04_expanded_partial_verify.json")
DEFAULT_ALPHA_RESOURCES = Path("data/alpha_resources.json")
EXPECTED_ALPHA_REVISION = "1f4a704cd8ff8c3f2679fd88b1d30bdec04275d2"

HORIZON_SECONDS = float(COMMUNICATION_INTERVAL_S)  # 300.0 s
EXPECTED_ROWS_PER_COMPLETE_EPISODE = 285  # origins 2..286 predicting targets 3..287


def _action_bucket(candidate_k: float, atol: float = 1e-6) -> str:
    for cand in CANDIDATE_SETPOINTS_K:
        if math.isclose(candidate_k, float(cand), rel_tol=0.0, abs_tol=atol):
            return f"{float(cand):.2f}K"
    return "non_candidate_recorded"


def _assert_dev_split_only(spec: Mapping[str, Any]) -> None:
    split = spec.get("split")
    if split not in ALLOWED_DEV_SPLITS:
        raise ValueError(
            f"Episode {spec.get('episode_id')!r} belongs to protected/disallowed split {split!r}; "
            f"C06 forecasting diagnostics allow only {ALLOWED_DEV_SPLITS}."
        )


def _compute_error_stats(errors: np.ndarray, total_rows: int) -> dict[str, Any]:
    """Compute MAE, RMSE, mean signed error, max abs error, and availability counts."""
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
            "max_abs_error_k": None,
        }
    abs_err = np.abs(errors)
    return {
        "total_rows": int(total_rows),
        "available_rows": available,
        "unavailable_rows": unavailable,
        "availability_rate": rate,
        "mae_k": float(abs_err.mean()),
        "rmse_k": float(np.sqrt(np.mean(errors ** 2))),
        "mean_signed_error_k": float(errors.mean()),
        "max_abs_error_k": float(abs_err.max()),
    }


def build_persistence_predictions(
    runtime_obs_frame: pd.DataFrame,
    clean_reference_frame: pd.DataFrame,
    spec: Mapping[str, Any],
    *,
    subset: str = "H0_full",
) -> pd.DataFrame:
    """Build 300 s persistence forecasts strictly aligned to clean targets.

    - Inputs `x` come exclusively from `runtime_obs_frame` via C05 `histories()`.
    - Targets `y` come exclusively from immutable `clean_reference_frame`.
    - No clean-reference substitution is ever performed for missing/invalid/omitted
      runtime channels; those prediction rows remain NaN with `available=False`.
    - Produces 285 aligned prediction rows per complete 288-step episode.
    """
    _assert_dev_split_only(spec)
    if subset not in SUBSETS:
        raise KeyError(f"Unknown C05 feature subset: {subset!r}")
    omit_sensor = SUBSETS[subset]

    window = str(spec["source_window_id"])
    mode = str(spec["schedule_mode"])
    start = float(spec["start_time_s"])
    eid = str(spec["episode_id"])
    split = str(spec["split"])

    validate_clock(runtime_obs_frame, window, mode, start)
    validate_clock(clean_reference_frame, window, mode, start)
    if len(runtime_obs_frame) != len(clean_reference_frame):
        raise ValueError(f"{eid}: runtime and clean frame lengths differ")
    if not np.array_equal(runtime_obs_frame[COMMAND].to_numpy(), clean_reference_frame[COMMAND].to_numpy()):
        raise ValueError(f"{eid}: commanded controls differ between runtime and clean frames")
    if not np.array_equal(runtime_obs_frame["obs_time_s"].to_numpy(), clean_reference_frame["obs_time_s"].to_numpy()):
        raise ValueError(f"{eid}: obs_time_s misalignment between runtime and clean frames")

    x = histories(runtime_obs_frame.iloc[:-1], runtime_obs_frame[COMMAND].iloc[3:], omit_sensor)
    y_clean = clean_reference_frame.iloc[3:][list(TARGETS)].copy()
    target_times = clean_reference_frame["obs_time_s"].iloc[3:].to_numpy(dtype=float)
    origin_times = x.index.to_numpy(dtype=float)

    if len(x) != len(y_clean):
        raise ValueError(f"{eid}: aligned origin/target length mismatch ({len(x)} vs {len(y_clean)})")
    if not np.allclose(target_times - origin_times, HORIZON_SECONDS, rtol=0.0, atol=1e-6):
        raise ValueError(f"{eid}: forecast horizon is not strictly {HORIZON_SECONDS} s for all rows")

    candidate_k = x["candidate_k"].to_numpy(dtype=float)
    action_buckets = [_action_bucket(float(c)) for c in candidate_k]

    records: list[dict[str, Any]] = []
    for target in TARGETS:
        lag0_col = f"{target}_lag0"
        valid_col = f"{target}_lag0_valid"
        y_true = pd.to_numeric(y_clean[target], errors="coerce").to_numpy(dtype=float)
        if target == omit_sensor or lag0_col not in x.columns:
            y_pred = np.full(len(x), np.nan, dtype=float)
            obs_valid = np.zeros(len(x), dtype=bool)
        else:
            y_pred = pd.to_numeric(x[lag0_col], errors="coerce").to_numpy(dtype=float)
            obs_valid = x[valid_col].to_numpy(dtype=bool) & np.isfinite(y_pred)

        avail = obs_valid & np.isfinite(y_true)
        err = np.where(avail, y_pred - y_true, np.nan)
        for i in range(len(x)):
            records.append(
                {
                    "episode_id": eid,
                    "source_window_id": window,
                    "split": split,
                    "schedule_mode": mode,
                    "subset": subset,
                    "origin_s": float(origin_times[i]),
                    "target_s": float(target_times[i]),
                    "horizon_s": float(target_times[i] - origin_times[i]),
                    "candidate_k": float(candidate_k[i]),
                    "action_bucket": action_buckets[i],
                    "target": target,
                    "y_pred": float(y_pred[i]) if np.isfinite(y_pred[i]) else np.nan,
                    "y_true": float(y_true[i]) if np.isfinite(y_true[i]) else np.nan,
                    "error_k": float(err[i]) if np.isfinite(err[i]) else np.nan,
                    "available": bool(avail[i]),
                    "omitted_target_channel": bool(target == omit_sensor),
                }
            )
    return pd.DataFrame.from_records(records)


def summarize_prediction_frame(pred_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize persistence forecast accuracy (row-weighted, window-balanced, per-action)."""
    if pred_df.empty:
        return {"total_rows": 0, "episode_count": 0, "distinct_source_windows": 0, "by_target": {}}

    by_target: dict[str, Any] = {}
    for target in TARGETS:
        sub = pred_df[pred_df["target"] == target]
        total_rows = len(sub)
        avail_sub = sub[sub["available"]]
        errs = avail_sub["error_k"].to_numpy(dtype=float)
        row_weighted = _compute_error_stats(errs, total_rows)

        # Source-window-balanced summary (equal weight per distinct source_window_id).
        win_maes: list[float] = []
        win_rmses: list[float] = []
        win_signed: list[float] = []
        win_maxabs: list[float] = []
        for _, wdf in sub.groupby("source_window_id", sort=True):
            w_errs = wdf[wdf["available"]]["error_k"].to_numpy(dtype=float)
            if w_errs.size > 0:
                w_abs = np.abs(w_errs)
                win_maes.append(float(w_abs.mean()))
                win_rmses.append(float(np.sqrt(np.mean(w_errs ** 2))))
                win_signed.append(float(w_errs.mean()))
                win_maxabs.append(float(w_abs.max()))
        window_balanced = {
            "source_window_count_total": int(sub["source_window_id"].nunique()),
            "source_window_count_with_available": len(win_maes),
            "mae_k": float(np.mean(win_maes)) if win_maes else None,
            "rmse_k": float(np.mean(win_rmses)) if win_rmses else None,
            "mean_signed_error_k": float(np.mean(win_signed)) if win_signed else None,
            "max_abs_error_k": float(np.mean(win_maxabs)) if win_maxabs else None,
            "worst_window_max_abs_error_k": float(np.max(win_maxabs)) if win_maxabs else None,
        }

        per_action: dict[str, Any] = {}
        for bucket, adf in sub.groupby("action_bucket", sort=True):
            a_errs = adf[adf["available"]]["error_k"].to_numpy(dtype=float)
            per_action[str(bucket)] = _compute_error_stats(a_errs, len(adf))

        by_target[target] = {
            "row_weighted": row_weighted,
            "source_window_balanced": window_balanced,
            "per_action": per_action,
            "omitted_target_rows": int(sub["omitted_target_channel"].sum()),
        }

    return {
        "total_prediction_rows": int(len(pred_df)),
        "total_rows_per_target": int(len(pred_df) // len(TARGETS)),
        "episode_count": int(pred_df["episode_id"].nunique()),
        "distinct_source_windows": int(pred_df["source_window_id"].nunique()),
        "by_target": by_target,
    }


def compute_temporal_shift_summary(pred_df: pd.DataFrame) -> dict[str, Any]:
    """Compare train vs tune target distributions and persistence-error shift."""
    out: dict[str, Any] = {}
    for target in TARGETS:
        tr = pred_df[(pred_df["target"] == target) & (pred_df["split"] == "train")]
        tu = pred_df[(pred_df["target"] == target) & (pred_df["split"] == "tune")]
        tr_y = tr["y_true"].dropna().to_numpy(dtype=float)
        tu_y = tu["y_true"].dropna().to_numpy(dtype=float)
        tr_e = tr[tr["available"]]["error_k"].to_numpy(dtype=float)
        tu_e = tu[tu["available"]]["error_k"].to_numpy(dtype=float)
        if tr_y.size == 0 or tu_y.size == 0:
            out[target] = {"status": "UNAVAILABLE", "reason": "missing train or tune rows"}
            continue
        tr_std = float(tr_y.std(ddof=0))
        smd = float((tu_y.mean() - tr_y.mean()) / tr_std) if tr_std > 0 else None
        tr_mae = float(np.abs(tr_e).mean()) if tr_e.size > 0 else None
        tu_mae = float(np.abs(tu_e).mean()) if tu_e.size > 0 else None
        out[target] = {
            "status": "AVAILABLE",
            "train_target_mean_k": float(tr_y.mean()),
            "train_target_std_k": tr_std,
            "train_target_q05_q50_q95_k": [float(q) for q in np.quantile(tr_y, [0.05, 0.5, 0.95])],
            "tune_target_mean_k": float(tu_y.mean()),
            "tune_target_std_k": float(tu_y.std(ddof=0)),
            "tune_target_q05_q50_q95_k": [float(q) for q in np.quantile(tu_y, [0.05, 0.5, 0.95])],
            "target_mean_shift_k": float(tu_y.mean() - tr_y.mean()),
            "target_standardized_mean_diff": smd,
            "train_persistence_mae_k": tr_mae,
            "tune_persistence_mae_k": tu_mae,
            "mae_shift_k": (tu_mae - tr_mae) if (tr_mae is not None and tu_mae is not None) else None,
            "mae_ratio_tune_over_train": (tu_mae / tr_mae) if (tr_mae and tu_mae is not None) else None,
        }
    return out


def _compare_clean_vs_degraded(
    clean_summary: Mapping[str, Any],
    degraded_summary: Mapping[str, Any],
) -> dict[str, Any]:
    comp: dict[str, Any] = {}
    for target in TARGETS:
        c = clean_summary["by_target"][target]["row_weighted"]
        d = degraded_summary["by_target"][target]["row_weighted"]
        comp[target] = {
            "clean_mae_k": c["mae_k"],
            "degraded_mae_k": d["mae_k"],
            "delta_mae_k": (d["mae_k"] - c["mae_k"]) if (c["mae_k"] is not None and d["mae_k"] is not None) else None,
            "clean_rmse_k": c["rmse_k"],
            "degraded_rmse_k": d["rmse_k"],
            "delta_rmse_k": (d["rmse_k"] - c["rmse_k"]) if (c["rmse_k"] is not None and d["rmse_k"] is not None) else None,
            "clean_available_rows": c["available_rows"],
            "degraded_available_rows": d["available_rows"],
            "delta_available_rows": int(d["available_rows"] - c["available_rows"]),
            "clean_unavailable_rows": c["unavailable_rows"],
            "degraded_unavailable_rows": d["unavailable_rows"],
        }
    return comp


def load_verified_dev_frames(
    root: Path = DEFAULT_C04_ROOT,
    report_path: Path = DEFAULT_C04_VERIFY,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Verify C04 batch provenance and load ONLY frozen C05 ``train`` and ``tune`` CSVs.

    Explicitly NEVER opens or reads ``calibration`` or ``fresh_reserved`` observation files.
    """
    contract, specs, _ = c05_split.checked()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    runtime = json.loads((root / "runtime.json").read_text(encoding="utf-8"))
    batch = report["batches"]["run_dir"]
    manifest_sha = c05_split.digest(c05_split.MANIFEST)
    alpha_res_sha = c05_split.digest(DEFAULT_ALPHA_RESOURCES)

    if not (
        report["all_checks_passed"] is True
        and report["manifest_sha256"] == manifest_sha
        and batch["passed"] is True
        and not batch["errors"]
        and batch["partial_accounting_verified"] is True
        and batch["episode_count"] == 89
        and batch["failed_episode_count"] == 7
        and batch["pending_episode_count"] == 0
        and batch["total_measured_steps"] == 25632
        and batch["total_wall_clock_seconds"] == runtime["total_wall_clock_seconds"]
    ):
        raise ValueError("Unverified C04 partial batch report")

    for source in (runtime, batch):
        if (
            source["episode_manifest_sha256"] != manifest_sha
            or source["execution_mode"] != "alpha_fmu"
            or source["alpha_resources_manifest_sha256"] != alpha_res_sha
            or source["status"] != "PARTIAL"
            or source["alpha_revision"] != EXPECTED_ALPHA_REVISION
        ):
            raise ValueError("C04 provenance mismatch")

    expected_all = sorted([*specs, *contract["excluded"]["unpaired_successful_trajectories"]])
    if (
        sorted(ep["episode_id"] for ep in runtime["episodes"]) != expected_all
        or sorted(ep["episode_id"] for ep in runtime["failed_episodes"])
        != sorted(contract["excluded"]["failed_trajectories"])
        or runtime["pending_episodes"]
    ):
        raise ValueError("C04 episode accounting mismatch")

    metadata = {ep["episode_id"]: ep for ep in runtime["episodes"]}
    dev_specs = {eid: sp for eid, sp in specs.items() if sp["split"] in ALLOWED_DEV_SPLITS}
    frames: dict[str, pd.DataFrame] = {}
    for eid in sorted(dev_specs):
        spec = dev_specs[eid]
        meta = metadata[eid]
        rel = f"observations/{eid}.csv"
        path = root / rel
        if (
            meta["observation_file"] != rel
            or path.resolve() != (root.resolve() / rel)
            or meta["source_window_id"] != spec["source_window_id"]
            or meta["schedule_mode"] != spec["schedule_mode"]
            or meta["all_fmi_ok"] is not True
            or meta["steps"] != 288
        ):
            raise ValueError(f"Invalid observation metadata for {eid}")
        data = path.read_bytes()
        if (
            len(data) != meta["observation_bytes"]
            or hashlib.sha256(data).hexdigest() != meta["observation_sha256"]
        ):
            raise ValueError(f"Corrupt observation digest for {eid}")
        frame = pd.read_csv(io.BytesIO(data))
        if tuple(frame.columns) != OBSERVATION_FIELDS:
            raise ValueError(f"Unexpected C04 columns in {eid}")
        frames[eid] = frame

    provenance = {
        "c04_root": str(root.as_posix()),
        "c04_verify_report": str(report_path.as_posix()),
        "c04_verify_report_sha256": c05_split.digest(report_path),
        "c04_runtime_sha256": c05_split.digest(root / "runtime.json"),
        "c05_split_sha256": contract["sha256"],
        "episode_manifest_sha256": manifest_sha,
        "alpha_resources_manifest_sha256": alpha_res_sha,
        "alpha_revision": EXPECTED_ALPHA_REVISION,
        "execution_mode": "alpha_fmu",
        "loaded_splits": list(ALLOWED_DEV_SPLITS),
        "loaded_episode_count": len(frames),
        "train_episode_count": sum(1 for s in dev_specs.values() if s["split"] == "train"),
        "tune_episode_count": sum(1 for s in dev_specs.values() if s["split"] == "tune"),
        "calibration_files_opened": 0,
        "fresh_reserved_files_opened": 0,
        "excluded_files_opened": 0,
    }
    return frames, provenance


def run_diagnostics(
    clean_frames: Mapping[str, pd.DataFrame],
    specs: Mapping[str, Mapping[str, Any]],
    *,
    evidence_tier: str,
    execution_mode: str,
    degraded_frames: Mapping[str, pd.DataFrame] | None = None,
    provenance: Mapping[str, Any] | None = None,
    subset: str = "H0_full",
) -> dict[str, Any]:
    """Run exploratory 300 s persistence diagnostics over permitted train/tune frames."""
    if not clean_frames:
        raise ValueError("No frames supplied to run_diagnostics")
    clean_parts: list[pd.DataFrame] = []
    degraded_parts: list[pd.DataFrame] = []
    for eid in sorted(clean_frames):
        spec = specs[eid]
        _assert_dev_split_only(spec)
        clean_df = clean_frames[eid]
        clean_parts.append(build_persistence_predictions(clean_df, clean_df, spec, subset=subset))
        if degraded_frames is not None and eid in degraded_frames:
            degraded_parts.append(
                build_persistence_predictions(degraded_frames[eid], clean_df, spec, subset=subset)
            )

    clean_all = pd.concat(clean_parts, ignore_index=True)
    clean_summary = summarize_prediction_frame(clean_all)
    clean_train = summarize_prediction_frame(clean_all[clean_all["split"] == "train"])
    clean_tune = summarize_prediction_frame(clean_all[clean_all["split"] == "tune"])
    shift = compute_temporal_shift_summary(clean_all)

    result: dict[str, Any] = {
        "checkpoint": "C06",
        "diagnostic_type": "exploratory_persistence_forecast_300s",
        "model_family": "persistence_baseline_lag0",
        "horizon_seconds": HORIZON_SECONDS,
        "expected_rows_per_complete_episode": EXPECTED_ROWS_PER_COMPLETE_EPISODE,
        "feature_subset": subset,
        "evidence_tier": evidence_tier,
        "execution_mode": execution_mode,
        "is_alpha_fmu_evidence": execution_mode == "alpha_fmu",
        "preferred_model_selected": False,
        "preferred_subset_selected": False,
        "unsupported_observations_preserved": True,
        "gate_a_status": "BLOCKED",
        "upstream_permission": "UNCONFIRMED",
        "final_evaluation": "PENDING",
        "statistical_independence_verified": False,
        "provenance": dict(provenance) if provenance is not None else None,
        "clean_overall": clean_summary,
        "clean_by_split": {
            "train": clean_train,
            "tune": clean_tune,
        },
        "temporal_distribution_shift_train_vs_tune": shift,
    }

    if degraded_parts:
        deg_all = pd.concat(degraded_parts, ignore_index=True)
        deg_summary = summarize_prediction_frame(deg_all)
        deg_train = summarize_prediction_frame(deg_all[deg_all["split"] == "train"])
        deg_tune = summarize_prediction_frame(deg_all[deg_all["split"] == "tune"])
        result["degraded_overall"] = deg_summary
        result["degraded_by_split"] = {"train": deg_train, "tune": deg_tune}
        result["clean_vs_degraded_overall"] = _compare_clean_vs_degraded(clean_summary, deg_summary)
    return result


def run_synthetic_diagnostics(
    manifest_path: Path = Path("data/quality_manifest.yaml"),
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Demonstrate C06 persistence diagnostics on deterministic synthetic dev fixtures."""
    contract, specs, _ = c05_split.checked()
    report = load_and_validate_quality_manifest(manifest_path)
    clean_frames: dict[str, pd.DataFrame] = {}
    degraded_frames: dict[str, pd.DataFrame] = {}
    for fix_spec in report["fixtures"]:
        eid = fix_spec.source_episode_id
        ep_spec = specs[eid]
        _assert_dev_split_only(ep_spec)
        clean_df = _synthetic_frame_for_spec(ep_spec, seed=seed)
        corrupted_df, _ = apply_quality_fixture(clean_df, fix_spec)
        clean_frames[eid] = clean_df
        degraded_frames[eid] = corrupted_df

    return run_diagnostics(
        clean_frames,
        specs,
        evidence_tier="synthetic_software_validation",
        execution_mode="synthetic",
        degraded_frames=degraded_frames,
        provenance={
            "manifest_path": str(manifest_path.as_posix()),
            "c05_split_sha256": contract["sha256"],
            "fixture_count": len(report["fixtures"]),
            "seed": seed,
            "calibration_files_opened": 0,
            "fresh_reserved_files_opened": 0,
        },
    )


def run_real_diagnostics(
    root: Path = DEFAULT_C04_ROOT,
    report_path: Path = DEFAULT_C04_VERIFY,
    manifest_path: Path = Path("data/quality_manifest.yaml"),
) -> dict[str, Any]:
    """Run C06 exploratory persistence diagnostics on verified C04 train/tune observations."""
    _, specs, _ = c05_split.checked()
    frames, provenance = load_verified_dev_frames(root=root, report_path=report_path)

    # Apply curated dev-only C06 fixtures ONLY to copies of their train/tune episodes
    # for clean-vs-degraded exploratory persistence comparison (real clean CSVs untouched).
    fix_report = load_and_validate_quality_manifest(manifest_path)
    degraded_subset: dict[str, pd.DataFrame] = {}
    fixture_clean_subset: dict[str, pd.DataFrame] = {}
    for fix_spec in fix_report["fixtures"]:
        eid = fix_spec.source_episode_id
        if eid not in frames:
            raise ValueError(f"Fixture episode {eid} missing from verified dev frames")
        corrupted_df, _ = apply_quality_fixture(frames[eid], fix_spec)
        fixture_clean_subset[eid] = frames[eid]
        degraded_subset[eid] = corrupted_df

    main_report = run_diagnostics(
        frames,
        specs,
        evidence_tier="real_alpha_fmu_dev_only",
        execution_mode="alpha_fmu",
        provenance=provenance,
    )
    fixture_comparison = run_diagnostics(
        fixture_clean_subset,
        specs,
        evidence_tier="real_base_with_synthetic_dev_fixtures",
        execution_mode="alpha_fmu",
        degraded_frames=degraded_subset,
        provenance={
            **provenance,
            "fixture_manifest_path": str(manifest_path.as_posix()),
            "fixture_count": len(fix_report["fixtures"]),
        },
    )
    main_report["synthetic_fixture_overlay_comparison"] = {
        "note": (
            "Real verified C04 train/tune clean observations overlaid with deterministic "
            "development-only synthetic quality fixtures on copies; real CSVs never modified."
        ),
        "episode_count": fixture_comparison["clean_overall"]["episode_count"],
        "distinct_source_windows": fixture_comparison["clean_overall"]["distinct_source_windows"],
        "clean_overall": fixture_comparison["clean_overall"],
        "degraded_overall": fixture_comparison["degraded_overall"],
        "clean_vs_degraded_overall": fixture_comparison["clean_vs_degraded_overall"],
    }
    return main_report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="C06 exploratory 300 s persistence forecasting & temporal shift diagnostics."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--synthetic", action="store_true", help="Run on deterministic synthetic dev fixtures.")
    group.add_argument("--real", action="store_true", help="Run on verified local C04 train/tune observations.")
    parser.add_argument("--c04-root", type=Path, default=DEFAULT_C04_ROOT)
    parser.add_argument("--c04-verify", type=Path, default=DEFAULT_C04_VERIFY)
    parser.add_argument("--manifest", type=Path, default=Path("data/quality_manifest.yaml"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.synthetic:
        summary = run_synthetic_diagnostics(manifest_path=args.manifest)
    else:
        if not args.c04_root.is_dir() or not args.c04_verify.is_file():
            payload = {
                "status": "NOT_RUN",
                "reason": f"Private C04 artifacts not found at {args.c04_root} / {args.c04_verify}",
            }
            print(json.dumps(payload, indent=2, allow_nan=False))
            return 2
        summary = run_real_diagnostics(
            root=args.c04_root,
            report_path=args.c04_verify,
            manifest_path=args.manifest,
        )

    text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
