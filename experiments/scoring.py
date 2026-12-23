"""Checkpoint C06 — Independent offline evaluator (`experiments/scoring.py`).

Strictly separates runtime observations from offline clean reference
trajectories, FMI evaluator CSVs, and private observation-quality fixture
metadata. Policies MUST NEVER receive outputs, clean reference trajectories, or
private fixture labels from this evaluator.

Every metric defines its exact inputs, formula, physical units, denominator,
missing-data handling, and incomplete-episode handling in `METRIC_CATALOG`.
Metrics requiring unapproved safety limits, unverified facility power/energy
metering, or unapproved recovery definitions return `status='UNAVAILABLE'` with
an explicit reason and `value=None` (never fabricated zeros).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from experiments.c01_pilot import SETPOINT_HIGH_K, SETPOINT_LOW_K
from models.features import SENSOR_CHANNELS, TARGETS
from plant.adapter import COMMUNICATION_INTERVAL_S, fmi_status_label

EXPLORATORY_RETURN_THRESHOLDS_C: tuple[float, ...] = (30.0, 33.0, 35.0, 37.0)
CANDIDATE_SETPOINTS_K: tuple[float, float] = (SETPOINT_LOW_K, SETPOINT_HIGH_K)
STEP_MINUTES: float = COMMUNICATION_INTERVAL_S / 60.0  # 5.0 min

PRIVATE_EVALUATOR_FIELDS: frozenset[str] = frozenset(
    {
        "fixture_metadata",
        "private_fixture_metadata",
        "clean_reference_summary",
        "evaluator_fmi",
        "corruption_deviation",
        "ground_truth_targets",
    }
)

METRIC_CATALOG: dict[str, dict[str, str]] = {
    "completion_status": {
        "definition": "Execution outcome classification separating complete OK runs, warning runs, partial/incomplete runs, and failures.",
        "required_inputs": "episode_id, planned_steps, completed_steps, optional fmi_status series",
        "formula": "FAILED if aborted/error or completed_steps == 0; PARTIAL if 0 < completed_steps < planned_steps; COMPLETED_WITH_WARNINGS if completed with FMI warning(s); else COMPLETED.",
        "units": "categorical",
        "denominator": "1 episode",
        "missing_handling": "Missing runtime/evaluator FMI marks status conservatively; never coerces failed runs to COMPLETED.",
        "incomplete_handling": "Reported separately from COMPLETED; never aggregated as zero-violation episodes.",
    },
    "valid_and_invalid_observations": {
        "definition": "Counts of finite and valid-flagged sensor cells across the 7 approved runtime channels in obs_frame.",
        "required_inputs": "obs_frame[SENSOR_CHANNELS] and optional <sensor>_valid columns",
        "formula": "missing_cells = sum(!isfinite(x)); flag_invalid_cells = sum(<sensor>_valid == 0); valid_rows = rows where all 7 channels are finite and valid-flagged.",
        "units": "steps / cells / fraction",
        "denominator": "completed_steps (rows) or completed_steps * 7 (cells)",
        "missing_handling": "Measured directly by NaN/non-finite and optional observable valid flag.",
        "incomplete_handling": "Uses actual observed rows (completed_steps), preserving planned_steps separately.",
    },
    "action_legality": {
        "definition": "Conformance of commanded/applied chiller setpoints to nominal passthrough vs bounded candidate override contract.",
        "required_inputs": "Tchws_set_CHI_commanded, Tchws_set_CHI_applied, Tchws_set_CHI_recorded, setpoint_override",
        "formula": "Override step is legal iff setpoint_override==1 and applied within 1e-9 of {285.95, 286.15} K and applied==commanded; nominal step is legal iff setpoint_override==0 and finite applied > 0 and applied==recorded.",
        "units": "steps / ratio",
        "denominator": "completed_steps",
        "missing_handling": "Non-finite or missing control fields count as illegal steps.",
        "incomplete_handling": "Evaluated only over recorded steps in this episode; denominator noted explicitly.",
    },
    "temperature_summary": {
        "definition": "Minimum, maximum, and mean temperature across valid physical evaluation steps per channel.",
        "required_inputs": "Physical target channels (clean_reference_frame when provided, otherwise obs_frame)",
        "formula": "min(T), max(T), mean(T) over finite steps; also expressed in degC via T_K - 273.15.",
        "units": "K and degC",
        "denominator": "valid finite steps per channel within the episode",
        "missing_handling": "Non-finite values excluded from statistics with missing_steps count reported.",
        "incomplete_handling": "Reported over completed valid steps with coverage flag; excluded from complete-horizon averages unless requested.",
    },
    "temperature_tracking_error": {
        "definition": "Deviation between chilled-water supply temperature and applied chilled-water setpoint.",
        "required_inputs": "Tchw_supply (from physical reference basis) and Tchws_set_CHI_applied",
        "formula": "err_t = Tchw_supply_t - Tchws_set_CHI_applied_t; mae = mean(|err_t|), rmse = sqrt(mean(err_t^2)), max_abs = max(|err_t|), signed_mean = mean(err_t).",
        "units": "K",
        "denominator": "count of steps where both Tchw_supply and Tchws_set_CHI_applied are finite",
        "missing_handling": "Pairs with non-finite values excluded and counted as skipped_steps.",
        "incomplete_handling": "Computed over available steps without cross-episode concatenation.",
    },
    "action_changes_and_variation_proxy": {
        "definition": "Intra-episode setpoint switching count, hourly switching frequency, and total/mean absolute setpoint step variation.",
        "required_inputs": "Tchws_set_CHI_applied ordered by step_idx within a single episode",
        "formula": "changes = sum_{t=0..N-2} 1(|u_{t+1} - u_t| > 1e-9); total_variation_k = sum |u_{t+1} - u_t|; switching_freq_per_h = changes / (completed_steps * 300 / 3600).",
        "units": "count, changes/h, K, K/transition",
        "denominator": "valid adjacent transitions (<= completed_steps - 1)",
        "missing_handling": "Transitions involving non-finite control values are excluded from valid_transitions.",
        "incomplete_handling": "Strictly intra-episode; never diffs across episode boundaries or < 2 steps.",
    },
    "exploratory_condenser_return_sensitivity": {
        "definition": "Exploratory temperature-exceedance sensitivity on Tcw_returnPipe at unapproved thresholds (30, 33, 35, 37 degC).",
        "required_inputs": "Tcw_returnPipe (from physical reference basis) and 300 s communication interval",
        "formula": "excess_t = max(T_t - (thr_c + 273.15), 0); exceed_minutes = exceed_steps * 5; degree_minutes = sum(excess_t) * 5; max_excess_c = max(excess_t); longest_consecutive_minutes = max run length(excess_t > 0) * 5.",
        "units": "steps, fraction, %, min, degC*min, degC",
        "denominator": "valid finite steps of Tcw_returnPipe within the episode",
        "missing_handling": "Non-finite steps break consecutive exceedance runs and are excluded from valid_steps.",
        "incomplete_handling": "Runs never span across episodes; incomplete episodes reported separately.",
    },
    "approved_constraint_metrics": {
        "definition": "Exceedance duration and magnitude against approved physical plant limits.",
        "required_inputs": "Approved engineering limits (configs/plant.yaml: approved_operating_limits_k)",
        "formula": "UNAVAILABLE while approved_operating_limits_k is null.",
        "units": "unavailable",
        "denominator": "n/a",
        "missing_handling": "Returns status='UNAVAILABLE', value=None.",
        "incomplete_handling": "Returns status='UNAVAILABLE', value=None.",
    },
    "energy_consumption": {
        "definition": "Measured electrical cooling power / energy consumption.",
        "required_inputs": "Verified facility/FMU power telemetry with verified physical unit calibration.",
        "formula": "UNAVAILABLE without verified power-unit contract; setpoint variation proxy is never labeled energy consumption.",
        "units": "unavailable",
        "denominator": "n/a",
        "missing_handling": "Returns status='UNAVAILABLE', value=None.",
        "incomplete_handling": "Returns status='UNAVAILABLE', value=None.",
    },
    "recovery_time_and_availability": {
        "definition": "Post-fault recovery time and autonomous operational availability.",
        "required_inputs": "Approved safety limits, fault definition, and authorized recovery policy.",
        "formula": "UNAVAILABLE until safety limits and recovery policy are approved in later checkpoints.",
        "units": "unavailable",
        "denominator": "n/a",
        "missing_handling": "Returns status='UNAVAILABLE', value=None.",
        "incomplete_handling": "Returns status='UNAVAILABLE', value=None.",
    },
}


def _unavailable_metric(metric_name: str, reason: str) -> dict[str, Any]:
    return {
        "metric": metric_name,
        "status": "UNAVAILABLE",
        "value": None,
        "units": METRIC_CATALOG.get(metric_name, {}).get("units", "unavailable"),
        "reason": reason,
    }


def _longest_consecutive_run(mask: np.ndarray) -> int:
    best = 0
    cur = 0
    for flag in mask:
        if bool(flag):
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def _validate_single_episode_clock(df: pd.DataFrame, step_size_s: float = COMMUNICATION_INTERVAL_S) -> dict[str, Any]:
    if len(df) == 0:
        return {"valid": False, "reason": "empty_frame", "duplicated_terminal_step": False}
    required = ("step_idx", "action_time_s", "obs_time_s")
    if not all(col in df.columns for col in required):
        return {"valid": False, "reason": "missing_clock_columns", "duplicated_terminal_step": False}

    step_idx = df["step_idx"].to_numpy()
    action_t = df["action_time_s"].to_numpy(dtype=float)
    obs_t = df["obs_time_s"].to_numpy(dtype=float)

    if not (np.isfinite(action_t).all() and np.isfinite(obs_t).all()):
        return {"valid": False, "reason": "non_finite_timestamps", "duplicated_terminal_step": False}
    dup_steps = len(step_idx) != len(np.unique(step_idx))
    dup_terminal = bool(len(obs_t) >= 2 and math.isclose(float(obs_t[-1]), float(obs_t[-2]), abs_tol=1e-6))
    expected_idx = np.arange(len(df))
    contiguous_idx = bool(np.array_equal(step_idx, expected_idx))
    interval_ok = bool(np.allclose(obs_t - action_t, step_size_s, atol=1e-6))
    diffs_ok = bool(len(df) <= 1 or np.allclose(np.diff(action_t), step_size_s, atol=1e-6))
    valid = (not dup_steps) and (not dup_terminal) and contiguous_idx and interval_ok and diffs_ok
    return {
        "valid": valid,
        "contiguous_step_idx": contiguous_idx,
        "duplicate_step_idx": dup_steps,
        "duplicated_terminal_step": dup_terminal,
        "obs_minus_action_300s": interval_ok,
        "contiguous_300s_diffs": diffs_ok,
    }


def _compute_fmi_accounting(
    eval_frame: pd.DataFrame | None,
    warmup_fmi_status: int | None,
    execution_error: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if eval_frame is None and execution_error is None and warmup_fmi_status is None:
        return _unavailable_metric(
            "fmi_accounting",
            "evaluator CSV / FMI status series was not supplied",
        )
    ok_steps = 0
    warning_steps = 0
    error_steps = 0
    unknown_steps = 0
    if eval_frame is not None and "fmi_status" in eval_frame.columns:
        statuses = eval_frame["fmi_status"].to_numpy()
        for s in statuses:
            if pd.isna(s):
                unknown_steps += 1
            else:
                iv = int(s)
                if iv == 0:
                    ok_steps += 1
                elif iv == 1:
                    warning_steps += 1
                else:
                    error_steps += 1
    elif execution_error is not None:
        err_status = execution_error.get("fmi_status")
        if err_status not in (None, 0, 1):
            error_steps += 1
    return {
        "status": "AVAILABLE",
        "evaluator_only": True,
        "warmup_fmi_status": warmup_fmi_status,
        "warmup_fmi_label": fmi_status_label(warmup_fmi_status) if warmup_fmi_status is not None else None,
        "fmi2_ok_steps": ok_steps,
        "fmi2_warning_steps": warning_steps,
        "fmi2_error_steps": error_steps,
        "unknown_status_steps": unknown_steps,
    }


def _compute_action_metrics(
    obs_frame: pd.DataFrame,
    step_size_s: float = COMMUNICATION_INTERVAL_S,
) -> tuple[dict[str, Any], dict[str, Any]]:
    n = len(obs_frame)
    required_legality = (
        "Tchws_set_CHI_commanded",
        "Tchws_set_CHI_applied",
        "Tchws_set_CHI_recorded",
        "setpoint_override",
    )
    if n == 0 or not all(c in obs_frame.columns for c in required_legality):
        legality = _unavailable_metric(
            "action_legality",
            "Missing required action columns in obs_frame or zero completed steps",
        )
        variation = _unavailable_metric(
            "action_changes_and_variation_proxy",
            "Missing Tchws_set_CHI_applied or insufficient steps",
        )
        return legality, variation

    cmd = pd.to_numeric(obs_frame["Tchws_set_CHI_commanded"], errors="coerce").to_numpy(dtype=float)
    app = pd.to_numeric(obs_frame["Tchws_set_CHI_applied"], errors="coerce").to_numpy(dtype=float)
    rec = pd.to_numeric(obs_frame["Tchws_set_CHI_recorded"], errors="coerce").to_numpy(dtype=float)
    ovr = pd.to_numeric(obs_frame["setpoint_override"], errors="coerce").to_numpy(dtype=float)

    legal_count = 0
    illegal_count = 0
    override_count = 0
    nominal_count = 0
    for c_v, a_v, r_v, o_v in zip(cmd, app, rec, ovr):
        if not (math.isfinite(c_v) and math.isfinite(a_v) and math.isfinite(r_v) and math.isfinite(o_v)):
            illegal_count += 1
            continue
        if o_v not in (0.0, 1.0) or a_v <= 0.0 or not math.isclose(c_v, a_v, abs_tol=1e-9):
            illegal_count += 1
            continue
        if o_v == 1.0:
            override_count += 1
            if any(math.isclose(a_v, cand, abs_tol=1e-9) for cand in CANDIDATE_SETPOINTS_K):
                legal_count += 1
            else:
                illegal_count += 1
        else:
            nominal_count += 1
            if math.isclose(a_v, r_v, abs_tol=1e-9):
                legal_count += 1
            else:
                illegal_count += 1

    legality = {
        "status": "AVAILABLE",
        "denominator_steps": n,
        "legal_steps": legal_count,
        "illegal_steps": illegal_count,
        "legal_fraction": float(legal_count / n) if n else None,
        "override_steps": override_count,
        "nominal_steps": nominal_count,
    }

    if n < 2:
        variation = _unavailable_metric(
            "action_changes_and_variation_proxy",
            "Requires at least 2 completed steps within a single episode to compute transitions",
        )
        return legality, variation

    finite_pairs = np.isfinite(app[:-1]) & np.isfinite(app[1:])
    valid_transitions = int(finite_pairs.sum())
    if valid_transitions == 0:
        variation = _unavailable_metric(
            "action_changes_and_variation_proxy",
            "No adjacent pairs with finite Tchws_set_CHI_applied values",
        )
        return legality, variation

    deltas = np.abs(app[1:][finite_pairs] - app[:-1][finite_pairs])
    changes = int((deltas > 1e-9).sum())
    total_var_k = float(deltas.sum())
    mean_var_k = float(total_var_k / valid_transitions)
    duration_hours = (n * step_size_s) / 3600.0
    variation = {
        "status": "AVAILABLE",
        "is_energy_measurement": False,
        "note": (
            "Setpoint switching and total-variation proxy ONLY; NOT facility electrical energy "
            "or thermal cooling capacity."
        ),
        "action_changes": changes,
        "valid_transitions": valid_transitions,
        "switching_frequency_per_hour": float(changes / duration_hours),
        "setpoint_total_variation_k": total_var_k,
        "setpoint_mean_step_variation_k": mean_var_k,
        "units": {
            "action_changes": "count",
            "switching_frequency_per_hour": "changes/h",
            "setpoint_total_variation_k": "K",
            "setpoint_mean_step_variation_k": "K/transition",
        },
    }
    return legality, variation


def _compute_observation_quality(obs_frame: pd.DataFrame) -> dict[str, Any]:
    n = len(obs_frame)
    if n == 0:
        return _unavailable_metric("valid_and_invalid_observations", "Zero completed steps in obs_frame")
    per_channel: dict[str, Any] = {}
    row_all_valid = np.ones(n, dtype=bool)
    total_missing_cells = 0
    total_flag_invalid_cells = 0

    for ch in SENSOR_CHANNELS:
        if ch not in obs_frame.columns:
            missing_mask = np.ones(n, dtype=bool)
            flag_invalid_mask = np.zeros(n, dtype=bool)
        else:
            vals = pd.to_numeric(obs_frame[ch], errors="coerce").to_numpy(dtype=float)
            missing_mask = ~np.isfinite(vals)
            valid_col = f"{ch}_valid"
            if valid_col in obs_frame.columns:
                vflag = pd.to_numeric(obs_frame[valid_col], errors="coerce").to_numpy(dtype=float)
                flag_invalid_mask = (~np.isfinite(vflag)) | (vflag == 0.0)
            else:
                flag_invalid_mask = np.zeros(n, dtype=bool)
        valid_mask = (~missing_mask) & (~flag_invalid_mask)
        row_all_valid &= valid_mask
        n_miss = int(missing_mask.sum())
        n_inv = int(flag_invalid_mask.sum())
        total_missing_cells += n_miss
        total_flag_invalid_cells += n_inv
        per_channel[ch] = {
            "valid_steps": int(valid_mask.sum()),
            "missing_or_nonfinite_steps": n_miss,
            "flag_invalid_steps": n_inv,
        }

    total_cells = n * len(SENSOR_CHANNELS)
    valid_rows = int(row_all_valid.sum())
    return {
        "status": "AVAILABLE",
        "completed_steps": n,
        "valid_complete_rows": valid_rows,
        "invalid_or_missing_rows": int(n - valid_rows),
        "total_sensor_cells": total_cells,
        "missing_or_nonfinite_cells": total_missing_cells,
        "flag_invalid_cells": total_flag_invalid_cells,
        "missing_cell_fraction": float(total_missing_cells / total_cells),
        "per_channel": per_channel,
    }


def _compute_temperature_metrics(
    phys_frame: pd.DataFrame,
    applied_frame: pd.DataFrame,
    basis_label: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if len(phys_frame) == 0:
        unavail = _unavailable_metric("temperature_summary", "Zero completed steps")
        return unavail, unavail, unavail

    temp_stats: dict[str, Any] = {
        "status": "AVAILABLE",
        "physical_basis": basis_label,
        "channels": {},
    }
    for ch in TARGETS:
        if ch not in phys_frame.columns:
            temp_stats["channels"][ch] = _unavailable_metric(
                f"temperature_summary.{ch}", f"Missing column {ch}"
            )
            continue
        vals = pd.to_numeric(phys_frame[ch], errors="coerce").to_numpy(dtype=float)
        finite = np.isfinite(vals)
        n_valid = int(finite.sum())
        n_miss = int((~finite).sum())
        if n_valid == 0:
            temp_stats["channels"][ch] = _unavailable_metric(
                f"temperature_summary.{ch}", f"All {n_miss} rows non-finite"
            )
            continue
        v = vals[finite]
        temp_stats["channels"][ch] = {
            "status": "AVAILABLE",
            "valid_steps": n_valid,
            "missing_steps": n_miss,
            "min_k": float(v.min()),
            "max_k": float(v.max()),
            "mean_k": float(v.mean()),
            "min_c": float(v.min() - 273.15),
            "max_c": float(v.max() - 273.15),
            "mean_c": float(v.mean() - 273.15),
        }

    # Tracking error: Tchw_supply - Tchws_set_CHI_applied
    if "Tchw_supply" in phys_frame.columns and "Tchws_set_CHI_applied" in applied_frame.columns:
        sup = pd.to_numeric(phys_frame["Tchw_supply"], errors="coerce").to_numpy(dtype=float)
        sp = pd.to_numeric(applied_frame["Tchws_set_CHI_applied"], errors="coerce").to_numpy(dtype=float)
        pair_ok = np.isfinite(sup) & np.isfinite(sp)
        n_ok = int(pair_ok.sum())
        if n_ok > 0:
            err = sup[pair_ok] - sp[pair_ok]
            tracking = {
                "status": "AVAILABLE",
                "physical_basis": basis_label,
                "valid_steps": n_ok,
                "skipped_steps": int(len(sup) - n_ok),
                "mae_k": float(np.abs(err).mean()),
                "rmse_k": float(np.sqrt(np.mean(err ** 2))),
                "max_abs_k": float(np.abs(err).max()),
                "signed_mean_k": float(err.mean()),
                "units": "K",
            }
        else:
            tracking = _unavailable_metric("temperature_tracking_error", "No finite paired Tchw_supply/setpoint rows")
    else:
        tracking = _unavailable_metric(
            "temperature_tracking_error",
            "Missing Tchw_supply or Tchws_set_CHI_applied",
        )

    # Exploratory condenser-return threshold sensitivity (NOT approved limits!)
    if "Tcw_returnPipe" not in phys_frame.columns:
        sensitivity = _unavailable_metric(
            "exploratory_condenser_return_sensitivity",
            "Missing Tcw_returnPipe column",
        )
    else:
        ret = pd.to_numeric(phys_frame["Tcw_returnPipe"], errors="coerce").to_numpy(dtype=float)
        finite = np.isfinite(ret)
        n_valid = int(finite.sum())
        if n_valid == 0:
            sensitivity = _unavailable_metric(
                "exploratory_condenser_return_sensitivity",
                "No finite Tcw_returnPipe rows",
            )
        else:
            thr_reports: dict[str, Any] = {}
            for thr_c in EXPLORATORY_RETURN_THRESHOLDS_C:
                thr_k = thr_c + 273.15
                excess = np.where(finite, np.maximum(ret - thr_k, 0.0), 0.0)
                above = finite & (ret > thr_k)
                n_above = int(above.sum())
                longest_steps = _longest_consecutive_run(above)
                thr_reports[f"{thr_c:.0f}C"] = {
                    "threshold_c": float(thr_c),
                    "threshold_k": float(thr_k),
                    "valid_steps": n_valid,
                    "missing_steps": int(len(ret) - n_valid),
                    "exceed_steps": n_above,
                    "exceed_fraction": float(n_above / n_valid),
                    "exceed_pct": float(100.0 * n_above / n_valid),
                    "exceed_minutes": float(n_above * STEP_MINUTES),
                    "degree_minutes": float(excess[finite].sum() * STEP_MINUTES),
                    "max_excess_c": float(excess[finite].max()),
                    "longest_consecutive_steps": int(longest_steps),
                    "longest_consecutive_minutes": float(longest_steps * STEP_MINUTES),
                }
            sensitivity = {
                "status": "AVAILABLE",
                "approved_safety_limit": False,
                "physical_basis": basis_label,
                "channel": "Tcw_returnPipe",
                "note": (
                    "Exploratory sensitivity thresholds (30/33/35/37 degC) only; "
                    "no operational safety limit has been approved."
                ),
                "thresholds": thr_reports,
            }
    return temp_stats, tracking, sensitivity


def _score_fixture_deviation(
    obs_frame: pd.DataFrame,
    clean_reference_frame: pd.DataFrame | None,
    private_fixture_metadata: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if private_fixture_metadata is None:
        return None
    sensor = private_fixture_metadata.get("affected_sensor")
    dev: dict[str, Any] = {
        "evaluator_only": True,
        "fixture_id": private_fixture_metadata.get("fixture_id"),
        "transformation_type": private_fixture_metadata.get("transformation_type"),
        "affected_sensor": sensor,
        "start_step": private_fixture_metadata.get("start_step"),
        "end_step": private_fixture_metadata.get("end_step"),
        "magnitude": private_fixture_metadata.get("magnitude"),
        "units": private_fixture_metadata.get("units"),
    }
    if (
        clean_reference_frame is not None
        and sensor in SENSOR_CHANNELS
        and sensor in obs_frame.columns
        and sensor in clean_reference_frame.columns
        and len(obs_frame) == len(clean_reference_frame)
    ):
        cor = pd.to_numeric(obs_frame[sensor], errors="coerce").to_numpy(dtype=float)
        cln = pd.to_numeric(clean_reference_frame[sensor], errors="coerce").to_numpy(dtype=float)
        both_ok = np.isfinite(cor) & np.isfinite(cln)
        if both_ok.any():
            diff = np.abs(cor[both_ok] - cln[both_ok])
            dev["observed_vs_clean_mae"] = float(diff.mean())
            dev["observed_vs_clean_max_abs"] = float(diff.max())
            dev["finite_compared_steps"] = int(both_ok.sum())
    return dev


def score_episode(
    obs_frame: pd.DataFrame | None,
    *,
    episode_id: str,
    source_window_id: str,
    planned_steps: int = 288,
    step_size_s: float = COMMUNICATION_INTERVAL_S,
    clean_reference_frame: pd.DataFrame | None = None,
    eval_frame: pd.DataFrame | None = None,
    warmup_fmi_status: int | None = None,
    execution_error: Mapping[str, Any] | None = None,
    private_fixture_metadata: Mapping[str, Any] | None = None,
    approved_operating_limits_k: Mapping[str, Any] | None = None,
    verified_energy_contract: bool = False,
) -> dict[str, Any]:
    """Independently score a single episode without concatenating episodes or leaking truth.

    When `clean_reference_frame` is supplied (for corrupted runtime observations),
    physical temperature statistics, tracking error, and sensitivity metrics are
    evaluated against `clean_reference_frame` while sensor missingness/validity
    reflect `obs_frame`.
    """
    completed_steps = len(obs_frame) if obs_frame is not None else 0
    fmi_acc = _compute_fmi_accounting(eval_frame, warmup_fmi_status, execution_error)

    if obs_frame is None:
        obs_df = pd.DataFrame()
    else:
        obs_df = obs_frame.reset_index(drop=True)

    clock_check = _validate_single_episode_clock(obs_df, step_size_s=step_size_s) if completed_steps > 0 else {
        "valid": False,
        "reason": "no_measured_rows",
        "duplicated_terminal_step": False,
    }

    has_fmi_error = (
        execution_error is not None
        or (fmi_acc.get("status") == "AVAILABLE" and int(fmi_acc.get("fmi2_error_steps", 0)) > 0)
        or (warmup_fmi_status is not None and warmup_fmi_status not in (0, 1))
    )
    has_fmi_warn = (
        fmi_acc.get("status") == "AVAILABLE" and int(fmi_acc.get("fmi2_warning_steps", 0)) > 0
    ) or warmup_fmi_status == 1

    if has_fmi_error or (completed_steps == 0 and planned_steps > 0):
        completion_status = "FAILED"
    elif completed_steps < planned_steps:
        completion_status = "PARTIAL"
    elif has_fmi_warn:
        completion_status = "COMPLETED_WITH_WARNINGS"
    else:
        completion_status = "COMPLETED"

    obs_quality = _compute_observation_quality(obs_df)
    legality, variation = _compute_action_metrics(obs_df, step_size_s=step_size_s)

    if clean_reference_frame is not None:
        phys_df = clean_reference_frame.reset_index(drop=True)
        basis_label = "clean_reference_frame"
        if len(obs_df) > 0 and len(phys_df) != len(obs_df):
            raise ValueError(
                f"{episode_id}: clean_reference_frame length ({len(phys_df)}) "
                f"!= obs_frame length ({len(obs_df)})"
            )
    else:
        phys_df = obs_df
        basis_label = "runtime_obs_frame"

    applied_basis_df = obs_df if len(obs_df) > 0 else phys_df
    temp_stats, tracking, sensitivity = _compute_temperature_metrics(
        phys_df, applied_basis_df, basis_label=basis_label
    )

    if approved_operating_limits_k is None:
        approved_dur = _unavailable_metric(
            "approved_constraint_metrics",
            "approved_operating_limits_k is null; no operational limits approved in configs/plant.yaml",
        )
        approved_mag = _unavailable_metric(
            "approved_constraint_metrics",
            "approved_operating_limits_k is null; no operational limits approved in configs/plant.yaml",
        )
    else:
        approved_dur = _unavailable_metric(
            "approved_constraint_metrics",
            "approved limit evaluation requires governance signoff in later checkpoints",
        )
        approved_mag = approved_dur

    energy_metric = _unavailable_metric(
        "energy_consumption",
        "Verified electrical power metering contract not available"
        if not verified_energy_contract
        else "Not implemented in C06",
    )
    recovery_metric = _unavailable_metric(
        "recovery_time_and_availability",
        "Requires approved safety limits and authorized autonomous recovery policy (blocked at Gate A)",
    )
    availability_metric = _unavailable_metric(
        "recovery_time_and_availability",
        "No approved operational availability or safety requirement defined",
    )

    valid_step_count = int(obs_quality.get("valid_complete_rows", 0)) if obs_quality.get("status") == "AVAILABLE" else 0
    invalid_step_count = completed_steps - valid_step_count

    return {
        "episode_id": episode_id,
        "source_window_id": source_window_id,
        "completion_status": completion_status,
        "is_complete_without_error": completion_status in ("COMPLETED", "COMPLETED_WITH_WARNINGS"),
        "planned_steps": int(planned_steps),
        "completed_steps": int(completed_steps),
        "completion_ratio": float(completed_steps / planned_steps) if planned_steps > 0 else 0.0,
        "valid_steps": valid_step_count,
        "invalid_or_missing_steps": invalid_step_count,
        "clock_check": clock_check,
        "fmi_accounting": fmi_acc,
        "execution_error": dict(execution_error) if execution_error is not None else None,
        "observation_quality": obs_quality,
        "action_legality": legality,
        "setpoint_variation_proxy": variation,
        "temperature_summary": temp_stats,
        "temperature_tracking_error": tracking,
        "exploratory_condenser_return_sensitivity": sensitivity,
        "approved_constraint_exceedance_duration": approved_dur,
        "approved_constraint_exceedance_magnitude": approved_mag,
        "energy_consumption": energy_metric,
        "recovery_time": recovery_metric,
        "availability": availability_metric,
        "private_evaluation_only": {
            "fixture_summary": _score_fixture_deviation(
                obs_df, clean_reference_frame, private_fixture_metadata
            ),
        },
    }


def score_batch(
    episode_reports: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate scored episodes strictly separating complete vs partial/failed runs
    and grouping repeated/seeded trajectories under distinct source_window_id.
    """
    seen_ids: set[str] = set()
    complete: list[Mapping[str, Any]] = []
    failed_or_partial: list[Mapping[str, Any]] = []
    by_window: dict[str, list[Mapping[str, Any]]] = defaultdict(list)

    for rep in episode_reports:
        eid = str(rep["episode_id"])
        if eid in seen_ids:
            raise ValueError(f"Duplicate episode_id in batch scoring: {eid}")
        seen_ids.add(eid)
        by_window[str(rep["source_window_id"])].append(rep)
        if rep.get("is_complete_without_error"):
            complete.append(rep)
        else:
            failed_or_partial.append(rep)

    complete_windows = sorted({str(r["source_window_id"]) for r in complete})
    failed_windows = sorted({str(r["source_window_id"]) for r in failed_or_partial})

    per_window_summary: dict[str, Any] = {}
    for wid, items in sorted(by_window.items()):
        comp_items = [x for x in items if x.get("is_complete_without_error")]
        fail_items = [x for x in items if not x.get("is_complete_without_error")]
        win_entry: dict[str, Any] = {
            "episode_count_total": len(items),
            "completed_episode_count": len(comp_items),
            "failed_or_partial_episode_count": len(fail_items),
            "completed_episode_ids": sorted(str(x["episode_id"]) for x in comp_items),
            "failed_or_partial_episode_ids": sorted(str(x["episode_id"]) for x in fail_items),
        }
        if comp_items:
            mean_ret = [
                x["temperature_summary"]["channels"]["Tcw_returnPipe"]["mean_c"]
                for x in comp_items
                if x["temperature_summary"].get("status") == "AVAILABLE"
                and x["temperature_summary"]["channels"].get("Tcw_returnPipe", {}).get("status") == "AVAILABLE"
            ]
            if mean_ret:
                win_entry["complete_Tcw_returnPipe_mean_c_avg"] = float(np.mean(mean_ret))
            sens_summary = {}
            for thr_c in EXPLORATORY_RETURN_THRESHOLDS_C:
                key = f"{thr_c:.0f}C"
                dms = [
                    x["exploratory_condenser_return_sensitivity"]["thresholds"][key]["degree_minutes"]
                    for x in comp_items
                    if x["exploratory_condenser_return_sensitivity"].get("status") == "AVAILABLE"
                ]
                rates = [
                    x["exploratory_condenser_return_sensitivity"]["thresholds"][key]["exceed_pct"]
                    for x in comp_items
                    if x["exploratory_condenser_return_sensitivity"].get("status") == "AVAILABLE"
                ]
                if dms:
                    sens_summary[key] = {
                        "mean_degree_minutes": float(np.mean(dms)),
                        "mean_exceed_pct": float(np.mean(rates)),
                    }
            win_entry["exploratory_condenser_return_sensitivity"] = sens_summary
        per_window_summary[wid] = win_entry

    return {
        "total_episodes": len(episode_reports),
        "completed_episodes_count": len(complete),
        "failed_or_partial_episodes_count": len(failed_or_partial),
        "distinct_source_windows_total": len(by_window),
        "distinct_source_windows_with_complete_episodes": len(complete_windows),
        "distinct_source_windows_with_failures": len(failed_windows),
        "failed_episode_ids": sorted(str(x["episode_id"]) for x in failed_or_partial),
        "per_source_window": per_window_summary,
        "completed_episodes": list(complete),
        "failed_or_partial_episodes": list(failed_or_partial),
        "approved_safety_limit": False,
        "statistical_independence_verified": False,
    }


def audit_c04_batch_accounting(runtime_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and summarize a C04 runtime.json payload preserving failure accounting.

    Never treats failed or partial episodes as zero-cost completions.
    """
    episodes = list(runtime_payload.get("episodes", []))
    failed = list(runtime_payload.get("failed_episodes", []))
    pending = list(runtime_payload.get("pending_episodes", []))
    planned = int(runtime_payload.get("planned_episodes", len(episodes) + len(failed) + len(pending)))

    comp_ids = {str(e["episode_id"]) for e in episodes}
    fail_ids = {str(f["episode_id"]) for f in failed}
    pend_ids = {str(p) for p in pending}
    if comp_ids & fail_ids or comp_ids & pend_ids or fail_ids & pend_ids:
        raise ValueError("Overlap among completed, failed, and pending episode IDs")

    modes_by_win: dict[str, set[str]] = defaultdict(set)
    for ep in episodes:
        modes_by_win[str(ep["source_window_id"])].add(str(ep["schedule_mode"]))
    fail_windows = sorted({str(f["source_window_id"]) for f in failed})
    complete_pairs = sorted(
        wid
        for wid, modes in modes_by_win.items()
        if "nominal" in modes and ("seeded_bounded" in modes or "paired_low_high" in modes)
        and wid not in fail_windows
    )
    unpaired_success = sorted(
        str(e["episode_id"]) for e in episodes if str(e["source_window_id"]) not in complete_pairs
    )
    return {
        "status": runtime_payload.get("status"),
        "planned_episodes": planned,
        "completed_episodes": len(episodes),
        "failed_episodes": len(failed),
        "pending_episodes": len(pending),
        "failed_source_windows": fail_windows,
        "failed_source_window_count": len(fail_windows),
        "complete_pair_windows": complete_pairs,
        "complete_pair_count": len(complete_pairs),
        "paired_trajectories_count": len(complete_pairs) * 2,
        "unpaired_successful_trajectories": unpaired_success,
        "unpaired_successful_count": len(unpaired_success),
        "accounting_consistent": (len(episodes) + len(failed) + len(pending)) == planned,
        "failed_episodes_treated_as_zero_cost": False,
    }


def score_batch_directory(batch_dir: Path) -> dict[str, Any]:
    """Load and score all episodes recorded under a C04/C06 artifact directory."""
    rt_path = batch_dir / "runtime.json"
    rt = json.loads(rt_path.read_text(encoding="utf-8"))
    reports: list[dict[str, Any]] = []
    for ep in rt.get("episodes", []):
        eid = str(ep["episode_id"])
        obs_df = pd.read_csv(batch_dir / ep["observation_file"])
        eval_rel = ep.get("evaluator_file")
        eval_df = pd.read_csv(batch_dir / eval_rel) if eval_rel and (batch_dir / eval_rel).is_file() else None
        reports.append(
            score_episode(
                obs_df,
                episode_id=eid,
                source_window_id=str(ep["source_window_id"]),
                planned_steps=int(ep.get("steps", 288)),
                eval_frame=eval_df,
                warmup_fmi_status=ep.get("warmup_fmi_status"),
            )
        )
    for fail in rt.get("failed_episodes", []):
        reports.append(
            score_episode(
                None,
                episode_id=str(fail["episode_id"]),
                source_window_id=str(fail["source_window_id"]),
                planned_steps=int(fail.get("planned_steps", 288)),
                warmup_fmi_status=fail.get("warmup_fmi_status"),
                execution_error=fail,
            )
        )
    summary = score_batch(reports)
    summary["c04_accounting"] = audit_c04_batch_accounting(rt)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score an offline episode batch without policy leakage.")
    parser.add_argument("--batch-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    summary = score_batch_directory(args.batch_dir)
    text = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
