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


class ReferenceAlignmentError(ValueError):
    """Raised when clean_reference_frame or supplied metadata disagrees with runtime observations."""


IMMUTABLE_ALIGNMENT_STRING_FIELDS: tuple[str, ...] = (
    "source_window_id",
    "schedule_mode",
)

IMMUTABLE_ALIGNMENT_NUMERIC_FIELDS: tuple[str, ...] = (
    "step_idx",
    "action_time_s",
    "obs_time_s",
    "Tchws_set_CHI_commanded",
    "Tchws_set_CHI_recorded",
    "Tchws_set_CHI_applied",
    "setpoint_override",
)


def _validate_single_episode_clock(
    df: pd.DataFrame,
    step_size_s: float = COMMUNICATION_INTERVAL_S,
    *,
    planned_steps: int | None = None,
) -> dict[str, Any]:
    """Validate single-episode step indices, monotonicity, spacing, duplicates, and length."""
    if not math.isfinite(step_size_s) or step_size_s <= 0.0:
        raise ValueError(f"step_size_s must be finite and > 0, got {step_size_s!r}")
    if len(df) == 0:
        return {
            "valid": False,
            "reason": "empty_frame",
            "reasons": ["empty_frame"],
            "duplicated_terminal_step": False,
            "duplicated_intermediate_step": False,
            "duplicate_step_idx": False,
            "duplicate_timestamps": False,
            "non_monotonic_timestamps": False,
            "unexpected_gaps": False,
            "excess_measured_rows": False,
            "contiguous_step_idx": False,
            "obs_minus_action_300s": False,
            "contiguous_300s_diffs": False,
        }
    if df.columns.has_duplicates:
        return {
            "valid": False,
            "reason": "duplicate_columns",
            "reasons": ["duplicate_columns"],
            "duplicated_terminal_step": False,
            "duplicated_intermediate_step": False,
            "duplicate_step_idx": False,
            "duplicate_timestamps": False,
            "non_monotonic_timestamps": False,
            "unexpected_gaps": False,
            "excess_measured_rows": False,
            "contiguous_step_idx": False,
            "obs_minus_action_300s": False,
            "contiguous_300s_diffs": False,
        }
    required = ("step_idx", "action_time_s", "obs_time_s")
    if not all(col in df.columns for col in required):
        return {
            "valid": False,
            "reason": "missing_clock_columns",
            "reasons": ["missing_clock_columns"],
            "duplicated_terminal_step": False,
            "duplicated_intermediate_step": False,
            "duplicate_step_idx": False,
            "duplicate_timestamps": False,
            "non_monotonic_timestamps": False,
            "unexpected_gaps": False,
            "excess_measured_rows": False,
            "contiguous_step_idx": False,
            "obs_minus_action_300s": False,
            "contiguous_300s_diffs": False,
        }

    step_idx_raw = pd.to_numeric(df["step_idx"], errors="coerce").to_numpy(dtype=float)
    action_t = pd.to_numeric(df["action_time_s"], errors="coerce").to_numpy(dtype=float)
    obs_t = pd.to_numeric(df["obs_time_s"], errors="coerce").to_numpy(dtype=float)

    if not (np.isfinite(step_idx_raw).all() and np.isfinite(action_t).all() and np.isfinite(obs_t).all()):
        return {
            "valid": False,
            "reason": "non_finite_timestamps",
            "reasons": ["non_finite_timestamps"],
            "duplicated_terminal_step": False,
            "duplicated_intermediate_step": False,
            "duplicate_step_idx": False,
            "duplicate_timestamps": False,
            "non_monotonic_timestamps": False,
            "unexpected_gaps": False,
            "excess_measured_rows": False,
            "contiguous_step_idx": False,
            "obs_minus_action_300s": False,
            "contiguous_300s_diffs": False,
        }

    reasons: list[str] = []
    step_idx_is_int = bool(np.all(step_idx_raw == np.floor(step_idx_raw)))
    if not step_idx_is_int:
        reasons.append("non_integer_step_idx")
    step_idx = step_idx_raw.astype(np.int64) if step_idx_is_int else step_idx_raw

    dup_steps = bool(len(step_idx) != len(np.unique(step_idx)))
    dup_action_t = bool(len(action_t) != len(np.unique(action_t)))
    dup_obs_t = bool(len(obs_t) != len(np.unique(obs_t)))
    dup_timestamps = dup_action_t or dup_obs_t

    dup_terminal = bool(
        len(df) >= 2
        and (
            math.isclose(float(obs_t[-1]), float(obs_t[-2]), abs_tol=1e-6)
            or math.isclose(float(action_t[-1]), float(action_t[-2]), abs_tol=1e-6)
            or step_idx[-1] == step_idx[-2]
        )
    )
    dup_intermediate = False
    if len(df) >= 3:
        for pos in range(len(df) - 2):
            if (
                step_idx[pos] == step_idx[pos + 1]
                or math.isclose(float(action_t[pos]), float(action_t[pos + 1]), abs_tol=1e-6)
                or math.isclose(float(obs_t[pos]), float(obs_t[pos + 1]), abs_tol=1e-6)
            ):
                dup_intermediate = True
                break
        if not dup_intermediate and (dup_steps or dup_timestamps) and not dup_terminal:
            dup_intermediate = True

    expected_idx = np.arange(len(df), dtype=np.int64)
    contiguous_idx = bool(step_idx_is_int and np.array_equal(step_idx, expected_idx))
    interval_ok = bool(np.allclose(obs_t - action_t, step_size_s, atol=1e-6))

    if len(df) <= 1:
        action_diffs_ok = True
        obs_diffs_ok = True
        non_monotonic = False
        unexpected_gaps = not interval_ok
    else:
        adiff = np.diff(action_t)
        odiff = np.diff(obs_t)
        non_monotonic = bool(np.any(adiff <= 0.0) or np.any(odiff <= 0.0))
        action_diffs_ok = bool(np.allclose(adiff, step_size_s, atol=1e-6))
        obs_diffs_ok = bool(np.allclose(odiff, step_size_s, atol=1e-6))
        unexpected_gaps = bool(
            (not interval_ok)
            or np.any(adiff > step_size_s + 1e-6)
            or np.any(odiff > step_size_s + 1e-6)
            or np.any((adiff > 0.0) & (np.abs(adiff - step_size_s) > 1e-6))
            or np.any((odiff > 0.0) & (np.abs(odiff - step_size_s) > 1e-6))
        )

    diffs_ok = action_diffs_ok and obs_diffs_ok
    excess_rows = bool(planned_steps is not None and len(df) > planned_steps)

    if excess_rows:
        reasons.append("excess_measured_rows")
    if dup_terminal:
        reasons.append("duplicated_terminal_step")
    if dup_intermediate:
        reasons.append("duplicated_intermediate_step")
    if dup_steps:
        reasons.append("duplicate_step_idx")
    if dup_timestamps:
        reasons.append("duplicate_timestamps")
    if non_monotonic:
        reasons.append("non_monotonic_timestamps")
    if not contiguous_idx:
        reasons.append("non_contiguous_step_idx")
    if not interval_ok:
        reasons.append("obs_minus_action_mismatch")
    if unexpected_gaps:
        reasons.append("unexpected_gaps")
    if not diffs_ok and "unexpected_gaps" not in reasons and "non_monotonic_timestamps" not in reasons:
        reasons.append("invalid_step_spacing")

    valid = (
        step_idx_is_int
        and (not dup_steps)
        and (not dup_timestamps)
        and (not dup_terminal)
        and (not dup_intermediate)
        and (not non_monotonic)
        and (not unexpected_gaps)
        and (not excess_rows)
        and contiguous_idx
        and interval_ok
        and diffs_ok
    )
    return {
        "valid": valid,
        "reason": reasons[0] if reasons else None,
        "reasons": reasons,
        "contiguous_step_idx": contiguous_idx,
        "duplicate_step_idx": dup_steps,
        "duplicate_timestamps": dup_timestamps,
        "duplicated_terminal_step": dup_terminal,
        "duplicated_intermediate_step": dup_intermediate,
        "non_monotonic_timestamps": non_monotonic,
        "unexpected_gaps": unexpected_gaps,
        "excess_measured_rows": excess_rows,
        "obs_minus_action_300s": interval_ok,
        "contiguous_300s_diffs": diffs_ok,
        "step_size_s": float(step_size_s),
    }


def _validate_frame_metadata_agreement(
    df: pd.DataFrame,
    *,
    frame_name: str,
    episode_id: str,
    source_window_id: str,
    schedule_mode: str | None = None,
) -> None:
    """Verify dataframe identity columns agree with supplied episode metadata."""
    if len(df) == 0:
        return
    if "source_window_id" in df.columns:
        wids = set(df["source_window_id"].astype(str).unique())
        if wids != {str(source_window_id)}:
            raise ReferenceAlignmentError(
                f"{episode_id}: {frame_name} source_window_id {sorted(wids)} "
                f"does not match metadata {source_window_id!r}"
            )
    if "episode_id" in df.columns:
        eids = set(df["episode_id"].astype(str).unique())
        if eids != {str(episode_id)}:
            raise ReferenceAlignmentError(
                f"{episode_id}: {frame_name} episode_id {sorted(eids)} "
                f"does not match metadata {episode_id!r}"
            )
    if schedule_mode is not None and "schedule_mode" in df.columns:
        modes = set(df["schedule_mode"].astype(str).unique())
        if modes != {str(schedule_mode)}:
            raise ReferenceAlignmentError(
                f"{episode_id}: {frame_name} schedule_mode {sorted(modes)} "
                f"does not match metadata {schedule_mode!r}"
            )


def _validate_clean_reference_alignment(
    obs_df: pd.DataFrame,
    clean_df: pd.DataFrame,
    *,
    episode_id: str,
    source_window_id: str,
    schedule_mode: str | None = None,
    clean_reference_metadata: Mapping[str, Any] | None = None,
    private_fixture_metadata: Mapping[str, Any] | None = None,
) -> None:
    """Strictly verify clean_reference_frame aligns with runtime obs_frame on immutable fields.

    Corrupted sensor channels (SENSOR_CHANNELS) are intentionally NOT required to match.
    """
    if clean_df.columns.has_duplicates:
        raise ReferenceAlignmentError(f"{episode_id}: clean_reference_frame has duplicate columns")
    if obs_df.columns.has_duplicates:
        raise ReferenceAlignmentError(f"{episode_id}: obs_frame has duplicate columns")

    _validate_frame_metadata_agreement(
        clean_df,
        frame_name="clean_reference_frame",
        episode_id=episode_id,
        source_window_id=source_window_id,
        schedule_mode=schedule_mode,
    )

    if len(obs_df) > 0 and len(clean_df) != len(obs_df):
        raise ReferenceAlignmentError(
            f"{episode_id}: clean_reference_frame length ({len(clean_df)}) "
            f"!= obs_frame length ({len(obs_df)})"
        )

    # Check provenance metadata where episode identity is stored outside CSV.
    for meta_name, meta in (
        ("clean_reference_metadata", clean_reference_metadata),
        ("private_fixture_metadata", private_fixture_metadata),
    ):
        if meta is None:
            continue
        meta_ep = meta.get("source_episode_id", meta.get("episode_id"))
        if meta_ep is not None and str(meta_ep) != str(episode_id):
            raise ReferenceAlignmentError(
                f"{episode_id}: {meta_name} episode identity {meta_ep!r} != {episode_id!r}"
            )
        meta_wid = meta.get("source_window_id")
        if meta_wid is not None and str(meta_wid) != str(source_window_id):
            raise ReferenceAlignmentError(
                f"{episode_id}: {meta_name} source_window_id {meta_wid!r} != {source_window_id!r}"
            )
        meta_mode = meta.get("schedule_mode")
        if schedule_mode is not None and meta_mode is not None and str(meta_mode) != str(schedule_mode):
            raise ReferenceAlignmentError(
                f"{episode_id}: {meta_name} schedule_mode {meta_mode!r} != {schedule_mode!r}"
            )

    if len(obs_df) == 0:
        return

    # Verify episode_id column when present in either/both frames.
    if "episode_id" in obs_df.columns and "episode_id" in clean_df.columns:
        if not np.array_equal(obs_df["episode_id"].astype(str).to_numpy(), clean_df["episode_id"].astype(str).to_numpy()):
            raise ReferenceAlignmentError(
                f"{episode_id}: episode_id mismatch between obs_frame and clean_reference_frame"
            )

    for col in IMMUTABLE_ALIGNMENT_STRING_FIELDS:
        in_obs = col in obs_df.columns
        in_clean = col in clean_df.columns
        if in_obs != in_clean:
            raise ReferenceAlignmentError(
                f"{episode_id}: immutable column {col!r} missing from "
                f"{'clean_reference_frame' if in_obs else 'obs_frame'}"
            )
        if in_obs and in_clean:
            obs_vals = obs_df[col].astype(str).to_numpy()
            clean_vals = clean_df[col].astype(str).to_numpy()
            if not np.array_equal(obs_vals, clean_vals):
                raise ReferenceAlignmentError(
                    f"{episode_id}: immutable field mismatch for {col!r} between obs_frame and clean_reference_frame"
                )

    for col in IMMUTABLE_ALIGNMENT_NUMERIC_FIELDS:
        in_obs = col in obs_df.columns
        in_clean = col in clean_df.columns
        if in_obs != in_clean:
            raise ReferenceAlignmentError(
                f"{episode_id}: immutable column {col!r} missing from "
                f"{'clean_reference_frame' if in_obs else 'obs_frame'}"
            )
        if in_obs and in_clean:
            obs_num = pd.to_numeric(obs_df[col], errors="coerce").to_numpy(dtype=float)
            clean_num = pd.to_numeric(clean_df[col], errors="coerce").to_numpy(dtype=float)
            if not (np.isfinite(obs_num).all() and np.isfinite(clean_num).all()):
                raise ReferenceAlignmentError(
                    f"{episode_id}: non-finite values in immutable field {col!r} during clean-reference alignment"
                )
            atol = 1e-6 if col in ("action_time_s", "obs_time_s") else 1e-9
            if not np.allclose(obs_num, clean_num, rtol=0.0, atol=atol):
                raise ReferenceAlignmentError(
                    f"{episode_id}: immutable field mismatch for {col!r} between obs_frame and clean_reference_frame"
                )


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
    schedule_mode: str | None = None,
    clean_reference_frame: pd.DataFrame | None = None,
    clean_reference_metadata: Mapping[str, Any] | None = None,
    eval_frame: pd.DataFrame | None = None,
    warmup_fmi_status: int | None = None,
    execution_error: Mapping[str, Any] | None = None,
    private_fixture_metadata: Mapping[str, Any] | None = None,
    approved_operating_limits_k: Mapping[str, Any] | None = None,
    verified_energy_contract: bool = False,
) -> dict[str, Any]:
    """Independently score a single episode without concatenating episodes or leaking truth.

    When `clean_reference_frame` is supplied (for corrupted runtime observations),
    alignment against `obs_frame` and episode metadata is strictly validated BEFORE
    computing physical temperature statistics, tracking error, sensitivity, or fixture
    deviation metrics. Malformed clocks or excess rows are classified as `INVALID`
    (distinct from FMU `FAILED` runs) and never marked `is_complete_without_error=True`.
    """
    if isinstance(planned_steps, bool) or not isinstance(planned_steps, int) or planned_steps <= 0:
        raise ValueError(f"{episode_id}: planned_steps must be a positive int, got {planned_steps!r}")
    if isinstance(step_size_s, bool) or not math.isfinite(float(step_size_s)) or float(step_size_s) <= 0.0:
        raise ValueError(f"{episode_id}: step_size_s must be finite and > 0, got {step_size_s!r}")
    step_size_s = float(step_size_s)

    completed_steps = len(obs_frame) if obs_frame is not None else 0
    fmi_acc = _compute_fmi_accounting(eval_frame, warmup_fmi_status, execution_error)

    if obs_frame is None:
        obs_df = pd.DataFrame()
    else:
        obs_df = obs_frame.reset_index(drop=True)

    _validate_frame_metadata_agreement(
        obs_df,
        frame_name="obs_frame",
        episode_id=episode_id,
        source_window_id=source_window_id,
        schedule_mode=schedule_mode,
    )

    # Validate clean reference correspondence BEFORE computing any physical/tracking/degradation metrics.
    if clean_reference_frame is not None:
        phys_df = clean_reference_frame.reset_index(drop=True)
        _validate_clean_reference_alignment(
            obs_df,
            phys_df,
            episode_id=episode_id,
            source_window_id=source_window_id,
            schedule_mode=schedule_mode,
            clean_reference_metadata=clean_reference_metadata,
            private_fixture_metadata=private_fixture_metadata,
        )
        basis_label = "clean_reference_frame"
    else:
        phys_df = obs_df
        basis_label = "runtime_obs_frame"

    clock_check = (
        _validate_single_episode_clock(obs_df, step_size_s=step_size_s, planned_steps=planned_steps)
        if completed_steps > 0
        else {
            "valid": False,
            "reason": "no_measured_rows",
            "reasons": ["no_measured_rows"],
            "duplicated_terminal_step": False,
            "duplicated_intermediate_step": False,
            "duplicate_step_idx": False,
            "duplicate_timestamps": False,
            "non_monotonic_timestamps": False,
            "unexpected_gaps": False,
            "excess_measured_rows": False,
            "contiguous_step_idx": False,
            "obs_minus_action_300s": False,
            "contiguous_300s_diffs": False,
        }
    )

    has_fmi_error = (
        execution_error is not None
        or (fmi_acc.get("status") == "AVAILABLE" and int(fmi_acc.get("fmi2_error_steps", 0)) > 0)
        or (warmup_fmi_status is not None and warmup_fmi_status not in (0, 1))
    )
    has_fmi_warn = (
        fmi_acc.get("status") == "AVAILABLE" and int(fmi_acc.get("fmi2_warning_steps", 0)) > 0
    ) or warmup_fmi_status == 1

    data_validity_diagnostics: dict[str, Any] | None = None
    if has_fmi_error or completed_steps == 0:
        completion_status = "FAILED"
    elif completed_steps > planned_steps or not bool(clock_check.get("valid", False)):
        completion_status = "INVALID"
        data_validity_diagnostics = {
            "category": "invalid_observation_data_or_clock",
            "is_fmu_execution_failure": False,
            "planned_steps": int(planned_steps),
            "completed_steps": int(completed_steps),
            "clock_reasons": list(clock_check.get("reasons", [])),
            "excess_measured_rows": bool(completed_steps > planned_steps),
        }
    elif completed_steps < planned_steps:
        completion_status = "PARTIAL"
    elif has_fmi_warn:
        completion_status = "COMPLETED_WITH_WARNINGS"
    else:
        completion_status = "COMPLETED"

    is_complete_without_error = (
        completion_status in ("COMPLETED", "COMPLETED_WITH_WARNINGS")
        and completed_steps == planned_steps
        and bool(clock_check.get("valid", False))
    )

    obs_quality = _compute_observation_quality(obs_df)
    legality, variation = _compute_action_metrics(obs_df, step_size_s=step_size_s)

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
        "is_complete_without_error": is_complete_without_error,
        "planned_steps": int(planned_steps),
        "completed_steps": int(completed_steps),
        "completion_ratio": float(completed_steps / planned_steps),
        "valid_steps": valid_step_count,
        "invalid_or_missing_steps": invalid_step_count,
        "clock_check": clock_check,
        "data_validity_diagnostics": data_validity_diagnostics,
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
    invalid_eps: list[Mapping[str, Any]] = []
    status_counts: dict[str, int] = defaultdict(int)
    by_window: dict[str, list[Mapping[str, Any]]] = defaultdict(list)

    for rep in episode_reports:
        eid = str(rep["episode_id"])
        if eid in seen_ids:
            raise ValueError(f"Duplicate episode_id in batch scoring: {eid}")
        seen_ids.add(eid)
        by_window[str(rep["source_window_id"])].append(rep)
        status = str(rep.get("completion_status", "INVALID"))
        status_counts[status] += 1
        clock_valid = bool(rep.get("clock_check", {}).get("valid", False))
        planned = rep.get("planned_steps")
        completed = rep.get("completed_steps")
        counts_ok = (
            isinstance(planned, int)
            and not isinstance(planned, bool)
            and planned > 0
            and isinstance(completed, int)
            and not isinstance(completed, bool)
            and completed == planned
        )
        is_valid_complete = (
            bool(rep.get("is_complete_without_error"))
            and status in ("COMPLETED", "COMPLETED_WITH_WARNINGS")
            and clock_valid
            and counts_ok
        )
        if is_valid_complete:
            complete.append(rep)
        else:
            failed_or_partial.append(rep)
            if status == "INVALID":
                invalid_eps.append(rep)

    complete_windows = sorted({str(r["source_window_id"]) for r in complete})
    failed_windows = sorted({str(r["source_window_id"]) for r in failed_or_partial})

    complete_ids = {str(r["episode_id"]) for r in complete}
    per_window_summary: dict[str, Any] = {}
    for wid, items in sorted(by_window.items()):
        comp_items = [x for x in items if str(x["episode_id"]) in complete_ids]
        fail_items = [x for x in items if str(x["episode_id"]) not in complete_ids]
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
        "invalid_episodes_count": len(invalid_eps),
        "invalid_episode_ids": sorted(str(x["episode_id"]) for x in invalid_eps),
        "status_counts": dict(sorted(status_counts.items())),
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
        raw_planned = ep.get("planned_steps", ep.get("steps"))
        if raw_planned is None:
            raise ValueError(
                f"{eid}: missing explicit planned_steps/steps in runtime.json; "
                "refusing to infer planned horizon from measured row count."
            )
        obs_df = pd.read_csv(batch_dir / ep["observation_file"])
        eval_rel = ep.get("evaluator_file")
        eval_df = pd.read_csv(batch_dir / eval_rel) if eval_rel and (batch_dir / eval_rel).is_file() else None
        reports.append(
            score_episode(
                obs_df,
                episode_id=eid,
                source_window_id=str(ep["source_window_id"]),
                planned_steps=int(raw_planned),
                schedule_mode=ep.get("schedule_mode"),
                eval_frame=eval_df,
                warmup_fmi_status=ep.get("warmup_fmi_status"),
            )
        )
    for fail in rt.get("failed_episodes", []):
        raw_fail_planned = fail.get("planned_steps", fail.get("steps", 288))
        reports.append(
            score_episode(
                None,
                episode_id=str(fail["episode_id"]),
                source_window_id=str(fail["source_window_id"]),
                planned_steps=int(raw_fail_planned),
                schedule_mode=fail.get("schedule_mode"),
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
