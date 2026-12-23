"""Checkpoint C06 — Nominal Baseline B0 controller (recorded-control replay).

Implements the documented B0 nominal baseline strictly using permitted runtime
interfaces (`observe()`, `OBSERVATION_FIELDS`, recorded schedule controls).
Preserves the C03/C04 no-override recorded-control convention (`action=None`
passed to `adapter.step()`, `setpoint_override=0`).

IMPORTANT GOVERNANCE & TECHNICAL DISCLAIMERS:
- B0 is a passive historical-schedule baseline, NOT an approved independent
  safety fallback (`is_approved_safety_fallback = False`).
- Recorded nominal setpoints may legitimately take values outside the two
  experimental candidate overrides `(285.95 K, 286.15 K)` (for example `286.05 K`,
  `286.95 K`, `288.15 K`) and are NEVER forced into those candidate values.
- Missing, non-finite, or non-positive setpoint/head inputs raise an explicit
  `InvalidNominalInputError`; no silent default substitution is ever performed.
- Policies receive strictly permitted runtime observations and current-step
  recorded actions: zero access to `evaluator_snapshot()`, private fixture
  metadata, ground-truth fault labels, or future observations.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from experiments.c01_pilot import SETPOINT_HIGH_K, SETPOINT_LOW_K, SETPOINT_VAR
from experiments.generate import (
    CANDIDATE_SETPOINTS_K,
    EVALUATOR_PREFIX_FIELDS,
    OBSERVATION_FIELDS,
    PlantAdapterProtocol,
    SyntheticPlantAdapter,
    _build_synthetic_inputs,
)
from plant.adapter import (
    CLEAN_OUTPUT_VARS,
    COMMUNICATION_INTERVAL_S,
    DISTURBANCE_VARS,
    HEAD_REQUIRED_VAR,
    AlphaFMUAdapter,
    fmi_status_label,
    sha256_file,
)

POLICY_ID = "B0_nominal_recorded"
ActionCategory = Literal["nominal_recorded", "candidate_override", "invalid_or_unavailable"]

FORBIDDEN_RUNTIME_KEYS: frozenset[str] = frozenset(
    {
        "raw_outputs",
        "fmi_status",
        "fmi_status_label",
        "P_Chillers_sum",
        "evaluator_only_synthetic",
        "fixture_id",
        "fault_type",
        "corrupted_sensor",
        "affected_sensor",
        "injection_magnitude",
        "clean_reference",
        "is_corrupted",
    }
)

POLICY_METADATA: dict[str, Any] = {
    "policy_id": POLICY_ID,
    "checkpoint": "C06",
    "is_approved_safety_fallback": False,
    "control_mode": "recorded_passthrough_no_override",
    "communication_interval_s": COMMUNICATION_INTERVAL_S,
    "candidate_setpoints_k": list(CANDIDATE_SETPOINTS_K),
    "uses_evaluator_truth": False,
    "uses_future_observations": False,
    "uses_learned_reliability": False,
    "limitations": [
        "Follows pre-recorded historical Tchws_set_CHI and Head_required schedules without feedback adaptation.",
        "Does not compensate for sensor corruption, plant faults, or unmodeled thermal excursions.",
        "Cannot be claimed as an approved independent safety fallback or recovery controller.",
    ],
}


class InvalidNominalInputError(ValueError):
    """Raised when a recorded action, setpoint, or runtime observation is invalid."""


def _validate_adapter_execution_mode(
    adapter: Any,
    execution_mode: str,
) -> tuple[str, str]:
    """Validate execution_mode against the concrete adapter implementation.

    Reuses the C04 AlphaFMUAdapter / SyntheticPlantAdapter separation so that:
    - Synthetic adapters (or explicit synthetic test doubles) cannot produce Alpha FMU evidence.
    - AlphaFMUAdapter instances cannot be mislabeled as synthetic.
    - Unknown adapters cannot automatically claim Alpha FMU evidence or silently bypass validation.
    Returns (validated_execution_mode, evidence_tier).
    """
    if execution_mode not in ("synthetic", "alpha_fmu"):
        raise ValueError(f"Invalid execution_mode={execution_mode!r}; expected 'synthetic' or 'alpha_fmu'")

    is_alpha = isinstance(adapter, AlphaFMUAdapter)
    is_exact_alpha = type(adapter) is AlphaFMUAdapter
    is_synthetic = isinstance(adapter, SyntheticPlantAdapter)
    declared_mode = getattr(adapter, "execution_mode", None)
    declared_synthetic_flag = getattr(adapter, "is_synthetic", None)

    if is_alpha and is_synthetic:
        raise InvalidNominalInputError(
            f"Ambiguous adapter type {type(adapter).__name__}: cannot inherit from both "
            "AlphaFMUAdapter and SyntheticPlantAdapter."
        )

    if execution_mode == "alpha_fmu":
        if is_synthetic or declared_synthetic_flag is True or declared_mode == "synthetic":
            raise InvalidNominalInputError(
                f"Execution mode integrity violation: synthetic adapter {type(adapter).__name__} "
                "cannot run with execution_mode='alpha_fmu' or produce Alpha FMU evidence."
            )
        if not is_alpha or not is_exact_alpha:
            raise InvalidNominalInputError(
                f"Execution mode integrity violation: adapter {type(adapter).__name__} is not a "
                "verified AlphaFMUAdapter instance and cannot claim execution_mode='alpha_fmu'."
            )
        if declared_mode not in (None, "alpha_fmu") or declared_synthetic_flag is not False and declared_synthetic_flag is not None:
            raise InvalidNominalInputError(
                f"Execution mode integrity violation: adapter {type(adapter).__name__} declares "
                f"incompatible mode metadata (execution_mode={declared_mode!r}, is_synthetic={declared_synthetic_flag!r})."
            )
        return "alpha_fmu", "alpha_fmu_real"

    # execution_mode == "synthetic"
    if is_alpha or declared_mode == "alpha_fmu" or declared_synthetic_flag is False:
        raise InvalidNominalInputError(
            f"Execution mode integrity violation: Alpha/non-synthetic adapter {type(adapter).__name__} "
            "cannot be mislabeled with execution_mode='synthetic'."
        )
    if not is_synthetic and declared_mode != "synthetic" and declared_synthetic_flag is not True:
        raise InvalidNominalInputError(
            f"Execution mode integrity violation: unknown adapter {type(adapter).__name__} "
            "cannot run under execution_mode='synthetic' without inheriting SyntheticPlantAdapter "
            "or explicitly declaring is_synthetic=True or execution_mode='synthetic'."
        )
    return "synthetic", "synthetic_software_validation"


def _validate_positive_finite_scalar(value: Any, name: str) -> float:
    if isinstance(value, bool) or value is None:
        raise InvalidNominalInputError(f"Missing or boolean value for {name}: {value!r}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise InvalidNominalInputError(f"Non-numeric value for {name}: {value!r}") from exc
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise InvalidNominalInputError(f"Invalid {name}={parsed!r}; expected finite > 0.0")
    return parsed


def _assert_no_forbidden_keys(mapping: Mapping[str, Any], source_name: str) -> None:
    leaked = sorted(FORBIDDEN_RUNTIME_KEYS.intersection(mapping.keys()))
    if leaked:
        raise InvalidNominalInputError(
            f"Privacy/leakage violation: forbidden evaluator or private keys {leaked} "
            f"present in {source_name}"
        )


def classify_action(
    commanded_k: Any,
    recorded_k: Any,
    *,
    is_override: bool,
    candidates_k: Sequence[float] = CANDIDATE_SETPOINTS_K,
    atol: float = 1e-9,
) -> tuple[ActionCategory, float | None]:
    """Classify an action into nominal recorded, candidate override, or invalid.

    Recorded nominal actions are valid for any finite positive Kelvin temperature
    (for instance 286.05 K, 286.95 K, 288.15 K) and are never coerced into
    CANDIDATE_SETPOINTS_K. Experimental overrides must match CANDIDATE_SETPOINTS_K.
    """
    rec = _validate_positive_finite_scalar(recorded_k, "recorded_setpoint_k")
    cmd = _validate_positive_finite_scalar(commanded_k, "commanded_setpoint_k")
    candidate_match = next(
        (float(c) for c in candidates_k if math.isclose(cmd, float(c), rel_tol=0.0, abs_tol=atol)),
        None,
    )
    if is_override:
        if candidate_match is None:
            raise InvalidNominalInputError(
                f"Candidate override {cmd} K is outside experimental candidates {tuple(candidates_k)}"
            )
        return "candidate_override", candidate_match
    if not math.isclose(cmd, rec, rel_tol=0.0, abs_tol=atol):
        raise InvalidNominalInputError(
            f"Nominal non-override commanded setpoint {cmd} K differs from recorded {rec} K"
        )
    return "nominal_recorded", candidate_match


@dataclass(frozen=True)
class NominalPolicyDecision:
    """Deterministic single-step B0 policy output."""

    step_idx: int
    action_time_s: float
    adapter_action_arg: dict[str, float] | None
    release_override: bool
    commanded_setpoint_k: float
    recorded_setpoint_k: float
    head_required_m: float
    action_category: ActionCategory
    candidate_match_k: float | None
    policy_id: str = POLICY_ID


@dataclass(frozen=True)
class NominalEpisodeResult:
    """Outcome summary for a single B0 nominal episode execution."""

    episode_id: str
    source_window_id: str
    execution_mode: str
    is_alpha_fmu_evidence: bool
    is_approved_safety_fallback: bool
    status: str
    start_time_s: float
    end_time_s: float
    planned_steps: int
    completed_steps: int
    warmup_fmi_status: int | None
    warmup_fmi_ok: bool
    warmup_elapsed_seconds: float
    episode_steps_seconds: float
    fmi2_ok_steps: int
    fmi2_warning_steps: int
    fmi2_error_or_other_steps: int
    observation_file: str | None
    observation_sha256: str | None
    evaluator_file: str | None
    evaluator_sha256: str | None
    metadata: dict[str, Any]
    failure_diagnostics: dict[str, Any] | None


class NominalBaselinePolicy:
    """B0 nominal baseline policy using only runtime observations and current recorded control."""

    def __init__(
        self,
        step_size_s: float = COMMUNICATION_INTERVAL_S,
        candidates_k: Sequence[float] = CANDIDATE_SETPOINTS_K,
    ) -> None:
        if not math.isfinite(step_size_s) or step_size_s <= 0.0:
            raise ValueError(f"step_size_s must be positive finite, got {step_size_s!r}")
        self.step_size_s = float(step_size_s)
        self.candidates_k = tuple(float(c) for c in candidates_k)

    def select_action(
        self,
        observation: Mapping[str, Any],
        recorded_action: Mapping[str, Any] | None,
        *,
        step_idx: int,
        action_time_s: float,
    ) -> NominalPolicyDecision:
        """Validate current observation and return the passive recorded-control decision."""
        if step_idx < 0:
            raise InvalidNominalInputError(f"step_idx must be >= 0, got {step_idx}")
        if recorded_action is None:
            raise InvalidNominalInputError(
                f"Missing recorded action row at step_idx={step_idx}, t={action_time_s}s; "
                "silent substitution is forbidden."
            )
        _assert_no_forbidden_keys(observation, "runtime_observation")
        _assert_no_forbidden_keys(recorded_action, "recorded_action")

        if "time_s" not in observation:
            raise InvalidNominalInputError("Runtime observation missing required 'time_s'")
        obs_t = float(observation["time_s"])
        if not math.isfinite(obs_t) or not math.isclose(obs_t, action_time_s, rel_tol=0.0, abs_tol=1e-6):
            raise InvalidNominalInputError(
                f"Observation clock misalignment before step {step_idx}: expected {action_time_s}s, got {obs_t}s"
            )
        if SETPOINT_VAR not in recorded_action:
            raise InvalidNominalInputError(
                f"Recorded action missing '{SETPOINT_VAR}' at t={action_time_s}s"
            )
        if HEAD_REQUIRED_VAR not in recorded_action:
            raise InvalidNominalInputError(
                f"Recorded action missing '{HEAD_REQUIRED_VAR}' at t={action_time_s}s"
            )

        rec_sp = _validate_positive_finite_scalar(recorded_action[SETPOINT_VAR], SETPOINT_VAR)
        head_m = _validate_positive_finite_scalar(recorded_action[HEAD_REQUIRED_VAR], HEAD_REQUIRED_VAR)
        category, cand_match = classify_action(
            rec_sp,
            rec_sp,
            is_override=False,
            candidates_k=self.candidates_k,
        )
        # B0 releases overrides (action=None) so the plant tracks recorded controls.
        return NominalPolicyDecision(
            step_idx=int(step_idx),
            action_time_s=float(action_time_s),
            adapter_action_arg=None,
            release_override=True,
            commanded_setpoint_k=rec_sp,
            recorded_setpoint_k=rec_sp,
            head_required_m=head_m,
            action_category=category,
            candidate_match_k=cand_match,
        )


def _validate_step_observation(obs: Mapping[str, Any], expected_obs_time_s: float) -> dict[str, float]:
    required = ("time_s", *CLEAN_OUTPUT_VARS, *DISTURBANCE_VARS)
    missing = [k for k in required if k not in obs]
    if missing:
        raise InvalidNominalInputError(f"Observation missing required runtime channels: {missing}")
    _assert_no_forbidden_keys(obs, "post_step_observation")
    if not math.isclose(float(obs["time_s"]), expected_obs_time_s, rel_tol=0.0, abs_tol=1e-6):
        raise InvalidNominalInputError(
            f"Timestamp mismatch: expected obs_time_s={expected_obs_time_s}, got {obs['time_s']}"
        )
    cleaned: dict[str, float] = {}
    for k in required:
        val = float(obs[k])
        if not math.isfinite(val):
            raise InvalidNominalInputError(
                f"Non-finite observation for {k}={obs[k]!r} at obs_time_s={expected_obs_time_s}s"
            )
        cleaned[k] = val
    return cleaned


def _atomic_write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (repr(row[k]) if isinstance(row[k], float) else row[k]) for k in fieldnames})
    os.replace(tmp_path, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def run_nominal_episode(
    adapter: PlantAdapterProtocol,
    *,
    episode_id: str,
    source_window_id: str,
    start_time_s: float,
    actions: Mapping[float, Mapping[str, Any]],
    steps: int = 288,
    step_size_s: float = COMMUNICATION_INTERVAL_S,
    policy: NominalBaselinePolicy | None = None,
    execution_mode: Literal["synthetic", "alpha_fmu"] = "synthetic",
    out_dir: Path | None = None,
    overwrite: bool = False,
) -> tuple[NominalEpisodeResult, list[dict[str, Any]]]:
    """Execute one full-horizon B0 nominal episode with separate warm-up and evaluator paths.

    Returns (NominalEpisodeResult, obs_rows). Failed episodes report status='FAILED'
    and explicit failure_diagnostics instead of silently substituting partial outputs.
    """
    if not episode_id or "/" in episode_id or "\\" in episode_id:
        raise InvalidNominalInputError(f"Invalid episode_id: {episode_id!r}")
    if steps <= 0:
        raise InvalidNominalInputError(f"steps must be positive, got {steps}")
    start_time_s = float(start_time_s)
    step_size_s = float(step_size_s)
    if start_time_s < step_size_s or start_time_s % step_size_s != 0.0:
        raise InvalidNominalInputError(
            f"start_time_s must be >= {step_size_s}s and a multiple of {step_size_s}s; got {start_time_s}s"
        )
    if execution_mode not in ("synthetic", "alpha_fmu"):
        raise ValueError(f"Invalid execution_mode={execution_mode!r}")
    validated_mode, evidence_tier = _validate_adapter_execution_mode(adapter, execution_mode)
    is_alpha_evidence = validated_mode == "alpha_fmu"
    adapter_class_name = type(adapter).__name__

    policy_obj = policy or NominalBaselinePolicy(step_size_s=step_size_s)
    obs_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    status_counts: Counter[int] = Counter()
    recent_obs: deque[dict[str, float]] = deque(maxlen=3)
    raw_output_names: list[str] = []

    obs_path = (out_dir / "observations" / f"{episode_id}.csv") if out_dir is not None else None
    eval_path = (out_dir / "evaluator" / f"{episode_id}.csv") if out_dir is not None else None
    if obs_path is not None and not overwrite and (obs_path.exists() or eval_path.exists()):
        raise FileExistsError(f"Refusing to overwrite existing artifacts for {episode_id}")

    warmup_status: int | None = None
    warmup_elapsed_s = 0.0
    try:
        t0_init = time.perf_counter()
        current_obs = dict(adapter.reset(start_time=start_time_s, warmup=True, preload_steps=steps))
        warmup_elapsed_s = time.perf_counter() - t0_init
        if not math.isclose(float(current_obs.get("time_s", -1.0)), start_time_s, rel_tol=0.0, abs_tol=1e-6):
            raise InvalidNominalInputError(
                f"Warm-up terminal time mismatch: expected {start_time_s}s, got {current_obs.get('time_s')}"
            )
        warmup_snap = adapter.evaluator_snapshot()
        warmup_status = warmup_snap.get("fmi_status")
        raw_output_names = sorted(warmup_snap["raw_outputs"].keys())
        if warmup_status not in (0, 1):
            raise RuntimeError(f"Warm-up failed with FMI status {warmup_status}")
    except Exception as exc:
        diag = {
            "episode_id": episode_id,
            "source_window_id": source_window_id,
            "stage": "init_warmup",
            "start_time_s": start_time_s,
            "last_completed_step": -1,
            "attempted_step_idx": -1,
            "attempted_action_time_s": start_time_s - step_size_s,
            "attempted_obs_time_s": start_time_s,
            "warmup_fmi_status": getattr(adapter, "last_status", None),
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
        }
        res = NominalEpisodeResult(
            episode_id=episode_id,
            source_window_id=source_window_id,
            execution_mode=validated_mode,
            is_alpha_fmu_evidence=is_alpha_evidence,
            is_approved_safety_fallback=False,
            status="FAILED",
            start_time_s=start_time_s,
            end_time_s=start_time_s + steps * step_size_s,
            planned_steps=steps,
            completed_steps=0,
            warmup_fmi_status=warmup_status,
            warmup_fmi_ok=False,
            warmup_elapsed_seconds=round(warmup_elapsed_s, 6),
            episode_steps_seconds=0.0,
            fmi2_ok_steps=0,
            fmi2_warning_steps=0,
            fmi2_error_or_other_steps=1,
            observation_file=None,
            observation_sha256=None,
            evaluator_file=None,
            evaluator_sha256=None,
            metadata={
                **POLICY_METADATA,
                "adapter_class": adapter_class_name,
                "evidence_tier": evidence_tier,
            },
            failure_diagnostics=diag,
        )
        return res, []

    last_completed_step = -1
    t0_steps = time.perf_counter()
    for step_idx in range(steps):
        action_time_s = start_time_s + step_idx * step_size_s
        expected_obs_time_s = action_time_s + step_size_s
        rec_row = actions.get(action_time_s)
        try:
            decision = policy_obj.select_action(
                current_obs,
                rec_row,
                step_idx=step_idx,
                action_time_s=action_time_s,
            )
            obs_after = dict(adapter.step(action=decision.adapter_action_arg))
            snap = adapter.evaluator_snapshot()
            fmi_status = int(snap["fmi_status"])
            status_counts[fmi_status] += 1
            if fmi_status not in (0, 1):
                raise RuntimeError(
                    f"Non-recoverable FMI status {fmi_status} ({fmi_status_label(fmi_status)}) at step {step_idx}"
                )
            cleaned = _validate_step_observation(obs_after, expected_obs_time_s)
        except Exception as exc:
            episode_steps_s = time.perf_counter() - t0_steps
            diag = {
                "episode_id": episode_id,
                "source_window_id": source_window_id,
                "stage": "step",
                "start_time_s": start_time_s,
                "warmup_fmi_status": int(warmup_status),
                "last_completed_step": last_completed_step,
                "attempted_step_idx": step_idx,
                "attempted_action_time_s": action_time_s,
                "attempted_obs_time_s": expected_obs_time_s,
                "recent_valid_observations": list(recent_obs),
                "fmi_status": getattr(adapter, "last_status", None),
                "exception_type": type(exc).__name__,
                "exception_message": str(exc),
            }
            res = NominalEpisodeResult(
                episode_id=episode_id,
                source_window_id=source_window_id,
                execution_mode=validated_mode,
                is_alpha_fmu_evidence=is_alpha_evidence,
                is_approved_safety_fallback=False,
                status="FAILED",
                start_time_s=start_time_s,
                end_time_s=start_time_s + steps * step_size_s,
                planned_steps=steps,
                completed_steps=len(obs_rows),
                warmup_fmi_status=int(warmup_status),
                warmup_fmi_ok=(warmup_status == 0),
                warmup_elapsed_seconds=round(warmup_elapsed_s, 6),
                episode_steps_seconds=round(episode_steps_s, 6),
                fmi2_ok_steps=int(status_counts.get(0, 0)),
                fmi2_warning_steps=int(status_counts.get(1, 0)),
                fmi2_error_or_other_steps=int(sum(v for k, v in status_counts.items() if k not in (0, 1))),
                observation_file=None,
                observation_sha256=None,
                evaluator_file=None,
                evaluator_sha256=None,
                metadata={
                    **POLICY_METADATA,
                    "adapter_class": adapter_class_name,
                    "evidence_tier": evidence_tier,
                },
                failure_diagnostics=diag,
            )
            return res, obs_rows

        current_obs = cleaned
        last_completed_step = step_idx
        recent_obs.append(dict(cleaned))

        obs_row: dict[str, Any] = {
            "step_idx": step_idx,
            "action_time_s": action_time_s,
            "obs_time_s": float(cleaned["time_s"]),
            "Tchws_set_CHI_commanded": decision.commanded_setpoint_k,
            "Tchws_set_CHI_applied": decision.commanded_setpoint_k,
            "Tchws_set_CHI_recorded": decision.recorded_setpoint_k,
            "Head_required": decision.head_required_m,
            "setpoint_override": 0,
            "schedule_mode": "nominal",
            "source_window_id": source_window_id,
        }
        for name in (*CLEAN_OUTPUT_VARS, *DISTURBANCE_VARS):
            obs_row[name] = float(cleaned[name])
        obs_rows.append(obs_row)

        eval_row: dict[str, Any] = {
            "step_idx": step_idx,
            "action_time_s": action_time_s,
            "obs_time_s": float(snap["time_s"]),
            "fmi_status": fmi_status,
            "fmi_status_label": snap["fmi_status_label"],
        }
        for name in raw_output_names:
            eval_row[name] = float(snap["raw_outputs"][name])
        eval_rows.append(eval_row)

    episode_steps_s = time.perf_counter() - t0_steps
    ok_steps = int(status_counts.get(0, 0))
    warn_steps = int(status_counts.get(1, 0))
    err_steps = int(sum(v for k, v in status_counts.items() if k not in (0, 1)))
    final_status = "COMPLETED_WITH_WARNINGS" if (warmup_status == 1 or warn_steps > 0) else "COMPLETED"

    obs_rel = None
    obs_sha = None
    eval_rel = None
    eval_sha = None
    if obs_path is not None and eval_path is not None:
        eval_fields = (*EVALUATOR_PREFIX_FIELDS, *raw_output_names)
        _atomic_write_csv(obs_path, OBSERVATION_FIELDS, obs_rows)
        _atomic_write_csv(eval_path, eval_fields, eval_rows)
        obs_rel = f"observations/{obs_path.name}"
        eval_rel = f"evaluator/{eval_path.name}"
        obs_sha = sha256_file(obs_path)
        eval_sha = sha256_file(eval_path)

    meta = {
        **POLICY_METADATA,
        "adapter_class": adapter_class_name,
        "evidence_tier": evidence_tier,
        "warmup_step_separate_from_measured": True,
        "non_candidate_recorded_setpoint_count": sum(
            1
            for r in obs_rows
            if not any(math.isclose(float(r["Tchws_set_CHI_recorded"]), c, abs_tol=1e-9) for c in CANDIDATE_SETPOINTS_K)
        ),
        "step_fmi_status_counts": {str(k): v for k, v in sorted(status_counts.items())},
        "step_rows_sha256": hashlib.sha256(
            json.dumps(obs_rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }
    res = NominalEpisodeResult(
        episode_id=episode_id,
        source_window_id=source_window_id,
        execution_mode=validated_mode,
        is_alpha_fmu_evidence=is_alpha_evidence,
        is_approved_safety_fallback=False,
        status=final_status,
        start_time_s=start_time_s,
        end_time_s=start_time_s + steps * step_size_s,
        planned_steps=steps,
        completed_steps=len(obs_rows),
        warmup_fmi_status=int(warmup_status),
        warmup_fmi_ok=(warmup_status == 0),
        warmup_elapsed_seconds=round(warmup_elapsed_s, 6),
        episode_steps_seconds=round(episode_steps_s, 6),
        fmi2_ok_steps=ok_steps,
        fmi2_warning_steps=warn_steps,
        fmi2_error_or_other_steps=err_steps,
        observation_file=obs_rel,
        observation_sha256=obs_sha,
        evaluator_file=eval_rel,
        evaluator_sha256=eval_sha,
        metadata=meta,
        failure_diagnostics=None,
    )
    return res, obs_rows


def run_synthetic_nominal_demo(
    out_dir: Path | None = None,
    *,
    episode_id: str = "syn_b0_win0__nominal",
    source_window_id: str = "syn_b0_win0",
    start_time_s: float = 2743500.0,
    steps: int = 288,
    seed: int = 42,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Run a deterministic 288-step synthetic B0 demo and verify replay repeatability."""
    actions, dists = _build_synthetic_inputs(start_time_s, steps, seed)
    # Include an additional non-candidate recorded setpoint (286.35 K) to verify no forced clamping.
    if steps >= 10:
        t_sample = start_time_s + 7 * COMMUNICATION_INTERVAL_S
        actions[t_sample] = dict(actions[t_sample], Tchws_set_CHI=286.35)

    dir_a = (out_dir / "run_a") if out_dir is not None else None
    dir_b = (out_dir / "run_b") if out_dir is not None else None

    with SyntheticPlantAdapter(actions_by_time=actions, disturbances_by_time=dists) as ad_a:
        res_a, rows_a = run_nominal_episode(
            ad_a,
            episode_id=episode_id,
            source_window_id=source_window_id,
            start_time_s=start_time_s,
            actions=actions,
            steps=steps,
            execution_mode="synthetic",
            out_dir=dir_a,
            overwrite=overwrite,
        )
    with SyntheticPlantAdapter(actions_by_time=actions, disturbances_by_time=dists) as ad_b:
        res_b, rows_b = run_nominal_episode(
            ad_b,
            episode_id=episode_id,
            source_window_id=source_window_id,
            start_time_s=start_time_s,
            actions=actions,
            steps=steps,
            execution_mode="synthetic",
            out_dir=dir_b,
            overwrite=overwrite,
        )

    exact_rows_match = rows_a == rows_b
    exact_file_sha_match = (
        res_a.observation_sha256 == res_b.observation_sha256
        and res_a.evaluator_sha256 == res_b.evaluator_sha256
    )

    if out_dir is not None:
        for run_sub, res_obj in ((dir_a, res_a), (dir_b, res_b)):
            assert run_sub is not None
            rt_payload = {
                "checkpoint": "C06",
                "execution_mode": res_obj.execution_mode,
                "is_alpha_fmu_evidence": res_obj.is_alpha_fmu_evidence,
                "status": res_obj.status,
                "planned_episodes": 1,
                "completed_episodes": 1 if res_obj.status in ("COMPLETED", "COMPLETED_WITH_WARNINGS") else 0,
                "failed_episodes": [],
                "pending_episodes": [],
                "episodes": [
                    {
                        "episode_id": res_obj.episode_id,
                        "source_window_id": res_obj.source_window_id,
                        "schedule_mode": "nominal",
                        "steps": res_obj.planned_steps,
                        "warmup_fmi_status": res_obj.warmup_fmi_status,
                        "all_fmi_ok": res_obj.fmi2_error_or_other_steps == 0 and res_obj.fmi2_warning_steps == 0,
                        "observation_file": res_obj.observation_file,
                        "observation_sha256": res_obj.observation_sha256,
                        "evaluator_file": res_obj.evaluator_file,
                        "evaluator_sha256": res_obj.evaluator_sha256,
                    }
                ],
            }
            _atomic_write_json(run_sub / "runtime.json", rt_payload)

    summary = {
        "checkpoint": "C06",
        "policy_id": POLICY_ID,
        "execution_mode": "synthetic",
        "evidence_tier": "synthetic_software_validation",
        "is_alpha_fmu_evidence": False,
        "is_approved_safety_fallback": False,
        "real_alpha_fmu_execution": "PENDING_SANJAY_SCOPE_RECONCILIATION",
        "gate_a_status": "BLOCKED",
        "upstream_permission": "UNCONFIRMED",
        "episode_id": episode_id,
        "source_window_id": source_window_id,
        "steps": steps,
        "communication_interval_s": COMMUNICATION_INTERVAL_S,
        "horizon_seconds": steps * COMMUNICATION_INTERVAL_S,
        "deterministic_rows_match": exact_rows_match,
        "deterministic_file_sha_match": exact_file_sha_match,
        "non_candidate_recorded_setpoint_count": res_a.metadata["non_candidate_recorded_setpoint_count"],
        "distinct_recorded_setpoints_k": sorted(
            {round(float(r["Tchws_set_CHI_recorded"]), 4) for r in rows_a}
        ),
        "first_action_time_s": rows_a[0]["action_time_s"],
        "first_obs_time_s": rows_a[0]["obs_time_s"],
        "terminal_action_time_s": rows_a[-1]["action_time_s"],
        "terminal_obs_time_s": rows_a[-1]["obs_time_s"],
        "run_a": asdict(res_a),
    }
    if out_dir is not None:
        _atomic_write_json(out_dir / "synthetic_nominal_summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="C06 B0 nominal baseline controller (synthetic demo; real Alpha FMU remains gated)."
    )
    parser.add_argument("--synthetic", action="store_true", help="Run deterministic 288-step synthetic B0 demo.")
    parser.add_argument("--alpha", type=Path, default=None, help="Path to local Alpha repo (currently gated).")
    parser.add_argument(
        "--authorize-alpha-dev",
        action="store_true",
        help="Explicit authorization flag required before any real FMU run.",
    )
    parser.add_argument("--out", type=Path, default=Path("artifacts/c06/nominal_demo"))
    parser.add_argument("--start-time", type=float, default=2743500.0)
    parser.add_argument("--steps", type=int, default=288)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    if not args.synthetic:
        if args.alpha is None or not args.authorize_alpha_dev:
            print(
                "REFUSED: Real B0 Alpha FMU execution is pending C05/C06 scope reconciliation "
                "and requires --alpha with --authorize-alpha-dev. Pass --synthetic for C06 software validation.",
                file=sys.stderr,
            )
            return 2
        print(
            "PENDING: Real Alpha FMU execution for B0 is held pending Sanjay confirmation under C05 scope restriction.",
            file=sys.stderr,
        )
        return 2

    summary = run_synthetic_nominal_demo(
        args.out,
        start_time_s=args.start_time,
        steps=args.steps,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0 if summary["deterministic_rows_match"] and summary["deterministic_file_sha_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
