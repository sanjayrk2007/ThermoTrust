"""C04 deterministic action-varied trajectory generator and support diagnostics.

Reuses AlphaFMUAdapter and pinned C01-C03 utilities without modifying historical
results. Runtime observations strictly follow the approved sensor inventory
(data/sensors.yaml); evaluator-only raw outputs are stored separately under
evaluator/. Final train/tune/calibration/test splits are NOT assigned here (C05).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np
import yaml

from experiments.c01_pilot import (
    CHILLER_BOOL_VARS,
    SETPOINT_HIGH_K,
    SETPOINT_LOW_K,
    SETPOINT_VAR,
    WINDOW_A,
    WINDOW_B,
)
from plant.adapter import (
    CLEAN_OUTPUT_VARS,
    COMMUNICATION_INTERVAL_S,
    DEFAULT_MANIFEST_PATH,
    DISTURBANCE_VARS,
    HEAD_REQUIRED_VAR,
    AlphaFMUAdapter,
    fmi_status_label,
    load_recorded_window,
    sha256_file,
    verify_resource_hashes,
)

DEFAULT_EPISODE_MANIFEST = Path("data/episode_manifest.yaml")
DEFAULT_OUT_DIR = Path("artifacts/c04")
CANDIDATE_SETPOINTS_K: tuple[float, ...] = (SETPOINT_LOW_K, SETPOINT_HIGH_K)
ALLOWED_SCHEDULE_MODES = ("nominal", "paired_low_high", "paired_high_low", "seeded_bounded")
PRIMARY_TARGET = "Tcw_returnPipe"
SECONDARY_TARGET = "Tcw_supply"
CONTROL_TARGET = "Tchw_supply"
PROVISIONAL_UPPER_C = 30.0
PROVISIONAL_UPPER_K = PROVISIONAL_UPPER_C + 273.15
CALIBRATION_MIN_EPISODES = 40
CALIBRATION_COVERAGE = 0.95
HISTORICAL_START_TIMES_S: frozenset[float] = frozenset(
    {2743500.0, 3348300.0, 3434700.0, 3521100.0}
)
DAY_ALIGN_OFFSET_S = 65100.0  # Matches C01 (2743500 % 86400) and C02/C03 day7-9

OBSERVATION_FIELDS: tuple[str, ...] = (
    "step_idx",
    "action_time_s",
    "obs_time_s",
    "Tchws_set_CHI_commanded",
    "Tchws_set_CHI_applied",
    "Tchws_set_CHI_recorded",
    "Head_required",
    *CLEAN_OUTPUT_VARS,
    *DISTURBANCE_VARS,
    "setpoint_override",
    "schedule_mode",
    "source_window_id",
)

EVALUATOR_PREFIX_FIELDS: tuple[str, ...] = (
    "step_idx",
    "action_time_s",
    "obs_time_s",
    "fmi_status",
    "fmi_status_label",
)


class PlantAdapterProtocol(Protocol):
    last_status: int | None

    def reset(
        self,
        start_time: float = 300.0,
        warmup: bool = True,
        preload_steps: int = 3,
    ) -> dict[str, float]: ...

    def step(
        self,
        action: Mapping[str, float] | None = None,
        disturbance: Mapping[str, float] | None = None,
        head_required: float | None = None,
    ) -> dict[str, float]: ...

    def observe(self) -> dict[str, float]: ...

    def evaluator_snapshot(self) -> dict[str, Any]: ...


class SyntheticPlantAdapter:
    """Deterministic mock adapter for macOS unit tests and --synthetic validation.

    Produces physically plausible, repeatable trajectories with strictly separated
    observe() and evaluator_snapshot() payloads. Never represents Alpha FMU evidence.
    """

    def __init__(
        self,
        actions_by_time: Mapping[float, Mapping[str, float]] | None = None,
        disturbances_by_time: Mapping[float, Mapping[str, float]] | None = None,
        step_size: float = COMMUNICATION_INTERVAL_S,
        fail_at_step: int | None = None,
        nan_at_step: int | None = None,
        missing_channel: str | None = None,
    ) -> None:
        self.step_size = float(step_size)
        self._actions_by_time = actions_by_time or {}
        self._disturbances_by_time = disturbances_by_time or {}
        self._fail_at_step = fail_at_step
        self._nan_at_step = nan_at_step
        self._missing_channel = missing_channel

        self.current_time: float = 0.0
        self.last_status: int | None = None
        self.reset_count: int = 0
        self._step_counter: int = 0
        self._last_obs: dict[str, float] = {}
        self._last_raw: dict[str, float] = {}

    def _synthetic_state(self, t_s: float, sp_k: float, head_m: float) -> tuple[dict[str, float], dict[str, float]]:
        phase = t_s / 86400.0 * 2.0 * math.pi
        twb = 290.0 + 1.5 * math.sin(phase)
        mchw = 120.0 + 4.0 * math.cos(phase * 1.5)
        tchw_r = 291.2 + 0.35 * math.sin(phase + 0.4)
        if t_s in self._disturbances_by_time:
            drow = self._disturbances_by_time[t_s]
            twb = float(drow["Twb_outside"])
            mchw = float(drow["Mchw"])
            tchw_r = float(drow["Tchw_r"])

        flow = 0.135 + 0.008 * (head_m - 15.6) + 0.0005 * math.sin(phase)
        tchw_sup = sp_k + 5.0e-5
        tcw_sup = twb + 7.5 + 0.8 * math.sin(phase * 0.5)
        q_chw = mchw * 4184.0 * max(tchw_r - tchw_sup, 0.5)
        delta_t_cw = (q_chw * 1.129) / (max(flow, 0.05) * 997.0 * 4184.0)
        tcw_ret = tcw_sup + delta_t_cw

        obs: dict[str, float] = {
            "time_s": float(t_s),
            "Tchw_supply": float(tchw_sup),
            "Tcw_supply": float(tcw_sup),
            "Tcw_returnPipe": float(tcw_ret),
            "VolumeFlowRate_cw": float(flow),
            "Twb_outside": float(twb),
            "Mchw": float(mchw),
            "Tchw_r": float(tchw_r),
        }
        raw: dict[str, float] = {
            "Tchw_supply": obs["Tchw_supply"],
            "Tcw_supply": obs["Tcw_supply"],
            "Tcw_returnPipe": obs["Tcw_returnPipe"],
            "VolumeFlowRate_cw": obs["VolumeFlowRate_cw"],
            "P_Chillers_sum": float(q_chw / 7.75),
            "evaluator_only_synthetic": 1.0,
        }
        return obs, raw

    def reset(
        self,
        start_time: float = 300.0,
        warmup: bool = True,
        preload_steps: int = 3,
    ) -> dict[str, float]:
        del warmup, preload_steps
        start_time = float(start_time)
        if start_time < 0.0 or start_time % self.step_size != 0.0:
            raise ValueError(
                f"start_time must be non-negative and a multiple of {self.step_size}s; got {start_time}s"
            )
        self.reset_count += 1
        self._step_counter = 0
        self.current_time = start_time
        self.last_status = 0
        arow = self._actions_by_time.get(start_time, {})
        sp = float(arow.get(SETPOINT_VAR, SETPOINT_LOW_K))
        head = float(arow.get(HEAD_REQUIRED_VAR, 15.75))
        obs, raw = self._synthetic_state(start_time, sp, head)
        self._last_obs = obs
        self._last_raw = raw
        return self.observe()

    def step(
        self,
        action: Mapping[str, float] | None = None,
        disturbance: Mapping[str, float] | None = None,
        head_required: float | None = None,
    ) -> dict[str, float]:
        del disturbance
        if self._fail_at_step is not None and self._step_counter == self._fail_at_step:
            self.last_status = 3  # fmi2Error
            raise RuntimeError(
                f"FMU doStep failed at t={self.current_time}s (+{self.step_size}s): status=3 (fmi2Error)"
            )
        t_now = self.current_time
        arow = self._actions_by_time.get(t_now, {})
        sp = float(action[SETPOINT_VAR]) if action and SETPOINT_VAR in action else float(arow.get(SETPOINT_VAR, SETPOINT_LOW_K))
        head = float(head_required) if head_required is not None else float(arow.get(HEAD_REQUIRED_VAR, 15.75))
        t_next = t_now + self.step_size
        obs, raw = self._synthetic_state(t_next, sp, head)

        if self._nan_at_step is not None and self._step_counter == self._nan_at_step:
            obs["Tcw_returnPipe"] = float("nan")
            raw["Tcw_returnPipe"] = float("nan")
        if self._missing_channel is not None and self._missing_channel in obs:
            del obs[self._missing_channel]

        self.current_time = t_next
        self.last_status = 0
        self._step_counter += 1
        self._last_obs = obs
        self._last_raw = raw
        return self.observe()

    def observe(self) -> dict[str, float]:
        if not self._last_obs:
            raise RuntimeError("No observation available; call reset() first")
        return dict(self._last_obs)

    def evaluator_snapshot(self) -> dict[str, Any]:
        if not self._last_raw:
            raise RuntimeError("No evaluator snapshot available; call reset() first")
        return {
            "time_s": self.current_time,
            "fmi_status": self.last_status,
            "fmi_status_label": fmi_status_label(self.last_status) if self.last_status is not None else None,
            "raw_outputs": dict(self._last_raw),
        }

    def close(self) -> None:
        return None

    def __enter__(self) -> "SyntheticPlantAdapter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _sha256_json(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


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
            formatted = {}
            for k in fieldnames:
                v = row[k]
                if isinstance(v, float):
                    formatted[k] = repr(v)
                else:
                    formatted[k] = v
            writer.writerow(formatted)
    os.replace(tmp_path, path)


def load_episode_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Episode manifest not found: {manifest_path}")
    data = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Episode manifest must be a YAML mapping: {manifest_path}")
    return data


def validate_candidate_action(
    value: float,
    candidates_k: Sequence[float] = CANDIDATE_SETPOINTS_K,
) -> float:
    """Ensure candidate action is finite and strictly matches a documented setpoint."""
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"Action value must be finite, got {value!r}")
    for cand in candidates_k:
        if math.isclose(val, float(cand), rel_tol=0.0, abs_tol=1e-9):
            return float(cand)
    raise ValueError(
        f"Unsupported action setpoint {val} K; allowed candidates are {list(candidates_k)}"
    )


def validate_episode_manifest(
    manifest: Mapping[str, Any],
    allow_protected_windows: bool = False,
) -> dict[str, Any]:
    """Validate manifest schema, unique IDs, candidate setpoints, provenance, and window overlaps."""
    sim = manifest.get("simulation", {})
    step_s = float(sim.get("communication_interval_s", COMMUNICATION_INTERVAL_S))
    if step_s != COMMUNICATION_INTERVAL_S:
        raise ValueError(
            f"Unsupported communication_interval_s={step_s}; expected {COMMUNICATION_INTERVAL_S}"
        )
    default_steps = int(sim.get("default_steps", 288))
    if default_steps <= 0:
        raise ValueError(f"default_steps must be positive, got {default_steps}")

    candidates = tuple(float(c) for c in sim.get("candidate_setpoints_k", CANDIDATE_SETPOINTS_K))
    if not candidates or not all(math.isfinite(c) and c > 0 for c in candidates):
        raise ValueError(f"Invalid candidate_setpoints_k: {candidates}")
    if candidates != CANDIDATE_SETPOINTS_K:
        raise ValueError(
            f"Candidate setpoints {candidates} differ from documented pilot candidates {CANDIDATE_SETPOINTS_K}"
        )

    split_policy = manifest.get("split_policy", {})
    if split_policy.get("assign_final_splits", False):
        raise ValueError("C04 must not assign final train/tune/calibration/test splits (deferred to C05).")

    source_windows_list = manifest.get("source_windows", [])
    if not source_windows_list:
        raise ValueError("Manifest must define at least one source_window.")

    source_windows: dict[str, dict[str, Any]] = {}
    intervals: list[tuple[str, float, float]] = []
    for win in source_windows_list:
        wid = str(win["source_window_id"])
        if wid in source_windows:
            raise ValueError(f"Duplicate source_window_id: {wid}")
        start_s = float(win["start_time_s"])
        steps = int(win.get("steps", default_steps))
        if start_s < step_s or start_s % step_s != 0.0:
            raise ValueError(f"Invalid start_time_s={start_s} for window {wid}")
        if steps <= 0:
            raise ValueError(f"Invalid steps={steps} for window {wid}")
        end_s = start_s + steps * step_s
        source_windows[wid] = dict(win, start_time_s=start_s, end_time_s=end_s, steps=steps)
        intervals.append((wid, start_s, end_s))

    overlaps = detect_overlapping_windows(intervals)
    if overlaps:
        raise ValueError(f"Overlapping source windows detected in manifest: {overlaps}")

    # Track warm-up step collisions ([start - step_s, end)) separately as diagnostics.
    warmup_intervals = [(wid, s - step_s, e) for wid, s, e in intervals]
    warmup_overlaps = detect_overlapping_windows(warmup_intervals)

    protected_tags = {"historical_reference", "fresh_reserved"}
    episodes_list = manifest.get("episodes", [])
    if not episodes_list:
        raise ValueError("Manifest must define at least one episode.")

    seen_ids: set[str] = set()
    validated_episodes: list[dict[str, Any]] = []
    for ep in episodes_list:
        eid = str(ep["episode_id"])
        if not eid or "/" in eid or "\\" in eid:
            raise ValueError(f"Invalid episode_id: {eid!r}")
        if eid in seen_ids:
            raise ValueError(f"Duplicate episode_id: {eid}")
        seen_ids.add(eid)

        wid = str(ep["source_window_id"])
        if wid not in source_windows:
            raise ValueError(f"Episode {eid} references unknown source_window_id={wid}")
        provenance_tag = str(source_windows[wid].get("provenance_tag", ""))
        if not allow_protected_windows and provenance_tag in protected_tags:
            raise ValueError(
                f"Episode {eid} references protected window {wid} (provenance_tag={provenance_tag!r}). "
                "Historical reference (incl. Day 9) and fresh reserved windows cannot enter C04 dev generation."
            )
        mode = str(ep["schedule_mode"])
        if mode not in ALLOWED_SCHEDULE_MODES:
            raise ValueError(
                f"Episode {eid} has invalid schedule_mode={mode!r}; allowed={ALLOWED_SCHEDULE_MODES}"
            )
        steps = int(ep.get("steps", source_windows[wid]["steps"]))
        if mode in ("paired_low_high", "paired_high_low") and steps <= WINDOW_B[1]:
            raise ValueError(
                f"Paired episode {eid} requires steps > {WINDOW_B[1]}, got {steps}"
            )
        validated_episodes.append(dict(ep, episode_id=eid, source_window_id=wid, schedule_mode=mode, steps=steps))

    return {
        "source_windows": source_windows,
        "episodes": validated_episodes,
        "candidates_k": candidates,
        "step_s": step_s,
        "warmup_overlaps": warmup_overlaps,
    }


def detect_overlapping_windows(
    intervals: Sequence[tuple[str, float, float]],
) -> list[dict[str, Any]]:
    """Detect timestamp overlaps between distinct source windows (half-open [start, end))."""
    sorted_items = sorted(intervals, key=lambda x: (x[1], x[2], x[0]))
    overlaps: list[dict[str, Any]] = []
    for i in range(len(sorted_items)):
        id_a, s_a, e_a = sorted_items[i]
        for j in range(i + 1, len(sorted_items)):
            id_b, s_b, e_b = sorted_items[j]
            if id_a == id_b:
                continue
            if s_b < e_a:
                overlap_s = min(e_a, e_b) - max(s_a, s_b)
                overlaps.append(
                    {
                        "window_a": id_a,
                        "window_b": id_b,
                        "overlap_seconds": float(overlap_s),
                        "interval_a": [float(s_a), float(e_a)],
                        "interval_b": [float(s_b), float(e_b)],
                    }
                )
            else:
                break
    return overlaps


def generate_action_schedule(
    episode_spec: Mapping[str, Any],
    base_seed: int,
    candidates_k: Sequence[float] = CANDIDATE_SETPOINTS_K,
    warmup_guard_steps: int = 3,
) -> list[float | None]:
    """Generate a deterministic list of per-step setpoint overrides (or None for nominal)."""
    mode = str(episode_spec["schedule_mode"])
    steps = int(episode_spec["steps"])
    seed_offset = int(episode_spec.get("seed_offset", 0))
    ep_seed = int(base_seed) + seed_offset

    if mode == "nominal":
        return [None] * steps

    if mode == "paired_low_high":
        sched: list[float | None] = [None] * steps
        for i in range(WINDOW_A[0], min(WINDOW_A[1] + 1, steps)):
            sched[i] = validate_candidate_action(SETPOINT_LOW_K, candidates_k)
        for i in range(WINDOW_B[0], min(WINDOW_B[1] + 1, steps)):
            sched[i] = validate_candidate_action(SETPOINT_HIGH_K, candidates_k)
        return sched

    if mode == "paired_high_low":
        sched = [None] * steps
        for i in range(WINDOW_A[0], min(WINDOW_A[1] + 1, steps)):
            sched[i] = validate_candidate_action(SETPOINT_HIGH_K, candidates_k)
        for i in range(WINDOW_B[0], min(WINDOW_B[1] + 1, steps)):
            sched[i] = validate_candidate_action(SETPOINT_LOW_K, candidates_k)
        return sched

    if mode == "seeded_bounded":
        block_len = int(episode_spec.get("block_length_steps", 12))
        override_frac = float(episode_spec.get("override_fraction", 0.35))
        if block_len <= 0:
            raise ValueError(f"block_length_steps must be positive, got {block_len}")
        if not (0.0 < override_frac <= 1.0):
            raise ValueError(f"override_fraction must be in (0, 1], got {override_frac}")

        rng = np.random.default_rng(ep_seed)
        sched = [None] * steps
        start = max(0, int(warmup_guard_steps))
        for block_start in range(start, steps, block_len):
            if rng.random() < override_frac:
                choice_idx = int(rng.integers(0, len(candidates_k)))
                val = validate_candidate_action(candidates_k[choice_idx], candidates_k)
                block_end = min(block_start + block_len, steps)
                for i in range(block_start, block_end):
                    sched[i] = val
        return sched

    raise ValueError(f"Unknown schedule_mode: {mode!r}")


def _build_synthetic_inputs(
    start_time_s: float,
    steps: int,
    seed: int,
    head_range_m: Sequence[float] = (15.65, 15.85),
) -> tuple[dict[float, dict[str, float]], dict[float, dict[str, float]]]:
    """Create deterministic synthetic recorded actions & disturbances for tests / --synthetic."""
    rng = np.random.default_rng(seed)
    actions: dict[float, dict[str, float]] = {}
    disturbances: dict[float, dict[str, float]] = {}
    h_lo, h_hi = float(head_range_m[0]), float(head_range_m[1])
    for i in range(-1, steps):
        t_s = start_time_s + i * COMMUNICATION_INTERVAL_S
        phase = t_s / 86400.0 * 2.0 * math.pi
        if i % 5 == 0:
            sp = SETPOINT_LOW_K
        elif i % 5 == 1:
            sp = SETPOINT_HIGH_K
        else:
            sp = 286.05
        head = h_lo + (h_hi - h_lo) * (0.5 + 0.45 * math.sin(phase + float(rng.uniform(-0.1, 0.1))))
        actions[t_s] = {
            SETPOINT_VAR: sp,
            HEAD_REQUIRED_VAR: head,
            "CHI01": 0.0,
            "CHI02": 0.0,
            "CHI03": 1.0,
            "CHI04": 0.0,
            "CHI05": 0.0,
            "CHI06": 0.0,
        }
        disturbances[t_s] = {
            "Twb_outside": 290.0 + 1.4 * math.sin(phase),
            "Mchw": 120.0 + 3.5 * math.cos(phase * 1.3),
            "Tchw_r": 291.2 + 0.3 * math.sin(phase),
        }
    return actions, disturbances


def _verify_window_actions(
    actions: Mapping[float, Mapping[str, float]],
    start_time_s: float,
    steps: int,
) -> dict[str, Any]:
    sp_counts: Counter[str] = Counter()
    chi_patterns: Counter[str] = Counter()
    active_steps = 0
    heads: list[float] = []

    for i in range(steps):
        t_s = start_time_s + i * COMMUNICATION_INTERVAL_S
        if t_s not in actions:
            raise KeyError(f"Missing recorded action row at t={t_s}s")
        row = actions[t_s]
        sp_val = float(row[SETPOINT_VAR])
        if not math.isfinite(sp_val) or sp_val <= 0.0:
            raise ValueError(f"Invalid recorded setpoint at t={t_s}s: {sp_val!r}")
        sp_counts[f"{sp_val:.2f}"] += 1
        head_val = float(row[HEAD_REQUIRED_VAR])
        if not math.isfinite(head_val):
            raise ValueError(f"Non-finite Head_required at t={t_s}s: {head_val!r}")
        heads.append(head_val)
        chis = tuple(int(round(float(row[name]))) for name in CHILLER_BOOL_VARS)
        chi_patterns["".join(str(v) for v in chis)] += 1
        if any(chis):
            active_steps += 1

    if active_steps == 0:
        raise ValueError(f"Source window at {start_time_s:.0f}s has zero active chiller steps.")

    return {
        "warmup_start_s": start_time_s - COMMUNICATION_INTERVAL_S,
        "start_time_s": start_time_s,
        "end_time_s": start_time_s + steps * COMMUNICATION_INTERVAL_S,
        "steps": steps,
        "active_chiller_steps": active_steps,
        "chiller_patterns": dict(sorted(chi_patterns.items())),
        "recorded_setpoint_counts": dict(sorted(sp_counts.items())),
        "head_required_range_m": [min(heads), max(heads)],
    }


def _validate_observation_step(
    obs: Mapping[str, Any],
    expected_obs_time_s: float,
) -> None:
    required = ("time_s", *CLEAN_OUTPUT_VARS, *DISTURBANCE_VARS)
    missing = [k for k in required if k not in obs]
    if missing:
        raise ValueError(f"Missing required runtime observation channels: {missing}")
    if not math.isclose(float(obs["time_s"]), expected_obs_time_s, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(
            f"Timestamp misalignment: expected obs_time_s={expected_obs_time_s}, got {obs['time_s']}"
        )
    for k in required:
        val = float(obs[k])
        if not math.isfinite(val):
            raise ValueError(f"Invalid non-finite observation value for {k}={obs[k]!r} at t={expected_obs_time_s}s")


def _format_duration_hhmmss(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


class EpisodeExecutionError(RuntimeError):
    """Structured error carrying clean diagnostic context from a failed episode."""

    def __init__(self, message: str, diagnostics: dict[str, Any]) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics


def _validate_and_load_checkpoint(
    resume_dir: Path,
    manifest_sha256: str,
    seed: int,
    expected_execution_mode: str,
    alpha_revision: str | None = None,
    alpha_resources_manifest_sha256: str | None = None,
    expected_episode_specs: Mapping[str, Mapping[str, Any]] | None = None,
    expected_schedule_hashes: Mapping[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Validate checkpoint runtime.json, execution mode, provenance, and SHA-256 of completed pairs."""
    rt_path = resume_dir / "runtime.json"
    if not rt_path.is_file():
        raise FileNotFoundError(f"Checkpoint runtime.json not found: {rt_path}")
    rt = json.loads(rt_path.read_text(encoding="utf-8"))
    actual_mode = rt.get("execution_mode")
    if actual_mode != expected_execution_mode:
        raise ValueError(
            f"Checkpoint execution_mode mismatch: checkpoint={actual_mode!r}, "
            f"requested={expected_execution_mode!r}. Cross-mode reuse is forbidden."
        )
    if rt.get("episode_manifest_sha256") != manifest_sha256:
        raise ValueError(
            f"Checkpoint manifest SHA-256 mismatch: checkpoint={rt.get('episode_manifest_sha256')}, "
            f"current={manifest_sha256}"
        )
    if int(rt.get("seed", -1)) != int(seed):
        raise ValueError(f"Checkpoint seed mismatch: checkpoint={rt.get('seed')}, current={seed}")
    if float(rt.get("communication_interval_s", -1.0)) != COMMUNICATION_INTERVAL_S:
        raise ValueError(
            f"Checkpoint communication_interval_s mismatch: {rt.get('communication_interval_s')}"
        )
    if alpha_revision is not None and rt.get("alpha_revision") != alpha_revision:
        raise ValueError(
            f"Checkpoint alpha_revision mismatch: checkpoint={rt.get('alpha_revision')}, current={alpha_revision}"
        )
    if (
        alpha_resources_manifest_sha256 is not None
        and rt.get("alpha_resources_manifest_sha256") != alpha_resources_manifest_sha256
    ):
        raise ValueError(
            f"Checkpoint alpha_resources_manifest_sha256 mismatch: "
            f"checkpoint={rt.get('alpha_resources_manifest_sha256')}, "
            f"current={alpha_resources_manifest_sha256}"
        )

    verified: dict[str, dict[str, Any]] = {}
    for ep in rt.get("episodes", []):
        eid = str(ep["episode_id"])
        if eid in verified:
            raise ValueError(f"Corrupted checkpoint: duplicate episode_id {eid}")
        if expected_episode_specs is not None:
            if eid not in expected_episode_specs:
                raise ValueError(f"Corrupted checkpoint: unexpected episode_id {eid} not in manifest")
            exp = expected_episode_specs[eid]
            if str(ep.get("source_window_id")) != str(exp["source_window_id"]):
                raise ValueError(
                    f"Corrupted checkpoint: {eid} source_window_id {ep.get('source_window_id')} "
                    f"!= manifest {exp['source_window_id']}"
                )
            exp_seed = int(seed) + int(exp.get("seed_offset", 0))
            if int(ep.get("seed", -1)) != exp_seed:
                raise ValueError(
                    f"Corrupted checkpoint: {eid} seed {ep.get('seed')} != expected {exp_seed}"
                )
        if expected_schedule_hashes is not None and eid in expected_schedule_hashes:
            if ep.get("schedule_sha256") != expected_schedule_hashes[eid]:
                raise ValueError(
                    f"Corrupted checkpoint: {eid} schedule_sha256 {ep.get('schedule_sha256')} "
                    f"!= expected {expected_schedule_hashes[eid]}"
                )
        obs_path = resume_dir / ep["observation_file"]
        eval_path = resume_dir / ep["evaluator_file"]
        if not obs_path.is_file() or not eval_path.is_file():
            raise FileNotFoundError(f"Corrupted checkpoint: missing CSV pair for {eid}")
        actual_obs_sha = sha256_file(obs_path)
        actual_eval_sha = sha256_file(eval_path)
        if actual_obs_sha != ep["observation_sha256"]:
            raise ValueError(f"Corrupted checkpoint: observation SHA-256 mismatch for {eid}")
        if actual_eval_sha != ep["evaluator_sha256"]:
            raise ValueError(f"Corrupted checkpoint: evaluator SHA-256 mismatch for {eid}")
        if not ep.get("all_fmi_ok", False) or int(ep.get("fmi2_error_or_other_steps", 0)) != 0:
            raise ValueError(f"Corrupted checkpoint: episode {eid} did not complete with fmi2OK")
        verified[eid] = dict(ep)
    return verified


def _copy_reused_episode(
    ep_meta: Mapping[str, Any],
    src_dir: Path,
    dst_dir: Path,
    overwrite: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Copy a verified episode pair atomically from src_dir to dst_dir without modifying src_dir."""
    eid = str(ep_meta["episode_id"])
    src_obs = src_dir / ep_meta["observation_file"]
    src_eval = src_dir / ep_meta["evaluator_file"]
    dst_obs = dst_dir / ep_meta["observation_file"]
    dst_eval = dst_dir / ep_meta["evaluator_file"]
    if not overwrite and (dst_obs.exists() or dst_eval.exists()):
        raise FileExistsError(f"Refusing to overwrite existing artifacts for {eid} in {dst_dir}")
    dst_obs.parent.mkdir(parents=True, exist_ok=True)
    dst_eval.parent.mkdir(parents=True, exist_ok=True)
    tmp_obs = dst_obs.with_suffix(dst_obs.suffix + ".tmp")
    tmp_eval = dst_eval.with_suffix(dst_eval.suffix + ".tmp")
    obs_replaced = False
    try:
        shutil.copy2(src_obs, tmp_obs)
        shutil.copy2(src_eval, tmp_eval)
        os.replace(tmp_obs, dst_obs)
        obs_replaced = True
        os.replace(tmp_eval, dst_eval)
    except Exception:
        if obs_replaced and dst_obs.exists():
            dst_obs.unlink(missing_ok=True)
        tmp_obs.unlink(missing_ok=True)
        tmp_eval.unlink(missing_ok=True)
        raise

    obs_rows: list[dict[str, Any]] = []
    with dst_obs.open("r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            obs_rows.append(raw)

    new_meta = dict(ep_meta)
    new_meta["reused"] = True
    new_meta["reused_from"] = str(src_dir)
    return new_meta, obs_rows


def _compute_scientific_failure_summary(
    episode_meta: Sequence[Mapping[str, Any]],
    failed_episodes: Sequence[Mapping[str, Any]],
    source_windows: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    nominal_failures = [f["episode_id"] for f in failed_episodes if f.get("schedule_mode") == "nominal"]
    seeded_failures = [f["episode_id"] for f in failed_episodes if f.get("schedule_mode") != "nominal"]
    nom_fail_windows = {str(f["source_window_id"]) for f in failed_episodes if f.get("schedule_mode") == "nominal"}
    seed_fail_windows = {str(f["source_window_id"]) for f in failed_episodes if f.get("schedule_mode") != "nominal"}
    flagged_windows = sorted(nom_fail_windows)
    all_failed_windows = sorted(nom_fail_windows | seed_fail_windows)
    nominal_only_windows = sorted(nom_fail_windows - seed_fail_windows)
    seeded_only_windows = sorted(seed_fail_windows - nom_fail_windows)
    both_failed_windows = sorted(nom_fail_windows & seed_fail_windows)

    completed_by_win: dict[str, set[str]] = {}
    for m in episode_meta:
        completed_by_win.setdefault(str(m["source_window_id"]), set()).add(str(m["schedule_mode"]))
    complete_pairs = sorted(
        wid
        for wid, modes in completed_by_win.items()
        if "nominal" in modes and ("seeded_bounded" in modes or "paired_low_high" in modes)
        and wid not in all_failed_windows
    )

    by_chiller_ok: Counter[str] = Counter()
    by_chiller_fail: Counter[str] = Counter()
    for m in episode_meta:
        pat = str(source_windows.get(str(m["source_window_id"]), {}).get("chiller_pattern", "unknown"))
        by_chiller_ok[pat] += 1
    for f in failed_episodes:
        pat = str(source_windows.get(str(f["source_window_id"]), {}).get("chiller_pattern", "unknown"))
        by_chiller_fail[pat] += 1

    all_pats = sorted(set(by_chiller_ok) | set(by_chiller_fail))
    failure_rates = {}
    for pat in all_pats:
        tot = by_chiller_ok[pat] + by_chiller_fail[pat]
        failure_rates[pat] = {
            "completed": by_chiller_ok[pat],
            "failed": by_chiller_fail[pat],
            "failure_rate": round(by_chiller_fail[pat] / tot, 6) if tot else 0.0,
        }

    return {
        "nominal_failures": nominal_failures,
        "seeded_failures": seeded_failures,
        "flagged_source_windows": flagged_windows,
        "all_failed_source_windows": all_failed_windows,
        "nominal_only_failure_windows": nominal_only_windows,
        "seeded_only_failure_windows": seeded_only_windows,
        "both_failed_windows": both_failed_windows,
        "complete_pair_windows": complete_pairs,
        "complete_nominal_seeded_pairs": complete_pairs,
        "complete_pair_count": len(complete_pairs),
        "failure_rates_by_chiller": failure_rates,
    }


def run_episode(
    adapter: PlantAdapterProtocol,
    episode_spec: Mapping[str, Any],
    source_window: Mapping[str, Any],
    actions: Mapping[float, Mapping[str, float]],
    schedule: Sequence[float | None],
    base_seed: int,
    out_dir: Path,
    overwrite: bool = False,
    progress_every_steps: int = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute one episode with fresh reset, separated outputs, and strict validation."""
    eid = str(episode_spec["episode_id"])
    wid = str(episode_spec["source_window_id"])
    mode = str(episode_spec["schedule_mode"])
    start_time_s = float(source_window["start_time_s"])
    steps = int(episode_spec["steps"])
    seed_offset = int(episode_spec.get("seed_offset", 0))

    obs_path = out_dir / "observations" / f"{eid}.csv"
    eval_path = out_dir / "evaluator" / f"{eid}.csv"
    if not overwrite and (obs_path.exists() or eval_path.exists()):
        raise FileExistsError(
            f"Refusing to overwrite existing episode artifacts for {eid}. Pass --overwrite to replace."
        )

    warmup_status: int | None = None
    last_completed_step = -1
    recent_obs: deque[dict[str, float]] = deque(maxlen=3)
    obs_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    status_counts: Counter[int] = Counter()

    try:
        t0_init = time.perf_counter()
        adapter.reset(start_time=start_time_s, warmup=True, preload_steps=steps)
        init_warmup_s = time.perf_counter() - t0_init
        warmup_snap = adapter.evaluator_snapshot()
        warmup_status = warmup_snap["fmi_status"]
        raw_output_names = sorted(warmup_snap["raw_outputs"].keys())
    except Exception as exc:
        diag = {
            "episode_id": eid,
            "source_window_id": wid,
            "schedule_mode": mode,
            "seed": int(base_seed) + seed_offset,
            "stage": "init_warmup",
            "start_time_s": start_time_s,
            "warmup_fmi_status": getattr(adapter, "last_status", None),
            "last_completed_step": -1,
            "attempted_action_time_s": start_time_s - COMMUNICATION_INTERVAL_S,
            "attempted_obs_time_s": start_time_s,
            "chiller_pattern": str(source_window.get("chiller_pattern", "unknown")),
            "recent_valid_observations": [],
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
        }
        raise EpisodeExecutionError(f"{type(exc).__name__}: {exc}", diag) from exc

    t0_steps = time.perf_counter()
    for step_idx in range(steps):
        action_time_s = start_time_s + step_idx * COMMUNICATION_INTERVAL_S
        expected_obs_time_s = action_time_s + COMMUNICATION_INTERVAL_S
        rec_row = actions[action_time_s]
        recorded_sp = float(rec_row[SETPOINT_VAR])
        override_sp = schedule[step_idx]
        commanded_sp = validate_candidate_action(override_sp) if override_sp is not None else recorded_sp

        try:
            action_arg = {SETPOINT_VAR: commanded_sp} if override_sp is not None else None
            obs = adapter.step(action=action_arg)
            snap = adapter.evaluator_snapshot()
            status = int(snap["fmi_status"])
            status_counts[status] += 1
            _validate_observation_step(obs, expected_obs_time_s)
        except Exception as exc:
            diag = {
                "episode_id": eid,
                "source_window_id": wid,
                "schedule_mode": mode,
                "seed": int(base_seed) + seed_offset,
                "stage": "step",
                "start_time_s": start_time_s,
                "warmup_fmi_status": int(warmup_status) if warmup_status is not None else None,
                "last_completed_step": last_completed_step,
                "attempted_step_idx": step_idx,
                "attempted_action_time_s": action_time_s,
                "attempted_obs_time_s": expected_obs_time_s,
                "recorded_setpoint_k": recorded_sp,
                "commanded_setpoint_k": commanded_sp,
                "head_required_m": float(rec_row[HEAD_REQUIRED_VAR]),
                "chiller_pattern": "".join(
                    str(int(round(float(rec_row[c])))) for c in CHILLER_BOOL_VARS
                ) if all(c in rec_row for c in CHILLER_BOOL_VARS) else str(source_window.get("chiller_pattern", "unknown")),
                "recent_valid_observations": list(recent_obs),
                "fmi_status": getattr(adapter, "last_status", None),
                "exception_type": type(exc).__name__,
                "exception_message": str(exc),
            }
            raise EpisodeExecutionError(f"{type(exc).__name__}: {exc}", diag) from exc

        last_completed_step = step_idx
        clean_snap = {"time_s": float(obs["time_s"])}
        for name in (*CLEAN_OUTPUT_VARS, *DISTURBANCE_VARS):
            clean_snap[name] = float(obs[name])
        recent_obs.append(clean_snap)

        if progress_every_steps > 0 and ((step_idx + 1) % progress_every_steps == 0):
            print(
                f"    step {step_idx + 1:03d}/{steps:03d} t={expected_obs_time_s:.0f}s "
                f"elapsed={_format_duration_hhmmss(time.perf_counter() - t0_steps)}",
                flush=True,
            )

        obs_row: dict[str, Any] = {
            "step_idx": step_idx,
            "action_time_s": action_time_s,
            "obs_time_s": float(obs["time_s"]),
            "Tchws_set_CHI_commanded": commanded_sp,
            "Tchws_set_CHI_applied": commanded_sp,
            "Tchws_set_CHI_recorded": recorded_sp,
            "Head_required": float(rec_row[HEAD_REQUIRED_VAR]),
            "setpoint_override": int(override_sp is not None),
            "schedule_mode": mode,
            "source_window_id": wid,
        }
        for name in (*CLEAN_OUTPUT_VARS, *DISTURBANCE_VARS):
            obs_row[name] = float(obs[name])
        obs_rows.append(obs_row)

        eval_row: dict[str, Any] = {
            "step_idx": step_idx,
            "action_time_s": action_time_s,
            "obs_time_s": float(snap["time_s"]),
            "fmi_status": status,
            "fmi_status_label": snap["fmi_status_label"],
        }
        for name in raw_output_names:
            eval_row[name] = float(snap["raw_outputs"][name])
        eval_rows.append(eval_row)

    episode_steps_s = time.perf_counter() - t0_steps

    warmup_is_ok = warmup_status == 0
    warmup_is_warning = warmup_status == 1
    warmup_is_failed = warmup_status not in (0, 1)
    ok_steps = int(status_counts.get(0, 0))
    warning_steps = int(status_counts.get(1, 0))
    error_steps = int(sum(v for k, v in status_counts.items() if k not in (0, 1)))
    if warmup_is_failed or error_steps > 0:
        raise RuntimeError(
            f"Episode {eid} recorded non-recoverable FMI status: "
            f"warmup_status={warmup_status}, step_fmi_status_counts={dict(sorted(status_counts.items()))}"
        )

    # Atomic paired publication: stage both temp files, replace both, roll back on error.
    obs_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    obs_tmp = obs_path.with_suffix(obs_path.suffix + ".tmp")
    eval_tmp = eval_path.with_suffix(eval_path.suffix + ".tmp")
    obs_replaced = False
    try:
        with obs_tmp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=OBSERVATION_FIELDS, lineterminator="\n")
            writer.writeheader()
            for row in obs_rows:
                writer.writerow({k: (repr(row[k]) if isinstance(row[k], float) else row[k]) for k in OBSERVATION_FIELDS})
        eval_fields = (*EVALUATOR_PREFIX_FIELDS, *raw_output_names)
        with eval_tmp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=eval_fields, lineterminator="\n")
            writer.writeheader()
            for row in eval_rows:
                writer.writerow({k: (repr(row[k]) if isinstance(row[k], float) else row[k]) for k in eval_fields})
        os.replace(obs_tmp, obs_path)
        obs_replaced = True
        os.replace(eval_tmp, eval_path)
    except Exception:
        if obs_replaced and obs_path.exists():
            obs_path.unlink(missing_ok=True)
        obs_tmp.unlink(missing_ok=True)
        eval_tmp.unlink(missing_ok=True)
        raise

    all_ok = warmup_is_ok and warning_steps == 0 and error_steps == 0
    has_warnings = warmup_is_warning or warning_steps > 0
    meta = {
        "episode_id": eid,
        "source_window_id": wid,
        "schedule_mode": mode,
        "description": str(episode_spec.get("description", "")),
        "seed": int(base_seed) + seed_offset,
        "seed_offset": seed_offset,
        "schedule_sha256": _sha256_json(list(schedule)),
        "override_steps": int(sum(1 for v in schedule if v is not None)),
        "start_time_s": start_time_s,
        "end_time_s": start_time_s + steps * COMMUNICATION_INTERVAL_S,
        "steps": steps,
        "init_warmup_seconds": round(init_warmup_s, 6),
        "episode_steps_seconds": round(episode_steps_s, 6),
        "episode_total_seconds": round(init_warmup_s + episode_steps_s, 6),
        "mean_step_seconds": round(episode_steps_s / steps, 6),
        "warmup_fmi_status": int(warmup_status) if warmup_status is not None else None,
        "warmup_fmi_status_label": fmi_status_label(warmup_status) if warmup_status is not None else None,
        "warmup_fmi_ok": warmup_is_ok,
        "warmup_fmi_warning": warmup_is_warning,
        "step_fmi_status_counts": {str(k): v for k, v in sorted(status_counts.items())},
        "fmi2_ok_steps": ok_steps,
        "fmi2_warning_steps": warning_steps,
        "fmi2_error_or_other_steps": error_steps,
        "has_fmi_warnings": has_warnings,
        "all_fmi_ok": all_ok,
        "observation_file": f"observations/{obs_path.name}",
        "observation_sha256": sha256_file(obs_path),
        "observation_bytes": obs_path.stat().st_size,
        "evaluator_file": f"evaluator/{eval_path.name}",
        "evaluator_sha256": sha256_file(eval_path),
        "evaluator_bytes": eval_path.stat().st_size,
    }
    return meta, obs_rows


def _interval_overlap_metrics(range_a: Sequence[float], range_b: Sequence[float]) -> dict[str, float]:
    lo_a, hi_a = float(range_a[0]), float(range_a[1])
    lo_b, hi_b = float(range_b[0]), float(range_b[1])
    overlap = max(0.0, min(hi_a, hi_b) - max(lo_a, lo_b))
    union = max(hi_a, hi_b) - min(lo_a, lo_b)
    return {
        "overlap_width": float(overlap),
        "iou": float(overlap / union) if union > 0.0 else (1.0 if overlap == 0.0 and lo_a == lo_b else 0.0),
        "is_disjoint": overlap == 0.0,
    }


def compute_support_diagnostics(
    obs_by_episode: Mapping[str, Sequence[Mapping[str, Any]]],
    episode_meta: Sequence[Mapping[str, Any]],
    source_windows: Mapping[str, Mapping[str, Any]],
    minimum_independent_per_group: int = CALIBRATION_MIN_EPISODES,
) -> dict[str, Any]:
    """Compute quantitative development-data support diagnostics from observations ONLY.

    Repeated seeds over the same source_window_id are explicitly grouped and NEVER
    counted as independent source windows.
    """
    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    for m in episode_meta:
        eid = str(m["episode_id"])
        if eid in seen_ids:
            dup_ids.append(eid)
        seen_ids.add(eid)

    by_window_episodes: dict[str, list[str]] = {}
    window_intervals: dict[str, tuple[float, float]] = {}
    flow_by_window: dict[str, list[float]] = {}
    action_counts_global: Counter[str] = Counter()
    missing_counts: Counter[str] = Counter()
    temp_ranges: dict[str, list[float]] = {t: [] for t in (PRIMARY_TARGET, SECONDARY_TARGET, CONTROL_TARGET)}
    provisional_above_30c: dict[str, int] = {t: 0 for t in (PRIMARY_TARGET, SECONDARY_TARGET, CONTROL_TARGET)}
    regime_counts: Counter[str] = Counter()
    action_rep_by_window: dict[str, dict[str, int]] = {}

    for m in episode_meta:
        eid = str(m["episode_id"])
        wid = str(m["source_window_id"])
        by_window_episodes.setdefault(wid, []).append(eid)
        rows = obs_by_episode[eid]
        if rows:
            t_start = float(rows[0]["action_time_s"])
            t_end = float(rows[-1]["obs_time_s"])
            window_intervals[wid] = (t_start, t_end)
        win_info = source_windows.get(wid, {})
        pat = str(win_info.get("chiller_pattern", "unknown"))
        regime_counts[pat] += 1

        w_actions = action_rep_by_window.setdefault(wid, {"285.95": 0, "286.15": 0, "other": 0})
        for r in rows:
            for ch in (*CLEAN_OUTPUT_VARS, *DISTURBANCE_VARS):
                v = r.get(ch)
                if v is None or not math.isfinite(float(v)):
                    missing_counts[ch] += 1
            flow_by_window.setdefault(wid, []).append(float(r["VolumeFlowRate_cw"]))
            sp = float(r["Tchws_set_CHI_applied"])
            if math.isclose(sp, SETPOINT_LOW_K, abs_tol=1e-6):
                bucket = "285.95"
            elif math.isclose(sp, SETPOINT_HIGH_K, abs_tol=1e-6):
                bucket = "286.15"
            else:
                bucket = "other"
            action_counts_global[bucket] += 1
            w_actions[bucket] += 1
            for t in (PRIMARY_TARGET, SECONDARY_TARGET, CONTROL_TARGET):
                tv = float(r[t])
                if math.isfinite(tv):
                    temp_ranges[t].append(tv)
                    if tv > PROVISIONAL_UPPER_K:
                        provisional_above_30c[t] += 1

    flow_stats_by_window: dict[str, dict[str, float]] = {}
    for wid, vals in sorted(flow_by_window.items()):
        arr = np.asarray(vals, dtype=float)
        flow_stats_by_window[wid] = {
            "min": float(np.min(arr)),
            "q05": float(np.quantile(arr, 0.05)),
            "q50": float(np.quantile(arr, 0.50)),
            "q95": float(np.quantile(arr, 0.95)),
            "max": float(np.max(arr)),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
        }

    window_ids = sorted(flow_stats_by_window.keys())
    pairwise_flow_overlap: list[dict[str, Any]] = []
    disjoint_pairs = 0
    for i in range(len(window_ids)):
        for j in range(i + 1, len(window_ids)):
            wa, wb = window_ids[i], window_ids[j]
            ov = _interval_overlap_metrics(
                [flow_stats_by_window[wa]["min"], flow_stats_by_window[wa]["max"]],
                [flow_stats_by_window[wb]["min"], flow_stats_by_window[wb]["max"]],
            )
            if ov["is_disjoint"]:
                disjoint_pairs += 1
            pairwise_flow_overlap.append({"window_a": wa, "window_b": wb, **ov})

    overlaps = detect_overlapping_windows([(w, iv[0], iv[1]) for w, iv in window_intervals.items()])
    temp_summary = {
        t: (
            {
                "min_k": float(np.min(vals)),
                "max_k": float(np.max(vals)),
                "mean_k": float(np.mean(vals)),
                "std_k": float(np.std(vals)),
                "provisional_above_30c_steps": provisional_above_30c[t],
            }
            if vals
            else None
        )
        for t, vals in temp_ranges.items()
    }

    independent_windows_count = len(by_window_episodes)
    windows_with_both_candidates = sum(
        1 for counts in action_rep_by_window.values() if counts["285.95"] > 0 and counts["286.15"] > 0
    )
    shortfall_clean = max(0, minimum_independent_per_group - windows_with_both_candidates)

    return {
        "total_episodes": len(episode_meta),
        "independent_source_window_count": independent_windows_count,
        "repeated_seed_episodes": len(episode_meta) - independent_windows_count,
        "episodes_grouped_by_source_window": by_window_episodes,
        "duplicate_episode_ids": dup_ids,
        "overlapping_source_windows": overlaps,
        "missing_or_nonfinite_observations": dict(missing_counts),
        "action_sample_counts": dict(sorted(action_counts_global.items())),
        "candidate_action_representation_by_window": action_rep_by_window,
        "windows_with_both_candidates": windows_with_both_candidates,
        "operating_regime_episode_counts": dict(sorted(regime_counts.items())),
        "flow_distributions_by_window_m3s": flow_stats_by_window,
        "pairwise_flow_overlap": pairwise_flow_overlap,
        "disjoint_flow_window_pairs": disjoint_pairs,
        "range_overlap_implies_multivariate_support": False,
        "head_required_is_correlated_proxy": True,
        "temperature_ranges": temp_summary,
        "provisional_threshold_note": (
            f"30.0 C ({PROVISIONAL_UPPER_K} K) counts are exploratory sensitivity diagnostics only; "
            "NOT used to filter trajectories or declare plant safety."
        ),
        "calibration_feasibility": {
            "coverage": CALIBRATION_COVERAGE,
            "minimum_independent_episodes_per_group": minimum_independent_per_group,
            "available_independent_clean_windows_in_run": windows_with_both_candidates,
            "available_independent_degraded_windows_in_run": 0,
            "clean_group_shortfall": shortfall_clean,
            "degraded_group_shortfall": minimum_independent_per_group,
            "achievable_from_current_run": shortfall_clean == 0 and False,
        },
        "final_splits_assigned": False,
    }


def _overlaps_any_interval(
    w_start: float,
    w_end: float,
    intervals: Sequence[tuple[str, float, float]],
) -> bool:
    return any(w_start < b and w_end > a for _, a, b in intervals)


def scan_candidate_source_windows(
    alpha_dir: Path,
    steps: int = 288,
    min_each_candidate: int = 19,
    head_band_m: tuple[float, float] = (15.35, 16.15),
    protected_windows: Mapping[str, Mapping[str, Any]] | None = None,
    minimum_independent_per_group: int = CALIBRATION_MIN_EPISODES,
) -> dict[str, Any]:
    """Scan Initialization_actions.csv for disjoint candidate windows.

    Classifies constant single-active-chiller (1 bit on), constant multi-active-chiller
    (>=2 bits on), and all constant nonzero-pattern windows using actual active-bit
    counts. Excludes historical_reference and fresh_reserved windows using warm-up-
    inclusive interval intersection [start - 300 s, end). Never inspects forecast
    errors, common-action outcomes, or the exploratory 30 C threshold.
    """
    actions_csv = alpha_dir / "Resources" / "Initialization_actions.csv"
    if not actions_csv.is_file():
        raise FileNotFoundError(f"Missing {actions_csv}")

    step_s = COMMUNICATION_INTERVAL_S
    hist_ivs: list[tuple[str, float, float]] = []
    res_ivs: list[tuple[str, float, float]] = []
    if protected_windows is not None:
        for wid, win in protected_windows.items():
            tag = str(win.get("provenance_tag", ""))
            ws = float(win["start_time_s"])
            w_steps = int(win.get("steps", steps))
            we = ws + w_steps * step_s
            iv = (str(wid), ws - step_s, we)
            if tag == "historical_reference":
                hist_ivs.append(iv)
            elif tag == "fresh_reserved":
                res_ivs.append(iv)
    else:
        for idx, t0 in enumerate(sorted(HISTORICAL_START_TIMES_S)):
            hist_ivs.append((f"historical_{idx}", t0 - step_s, t0 + steps * step_s))

    rows_time: list[float] = []
    rows_pat: list[str] = []
    rows_sp: list[float] = []
    rows_head: list[float] = []

    with actions_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            rows_time.append(float(raw["time"]))
            rows_pat.append("".join(str(int(round(float(raw[c])))) for c in CHILLER_BOOL_VARS))
            rows_sp.append(round(float(raw[SETPOINT_VAR]), 2))
            rows_head.append(float(raw[HEAD_REQUIRED_VAR]))

    start_idx = next(
        (i for i, t in enumerate(rows_time) if math.isclose(t % 86400.0, DAY_ALIGN_OFFSET_S, abs_tol=1e-6)),
        None,
    )
    if start_idx is None:
        raise ValueError(f"Could not find timestamp aligned to {DAY_ALIGN_OFFSET_S}s mod 86400")

    def _new_bucket() -> dict[str, Any]:
        return {
            "total": 0,
            "excluded_historical_warmup": 0,
            "excluded_reserved_warmup": 0,
            "eligible_dev": 0,
            "eligible_dev_in_head_band": 0,
            "eligible_dev_both_candidates": 0,
            "eligible_dev_min_each_candidate": 0,
            "eligible_dev_in_band_and_min_each": 0,
            "unique_days_eligible": set(),
            "chiller_pattern_counts_eligible": Counter(),
        }

    single = _new_bucket()
    multi = _new_bucket()
    all_const = _new_bucket()

    total_windows = 0
    mech_windows = 0
    both_sp_any_pat = 0
    candidate_windows_in_band: list[dict[str, Any]] = []

    for i0 in range(max(1, start_idx), len(rows_time) - steps + 1, steps):
        total_windows += 1
        pats = rows_pat[i0 : i0 + steps]
        if any(p == "000000" for p in pats):
            continue
        mech_windows += 1
        sps = rows_sp[i0 : i0 + steps]
        c_lo = sum(1 for v in sps if v == SETPOINT_LOW_K)
        c_hi = sum(1 for v in sps if v == SETPOINT_HIGH_K)
        has_both = c_lo > 0 and c_hi > 0
        if has_both:
            both_sp_any_pat += 1

        uniq_pats = set(pats)
        if len(uniq_pats) != 1:
            continue

        pat = next(iter(uniq_pats))
        active_bits = pat.count("1")
        if active_bits == 0:
            continue

        t0 = rows_time[i0]
        t1 = t0 + steps * step_s
        w0 = t0 - step_s
        is_hist = _overlaps_any_interval(w0, t1, hist_ivs)
        is_res = _overlaps_any_interval(w0, t1, res_ivs)
        is_dev = (not is_hist) and (not is_res)

        heads = rows_head[i0 : i0 + steps]
        h_min, h_max = min(heads), max(heads)
        in_band = (h_min >= head_band_m[0]) and (h_max <= head_band_m[1])
        is_min_each = (c_lo >= min_each_candidate) and (c_hi >= min_each_candidate)
        day_idx = int((t0 - DAY_ALIGN_OFFSET_S) // 86400.0)

        target_buckets = (all_const, single) if active_bits == 1 else (all_const, multi)
        for bucket in target_buckets:
            bucket["total"] += 1
            if is_hist:
                bucket["excluded_historical_warmup"] += 1
            if is_res:
                bucket["excluded_reserved_warmup"] += 1
            if is_dev:
                bucket["eligible_dev"] += 1
                bucket["unique_days_eligible"].add(day_idx)
                bucket["chiller_pattern_counts_eligible"][pat] += 1
                if in_band:
                    bucket["eligible_dev_in_head_band"] += 1
                if has_both:
                    bucket["eligible_dev_both_candidates"] += 1
                if is_min_each:
                    bucket["eligible_dev_min_each_candidate"] += 1
                if in_band and is_min_each:
                    bucket["eligible_dev_in_band_and_min_each"] += 1

        if is_dev and active_bits == 1 and in_band:
            candidate_windows_in_band.append(
                {
                    "start_time_s": t0,
                    "day_index": day_idx,
                    "chiller_pattern": pat,
                    "active_chiller_count": active_bits,
                    "count_285_95_k": c_lo,
                    "count_286_15_k": c_hi,
                    "head_required_range_m": [round(h_min, 4), round(h_max, 4)],
                }
            )

    def _finalize(bucket: dict[str, Any]) -> dict[str, Any]:
        return {
            "total": bucket["total"],
            "excluded_historical_warmup": bucket["excluded_historical_warmup"],
            "excluded_reserved_warmup": bucket["excluded_reserved_warmup"],
            "eligible_dev": bucket["eligible_dev"],
            "unique_days_eligible": len(bucket["unique_days_eligible"]),
            "eligible_dev_in_head_band": bucket["eligible_dev_in_head_band"],
            "eligible_dev_both_candidates": bucket["eligible_dev_both_candidates"],
            "eligible_dev_min_each_candidate": bucket["eligible_dev_min_each_candidate"],
            "eligible_dev_in_band_and_min_each": bucket["eligible_dev_in_band_and_min_each"],
            "chiller_pattern_counts_eligible": dict(sorted(bucket["chiller_pattern_counts_eligible"].items())),
        }

    s_out = _finalize(single)
    m_out = _finalize(multi)
    a_out = _finalize(all_const)
    natural_single_ok = s_out["eligible_dev_min_each_candidate"] >= minimum_independent_per_group
    band_single_ok = s_out["eligible_dev_in_head_band"] >= minimum_independent_per_group
    override_single_ok = s_out["eligible_dev"] >= minimum_independent_per_group

    return {
        "alignment_offset_s_mod_86400": DAY_ALIGN_OFFSET_S,
        "window_steps": steps,
        "min_each_candidate": min_each_candidate,
        "head_band_m": list(head_band_m),
        "protected_historical_count": len(hist_ivs),
        "protected_reserved_count": len(res_ivs),
        "total_disjoint_windows": total_windows,
        "all_step_mechanical_cooling_windows": mech_windows,
        "both_candidates_any_active_pattern": both_sp_any_pat,
        "constant_single_active_chiller": s_out,
        "constant_multi_active_chiller": m_out,
        "all_constant_nonzero_patterns": a_out,
        "calibration_contract_min_per_group": minimum_independent_per_group,
        "candidate_count_assessment": {
            "note": (
                "Candidate source-window counts are NOT verified independent calibration episodes; "
                "temporal/weather dependence and degraded-group protocols still require review."
            ),
            "natural_single_chiller_min_each_meets_minimum": natural_single_ok,
            "single_chiller_head_band_meets_minimum": band_single_ok,
            "unrestricted_single_chiller_override_pool_meets_minimum": override_single_ok,
            "shortfall_natural_single_min_each": max(
                0, minimum_independent_per_group - s_out["eligible_dev_min_each_candidate"]
            ),
            "shortfall_single_head_band": max(
                0, minimum_independent_per_group - s_out["eligible_dev_in_head_band"]
            ),
        },
        "eligible_single_chiller_windows_in_band": candidate_windows_in_band,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="C04 deterministic action-varied trajectory generation and support diagnostics."
    )
    parser.add_argument(
        "--alpha",
        type=Path,
        default=None,
        help="Path to local pinned AlphaDataCenterCooling repository (upstream/alpha).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_EPISODE_MANIFEST,
        help=f"Path to episode manifest YAML (default: {DEFAULT_EPISODE_MANIFEST}).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory for observations/, evaluator/, and reports (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Validate manifest, resource checksums (if --alpha given), and source windows without running FMU.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate and validate deterministic schedules and overlap checks without running FMU or writing CSVs.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run the full pipeline using SyntheticPlantAdapter (no Alpha FMU required; software validation only).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base deterministic PRNG seed combined with per-episode seed_offset (default: 42).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing episode CSVs in --out.",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Optional cap on number of episodes to execute from the manifest.",
    )
    parser.add_argument(
        "--alpha-resources",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help=f"Path to pinned alpha_resources.json manifest (default: {DEFAULT_MANIFEST_PATH}).",
    )
    parser.add_argument(
        "--authorize-alpha-dev",
        action="store_true",
        help="Explicitly acknowledge Gate A is BLOCKED and upstream permission is UNCONFIRMED before running real Alpha FMU dev generation.",
    )
    parser.add_argument(
        "--episode-id",
        type=str,
        default=None,
        help="Run exactly one existing manifest episode in isolation without changing its schedule, seed offset, or source window.",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Existing checkpoint run directory whose verified completed episodes will be reused into a fresh --out directory.",
    )
    parser.add_argument(
        "--continue-on-episode-error",
        action="store_true",
        help="Record failed episodes, dispose of the affected adapter, and continue with remaining episodes on fresh instances.",
    )
    parser.add_argument(
        "--progress-every-steps",
        type=int,
        default=48,
        help="Emit flushed step progress every N measured steps (0 to disable; default: 48).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = load_episode_manifest(args.manifest)
    validated = validate_episode_manifest(manifest)
    source_windows = validated["source_windows"]
    episodes = validated["episodes"]
    if args.episode_id is not None:
        matched = [e for e in episodes if e["episode_id"] == args.episode_id]
        if not matched:
            print(
                f"ERROR: --episode-id {args.episode_id!r} not found in manifest {args.manifest}.",
                file=sys.stderr,
            )
            return 2
        episodes = matched
    if args.max_episodes is not None:
        if int(args.max_episodes) <= 0:
            print(
                f"ERROR: --max-episodes must be a positive integer, got {args.max_episodes}.",
                file=sys.stderr,
            )
            return 2
        episodes = episodes[: int(args.max_episodes)]
    if args.resume_from is not None and args.resume_from.resolve() == args.out.resolve():
        print(
            "ERROR: --out must be a fresh directory distinct from --resume-from to preserve existing evidence.",
            file=sys.stderr,
        )
        return 2
    candidates_k = validated["candidates_k"]
    warmup_guard = int(manifest.get("simulation", {}).get("seeded_schedule", {}).get("warmup_guard_steps", 3))

    if args.preflight:
        report: dict[str, Any] = {
            "mode": "preflight",
            "manifest": str(args.manifest),
            "manifest_sha256": sha256_file(args.manifest),
            "gate_a_status": manifest.get("gate_a_status", "BLOCKED"),
            "upstream_permission": manifest.get("upstream_permission", "UNCONFIRMED"),
            "source_window_count": len(source_windows),
            "planned_episode_count": len(episodes),
            "independent_planned_source_windows": len({e["source_window_id"] for e in episodes}),
            "warmup_overlaps_in_manifest": len(validated["warmup_overlaps"]),
            "final_splits_assigned": False,
        }
        if args.alpha is not None and not args.synthetic:
            alpha_manifest = verify_resource_hashes(args.alpha, args.alpha_resources)
            report["alpha_revision"] = alpha_manifest["source_revision"]
            report["alpha_hashes_verified"] = len(alpha_manifest.get("required_inputs", {}))
            report["source_window_scan"] = scan_candidate_source_windows(
                args.alpha,
                protected_windows=source_windows,
            )
        print(json.dumps(report, indent=2))
        return 0

    schedules: dict[str, list[float | None]] = {}
    for ep in episodes:
        schedules[ep["episode_id"]] = generate_action_schedule(
            ep,
            base_seed=args.seed,
            candidates_k=candidates_k,
            warmup_guard_steps=warmup_guard,
        )

    if args.dry_run:
        schedule_summaries = []
        for ep in episodes:
            eid = ep["episode_id"]
            sched = schedules[eid]
            c_lo = sum(1 for v in sched if v == SETPOINT_LOW_K)
            c_hi = sum(1 for v in sched if v == SETPOINT_HIGH_K)
            schedule_summaries.append(
                {
                    "episode_id": eid,
                    "source_window_id": ep["source_window_id"],
                    "schedule_mode": ep["schedule_mode"],
                    "seed": int(args.seed) + int(ep.get("seed_offset", 0)),
                    "steps": int(ep["steps"]),
                    "override_steps": c_lo + c_hi,
                    "override_285_95_k": c_lo,
                    "override_286_15_k": c_hi,
                    "schedule_sha256": _sha256_json(sched),
                }
            )
        dry_report = {
            "mode": "dry_run",
            "manifest": str(args.manifest),
            "manifest_sha256": sha256_file(args.manifest),
            "seed": args.seed,
            "gate_a_status": manifest.get("gate_a_status", "BLOCKED"),
            "upstream_permission": manifest.get("upstream_permission", "UNCONFIRMED"),
            "total_episodes": len(episodes),
            "independent_source_windows": len({e["source_window_id"] for e in episodes}),
            "repeated_seed_episodes": len(episodes) - len({e["source_window_id"] for e in episodes}),
            "schedules": schedule_summaries,
            "final_splits_assigned": False,
        }
        print(json.dumps(dry_report, indent=2))
        return 0

    if not args.synthetic:
        if args.alpha is None:
            print("ERROR: Either --synthetic or --alpha <path> is required to execute generation.", file=sys.stderr)
            return 2
        if not args.authorize_alpha_dev:
            print(
                "REFUSED: Real Alpha FMU execution requires explicit --authorize-alpha-dev because "
                f"gate_a_status={manifest.get('gate_a_status')} and "
                f"upstream_permission={manifest.get('upstream_permission')}. "
                "Use --preflight, --dry-run, or --synthetic for local validation.",
                file=sys.stderr,
            )
            return 2

    args.out.mkdir(parents=True, exist_ok=True)
    t0_total = time.perf_counter()
    episode_meta: list[dict[str, Any]] = []
    failed_episodes: list[dict[str, Any]] = []
    obs_by_episode: dict[str, list[dict[str, Any]]] = {}
    run_status = "COMPLETED"
    failure_detail: dict[str, Any] | None = None
    reused_count = 0
    executed_count = 0
    executed_wall_s = 0.0

    alpha_revision = manifest.get("alpha_revision", "synthetic")
    input_manifest_sha256 = sha256_file(args.alpha_resources) if args.alpha_resources.is_file() else None
    ep_manifest_sha256 = sha256_file(args.manifest)
    runtime_path = args.out / "runtime.json"
    diagnostics_path = args.out / "support_diagnostics.json"

    def _write_progress_runtime(status_value: str, fail_info: dict[str, Any] | None) -> None:
        batch_all_ok = bool(episode_meta) and not failed_episodes and all(m["all_fmi_ok"] for m in episode_meta)
        batch_has_warn = any(m.get("has_fmi_warnings", False) for m in episode_meta)
        batch_warn_steps = sum(int(m.get("fmi2_warning_steps", 0)) for m in episode_meta)
        pending_ids = [
            e["episode_id"]
            for e in episodes
            if e["episode_id"] not in {m["episode_id"] for m in episode_meta}
            and e["episode_id"] not in {f["episode_id"] for f in failed_episodes}
        ]
        payload: dict[str, Any] = {
            "checkpoint": "C04",
            "execution_mode": "synthetic" if args.synthetic else "alpha_fmu",
            "evidence_tier": "synthetic_software_validation" if args.synthetic else "exploratory_dev_data",
            "status": status_value,
            "failure": fail_info,
            "resume_from": str(args.resume_from) if args.resume_from is not None else None,
            "batch_all_fmi_ok": batch_all_ok,
            "batch_has_fmi_warnings": batch_has_warn,
            "batch_total_warning_steps": batch_warn_steps,
            "gate_a_status": manifest.get("gate_a_status", "BLOCKED"),
            "upstream_permission": manifest.get("upstream_permission", "UNCONFIRMED"),
            "alpha_revision": alpha_revision,
            "alpha_resources_manifest_sha256": input_manifest_sha256,
            "episode_manifest": str(args.manifest),
            "episode_manifest_sha256": ep_manifest_sha256,
            "seed": args.seed,
            "communication_interval_s": COMMUNICATION_INTERVAL_S,
            "total_wall_clock_seconds": round(time.perf_counter() - t0_total, 6),
            "completed_episodes": len(episode_meta),
            "reused_episodes": reused_count,
            "failed_episode_count": len(failed_episodes),
            "pending_episode_count": len(pending_ids),
            "planned_episodes": len(episodes),
            "failed_episodes": failed_episodes,
            "pending_episodes": pending_ids,
            "scientific_failure_summary": _compute_scientific_failure_summary(
                episode_meta, failed_episodes, source_windows
            ),
            "episodes": episode_meta,
        }
        if fail_info is not None and not args.overwrite and status_value in ("FAILED", "PARTIAL") and runtime_path.exists() and not episode_meta:
            _atomic_write_text(args.out / "last_failed_retry.json", json.dumps(payload, indent=2, allow_nan=False) + "\n")
        else:
            _atomic_write_text(runtime_path, json.dumps(payload, indent=2, allow_nan=False) + "\n")

    verified_checkpoint: dict[str, dict[str, Any]] = {}
    if not args.synthetic:
        try:
            alpha_manifest = verify_resource_hashes(args.alpha, args.alpha_resources)
            alpha_revision = alpha_manifest["source_revision"]
        except Exception as exc:
            print(f"ERROR: Alpha verification failed: {exc}", file=sys.stderr)
            return 1

    if args.resume_from is not None:
        try:
            expected_mode = "synthetic" if args.synthetic else "alpha_fmu"
            ep_spec_map = {e["episode_id"]: e for e in episodes}
            sched_hash_map = {eid: _sha256_json(s) for eid, s in schedules.items()}
            verified_checkpoint = _validate_and_load_checkpoint(
                args.resume_from,
                manifest_sha256=ep_manifest_sha256,
                seed=args.seed,
                expected_execution_mode=expected_mode,
                alpha_revision=None if args.synthetic else alpha_revision,
                alpha_resources_manifest_sha256=None if args.synthetic else input_manifest_sha256,
                expected_episode_specs=ep_spec_map,
                expected_schedule_hashes=sched_hash_map,
            )
        except Exception as exc:
            print(f"ERROR: Checkpoint validation failed: {exc}", file=sys.stderr)
            return 1

    total_planned = len(episodes)
    try:
        for idx, ep in enumerate(episodes, start=1):
            eid = ep["episode_id"]
            wid = ep["source_window_id"]
            win = source_windows[wid]
            start_s = float(win["start_time_s"])
            steps = int(ep["steps"])

            if eid in verified_checkpoint:
                reused_meta, obs_rows = _copy_reused_episode(
                    verified_checkpoint[eid], args.resume_from, args.out, overwrite=args.overwrite
                )
                episode_meta.append(reused_meta)
                obs_by_episode[eid] = obs_rows
                reused_count += 1
                pct = 100.0 * (len(episode_meta) + len(failed_episodes)) / max(1, total_planned)
                print(
                    f"[{idx:03d}/{total_planned:03d}] {eid} (REUSED) "
                    f"Completed={len(episode_meta)} | Reused={reused_count} | Failed={len(failed_episodes)} | "
                    f"Pct={pct:.1f}%",
                    flush=True,
                )
                _write_progress_runtime("IN_PROGRESS", None)
                continue

            elapsed_s = time.perf_counter() - t0_total
            remaining_to_run = max(0, total_planned - (len(episode_meta) + len(failed_episodes)))
            if executed_count > 0:
                eta_s = (executed_wall_s / executed_count) * remaining_to_run
                eta_str = _format_duration_hhmmss(eta_s)
            else:
                eta_str = "estimating"
            pct = 100.0 * (len(episode_meta) + len(failed_episodes)) / max(1, total_planned)
            print(
                f"[{idx:03d}/{total_planned:03d}] {eid}\n"
                f"Completed={len(episode_meta)} | Reused={reused_count} | Failed={len(failed_episodes)} | "
                f"Pct={pct:.1f}% | Elapsed={_format_duration_hhmmss(elapsed_s)} | ETA={eta_str}",
                flush=True,
            )

            ep_t0 = time.perf_counter()
            try:
                if args.synthetic:
                    head_range = win.get("head_required_range_m", [15.65, 15.85])
                    win_seed = int(args.seed) + int(round(start_s / COMMUNICATION_INTERVAL_S)) % 10000
                    actions, dists = _build_synthetic_inputs(start_s, steps, win_seed, head_range)
                    _verify_window_actions(actions, start_s, steps)
                    with SyntheticPlantAdapter(actions_by_time=actions, disturbances_by_time=dists) as adapter:
                        meta, obs_rows = run_episode(
                            adapter=adapter,
                            episode_spec=ep,
                            source_window=win,
                            actions=actions,
                            schedule=schedules[eid],
                            base_seed=args.seed,
                            out_dir=args.out,
                            overwrite=args.overwrite,
                            progress_every_steps=args.progress_every_steps,
                        )
                else:
                    ts = [start_s - COMMUNICATION_INTERVAL_S] + [
                        start_s + i * COMMUNICATION_INTERVAL_S for i in range(steps)
                    ]
                    actions, _ = load_recorded_window(args.alpha, ts)
                    _verify_window_actions(actions, start_s, steps)
                    # Fresh FMU instance per episode so any failure is strictly disposed.
                    with AlphaFMUAdapter(
                        alpha_dir=args.alpha,
                        manifest_path=args.alpha_resources,
                        step_size=COMMUNICATION_INTERVAL_S,
                    ) as adapter:
                        meta, obs_rows = run_episode(
                            adapter=adapter,
                            episode_spec=ep,
                            source_window=win,
                            actions=actions,
                            schedule=schedules[eid],
                            base_seed=args.seed,
                            out_dir=args.out,
                            overwrite=args.overwrite,
                            progress_every_steps=args.progress_every_steps,
                        )
                ep_elapsed = time.perf_counter() - ep_t0
                executed_count += 1
                executed_wall_s += ep_elapsed
                episode_meta.append(meta)
                obs_by_episode[eid] = obs_rows
                print(
                    f"    done status={'OK' if meta['all_fmi_ok'] else 'WARN'} "
                    f"runtime={ep_elapsed:.2f}s",
                    flush=True,
                )
                _write_progress_runtime("IN_PROGRESS", None)
            except Exception as exc:
                ep_elapsed = time.perf_counter() - ep_t0
                diag = (
                    exc.diagnostics
                    if isinstance(exc, EpisodeExecutionError)
                    else {
                        "episode_id": eid,
                        "source_window_id": wid,
                        "schedule_mode": ep["schedule_mode"],
                        "seed": int(args.seed) + int(ep.get("seed_offset", 0)),
                        "exception_type": type(exc).__name__,
                        "exception_message": str(exc),
                    }
                )
                failed_episodes.append(diag)
                print(f"    FAILED ({ep_elapsed:.2f}s): {type(exc).__name__}: {exc}", flush=True)
                if not args.continue_on_episode_error:
                    failure_detail = {"type": type(exc).__name__, "message": str(exc)}
                    run_status = "PARTIAL" if episode_meta else "FAILED"
                    break
                _write_progress_runtime("IN_PROGRESS", None)
    except Exception as exc:
        run_status = "PARTIAL" if episode_meta else "FAILED"
        failure_detail = {"type": type(exc).__name__, "message": str(exc)}

    total_wall_s = time.perf_counter() - t0_total
    diagnostics = (
        compute_support_diagnostics(obs_by_episode, episode_meta, source_windows)
        if episode_meta
        else None
    )

    batch_all_fmi_ok = bool(episode_meta) and not failed_episodes and all(m["all_fmi_ok"] for m in episode_meta)
    batch_has_fmi_warnings = any(m.get("has_fmi_warnings", False) for m in episode_meta)
    batch_total_warning_steps = sum(int(m.get("fmi2_warning_steps", 0)) for m in episode_meta)
    if failed_episodes:
        run_status = "PARTIAL" if episode_meta else "FAILED"
        if failure_detail is None:
            failure_detail = {
                "type": "EpisodeFailures",
                "message": f"{len(failed_episodes)} episode(s) failed during execution.",
            }
    elif failure_detail is None and batch_has_fmi_warnings:
        run_status = "COMPLETED_WITH_WARNINGS"

    _write_progress_runtime(run_status, failure_detail)
    if diagnostics is not None and not (failure_detail is not None and not args.overwrite and not episode_meta):
        _atomic_write_text(
            diagnostics_path,
            json.dumps(diagnostics, indent=2, allow_nan=False) + "\n",
        )

    if failure_detail is not None or failed_episodes:
        print(
            f"ERROR ({run_status}): completed={len(episode_meta)}/{total_planned}, "
            f"reused={reused_count}, failed={len(failed_episodes)}",
            file=sys.stderr,
            flush=True,
        )
        return 1

    print(
        f"Completed {len(episode_meta)}/{total_planned} episodes "
        f"(reused={reused_count}, {'synthetic' if args.synthetic else 'alpha_fmu'}) "
        f"in {total_wall_s:.3f}s -> {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
