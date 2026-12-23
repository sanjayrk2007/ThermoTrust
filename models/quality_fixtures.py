"""Checkpoint C06 — Development-only synthetic observation-quality fixtures & leakage guards.

Applies deterministic, documented sensor-quality transformations strictly to
COPIED observation DataFrames (`runtime_obs_frame`), leaving:
1. Immutable clean reference observations (`clean_reference_frame`) untouched.
2. Transformed runtime observations (`runtime_obs_frame`) with ONLY permitted
   sensor/control columns + optional observable `<sensor>_valid` flags.
3. Private evaluator-only fixture metadata (`private_fixture_metadata`) stored
   strictly out-of-band from runtime predictors and policies.

Also provides `build_leakage_safe_episode()` around `models/features.py` so
forecasting inputs `x` come from transformed runtime observations while ground-
truth targets `y` come exclusively from the immutable clean reference frame.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from experiments import c05_split
from experiments.generate import OBSERVATION_FIELDS, _build_synthetic_inputs, generate_action_schedule
from models.features import COMMAND, SENSOR_CHANNELS, SUBSETS, TARGETS, Episode, histories, validate_clock
from plant.adapter import COMMUNICATION_INTERVAL_S

FIXTURE_VERSION = "1.0"
INTERVAL_CONVENTION = "half_open_0_based_[start_step, end_step)"
ALLOWED_DEV_SPLITS: tuple[str, ...] = ("train", "tune")
PROTECTED_SPLITS: tuple[str, ...] = ("calibration", "fresh_reserved", "historical_reference")

ALLOWED_TRANSFORMATION_TYPES: tuple[str, ...] = (
    "clean",
    "missing_observation",
    "invalid_quality_flag",
    "constant_offset",
    "gradual_drift",
    "frozen_stale",
    "isolated_spike",
    "increased_noise",
)

RELIABILITY_ROLES: tuple[str, ...] = (
    "clean",
    "benign_ambient_quality",
    "unreliable_single_sensor",
)

SENSOR_UNITS: dict[str, str] = {
    "Tchw_supply": "K",
    "Tcw_supply": "K",
    "Tcw_returnPipe": "K",
    "VolumeFlowRate_cw": "m3/s",
    "Twb_outside": "K",
    "Mchw": "kg/s",
    "Tchw_r": "K",
}

NON_CORRUPTIBLE_COLUMNS: tuple[str, ...] = (
    "step_idx",
    "action_time_s",
    "obs_time_s",
    "Tchws_set_CHI_commanded",
    "Tchws_set_CHI_applied",
    "Tchws_set_CHI_recorded",
    "Head_required",
    "setpoint_override",
    "schedule_mode",
    "source_window_id",
)

PRIVATE_METADATA_KEYS: tuple[str, ...] = (
    "fixture_id",
    "fixture_version",
    "source_episode_id",
    "source_window_id",
    "split",
    "schedule_mode",
    "reliability_role",
    "affected_sensor",
    "transformation_type",
    "start_step",
    "end_step",
    "interval_convention",
    "magnitude",
    "dropout_rate",
    "units",
    "seed",
    "development_only",
    "observable_quality_flag_behavior",
    "clean_reference_sha256",
    "generated_observation_sha256",
    "private_label_location",
)


class FixtureValidationError(ValueError):
    """Raised when a fixture specification, split assignment, or frame violates rules."""


@dataclass(frozen=True)
class QualityFixtureSpec:
    """Validated specification of one synthetic observation-quality fixture."""

    fixture_id: str
    fixture_version: str
    source_episode_id: str
    source_window_id: str
    split: str
    schedule_mode: str
    reliability_role: Literal["clean", "benign_ambient_quality", "unreliable_single_sensor"]
    affected_sensor: str | None
    transformation_type: str
    start_step: int
    end_step: int
    magnitude: float
    units: str
    seed: int
    dropout_rate: float = 1.0
    observable_quality_flag_behavior: str = "all_valid_1"
    development_only: bool = True
    rationale: str = ""
    steps_total: int = 288
    private_label_location: str = ""


def hash_dataframe_canonical(df: pd.DataFrame) -> str:
    """Deterministic cross-platform SHA-256 over a DataFrame's columns and values."""
    csv_bytes = df.to_csv(index=False, lineterminator="\n", na_rep="NaN").encode("utf-8")
    return hashlib.sha256(csv_bytes).hexdigest()


def _deterministic_seed(fixture_id: str, source_episode_id: str, seed: int) -> int:
    """Derive a reproducible 64-bit integer seed without Python's salted hash()."""
    payload = f"{FIXTURE_VERSION}|{fixture_id}|{source_episode_id}|{int(seed)}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big")


def validate_fixture_spec(
    raw: Mapping[str, Any],
    *,
    c05_contract: Mapping[str, Any] | None = None,
    c05_specs: Mapping[str, Mapping[str, Any]] | None = None,
    c05_windows: Mapping[str, Mapping[str, Any]] | None = None,
    steps_total: int = 288,
) -> QualityFixtureSpec:
    """Strictly validate fixture parameters, split membership, and protected boundaries.

    C06 observation-quality fixtures are restricted exclusively to frozen C05
    ``train`` and ``tune`` splits. ``calibration``, ``fresh_reserved``,
    ``historical_reference``, failed, excluded, and unpaired sources are always rejected.
    """
    if c05_contract is None or c05_specs is None:
        loaded_contract, loaded_specs, loaded_windows = c05_split.checked()
        if c05_contract is None:
            c05_contract = loaded_contract
        if c05_specs is None:
            c05_specs = loaded_specs
        if c05_windows is None:
            c05_windows = loaded_windows

    required = (
        "fixture_id",
        "source_episode_id",
        "source_window_id",
        "split",
        "schedule_mode",
        "transformation_type",
        "start_step",
        "end_step",
        "magnitude",
        "seed",
    )
    missing = [k for k in required if k not in raw]
    if missing:
        raise FixtureValidationError(f"Missing required fixture parameters: {missing}")

    fixture_id = str(raw["fixture_id"]).strip()
    if not fixture_id or "/" in fixture_id or "\\" in fixture_id:
        raise FixtureValidationError(f"Invalid fixture_id: {fixture_id!r}")

    ep_id = str(raw["source_episode_id"])
    win_id = str(raw["source_window_id"])
    split = str(raw["split"])
    mode = str(raw["schedule_mode"])
    tf_type = str(raw["transformation_type"])
    role = str(raw.get("reliability_role", "clean" if tf_type == "clean" else "unreliable_single_sensor"))
    affected_sensor = raw.get("affected_sensor")
    if affected_sensor is not None:
        affected_sensor = str(affected_sensor)

    if tf_type not in ALLOWED_TRANSFORMATION_TYPES:
        raise FixtureValidationError(
            f"{fixture_id}: invalid transformation_type={tf_type!r}; allowed={ALLOWED_TRANSFORMATION_TYPES}"
        )
    if role not in RELIABILITY_ROLES:
        raise FixtureValidationError(f"{fixture_id}: invalid reliability_role={role!r}")

    if split not in ALLOWED_DEV_SPLITS:
        raise FixtureValidationError(
            f"{fixture_id}: invalid split={split!r}; C06 fixtures are restricted to {ALLOWED_DEV_SPLITS}. "
            "calibration, fresh_reserved, historical_reference, failed, excluded, and unpaired sources "
            "cannot host C06 observation-quality fixtures."
        )

    if c05_contract is not None:
        protected = set(c05_contract.get("protected", []))
        calibration_wins = set(c05_contract.get("source_window_ids", {}).get("calibration", []))
        calibration_eps = set(c05_contract.get("episode_ids", {}).get("calibration", []))
        excluded_failed = set(c05_contract.get("excluded", {}).get("failed_trajectories", []))
        excluded_unpaired = set(c05_contract.get("excluded", {}).get("unpaired_successful_trajectories", []))
        if win_id in protected:
            raise FixtureValidationError(
                f"{fixture_id}: source_window_id={win_id} is protected (fresh_reserved)"
            )
        if win_id in calibration_wins or ep_id in calibration_eps:
            raise FixtureValidationError(
                f"{fixture_id}: calibration source ({ep_id} / {win_id}) is protected and cannot host C06 fixtures"
            )
        if ep_id in excluded_failed or ep_id in excluded_unpaired:
            raise FixtureValidationError(
                f"{fixture_id}: source_episode_id={ep_id} is excluded in C05 split contract"
            )
        if c05_windows is not None and win_id in c05_windows:
            prov_tag = c05_windows[win_id].get("provenance_tag")
            if prov_tag in ("fresh_reserved", "historical_reference"):
                raise FixtureValidationError(
                    f"{fixture_id}: source_window_id={win_id} has protected provenance_tag={prov_tag!r}"
                )
        expected_win_ids = set(c05_contract.get("source_window_ids", {}).get(split, []))
        if win_id not in expected_win_ids:
            raise FixtureValidationError(
                f"{fixture_id}: window {win_id} does not belong to C05 split={split!r}"
            )

    if c05_specs is not None:
        if ep_id not in c05_specs:
            raise FixtureValidationError(f"{fixture_id}: unknown C05 episode_id={ep_id!r}")
        spec = c05_specs[ep_id]
        if spec["split"] not in ALLOWED_DEV_SPLITS:
            raise FixtureValidationError(
                f"{fixture_id}: episode {ep_id} belongs to protected C05 split={spec['split']!r}; "
                f"C06 fixtures allow only {ALLOWED_DEV_SPLITS}"
            )
        if spec["source_window_id"] != win_id:
            raise FixtureValidationError(
                f"{fixture_id}: episode {ep_id} belongs to window {spec['source_window_id']}, not {win_id}"
            )
        if spec["split"] != split:
            raise FixtureValidationError(
                f"{fixture_id}: split reassignment forbidden ({ep_id} belongs to {spec['split']}, not {split})"
            )
        if spec["schedule_mode"] != mode:
            raise FixtureValidationError(
                f"{fixture_id}: schedule_mode mismatch for {ep_id} ({spec['schedule_mode']} != {mode})"
            )

    if isinstance(steps_total, bool) or not isinstance(steps_total, int) or steps_total <= 0:
        raise FixtureValidationError(f"{fixture_id}: steps_total must be a positive int, got {steps_total!r}")
    start_step = raw["start_step"]
    end_step = raw["end_step"]
    if isinstance(start_step, bool) or isinstance(end_step, bool):
        raise FixtureValidationError(f"{fixture_id}: boolean step index is invalid")
    if not isinstance(start_step, int) or not isinstance(end_step, int):
        raise FixtureValidationError(
            f"{fixture_id}: start_step and end_step must be integers, got ({start_step!r}, {end_step!r})"
        )
    start_i = start_step
    end_i = end_step
    if start_i < 0 or end_i > steps_total or start_i >= end_i:
        raise FixtureValidationError(
            f"{fixture_id}: invalid interval [{start_i}, {end_i}) for steps_total={steps_total}"
        )

    mag_raw = raw["magnitude"]
    if isinstance(mag_raw, bool) or mag_raw is None:
        raise FixtureValidationError(f"{fixture_id}: invalid magnitude={mag_raw!r}")
    mag = float(mag_raw)
    if not math.isfinite(mag):
        raise FixtureValidationError(f"{fixture_id}: non-finite magnitude={mag!r}")

    dropout_rate = float(raw.get("dropout_rate", 1.0))
    if not math.isfinite(dropout_rate) or not (0.0 < dropout_rate <= 1.0):
        raise FixtureValidationError(f"{fixture_id}: dropout_rate must be in (0, 1], got {dropout_rate!r}")

    seed_raw = raw["seed"]
    if isinstance(seed_raw, bool) or not isinstance(seed_raw, int):
        raise FixtureValidationError(f"{fixture_id}: seed must be an integer, got {seed_raw!r}")

    if tf_type == "clean":
        if affected_sensor is not None:
            raise FixtureValidationError(f"{fixture_id}: clean fixture must have affected_sensor=None")
        if mag != 0.0:
            raise FixtureValidationError(f"{fixture_id}: clean fixture must have magnitude=0.0")
        units = str(raw.get("units", "none"))
    else:
        if affected_sensor not in SENSOR_CHANNELS:
            raise FixtureValidationError(
                f"{fixture_id}: unknown or disallowed affected_sensor={affected_sensor!r}; "
                f"must be one of {SENSOR_CHANNELS}"
            )
        units = str(raw.get("units", SENSOR_UNITS[affected_sensor]))
        if units != SENSOR_UNITS[affected_sensor]:
            raise FixtureValidationError(
                f"{fixture_id}: unit mismatch for {affected_sensor} ({units!r} != {SENSOR_UNITS[affected_sensor]!r})"
            )
        if tf_type in ("constant_offset", "gradual_drift", "isolated_spike") and mag == 0.0:
            raise FixtureValidationError(f"{fixture_id}: {tf_type} requires non-zero magnitude")
        if tf_type == "increased_noise" and mag <= 0.0:
            raise FixtureValidationError(f"{fixture_id}: increased_noise requires positive sigma magnitude")
        if tf_type in ("missing_observation", "invalid_quality_flag", "frozen_stale") and mag != 0.0:
            raise FixtureValidationError(f"{fixture_id}: {tf_type} expects magnitude=0.0, got {mag}")

    default_flag_behavior = {
        "clean": "all_valid_1",
        "missing_observation": "NaN_reading_with_valid_0_on_affected_steps",
        "invalid_quality_flag": "finite_reading_with_valid_0_on_affected_steps",
        "constant_offset": "all_valid_1_undetected_by_sensor_flag",
        "gradual_drift": "all_valid_1_undetected_by_sensor_flag",
        "frozen_stale": "all_valid_1_undetected_by_sensor_flag",
        "isolated_spike": "all_valid_1_undetected_by_sensor_flag",
        "increased_noise": "all_valid_1_undetected_by_sensor_flag",
    }[tf_type]

    return QualityFixtureSpec(
        fixture_id=fixture_id,
        fixture_version=str(raw.get("fixture_version", FIXTURE_VERSION)),
        source_episode_id=ep_id,
        source_window_id=win_id,
        split=split,
        schedule_mode=mode,
        reliability_role=role,  # type: ignore[arg-type]
        affected_sensor=affected_sensor,
        transformation_type=tf_type,
        start_step=start_i,
        end_step=end_i,
        magnitude=mag,
        units=units,
        seed=seed_raw,
        dropout_rate=dropout_rate,
        observable_quality_flag_behavior=str(
            raw.get("observable_quality_flag_behavior", default_flag_behavior)
        ),
        development_only=bool(raw.get("development_only", True)),
        rationale=str(raw.get("rationale", "")),
        steps_total=steps_total,
        private_label_location=str(
            raw.get(
                "private_label_location",
                f"artifacts/c06/fixtures/private_labels/{fixture_id}.json",
            )
        ),
    )


def apply_quality_fixture(
    clean_frame: pd.DataFrame,
    spec: QualityFixtureSpec,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply a deterministic observation-quality fixture strictly to a COPY of `clean_frame`.

    Returns `(runtime_obs_frame, private_fixture_metadata)`.
    - Restricts execution strictly to frozen C05 ``train`` and ``tune`` episodes.
    - Never mutates `clean_frame`.
    - Adds observable `<sensor>_valid` flags (`1`/`0`) for all `SENSOR_CHANNELS` without
      exposing private fault labels, affected sensor identity, magnitudes, or seeds.
    - Never alters unaffected channels, timestamps, source/episode IDs, or controls.
    """
    if spec.split not in ALLOWED_DEV_SPLITS:
        raise FixtureValidationError(
            f"{spec.fixture_id}: cannot apply C06 fixture to split={spec.split!r}; allowed={ALLOWED_DEV_SPLITS}"
        )
    contract, specs, windows = c05_split.checked()
    if spec.source_episode_id not in specs:
        raise FixtureValidationError(
            f"{spec.fixture_id}: unknown or excluded source_episode_id={spec.source_episode_id!r}"
        )
    frozen_ep = specs[spec.source_episode_id]
    if (
        frozen_ep["split"] not in ALLOWED_DEV_SPLITS
        or frozen_ep["split"] != spec.split
        or frozen_ep["source_window_id"] != spec.source_window_id
        or frozen_ep["schedule_mode"] != spec.schedule_mode
    ):
        raise FixtureValidationError(
            f"{spec.fixture_id}: spec metadata disagrees with frozen C05 contract for {spec.source_episode_id}"
        )
    if spec.source_window_id in set(contract.get("protected", [])):
        raise FixtureValidationError(
            f"{spec.fixture_id}: source_window_id={spec.source_window_id} is protected (fresh_reserved)"
        )
    if windows.get(spec.source_window_id, {}).get("provenance_tag") in ("fresh_reserved", "historical_reference"):
        raise FixtureValidationError(
            f"{spec.fixture_id}: source_window_id={spec.source_window_id} has protected provenance"
        )
    if len(clean_frame) != spec.steps_total:
        raise FixtureValidationError(
            f"{spec.fixture_id}: expected {spec.steps_total} rows, got {len(clean_frame)}"
        )
    if "source_window_id" in clean_frame.columns:
        unique_wids = set(clean_frame["source_window_id"].astype(str).unique())
        if unique_wids != {spec.source_window_id}:
            raise FixtureValidationError(
                f"{spec.fixture_id}: frame source_window_id {unique_wids} != spec {spec.source_window_id}"
            )
    if "episode_id" in clean_frame.columns:
        unique_eids = set(clean_frame["episode_id"].astype(str).unique())
        if unique_eids != {spec.source_episode_id}:
            raise FixtureValidationError(
                f"{spec.fixture_id}: frame episode_id {unique_eids} != spec {spec.source_episode_id}"
            )
    if "schedule_mode" in clean_frame.columns:
        unique_modes = set(clean_frame["schedule_mode"].astype(str).unique())
        if unique_modes != {spec.schedule_mode}:
            raise FixtureValidationError(
                f"{spec.fixture_id}: frame schedule_mode {unique_modes} != spec {spec.schedule_mode}"
            )

    clean_hash = hash_dataframe_canonical(clean_frame)
    runtime_df = clean_frame.copy(deep=True)
    for ch in SENSOR_CHANNELS:
        valid_col = f"{ch}_valid"
        if valid_col not in runtime_df.columns:
            runtime_df[valid_col] = np.where(np.isfinite(pd.to_numeric(runtime_df[ch], errors="coerce")), 1, 0)

    affected_steps: list[int] = []
    idx_slice = slice(spec.start_step, spec.end_step)
    duration = spec.end_step - spec.start_step
    rng_seed = _deterministic_seed(spec.fixture_id, spec.source_episode_id, spec.seed)
    rng = np.random.default_rng(rng_seed)

    tf = spec.transformation_type
    sensor = spec.affected_sensor
    if tf != "clean":
        assert sensor is not None
        vals = runtime_df[sensor].to_numpy(dtype=float, copy=True)
        flags = runtime_df[f"{sensor}_valid"].to_numpy(dtype=int, copy=True)

        if tf == "missing_observation":
            if spec.dropout_rate >= 1.0:
                mask = np.ones(duration, dtype=bool)
            else:
                mask = rng.random(duration) < spec.dropout_rate
                if not mask.any():
                    mask[0] = True
            steps_local = np.arange(spec.start_step, spec.end_step)[mask]
            vals[steps_local] = np.nan
            flags[steps_local] = 0
            affected_steps = [int(i) for i in steps_local]
        elif tf == "invalid_quality_flag":
            flags[idx_slice] = 0
            affected_steps = list(range(spec.start_step, spec.end_step))
        elif tf == "constant_offset":
            vals[idx_slice] = vals[idx_slice] + spec.magnitude
            affected_steps = list(range(spec.start_step, spec.end_step))
        elif tf == "gradual_drift":
            ramps = spec.magnitude * (np.arange(1, duration + 1, dtype=float) / float(duration))
            vals[idx_slice] = vals[idx_slice] + ramps
            affected_steps = list(range(spec.start_step, spec.end_step))
        elif tf == "frozen_stale":
            anchor_idx = max(0, spec.start_step - 1)
            frozen_val = float(vals[anchor_idx])
            vals[idx_slice] = frozen_val
            affected_steps = list(range(spec.start_step, spec.end_step))
        elif tf == "isolated_spike":
            spike_step = spec.start_step if duration == 1 else int(spec.start_step + duration // 2)
            vals[spike_step] = vals[spike_step] + spec.magnitude
            affected_steps = [int(spike_step)]
        elif tf == "increased_noise":
            noise = rng.normal(0.0, spec.magnitude, size=duration)
            vals[idx_slice] = vals[idx_slice] + noise
            affected_steps = list(range(spec.start_step, spec.end_step))

        runtime_df[sensor] = vals
        runtime_df[f"{sensor}_valid"] = flags

    # Verify non-corruptible columns & unaffected channels remain identical to clean_frame.
    for col in NON_CORRUPTIBLE_COLUMNS:
        if col in clean_frame.columns:
            pd.testing.assert_series_equal(runtime_df[col], clean_frame[col], check_names=True)
    for ch in SENSOR_CHANNELS:
        if ch != sensor:
            pd.testing.assert_series_equal(runtime_df[ch], clean_frame[ch], check_names=True)

    # Strip any accidental private metadata keys from runtime frame before returning.
    for pk in PRIVATE_METADATA_KEYS:
        if pk in runtime_df.columns and pk not in NON_CORRUPTIBLE_COLUMNS:
            raise FixtureValidationError(f"Private key {pk} leaked into runtime observation frame!")

    generated_hash = hash_dataframe_canonical(runtime_df)
    private_meta = {
        "evaluator_only": True,
        "fixture_id": spec.fixture_id,
        "fixture_version": spec.fixture_version,
        "source_episode_id": spec.source_episode_id,
        "source_window_id": spec.source_window_id,
        "split": spec.split,
        "schedule_mode": spec.schedule_mode,
        "reliability_role": spec.reliability_role,
        "affected_sensor": spec.affected_sensor,
        "transformation_type": spec.transformation_type,
        "start_step": spec.start_step,
        "end_step": spec.end_step,
        "interval_convention": INTERVAL_CONVENTION,
        "affected_steps": affected_steps,
        "affected_step_count": len(affected_steps),
        "magnitude": spec.magnitude,
        "dropout_rate": spec.dropout_rate,
        "units": spec.units,
        "seed": spec.seed,
        "derived_rng_seed_64bit": rng_seed,
        "development_only": spec.development_only,
        "observable_quality_flag_behavior": spec.observable_quality_flag_behavior,
        "clean_reference_sha256": clean_hash,
        "generated_observation_sha256": generated_hash,
        "private_label_location": spec.private_label_location,
        "rationale": spec.rationale,
    }
    return runtime_df, private_meta


def build_leakage_safe_episode(
    clean_reference_frame: pd.DataFrame,
    runtime_obs_frame: pd.DataFrame,
    spec: Mapping[str, Any],
    *,
    subset: str = "H0_full",
) -> Episode:
    """Construct forecasting inputs `x` from `runtime_obs_frame` and targets `y` from
    `clean_reference_frame` (preventing `models/features.py:build_episode()` target corruption).

    Restricted strictly to frozen C05 ``train`` and ``tune`` splits. Clean calibration
    episodes continue to use C05's original ``models.features.build_episode()``.
    """
    if subset not in SUBSETS:
        raise KeyError(f"Unknown subset: {subset!r}")
    if spec.get("split") not in ALLOWED_DEV_SPLITS:
        raise FixtureValidationError(
            f"forbidden split for C06 leakage-safe fixture episode: {spec.get('split')!r}; "
            f"allowed={ALLOWED_DEV_SPLITS}"
        )
    episode_id = str(spec["episode_id"])
    window = str(spec["source_window_id"])
    mode = str(spec["schedule_mode"])
    start = float(spec["start_time_s"])

    contract, c05_specs, c05_windows = c05_split.checked()
    if episode_id not in c05_specs:
        raise FixtureValidationError(f"unknown or excluded C05 episode_id: {episode_id!r}")
    frozen_ep = c05_specs[episode_id]
    if (
        frozen_ep["split"] not in ALLOWED_DEV_SPLITS
        or frozen_ep["split"] != spec["split"]
        or frozen_ep["source_window_id"] != window
        or frozen_ep["schedule_mode"] != mode
        or not math.isclose(float(frozen_ep["start_time_s"]), start, rel_tol=0.0, abs_tol=1e-6)
    ):
        raise FixtureValidationError(
            f"Caller-supplied spec disagrees with frozen C05 contract for {episode_id!r}"
        )
    if window in set(contract.get("protected", [])):
        raise FixtureValidationError(f"source_window_id={window!r} is protected (fresh_reserved)")
    if c05_windows.get(window, {}).get("provenance_tag") in ("fresh_reserved", "historical_reference"):
        raise FixtureValidationError(f"source_window_id={window!r} has protected provenance")

    validate_clock(clean_reference_frame, window, mode, start)
    validate_clock(runtime_obs_frame, window, mode, start)
    if len(clean_reference_frame) != len(runtime_obs_frame):
        raise ValueError("clean_reference_frame and runtime_obs_frame lengths differ")

    for col in NON_CORRUPTIBLE_COLUMNS:
        if col in clean_reference_frame.columns and col in runtime_obs_frame.columns:
            pd.testing.assert_series_equal(runtime_obs_frame[col], clean_reference_frame[col])

    # Guard against private fixture columns sneaking into runtime frame.
    forbidden_cols = sorted(
        (set(PRIVATE_METADATA_KEYS) - set(NON_CORRUPTIBLE_COLUMNS)).union(
            {"fault_type", "corrupted_sensor", "evaluator_only", "is_corrupted", "clean_reference"}
        )
    )
    leaked_cols = [c for c in forbidden_cols if c in runtime_obs_frame.columns]
    if leaked_cols:
        raise FixtureValidationError(f"Private fixture columns leaked into runtime_obs_frame: {leaked_cols}")

    if not np.array_equal(runtime_obs_frame[COMMAND], runtime_obs_frame["Tchws_set_CHI_applied"]):
        raise ValueError("command mismatch in runtime_obs_frame")

    x = histories(runtime_obs_frame.iloc[:-1], runtime_obs_frame[COMMAND].iloc[3:], SUBSETS[subset])
    # Targets strictly from immutable clean reference frame!
    y = clean_reference_frame.iloc[3:][list(TARGETS)].copy()
    y.index = pd.Index(clean_reference_frame.obs_time_s.iloc[3:], name="target_s")
    return Episode(episode_id=episode_id, window=window, subset=subset, x=x, y=y)


def load_and_validate_quality_manifest(
    manifest_path: Path = Path("data/quality_manifest.yaml"),
    *,
    verify_against_c05: bool = True,
) -> dict[str, Any]:
    """Load `data/quality_manifest.yaml` and enforce schema, uniqueness, and split integrity."""
    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise FixtureValidationError(f"Manifest must be a mapping: {manifest_path}")

    contract: dict[str, Any] | None = None
    specs: dict[str, dict[str, Any]] | None = None
    windows: dict[str, dict[str, Any]] | None = None
    if verify_against_c05:
        contract, specs, windows = c05_split.checked()
        if raw.get("c05_split_sha256") != contract["sha256"]:
            raise FixtureValidationError(
                f"c05_split_sha256 mismatch: {raw.get('c05_split_sha256')} != {contract['sha256']}"
            )
    if "designated_splits" in raw and tuple(raw["designated_splits"]) != ALLOWED_DEV_SPLITS:
        raise FixtureValidationError(
            f"Manifest designated_splits must be {list(ALLOWED_DEV_SPLITS)}, got {raw['designated_splits']!r}"
        )

    seen_ids: set[str] = set()
    validated: list[QualityFixtureSpec] = []
    source_windows_seen: dict[str, set[str]] = {"train": set(), "tune": set(), "calibration": set()}
    categories_seen: set[str] = set()

    for item in raw.get("fixtures", []):
        spec = validate_fixture_spec(item, c05_contract=contract, c05_specs=specs, c05_windows=windows)
        if spec.fixture_id in seen_ids:
            raise FixtureValidationError(f"Duplicate fixture_id in manifest: {spec.fixture_id}")
        seen_ids.add(spec.fixture_id)
        validated.append(spec)
        source_windows_seen[spec.split].add(spec.source_window_id)
        categories_seen.add(spec.transformation_type)

    return {
        "manifest": raw,
        "fixtures": validated,
        "fixture_count": len(validated),
        "categories_covered": sorted(categories_seen),
        "distinct_source_windows_by_split": {k: sorted(v) for k, v in source_windows_seen.items()},
        "independent_source_window_count": len(
            set().union(*source_windows_seen.values())
        ),
        "note": (
            "Multiple fixtures over the same source_window_id are NEVER counted as "
            "independent calibration episodes."
        ),
    }


def _default_curated_fixture_definitions(specs: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Build deterministic development-only fixture specs anchored to frozen C05 train & tune episodes."""
    train_eps = sorted(eid for eid, sp in specs.items() if sp["split"] == "train")
    tune_eps = sorted(eid for eid, sp in specs.items() if sp["split"] == "tune")
    if len(train_eps) < 6 or len(tune_eps) < 4:
        raise RuntimeError("Unexpected C05 train/tune episode inventory")

    # Select distinct source windows across train and tune (never calibration or fresh_reserved).
    # Keep paired nominal/seeded episodes cleanly documented and never inflate independence.
    train_by_win: dict[str, list[str]] = {}
    for eid in train_eps:
        train_by_win.setdefault(specs[eid]["source_window_id"], []).append(eid)
    tune_by_win: dict[str, list[str]] = {}
    for eid in tune_eps:
        tune_by_win.setdefault(specs[eid]["source_window_id"], []).append(eid)

    tr_w = sorted(train_by_win.keys())
    tu_w = sorted(tune_by_win.keys())

    defs = [
        {
            "fixture_id": "qf_c06_clean_train_01",
            "source_episode_id": f"{tr_w[0]}__nominal",
            "source_window_id": tr_w[0],
            "split": "train",
            "schedule_mode": "nominal",
            "reliability_role": "clean",
            "affected_sensor": None,
            "transformation_type": "clean",
            "start_step": 0,
            "end_step": 288,
            "magnitude": 0.0,
            "units": "none",
            "seed": 6001,
            "rationale": "Clean reference baseline copy preserving exact nominal telemetry and valid flags=1.",
        },
        {
            "fixture_id": "qf_c06_benign_noise_train_02",
            "source_episode_id": f"{tr_w[1]}__seeded_0",
            "source_window_id": tr_w[1],
            "split": "train",
            "schedule_mode": "seeded_bounded",
            "reliability_role": "benign_ambient_quality",
            "affected_sensor": "Twb_outside",
            "transformation_type": "increased_noise",
            "start_step": 0,
            "end_step": 288,
            "magnitude": 0.08,
            "units": "K",
            "seed": 6002,
            "rationale": "Low-amplitude benign ambient sensor noise baseline (sigma=0.08 K across 24h) modeled separately from unreliable faults.",
        },
        {
            "fixture_id": "qf_c06_benign_missing_train_03",
            "source_episode_id": f"{tr_w[2]}__seeded_0",
            "source_window_id": tr_w[2],
            "split": "train",
            "schedule_mode": "seeded_bounded",
            "reliability_role": "benign_ambient_quality",
            "affected_sensor": "Tcw_supply",
            "transformation_type": "missing_observation",
            "start_step": 36,
            "end_step": 216,
            "magnitude": 0.0,
            "dropout_rate": 0.08,
            "units": "K",
            "seed": 6003,
            "rationale": "Sparse benign intermittent missing observations (8% dropout rate inside [36, 216)) separated from sustained sensor failure.",
        },
        {
            "fixture_id": "qf_c06_dropout_tune_01",
            "source_episode_id": f"{tu_w[0]}__nominal",
            "source_window_id": tu_w[0],
            "split": "tune",
            "schedule_mode": "nominal",
            "reliability_role": "unreliable_single_sensor",
            "affected_sensor": "Mchw",
            "transformation_type": "missing_observation",
            "start_step": 96,
            "end_step": 132,
            "magnitude": 0.0,
            "dropout_rate": 1.0,
            "units": "kg/s",
            "seed": 6004,
            "rationale": "Temporary contiguous sensor communication dropout on Mchw for 3h (36 steps = 180 min).",
        },
        {
            "fixture_id": "qf_c06_invalid_flag_tune_02",
            "source_episode_id": f"{tu_w[1]}__seeded_0",
            "source_window_id": tu_w[1],
            "split": "tune",
            "schedule_mode": "seeded_bounded",
            "reliability_role": "unreliable_single_sensor",
            "affected_sensor": "VolumeFlowRate_cw",
            "transformation_type": "invalid_quality_flag",
            "start_step": 60,
            "end_step": 120,
            "magnitude": 0.0,
            "units": "m3/s",
            "seed": 6005,
            "rationale": "Self-reported observable quality flag drops to 0 on condenser flow for 5h [60, 120).",
        },
        {
            "fixture_id": "qf_c06_offset_tune_03",
            "source_episode_id": f"{tu_w[2]}__seeded_0",
            "source_window_id": tu_w[2],
            "split": "tune",
            "schedule_mode": "seeded_bounded",
            "reliability_role": "unreliable_single_sensor",
            "affected_sensor": "Tcw_returnPipe",
            "transformation_type": "constant_offset",
            "start_step": 72,
            "end_step": 168,
            "magnitude": 2.5,
            "units": "K",
            "seed": 6006,
            "rationale": "Development-only additive calibration bias (+2.5 K over 8h) to stress-test silent offset undetected by valid flags.",
        },
        {
            "fixture_id": "qf_c06_drift_tune_04",
            "source_episode_id": f"{tu_w[3]}__nominal",
            "source_window_id": tu_w[3],
            "split": "tune",
            "schedule_mode": "nominal",
            "reliability_role": "unreliable_single_sensor",
            "affected_sensor": "Tchw_r",
            "transformation_type": "gradual_drift",
            "start_step": 48,
            "end_step": 192,
            "magnitude": -3.0,
            "units": "K",
            "seed": 6007,
            "rationale": "Development-only linear ramp drift reaching -3.0 K across 12h [48, 192) on chilled-water return sensor.",
        },
        {
            "fixture_id": "qf_c06_frozen_tune_05",
            "source_episode_id": f"{tu_w[4]}__seeded_0",
            "source_window_id": tu_w[4],
            "split": "tune",
            "schedule_mode": "seeded_bounded",
            "reliability_role": "unreliable_single_sensor",
            "affected_sensor": "Tcw_supply",
            "transformation_type": "frozen_stale",
            "start_step": 108,
            "end_step": 180,
            "magnitude": 0.0,
            "units": "K",
            "seed": 6008,
            "rationale": "Stuck-at/stale condenser supply telemetry holding last pre-fault reading flat for 6h [108, 180).",
        },
        {
            "fixture_id": "qf_c06_spike_tune_06",
            "source_episode_id": f"{tu_w[5]}__seeded_0",
            "source_window_id": tu_w[5],
            "split": "tune",
            "schedule_mode": "seeded_bounded",
            "reliability_role": "unreliable_single_sensor",
            "affected_sensor": "Mchw",
            "transformation_type": "isolated_spike",
            "start_step": 120,
            "end_step": 125,
            "magnitude": 15.0,
            "units": "kg/s",
            "seed": 6009,
            "rationale": "Single-step isolated transient spike (+15.0 kg/s) inside [120, 125) on chilled-water flow disturbance sensor.",
        },
        {
            "fixture_id": "qf_c06_noise_tune_07",
            "source_episode_id": f"{tu_w[6]}__nominal",
            "source_window_id": tu_w[6],
            "split": "tune",
            "schedule_mode": "nominal",
            "reliability_role": "unreliable_single_sensor",
            "affected_sensor": "VolumeFlowRate_cw",
            "transformation_type": "increased_noise",
            "start_step": 84,
            "end_step": 180,
            "magnitude": 0.015,
            "units": "m3/s",
            "seed": 6010,
            "rationale": "Development-only degraded high-variance transducer noise (sigma=0.015 m3/s, ~10% of nominal condenser flow) over 8h.",
        },
    ]
    return defs


def _synthetic_frame_for_spec(ep_spec: Mapping[str, Any], seed: int = 42) -> pd.DataFrame:
    """Create a synthetic observation DataFrame conforming to OBSERVATION_FIELDS & C05 clock."""
    start_s = float(ep_spec["start_time_s"])
    steps = 288
    actions, dists = _build_synthetic_inputs(start_s, steps, seed)
    sched = generate_action_schedule(
        {
            "schedule_mode": ep_spec["schedule_mode"],
            "steps": steps,
            "seed_offset": 0,
        },
        base_seed=seed,
    )
    from experiments.generate import SyntheticPlantAdapter

    rows: list[dict[str, Any]] = []
    with SyntheticPlantAdapter(actions_by_time=actions, disturbances_by_time=dists) as adapter:
        adapter.reset(start_time=start_s, warmup=True, preload_steps=steps)
        for i in range(steps):
            t_act = start_s + i * COMMUNICATION_INTERVAL_S
            rec = float(actions[t_act]["Tchws_set_CHI"])
            ov = sched[i]
            cmd = float(ov) if ov is not None else rec
            obs = adapter.step(action={"Tchws_set_CHI": cmd} if ov is not None else None)
            rows.append(
                {
                    "step_idx": i,
                    "action_time_s": t_act,
                    "obs_time_s": float(obs["time_s"]),
                    "Tchws_set_CHI_commanded": cmd,
                    "Tchws_set_CHI_applied": cmd,
                    "Tchws_set_CHI_recorded": rec,
                    "Head_required": float(actions[t_act]["Head_required"]),
                    "Tchw_supply": float(obs["Tchw_supply"]),
                    "Tcw_supply": float(obs["Tcw_supply"]),
                    "Tcw_returnPipe": float(obs["Tcw_returnPipe"]),
                    "VolumeFlowRate_cw": float(obs["VolumeFlowRate_cw"]),
                    "Twb_outside": float(obs["Twb_outside"]),
                    "Mchw": float(obs["Mchw"]),
                    "Tchw_r": float(obs["Tchw_r"]),
                    "setpoint_override": int(ov is not None),
                    "schedule_mode": str(ep_spec["schedule_mode"]),
                    "source_window_id": str(ep_spec["source_window_id"]),
                }
            )
    return pd.DataFrame(rows, columns=OBSERVATION_FIELDS)


def write_quality_manifest(
    out_yaml: Path = Path("data/quality_manifest.yaml"),
    *,
    synthetic_preview_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate/update `data/quality_manifest.yaml` strictly over development C05 splits."""
    contract, specs, _ = c05_split.checked()
    defs = _default_curated_fixture_definitions(specs)
    validated = [validate_fixture_spec(d, c05_contract=contract, c05_specs=specs) for d in defs]

    fixture_records: list[dict[str, Any]] = []
    preview_summary: list[dict[str, Any]] = []
    for spec_obj, raw_def in zip(validated, defs):
        ep_spec = specs[spec_obj.source_episode_id]
        clean_df = _synthetic_frame_for_spec(ep_spec, seed=42)
        corrupted_df, priv = apply_quality_fixture(clean_df, spec_obj)

        # Verify leakage-safe episode building works on all generated dev fixtures.
        ep_obj = build_leakage_safe_episode(clean_df, corrupted_df, ep_spec, subset="H0_full")
        if not np.array_equal(ep_obj.y.to_numpy(), clean_df.iloc[3:][list(TARGETS)].to_numpy()):
            raise AssertionError(f"Target leakage detected in {spec_obj.fixture_id}")

        rec = {
            "fixture_id": spec_obj.fixture_id,
            "fixture_version": spec_obj.fixture_version,
            "source_episode_id": spec_obj.source_episode_id,
            "source_window_id": spec_obj.source_window_id,
            "split": spec_obj.split,
            "schedule_mode": spec_obj.schedule_mode,
            "reliability_role": spec_obj.reliability_role,
            "affected_sensor": spec_obj.affected_sensor,
            "transformation_type": spec_obj.transformation_type,
            "start_step": spec_obj.start_step,
            "end_step": spec_obj.end_step,
            "interval_convention": INTERVAL_CONVENTION,
            "magnitude": spec_obj.magnitude,
            "dropout_rate": spec_obj.dropout_rate,
            "units": spec_obj.units,
            "seed": spec_obj.seed,
            "development_only": True,
            "observable_quality_flag_behavior": spec_obj.observable_quality_flag_behavior,
            "rationale": raw_def["rationale"],
            "synthetic_reference_sha256": priv["clean_reference_sha256"],
            "synthetic_generated_sha256": priv["generated_observation_sha256"],
            "private_evaluator_label_location": spec_obj.private_label_location,
        }
        fixture_records.append(rec)

        if synthetic_preview_dir is not None:
            obs_dir = synthetic_preview_dir / "observations"
            lbl_dir = synthetic_preview_dir / "private_labels"
            obs_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)
            corrupted_df.to_csv(obs_dir / f"{spec_obj.fixture_id}.csv", index=False, lineterminator="\n")
            (lbl_dir / f"{spec_obj.fixture_id}.json").write_text(
                json.dumps(priv, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            preview_summary.append(
                {
                    "fixture_id": spec_obj.fixture_id,
                    "transformation_type": spec_obj.transformation_type,
                    "split": spec_obj.split,
                    "affected_steps": priv["affected_step_count"],
                    "clean_reference_sha256": priv["clean_reference_sha256"],
                    "generated_observation_sha256": priv["generated_observation_sha256"],
                }
            )

    manifest_payload = {
        "schema_version": "1.0",
        "checkpoint": "C06",
        "status": "DEVELOPMENT_SYNTHETIC_FIXTURES_ONLY",
        "gate_a_status": contract["gate_a"],
        "upstream_permission": contract["upstream_permission"],
        "c05_split_sha256": contract["sha256"],
        "designated_splits": ["train", "tune"],
        "calibration_and_reserved_untouched": {
            "calibration_windows_count": len(contract["source_window_ids"]["calibration"]),
            "fresh_reserved_protected_count": len(contract["protected"]),
            "note": (
                "C05 calibration and fresh_reserved splits are never used for synthetic "
                "fixture development, and synthetic variants from one window never count "
                "as independent calibration episodes."
            ),
        },
        "assumption_note": (
            "Each development fixture either preserves clean/benign ambient quality or perturbs "
            "at most one fixed selected sensor per episode; parameters are development-only "
            "sensitivity levels and NOT claimed as physically validated field fault distributions."
        ),
        "private_artifacts_gitignored": True,
        "fixtures": fixture_records,
    }
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(yaml.safe_dump(manifest_payload, sort_keys=False), encoding="utf-8")

    summary = {
        "manifest_path": str(out_yaml.as_posix()),
        "fixture_count": len(fixture_records),
        "categories_covered": sorted({f["transformation_type"] for f in fixture_records}),
        "distinct_source_windows": len({f["source_window_id"] for f in fixture_records}),
        "preview_runs": preview_summary,
    }
    if synthetic_preview_dir is not None:
        (synthetic_preview_dir / "fixture_verification_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or verify C06 observation-quality fixtures.")
    parser.add_argument("--manifest", type=Path, default=Path("data/quality_manifest.yaml"))
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--verify-manifest", action="store_true")
    parser.add_argument("--synthetic-demo", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("artifacts/c06/fixtures"))
    args = parser.parse_args(argv)

    if args.write_manifest:
        preview_dir = args.out if args.synthetic_demo else None
        out = write_quality_manifest(args.manifest, synthetic_preview_dir=preview_dir)
        print(json.dumps(out, indent=2, allow_nan=False))
        return 0

    if args.verify_manifest:
        report = load_and_validate_quality_manifest(args.manifest)
        print(
            json.dumps(
                {
                    "fixture_count": report["fixture_count"],
                    "categories_covered": report["categories_covered"],
                    "distinct_source_windows_by_split": report["distinct_source_windows_by_split"],
                    "independent_source_window_count": report["independent_source_window_count"],
                },
                indent=2,
                allow_nan=False,
            )
        )
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
