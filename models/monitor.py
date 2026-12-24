"""Checkpoint C09 — Causal consistency monitor for runtime telemetry.

Strictly causal (5-minute 1-step-ahead residual comparison at time t using the
prediction issued at t-300s for the actual logged command), strictly
suspect-channel invariant (hypothesis h excludes its suspect sensor, history,
masks, imputations, target residuals, and physical checks involving that sensor),
strictly isolated from evaluator truth, hidden fixture labels, and future samples.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import yaml

from experiments.c05_split import digest
from experiments.c05_support import joint_reference
from experiments.generate import OBSERVATION_FIELDS
from models.features import (
    COMMAND,
    SENSOR_CHANNELS,
    SUBSETS,
    TARGETS,
    Episode,
    Preprocessor,
    histories,
)
from models.hypotheses import (
    HYPOTHESES,
    HypothesisEvidence,
    HypothesisManager,
    HypothesisManagerDecision,
)
from models.predictor import (
    CANDIDATE_ACTION_COL,
    CANDIDATE_ACTIONS_K,
    PredictorConfig,
    RidgeActionPredictor,
)
from models.subsets import FULL
from plant.adapter import COMMUNICATION_INTERVAL_S

DEFAULT_C09_CONFIG = Path("configs/c09.yaml")

FORBIDDEN_RUNTIME_COLUMNS: frozenset[str] = frozenset(
    {
        "fmi_status",
        "fmi_status_label",
        "raw_outputs",
        "P_Chillers_sum",
        "evaluator_only_synthetic",
        "fixture_id",
        "fault_type",
        "affected_sensor",
        "corrupted_sensor",
        "clean_reference",
        "magnitude",
        "seed",
        "is_corrupted",
        "private_label_location",
    }
)

PHYSICS_CHECK_SPECS: dict[str, dict[str, Any]] = {
    "chilled_supply_setpoint_tracking": {
        "units": "K",
        "formula": "|Tchw_supply(t) - Tchws_set_CHI_applied(t)|",
        "required_sensors": ("Tchw_supply",),
        "applicable_conditions": "Tchw_supply valid and finite; Tchws_set_CHI_applied finite > 0 K",
        "validated_for_exclusion": False,
    },
    "condenser_return_not_below_supply": {
        "units": "K",
        "formula": "Tcw_returnPipe(t) - Tcw_supply(t) >= -tolerance_k",
        "required_sensors": ("Tcw_returnPipe", "Tcw_supply"),
        "applicable_conditions": "Both condenser temps valid/finite; heat rejection cooling mode",
        "validated_for_exclusion": False,
    },
    "cross_loop_energy_balance_ratio": {
        "units": "dimensionless",
        "formula": "(VolumeFlowRate_cw * 997.0 * 4184.0 * (Tcw_returnPipe - Tcw_supply)) / (Mchw * 4184.0 * (Tchw_r - Tchw_supply))",
        "required_sensors": tuple(ch for ch in SENSOR_CHANNELS if ch != "Twb_outside"),
        "applicable_conditions": "All 6 hydraulic/loop channels valid/finite; VolumeFlowRate_cw > 0; Mchw > 0; Q_chw >= energy_balance_min_q_chw_w",
        "validated_for_exclusion": False,
    },
}


class MonitorConfigError(ValueError):
    """Raised when frozen C09 configuration or rule artifacts fail verification."""


class MonitorRuntimeError(ValueError):
    """Raised on leakage attempts or malformed runtime inputs."""


def load_c09_config(
    path: Path = DEFAULT_C09_CONFIG,
    *,
    contract: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    """Load and validate frozen configs/c09.yaml along with its raw SHA-256."""
    if digest(path) != "d9a560cfea4eeb2e06255d55d21e07a4cc503032b6fbd9630b79e4a8d1fa89a7":
        raise MonitorConfigError("C09 rules changed. Review and freeze a new protocol before use.")
    raw_text = path.read_text(encoding="utf-8")
    cfg = yaml.safe_load(raw_text)
    if not isinstance(cfg, dict) or cfg.get("checkpoint") != "C09":
        raise MonitorConfigError(f"Invalid C09 config at {path}")
    if cfg.get("hypotheses") != list(HYPOTHESES):
        raise MonitorConfigError("configs/c09.yaml must preserve exact 8 C08 hypotheses.")
    if tuple(float(a) for a in cfg.get("actions_k", ())) != tuple(CANDIDATE_ACTIONS_K):
        raise MonitorConfigError("Candidate actions_k mismatch in configs/c09.yaml.")
    if cfg.get("targets") != list(TARGETS):
        raise MonitorConfigError("Targets mismatch in configs/c09.yaml.")
    if cfg.get("physics_checks", {}).get("no_hardcoded_safety_limit_c") is not True:
        raise MonitorConfigError("configs/c09.yaml must prohibit hard-coded physical safety limits.")
    hm = cfg.get("hypothesis_manager", {})
    if hm.get("control_authorized") is not False or hm.get("calibrated_bounds_claimed") is not False:
        raise MonitorConfigError("Control authorization and calibration claims must remain disabled in C09.")

    fc = cfg.get("frozen_contracts", {})
    if contract is not None:
        if fc.get("split_sha256") != contract["sha256"]:
            raise MonitorConfigError("C09 config split_sha256 mismatch against checked C05 split.")
    return cfg, digest(path)


@dataclass(frozen=True)
class ActionSupportModel:
    """Frozen training-only support reference (matching C05/C08 joint_reference)."""

    subset: str
    phys_columns: tuple[str, ...]
    by_action: dict[float, dict[str, Any]]

    @classmethod
    def from_training_episodes(
        cls,
        train_episodes: Sequence[Episode],
        preprocessor: Preprocessor,
        subset: str,
        candidates_k: Sequence[float] = CANDIDATE_ACTIONS_K,
    ) -> "ActionSupportModel":
        phys_cols = tuple(
            c
            for c in preprocessor.center.index
            if not c.endswith(("_valid", "_missing")) and c != CANDIDATE_ACTION_COL
        )
        x_tr = np.vstack([preprocessor.transform(ep.x)[list(phys_cols)].to_numpy(dtype=float) for ep in train_episodes])
        valid_tr = np.concatenate(
            [ep.x[list(phys_cols)].notna().all(axis=1).to_numpy(dtype=bool) for ep in train_episodes]
        )
        act_tr = np.concatenate([ep.x[CANDIDATE_ACTION_COL].to_numpy(dtype=float) for ep in train_episodes])
        win_tr = np.concatenate([np.repeat(ep.window, len(ep.x)) for ep in train_episodes])

        all_actions = sorted(set(act_tr.tolist()) | set(float(c) for c in candidates_k))
        by_action: dict[float, dict[str, Any]] = {}
        for act in all_actions:
            mask = valid_tr & (act_tr == act)
            n_rows = int(mask.sum())
            if n_rows == 0:
                by_action[float(act)] = {"status": "NO_TRAINING_SAMPLES", "tree": None, "radius": None}
                continue
            tree, radius = joint_reference(x_tr[mask], win_tr[mask])
            if tree is None or radius is None:
                by_action[float(act)] = {
                    "status": "INSUFFICIENT_SOURCE_WINDOWS",
                    "tree": None,
                    "radius": None,
                }
            else:
                by_action[float(act)] = {
                    "status": "AVAILABLE",
                    "tree": tree,
                    "radius": float(radius),
                    "lower": x_tr[mask].min(axis=0),
                    "upper": x_tr[mask].max(axis=0),
                }
        return cls(subset=subset, phys_columns=phys_cols, by_action=by_action)

    def check_vector(self, scaled_phys_row: np.ndarray, valid_phys: bool, action_k: float) -> tuple[bool, str]:
        if not valid_phys or not np.isfinite(scaled_phys_row).all():
            return False, "INVALID_OR_MISSING_HISTORY"
        ref = self.by_action.get(float(action_k))
        if ref is None:
            return False, "UNSEEN_ACTION_NO_REFERENCE"
        if ref["status"] != "AVAILABLE":
            return False, str(ref["status"])
        in_box = not bool(((scaled_phys_row < ref["lower"]) | (scaled_phys_row > ref["upper"])).any())
        dist = float(ref["tree"].query(scaled_phys_row)[0])
        in_radius = dist <= float(ref["radius"])
        if in_box and in_radius:
            return True, "SUPPORTED"
        if (not in_box) and (not in_radius):
            return False, "RANGE_AND_DISTANCE"
        if not in_box:
            return False, "RANGE"
        return False, "DISTANCE"


@dataclass(frozen=True)
class TrainDerivedRules:
    """Frozen residual-scaling and threshold rules derived strictly from training folds."""

    checkpoint: str
    config_sha256: str
    oof_folds: int
    train_windows: tuple[str, ...]
    scales_k: dict[str, dict[str, float]]
    alarm_threshold_z: dict[str, float]
    exclusion_threshold_z: dict[str, float]
    persistence_steps: int
    require_logged_support_for_exclusion: bool
    require_non_imputed_history_for_exclusion: bool
    allow_h0_missingness_exclusion: bool
    rules_sha256: str = ""

    def with_hash(self) -> "TrainDerivedRules":
        payload = {
            "checkpoint": self.checkpoint,
            "config_sha256": self.config_sha256,
            "oof_folds": self.oof_folds,
            "train_windows": list(self.train_windows),
            "scales_k": self.scales_k,
            "alarm_threshold_z": self.alarm_threshold_z,
            "exclusion_threshold_z": self.exclusion_threshold_z,
            "persistence_steps": self.persistence_steps,
            "require_logged_support_for_exclusion": self.require_logged_support_for_exclusion,
            "require_non_imputed_history_for_exclusion": self.require_non_imputed_history_for_exclusion,
            "allow_h0_missingness_exclusion": self.allow_h0_missingness_exclusion,
        }
        digest_val = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return TrainDerivedRules(
            checkpoint=self.checkpoint,
            config_sha256=self.config_sha256,
            oof_folds=self.oof_folds,
            train_windows=self.train_windows,
            scales_k=self.scales_k,
            alarm_threshold_z=self.alarm_threshold_z,
            exclusion_threshold_z=self.exclusion_threshold_z,
            persistence_steps=self.persistence_steps,
            require_logged_support_for_exclusion=self.require_logged_support_for_exclusion,
            require_non_imputed_history_for_exclusion=self.require_non_imputed_history_for_exclusion,
            allow_h0_missingness_exclusion=self.allow_h0_missingness_exclusion,
            rules_sha256=digest_val,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def derive_training_rules(
    train_frames: Mapping[str, pd.DataFrame],
    specs: Mapping[str, Mapping[str, Any]],
    cfg: Mapping[str, Any],
    config_sha256: str,
) -> TrainDerivedRules:
    """Derive residual scale & thresholds strictly via grouped OOF over `train` source windows."""
    train_specs = {eid: specs[eid] for eid in sorted(train_frames) if specs[eid]["split"] == "train"}
    if len(train_specs) != len(train_frames) or not train_specs:
        raise MonitorRuntimeError("derive_training_rules accepts strictly `train` split frames only.")

    train_windows = sorted({str(sp["source_window_id"]) for sp in train_specs.values()})
    rm = cfg["residual_monitor"]
    n_folds = int(rm["oof_folds"])
    if n_folds < 2 or len(train_windows) < n_folds:
        raise MonitorConfigError(f"Invalid oof_folds={n_folds} for {len(train_windows)} train windows.")

    win_to_fold = {w: idx % n_folds for idx, w in enumerate(train_windows)}
    min_scale = float(rm["min_scale_k"])
    mad_factor = float(rm["mad_to_sigma_factor"])
    q_alarm = float(rm["alarm_oof_quantile"])
    q_excl = float(rm["exclusion_oof_quantile"])
    excl_mult = float(rm["exclusion_safety_multiplier"])
    min_alarm_z = float(rm["min_normalized_alarm"])
    min_excl_z = float(rm["min_normalized_exclusion"])
    alpha = float(cfg["alpha"])
    split_sha = str(cfg["frozen_contracts"]["split_sha256"])

    scales_k: dict[str, dict[str, float]] = {}
    alarm_z: dict[str, float] = {}
    excl_z: dict[str, float] = {}

    from models.features import build_episode

    for h in HYPOTHESES:
        omit = SUBSETS[h]
        non_suspect_targets = [t for t in TARGETS if t != omit]
        eps_by_id = {
            eid: build_episode(train_frames[eid], eid, train_specs[eid], subset=h)
            for eid in sorted(train_specs)
        }
        oof_res_by_win: dict[str, dict[str, np.ndarray]] = {w: {t: [] for t in non_suspect_targets} for w in train_windows}

        for fold in range(n_folds):
            fit_eps = [eps_by_id[eid] for eid, sp in train_specs.items() if win_to_fold[sp["source_window_id"]] != fold]
            val_eps = [eps_by_id[eid] for eid, sp in train_specs.items() if win_to_fold[sp["source_window_id"]] == fold]
            fit_specs = {ep.episode_id: train_specs[ep.episode_id] for ep in fit_eps}
            pred_model = RidgeActionPredictor(PredictorConfig(subset=h, alpha=alpha)).fit(
                fit_eps, fit_specs, split_sha256=split_sha
            )
            for ve in val_eps:
                preds = pred_model.predict(ve.x)
                for t in non_suspect_targets:
                    r = np.abs(ve.y[t].to_numpy(dtype=float) - preds[t].to_numpy(dtype=float))
                    oof_res_by_win[ve.window][t].append(r)

        h_scales: dict[str, float] = {}
        for t in non_suspect_targets:
            win_mads: list[float] = []
            for w in train_windows:
                arr = np.concatenate(oof_res_by_win[w][t])
                arr = arr[np.isfinite(arr)]
                if arr.size > 0:
                    win_mads.append(float(mad_factor * np.median(arr)))
            scale_val = max(min_scale, float(np.median(win_mads)) if win_mads else min_scale)
            h_scales[t] = scale_val
        scales_k[h] = h_scales

        max_z_all: list[np.ndarray] = []
        for w in train_windows:
            z_mats = []
            for t in non_suspect_targets:
                arr = np.concatenate(oof_res_by_win[w][t])
                z_mats.append(arr / h_scales[t])
            max_z_all.append(np.max(np.column_stack(z_mats), axis=1))
        pooled_z = np.concatenate(max_z_all)
        pooled_z = pooled_z[np.isfinite(pooled_z)]
        a_thr = max(min_alarm_z, float(np.quantile(pooled_z, q_alarm))) if pooled_z.size else min_alarm_z
        e_thr = max(min_excl_z, a_thr, float(np.quantile(pooled_z, q_excl)) * excl_mult) if pooled_z.size else min_excl_z
        alarm_z[h] = a_thr
        excl_z[h] = e_thr

    return TrainDerivedRules(
        checkpoint="C09",
        config_sha256=config_sha256,
        oof_folds=n_folds,
        train_windows=tuple(train_windows),
        scales_k=scales_k,
        alarm_threshold_z=alarm_z,
        exclusion_threshold_z=excl_z,
        persistence_steps=int(rm["persistence_steps"]),
        require_logged_support_for_exclusion=bool(rm["require_logged_support_for_exclusion"]),
        require_non_imputed_history_for_exclusion=bool(rm["require_non_imputed_history_for_exclusion"]),
        allow_h0_missingness_exclusion=bool(rm["allow_h0_missingness_exclusion"]),
    ).with_hash()


def evaluate_physics_checks(
    row: Mapping[str, Any],
    *,
    omit_sensor: str | None,
    physics_cfg: Mapping[str, Any],
) -> tuple[str, ...]:
    """Run documented physical checks respecting suspect-channel exclusion & prerequisites."""
    if not physics_cfg.get("enable_diagnostics", True):
        return ()

    flags: list[str] = []

    def _valid_val(sensor: str) -> float | None:
        vflag = row.get(f"{sensor}_valid", 1)
        if vflag in (0, 0.0, False) or pd.isna(vflag):
            return None
        val = row.get(sensor)
        if val is None or isinstance(val, bool):
            return None
        fval = float(val)
        return fval if math.isfinite(fval) else None

    # 1. Chilled supply tracking check
    spec1 = PHYSICS_CHECK_SPECS["chilled_supply_setpoint_tracking"]
    if omit_sensor in spec1["required_sensors"]:
        flags.append("PHYS_CHILLED_TRACKING_SKIPPED_SUSPECT")
    else:
        t_sup = _valid_val("Tchw_supply")
        sp_app = row.get("Tchws_set_CHI_applied")
        if t_sup is None or sp_app is None or not math.isfinite(float(sp_app)) or float(sp_app) <= 0.0:
            flags.append("PHYS_CHILLED_TRACKING_UNAVAILABLE")
        elif abs(t_sup - float(sp_app)) > float(physics_cfg["chilled_tracking_tolerance_k"]):
            flags.append("PHYS_DIAG_CHILLED_TRACKING_EXCURSION")

    # 2. Condenser return >= condenser supply check
    spec2 = PHYSICS_CHECK_SPECS["condenser_return_not_below_supply"]
    if omit_sensor in spec2["required_sensors"]:
        flags.append("PHYS_CONDENSER_DIRECTION_SKIPPED_SUSPECT")
    else:
        t_ret = _valid_val("Tcw_returnPipe")
        t_csup = _valid_val("Tcw_supply")
        if t_ret is None or t_csup is None:
            flags.append("PHYS_CONDENSER_DIRECTION_UNAVAILABLE")
        elif (t_ret - t_csup) < -float(physics_cfg["condenser_delta_t_tolerance_k"]):
            flags.append("PHYS_DIAG_CONDENSER_NEGATIVE_DELTA_T")

    # 3. Cross-loop energy balance ratio
    spec3 = PHYSICS_CHECK_SPECS["cross_loop_energy_balance_ratio"]
    if omit_sensor in spec3["required_sensors"]:
        flags.append("PHYS_ENERGY_BALANCE_SKIPPED_SUSPECT")
    else:
        vals = {s: _valid_val(s) for s in spec3["required_sensors"]}
        if any(v is None for v in vals.values()) or vals["VolumeFlowRate_cw"] <= 0.0 or vals["Mchw"] <= 0.0:  # type: ignore[operator]
            flags.append("PHYS_ENERGY_BALANCE_UNAVAILABLE")
        else:
            q_chw = float(vals["Mchw"]) * 4184.0 * (float(vals["Tchw_r"]) - float(vals["Tchw_supply"]))  # type: ignore[arg-type]
            if q_chw < float(physics_cfg["energy_balance_min_q_chw_w"]):
                flags.append("PHYS_ENERGY_BALANCE_UNAVAILABLE_LOW_LOAD")
            else:
                q_cw = float(vals["VolumeFlowRate_cw"]) * 997.0 * 4184.0 * (float(vals["Tcw_returnPipe"]) - float(vals["Tcw_supply"]))  # type: ignore[arg-type]
                ratio = q_cw / q_chw
                lo, hi = physics_cfg["energy_balance_ratio_bounds"]
                if ratio < float(lo) or ratio > float(hi):
                    flags.append("PHYS_DIAG_ENERGY_BALANCE_RATIO_OUT_OF_BAND")

    return tuple(flags)


class CausalConsistencyMonitor:
    """Per-episode stateful causal monitor and support evaluator (no hindsight or future leakage)."""

    def __init__(
        self,
        *,
        bank: Mapping[str, RidgeActionPredictor],
        support_models: Mapping[str, ActionSupportModel],
        rules: TrainDerivedRules,
        cfg: Mapping[str, Any],
        manager: HypothesisManager | None = None,
    ) -> None:
        if set(bank.keys()) != set(HYPOTHESES) or set(support_models.keys()) != set(HYPOTHESES):
            raise MonitorConfigError("Monitor requires all 8 hypotheses in both bank and support_models.")
        self.bank = dict(bank)
        self.support_models = dict(support_models)
        self.rules = rules
        self.cfg = cfg
        self.manager = manager or HypothesisManager(
            cfg["hypothesis_manager"]["initial_hypotheses"],
            unknown_support_fails_closed=True,
            actions_k=cfg["actions_k"],
        )
        self._active_episode_id: str | None = None
        self._active_window_id: str | None = None
        self._last_obs_time_s: float | None = None
        self._history_buffer: deque[dict[str, Any]] = deque(maxlen=3)
        self._inconsistency_streak: dict[str, int] = {h: 0 for h in HYPOTHESES}
        self._excluded: dict[str, bool] = {h: False for h in HYPOTHESES}
        self._pending_origin_s: float | None = None
        self._pending_expected_target_s: float | None = None
        self._pending_x_by_h: dict[str, pd.DataFrame] | None = None
        self._pending_imputed_by_h: dict[str, bool] | None = None

    def reset(self, *, episode_id: str, source_window_id: str) -> None:
        """Strictly reset all episode state, streaks, exclusions, and buffered history."""
        self._active_episode_id = str(episode_id)
        self._active_window_id = str(source_window_id)
        self._last_obs_time_s = None
        self._history_buffer.clear()
        self._inconsistency_streak = {h: 0 for h in HYPOTHESES}
        self._excluded = {h: False for h in HYPOTHESES}
        self._pending_origin_s = None
        self._pending_expected_target_s = None
        self._pending_x_by_h = None
        self._pending_imputed_by_h = None

    @staticmethod
    def validate_runtime_row(row: Mapping[str, Any], *, expected_episode_id: str | None = None, expected_window_id: str | None = None) -> None:
        leaked = sorted(FORBIDDEN_RUNTIME_COLUMNS.intersection(row.keys()))
        if leaked:
            raise MonitorRuntimeError(f"Runtime isolation violation: forbidden keys {leaked} passed to monitor.")
        if expected_window_id is not None and "source_window_id" in row:
            if str(row["source_window_id"]) != str(expected_window_id):
                raise MonitorRuntimeError(
                    f"Episode/window boundary mismatch without reset: {row['source_window_id']} != {expected_window_id}"
                )
        if expected_episode_id is not None and "episode_id" in row:
            if str(row["episode_id"]) != str(expected_episode_id):
                raise MonitorRuntimeError(
                    f"Episode boundary mismatch without reset: {row['episode_id']} != {expected_episode_id}"
                )

    def _build_single_origin_features(
        self,
        buf_rows: Sequence[Mapping[str, Any]],
        action_k: float,
        omit_sensor: str | None,
    ) -> tuple[pd.DataFrame, bool]:
        """Build 1-row feature vector from ONLY `[k-2, k-1, k]` buffered observations."""
        sub_df = pd.DataFrame([dict(r, step_idx=j) for j, r in enumerate(buf_rows)])
        cand_ser = pd.Series([float(action_k)], index=pd.Index([float(sub_df["obs_time_s"].iloc[-1])], name="origin_s"))
        x_row = histories(sub_df, cand_ser, omit=omit_sensor)
        non_mask_cols = [
            c for c in x_row.columns if c != CANDIDATE_ACTION_COL and not c.endswith(("_missing", "_valid"))
        ]
        had_imputed = bool(x_row[non_mask_cols].isna().any(axis=1).iloc[0])
        return x_row, had_imputed

    def observe_step(
        self,
        row: Mapping[str, Any],
        *,
        episode_id: str,
        source_window_id: str,
        next_logged_action_k: float | None = None,
    ) -> dict[str, Any]:
        """Process one chronological observation causally using NO future observations.

        Returns both `residual_evidence_by_h` (comparing obs[t] against forecast from t-300s)
        and `decision` (when at least 3 historical observations are buffered for support/prediction).
        """
        if self._active_episode_id is None:
            self.reset(episode_id=episode_id, source_window_id=source_window_id)
        elif self._active_episode_id != episode_id or self._active_window_id != source_window_id:
            raise MonitorRuntimeError(
                f"Episode switch from ({self._active_episode_id}, {self._active_window_id}) "
                f"to ({episode_id}, {source_window_id}) requires explicit reset()."
            )
        self.validate_runtime_row(row, expected_episode_id=episode_id, expected_window_id=source_window_id)

        obs_t = float(row["obs_time_s"])
        act_t = float(row["action_time_s"])
        dt_tol = float(self.cfg["residual_monitor"]["clock_tolerance_s"])
        step_s = float(self.cfg["communication_interval_s"])
        cmd_k = row.get(COMMAND)
        app_k = row.get("Tchws_set_CHI_applied")

        clock_ok = math.isfinite(obs_t) and math.isfinite(act_t) and math.isclose(obs_t - act_t, step_s, rel_tol=0, abs_tol=dt_tol)
        action_finite = (
            cmd_k is not None
            and app_k is not None
            and math.isfinite(float(cmd_k))
            and math.isfinite(float(app_k))
            and float(cmd_k) > 0.0
            and math.isclose(float(cmd_k), float(app_k), rel_tol=0, abs_tol=float(self.cfg["residual_monitor"]["action_tolerance_k"]))
        )

        gap_detected = False
        order_error = False
        if self._last_obs_time_s is not None:
            if obs_t <= self._last_obs_time_s:
                order_error = True
            elif not math.isclose(obs_t - self._last_obs_time_s, step_s, rel_tol=0, abs_tol=dt_tol):
                gap_detected = True

        if order_error:
            # Explicit mismatch; clear pending forecast safely
            self._pending_origin_s = None
            self._pending_expected_target_s = None
            self._pending_x_by_h = None
            self._history_buffer.clear()
        elif gap_detected and self.cfg["residual_monitor"]["reset_on_timestamp_gap"]:
            self._history_buffer.clear()
            self._pending_origin_s = None
            self._pending_expected_target_s = None
            self._pending_x_by_h = None
            self._inconsistency_streak = {h: 0 for h in HYPOTHESES}

        self._last_obs_time_s = obs_t
        phys_cfg = self.cfg["physics_checks"]

        # Step 1: Evaluate incoming observation at obs_t against forecast issued at obs_t - 300s
        evidence_by_h: dict[str, HypothesisEvidence] = {}
        for h in HYPOTHESES:
            omit = SUBSETS[h]
            phys_flags = evaluate_physics_checks(row, omit_sensor=omit, physics_cfg=phys_cfg)
            reasons: list[str] = list(phys_flags)
            res_map: dict[str, float | None] = {t: None for t in TARGETS}
            z_map: dict[str, float | None] = {t: None for t in TARGETS}
            max_z: float | None = None
            logged_sup = False
            alarm_active = False

            if self._excluded[h]:
                reasons.append("PREVIOUSLY_EXCLUDED_FIXED_EPISODE")

            if order_error or not clock_ok:
                ev_avail = "UNAVAILABLE_MISMATCH"
                reasons.append("TIMESTAMP_ALIGNMENT_MISMATCH")
                self._inconsistency_streak[h] = 0
            elif gap_detected:
                ev_avail = "UNAVAILABLE_GAP"
                reasons.append("TIMESTAMP_GAP_RESET")
                self._inconsistency_streak[h] = 0
            elif not action_finite or (
                self._pending_x_by_h is not None and not math.isclose(
                    float(self._pending_x_by_h[h][CANDIDATE_ACTION_COL].iloc[0]),
                    float(cmd_k), rel_tol=0,
                    abs_tol=float(self.cfg["residual_monitor"]["action_tolerance_k"]),
                )
            ):
                ev_avail = "UNAVAILABLE_MISMATCH"
                reasons.append("ACTION_ALIGNMENT_OR_INVALID_COMMAND")
                self._inconsistency_streak[h] = 0
            elif (
                self._pending_x_by_h is None
                or self._pending_expected_target_s is None
                or not math.isclose(obs_t, self._pending_expected_target_s, rel_tol=0, abs_tol=dt_tol)
            ):
                ev_avail = "PENDING_STARTUP"
                reasons.append("PENDING_STARTUP_WARMUP")
                self._inconsistency_streak[h] = 0
            else:
                # Pending forecast exists for exact target obs_t; score ONLY under actual logged cmd_k!
                x_prev = self._pending_x_by_h[h].copy(deep=True)
                actual_u = float(x_prev[CANDIDATE_ACTION_COL].iloc[0])
                pred_df = self.bank[h].predict(x_prev)
                prep = self.bank[h].preprocessor
                assert prep is not None
                sup_m = self.support_models[h]
                scaled_row = prep.transform(x_prev)[list(sup_m.phys_columns)].to_numpy(dtype=float)[0]
                had_imputed = bool(self._pending_imputed_by_h[h])  # type: ignore[index]
                logged_sup, log_sup_reason = sup_m.check_vector(scaled_row, not had_imputed, actual_u)
                if not logged_sup:
                    reasons.append(f"LOGGED_UNSUPPORTED:{log_sup_reason}")

                non_suspect_targets = [t for t in TARGETS if t != omit]
                valid_res_zs: list[float] = []
                for t in TARGETS:
                    if t == omit:
                        reasons.append(f"SUSPECT_TARGET_EXCLUDED:{t}")
                        continue
                    vflag = row.get(f"{t}_valid", 1)
                    obs_v = row.get(t)
                    if vflag in (0, 0.0, False) or pd.isna(vflag) or obs_v is None or not math.isfinite(float(obs_v)):
                        reasons.append(f"TARGET_MISSING_OR_INVALID:{t}")
                        continue
                    yhat = float(pred_df[t].iloc[0])
                    res_val = float(obs_v) - yhat
                    z_val = abs(res_val) / float(self.rules.scales_k[h][t])
                    res_map[t] = res_val
                    z_map[t] = z_val
                    valid_res_zs.append(z_val)

                if not valid_res_zs:
                    ev_avail = "UNAVAILABLE_MISSING"
                    reasons.append("NO_VALID_NON_SUSPECT_TARGETS")
                    self._inconsistency_streak[h] = 0
                elif had_imputed and self.rules.require_non_imputed_history_for_exclusion:
                    ev_avail = "DIAGNOSTIC_ONLY"
                    reasons.append("UNVALIDATED_IMPUTATION_NO_EXCLUSION")
                    max_z = float(max(valid_res_zs))
                    alarm_active = max_z >= float(self.rules.alarm_threshold_z[h])
                    if alarm_active:
                        reasons.append("DIAG_ALARM_RESIDUAL_EXCURSION")
                    self._inconsistency_streak[h] = 0
                elif self.rules.require_logged_support_for_exclusion and not logged_sup:
                    ev_avail = "DIAGNOSTIC_ONLY"
                    reasons.append("RESIDUAL_DIAGNOSTIC_ONLY_UNSUPPORTED_LOGGED_ACTION")
                    max_z = float(max(valid_res_zs))
                    alarm_active = max_z >= float(self.rules.alarm_threshold_z[h])
                    if alarm_active:
                        reasons.append("DIAG_ALARM_RESIDUAL_EXCURSION")
                    self._inconsistency_streak[h] = 0
                else:
                    ev_avail = "VALID"
                    max_z = float(max(valid_res_zs))
                    alarm_active = max_z >= float(self.rules.alarm_threshold_z[h])
                    if alarm_active:
                        reasons.append("DIAG_ALARM_RESIDUAL_EXCURSION")
                    if max_z >= float(self.rules.exclusion_threshold_z[h]):
                        self._inconsistency_streak[h] += 1
                        reasons.append("PERSISTENT_INCONSISTENCY_OBSERVED")
                        if self._inconsistency_streak[h] >= self.rules.persistence_steps:
                            self._excluded[h] = True
                            reasons.append("EXCLUDED_BY_FROZEN_OOF_RULE")
                    else:
                        self._inconsistency_streak[h] = 0

            evidence_by_h[h] = HypothesisEvidence(
                hypothesis=h,
                omitted_sensor=omit,
                evidence_availability=ev_avail,
                compatible=not self._excluded[h],
                excluded_by_rule=self._excluded[h],
                alarm_active=alarm_active,
                inconsistency_streak=self._inconsistency_streak[h],
                reason_codes=tuple(dict.fromkeys(reasons)),
                residuals_k=res_map,
                normalized_residuals=z_map,
                max_normalized_residual=max_z,
                logged_supported=logged_sup,
                physics_flags=phys_flags,
            )

        # Step 2: Buffer current row causally and issue origin decision if 3 steps buffered
        self._history_buffer.append(dict(row))
        decision: HypothesisManagerDecision | None = None
        if len(self._history_buffer) == 3 and clock_ok and not order_error:
            # Verify buffer timestamps are strictly contiguous 300 s apart before allowing support/forecast
            t_buf = [float(r["obs_time_s"]) for r in self._history_buffer]
            buf_contiguous = (
                math.isclose(t_buf[1] - t_buf[0], step_s, rel_tol=0, abs_tol=dt_tol)
                and math.isclose(t_buf[2] - t_buf[1], step_s, rel_tol=0, abs_tol=dt_tol)
            )
            if buf_contiguous:
                next_x_by_h: dict[str, pd.DataFrame] = {}
                next_imp_by_h: dict[str, bool] = {}
                sup_by_h: dict[str, dict[str, Any]] = {}
                low_k, high_k = float(self.cfg["actions_k"][0]), float(self.cfg["actions_k"][1])
                action_for_buf = float(next_logged_action_k) if next_logged_action_k is not None else low_k

                for h in HYPOTHESES:
                    omit = SUBSETS[h]
                    x_ori, had_imp = self._build_single_origin_features(self._history_buffer, action_for_buf, omit)
                    next_x_by_h[h] = x_ori
                    next_imp_by_h[h] = had_imp
                    prep = self.bank[h].preprocessor
                    assert prep is not None
                    sup_m = self.support_models[h]
                    scaled_vec = prep.transform(x_ori)[list(sup_m.phys_columns)].to_numpy(dtype=float)[0]
                    low_ok, low_rsn = sup_m.check_vector(scaled_vec, not had_imp, low_k)
                    high_ok, high_rsn = sup_m.check_vector(scaled_vec, not had_imp, high_k)
                    sup_by_h[h] = {
                        "low_supported": bool(low_ok),
                        "high_supported": bool(high_ok),
                        "low_reason": low_rsn,
                        "high_reason": high_rsn,
                    }

                decision = self.manager.evaluate_origin(
                    episode_id=episode_id,
                    source_window_id=source_window_id,
                    origin_s=obs_t,
                    target_s=obs_t + step_s,
                    logged_action_k=next_logged_action_k,
                    evidence_by_h=evidence_by_h,
                    candidate_support_by_h=sup_by_h,
                )
                self._pending_origin_s = obs_t
                self._pending_expected_target_s = obs_t + step_s
                # A placeholder candidate permits a support query, never residual scoring.
                self._pending_x_by_h = next_x_by_h if next_logged_action_k is not None else None
                self._pending_imputed_by_h = next_imp_by_h

        return {
            "episode_id": episode_id,
            "source_window_id": source_window_id,
            "obs_time_s": obs_t,
            "evidence_by_h": evidence_by_h,
            "decision": decision,
        }


def _vectorized_support_flags(
    sup_m: ActionSupportModel,
    scaled_phys: np.ndarray,
    valid_phys: np.ndarray,
    actions: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    out = np.zeros(len(scaled_phys), dtype=bool)
    reasons = ["INVALID_OR_MISSING_HISTORY"] * len(scaled_phys)
    for act in sorted(set(float(a) for a in actions)):
        mask_a = (actions == act)
        ref = sup_m.by_action.get(act)
        if ref is None:
            for idx in np.flatnonzero(mask_a):
                reasons[idx] = "UNSEEN_ACTION_NO_REFERENCE"
            continue
        if ref["status"] != "AVAILABLE":
            for idx in np.flatnonzero(mask_a):
                reasons[idx] = str(ref["status"])
            continue
        idx_ok = np.flatnonzero(mask_a & valid_phys)
        if idx_ok.size > 0:
            pts = scaled_phys[idx_ok]
            in_box = ~((pts < ref["lower"]) | (pts > ref["upper"])).any(axis=1)
            dists = ref["tree"].query(pts)[0]
            in_rad = dists <= float(ref["radius"])
            sup = in_box & in_rad
            out[idx_ok] = sup
            for pos, ok_v, b_v, r_v in zip(idx_ok, sup, in_box, in_rad):
                if ok_v:
                    reasons[pos] = "SUPPORTED"
                elif (not b_v) and (not r_v):
                    reasons[pos] = "RANGE_AND_DISTANCE"
                elif not b_v:
                    reasons[pos] = "RANGE"
                else:
                    reasons[pos] = "DISTANCE"
    return out, reasons


def run_causal_episode_monitor(
    obs_frame: pd.DataFrame,
    ep_spec: Mapping[str, Any],
    *,
    bank: Mapping[str, RidgeActionPredictor],
    support_models: Mapping[str, ActionSupportModel],
    rules: TrainDerivedRules,
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Replay a single episode chronologically, producing 285 origin decisions + terminal check.

    Uses a vectorized precompute when the frame has a clean contiguous 300s clock and falls
    back automatically to step-by-step streaming for gaps/mismatches/short frames.
    """
    eid = str(ep_spec["episode_id"])
    wid = str(ep_spec["source_window_id"])
    CausalConsistencyMonitor.validate_runtime_row({c: 0 for c in obs_frame.columns})

    step_s = float(cfg["communication_interval_s"])
    dt_tol = float(cfg["residual_monitor"]["clock_tolerance_s"])
    act_tol = float(cfg["residual_monitor"]["action_tolerance_k"])
    rows = obs_frame.to_dict(orient="records")

    can_vectorize = len(rows) >= 4
    if can_vectorize:
        obs_t = obs_frame["obs_time_s"].to_numpy(dtype=float)
        act_t = obs_frame["action_time_s"].to_numpy(dtype=float)
        cmd = pd.to_numeric(obs_frame[COMMAND], errors="coerce").to_numpy(dtype=float)
        app = pd.to_numeric(obs_frame["Tchws_set_CHI_applied"], errors="coerce").to_numpy(dtype=float)
        can_vectorize = bool(
            np.isfinite(obs_t).all()
            and np.isfinite(act_t).all()
            and np.allclose(obs_t - act_t, step_s, rtol=0, atol=dt_tol)
            and np.allclose(np.diff(obs_t), step_s, rtol=0, atol=dt_tol)
            and np.isfinite(cmd).all()
            and np.isfinite(app).all()
            and (cmd > 0.0).all()
            and np.allclose(cmd, app, rtol=0, atol=act_tol)
        )
        if "source_window_id" in obs_frame.columns and set(obs_frame["source_window_id"].astype(str).unique()) != {wid}:
            raise MonitorRuntimeError(f"Window boundary mismatch in {eid}")
        if "episode_id" in obs_frame.columns and set(obs_frame["episode_id"].astype(str).unique()) != {eid}:
            raise MonitorRuntimeError(f"Episode boundary mismatch in {eid}")

    if not can_vectorize:
        monitor = CausalConsistencyMonitor(bank=bank, support_models=support_models, rules=rules, cfg=cfg)
        monitor.reset(episode_id=eid, source_window_id=wid)
        step_outputs: list[dict[str, Any]] = []
        origin_decisions: list[HypothesisManagerDecision] = []
        terminal_evidence: dict[str, HypothesisEvidence] | None = None
        for k, row in enumerate(rows):
            next_act = (
                float(rows[k + 1][COMMAND])
                if k + 1 < len(rows) and rows[k + 1].get(COMMAND) is not None and math.isfinite(float(rows[k + 1][COMMAND]))
                else None
            )
            out = monitor.observe_step(row, episode_id=eid, source_window_id=wid, next_logged_action_k=next_act)
            step_outputs.append(out)
            if k < len(rows) - 1 and out["decision"] is not None:
                origin_decisions.append(out["decision"])
            if k == len(rows) - 1:
                terminal_evidence = out["evidence_by_h"]
        return {
            "episode_id": eid,
            "source_window_id": wid,
            "origin_decisions": origin_decisions,
            "terminal_evidence": terminal_evidence,
            "step_outputs": step_outputs,
        }

    # Vectorized exact precomputation for contiguous episode: N-3 origins (k = 2..N-2) + step N-1 terminal check.
    n_rows = len(obs_frame)
    n_origins = n_rows - 3  # e.g. 285
    low_k, high_k = float(cfg["actions_k"][0]), float(cfg["actions_k"][1])
    logged_actions = obs_frame[COMMAND].iloc[3:].to_numpy(dtype=float)  # len = N - 3
    origin_times = obs_frame["obs_time_s"].iloc[2:-1].to_numpy(dtype=float)
    target_times = obs_frame["obs_time_s"].iloc[3:].to_numpy(dtype=float)

    manager = HypothesisManager(
        cfg["hypothesis_manager"]["initial_hypotheses"],
        unknown_support_fails_closed=True,
        actions_k=cfg["actions_k"],
    )
    phys_cfg = cfg["physics_checks"]

    pre_preds: dict[str, pd.DataFrame] = {}
    pre_had_imp: dict[str, np.ndarray] = {}
    pre_log_sup: dict[str, np.ndarray] = {}
    pre_log_rsn: dict[str, list[str]] = {}
    pre_low_sup: dict[str, np.ndarray] = {}
    pre_low_rsn: dict[str, list[str]] = {}
    pre_high_sup: dict[str, np.ndarray] = {}
    pre_high_rsn: dict[str, list[str]] = {}

    x_base_full = obs_frame.iloc[:-1]
    cmd_ser = obs_frame[COMMAND].iloc[3:]
    for h in HYPOTHESES:
        omit = SUBSETS[h]
        x_h = histories(x_base_full, cmd_ser, omit=omit)
        non_mask_cols = [c for c in x_h.columns if c != CANDIDATE_ACTION_COL and not c.endswith(("_missing", "_valid"))]
        had_imp = x_h[non_mask_cols].isna().any(axis=1).to_numpy(dtype=bool)
        valid_phys = ~had_imp
        pre_had_imp[h] = had_imp
        pre_preds[h] = bank[h].predict(x_h)

        prep = bank[h].preprocessor
        assert prep is not None
        sup_m = support_models[h]
        scaled_phys = prep.transform(x_h)[list(sup_m.phys_columns)].to_numpy(dtype=float)
        pre_log_sup[h], pre_log_rsn[h] = _vectorized_support_flags(sup_m, scaled_phys, valid_phys, logged_actions)
        pre_low_sup[h], pre_low_rsn[h] = _vectorized_support_flags(
            sup_m, scaled_phys, valid_phys, np.full(n_origins, low_k)
        )
        pre_high_sup[h], pre_high_rsn[h] = _vectorized_support_flags(
            sup_m, scaled_phys, valid_phys, np.full(n_origins, high_k)
        )

    streak: dict[str, int] = {h: 0 for h in HYPOTHESES}
    excluded: dict[str, bool] = {h: False for h in HYPOTHESES}
    origin_decisions = []
    terminal_evidence = None

    # Pre-extract target observation arrays & _valid arrays for steps 0..n_rows-1
    obs_target_vals: dict[str, np.ndarray] = {}
    obs_target_valid: dict[str, np.ndarray] = {}
    for t in TARGETS:
        obs_target_vals[t] = pd.to_numeric(obs_frame[t], errors="coerce").to_numpy(dtype=float)
        vcol = f"{t}_valid"
        if vcol in obs_frame.columns:
            obs_target_valid[t] = pd.to_numeric(obs_frame[vcol], errors="coerce").to_numpy(dtype=float)
        else:
            obs_target_valid[t] = np.ones(n_rows, dtype=float)

    for k in range(2, n_rows):
        row = rows[k]
        o_idx = k - 2  # origin index at k (valid for 2 <= k <= n_rows - 2)
        p_idx = k - 3  # pending forecast issued at k - 1 predicting k (valid for k >= 3)
        ev_by_h: dict[str, HypothesisEvidence] = {}

        for h in HYPOTHESES:
            omit = SUBSETS[h]
            phys_flags = evaluate_physics_checks(row, omit_sensor=omit, physics_cfg=phys_cfg)
            reasons = list(phys_flags)
            res_map: dict[str, float | None] = {t: None for t in TARGETS}
            z_map: dict[str, float | None] = {t: None for t in TARGETS}
            max_z: float | None = None
            logged_sup = False
            alarm_active = False

            if excluded[h]:
                reasons.append("PREVIOUSLY_EXCLUDED_FIXED_EPISODE")

            if k == 2:
                ev_avail = "PENDING_STARTUP"
                reasons.append("PENDING_STARTUP_WARMUP")
                streak[h] = 0
            else:
                logged_sup = bool(pre_log_sup[h][p_idx])
                if not logged_sup:
                    reasons.append(f"LOGGED_UNSUPPORTED:{pre_log_rsn[h][p_idx]}")
                had_imputed = bool(pre_had_imp[h][p_idx])
                valid_res_zs: list[float] = []
                for t in TARGETS:
                    if t == omit:
                        reasons.append(f"SUSPECT_TARGET_EXCLUDED:{t}")
                        continue
                    vflag = obs_target_valid[t][k]
                    obs_v = obs_target_vals[t][k]
                    if vflag == 0.0 or not math.isfinite(vflag) or not math.isfinite(obs_v):
                        reasons.append(f"TARGET_MISSING_OR_INVALID:{t}")
                        continue
                    yhat = float(pre_preds[h][t].iloc[p_idx])
                    res_val = float(obs_v) - yhat
                    z_val = abs(res_val) / float(rules.scales_k[h][t])
                    res_map[t] = res_val
                    z_map[t] = z_val
                    valid_res_zs.append(z_val)

                if not valid_res_zs:
                    ev_avail = "UNAVAILABLE_MISSING"
                    reasons.append("NO_VALID_NON_SUSPECT_TARGETS")
                    streak[h] = 0
                elif had_imputed and rules.require_non_imputed_history_for_exclusion:
                    ev_avail = "DIAGNOSTIC_ONLY"
                    reasons.append("UNVALIDATED_IMPUTATION_NO_EXCLUSION")
                    max_z = float(max(valid_res_zs))
                    alarm_active = max_z >= float(rules.alarm_threshold_z[h])
                    if alarm_active:
                        reasons.append("DIAG_ALARM_RESIDUAL_EXCURSION")
                    streak[h] = 0
                elif rules.require_logged_support_for_exclusion and not logged_sup:
                    ev_avail = "DIAGNOSTIC_ONLY"
                    reasons.append("RESIDUAL_DIAGNOSTIC_ONLY_UNSUPPORTED_LOGGED_ACTION")
                    max_z = float(max(valid_res_zs))
                    alarm_active = max_z >= float(rules.alarm_threshold_z[h])
                    if alarm_active:
                        reasons.append("DIAG_ALARM_RESIDUAL_EXCURSION")
                    streak[h] = 0
                else:
                    ev_avail = "VALID"
                    max_z = float(max(valid_res_zs))
                    alarm_active = max_z >= float(rules.alarm_threshold_z[h])
                    if alarm_active:
                        reasons.append("DIAG_ALARM_RESIDUAL_EXCURSION")
                    if max_z >= float(rules.exclusion_threshold_z[h]):
                        streak[h] += 1
                        reasons.append("PERSISTENT_INCONSISTENCY_OBSERVED")
                        if streak[h] >= rules.persistence_steps:
                            excluded[h] = True
                            reasons.append("EXCLUDED_BY_FROZEN_OOF_RULE")
                    else:
                        streak[h] = 0

            ev_by_h[h] = HypothesisEvidence(
                hypothesis=h,
                omitted_sensor=omit,
                evidence_availability=ev_avail,
                compatible=not excluded[h],
                excluded_by_rule=excluded[h],
                alarm_active=alarm_active,
                inconsistency_streak=streak[h],
                reason_codes=tuple(dict.fromkeys(reasons)),
                residuals_k=res_map,
                normalized_residuals=z_map,
                max_normalized_residual=max_z,
                logged_supported=logged_sup,
                physics_flags=phys_flags,
            )

        if k < n_rows - 1:
            sup_by_h = {
                h: {
                    "low_supported": bool(pre_low_sup[h][o_idx]),
                    "high_supported": bool(pre_high_sup[h][o_idx]),
                    "low_reason": pre_low_rsn[h][o_idx],
                    "high_reason": pre_high_rsn[h][o_idx],
                }
                for h in HYPOTHESES
            }
            origin_decisions.append(
                manager.evaluate_origin(
                    episode_id=eid,
                    source_window_id=wid,
                    origin_s=float(origin_times[o_idx]),
                    target_s=float(target_times[o_idx]),
                    logged_action_k=float(logged_actions[o_idx]),
                    evidence_by_h=ev_by_h,
                    candidate_support_by_h=sup_by_h,
                )
            )
        else:
            terminal_evidence = ev_by_h

    return {
        "episode_id": eid,
        "source_window_id": wid,
        "origin_decisions": origin_decisions,
        "terminal_evidence": terminal_evidence,
        "step_outputs": None,
    }
