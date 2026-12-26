"""Checkpoint C12 — Forecast-to-decision contract validator, freeze manifest, and audit reports.

Connects frozen C08 predictors, frozen C09 causal consistency & 8-hypothesis
decisions, C10 grouped conformal intervals, and C11 unanimous action screening
exclusively in SYNTHETIC_ONLY mode. Never claims empirical calibration, safety,
or operational controller readiness, and never opens calibration, fresh_reserved,
or excluded data.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import yaml

from experiments.c05_split import checked, digest
from experiments.c11_optimize import LIMITS as SYNTHETIC_LIMITS_K
from models.calibration import (
    HORIZON_S,
    MIN_WINDOWS,
    Bank,
    Group,
    Observation,
    candidate_intervals,
    evaluate as evaluate_conformal_bank,
    fit as fit_conformal_bank,
    training_scales,
)
from models.features import COMMAND, SENSOR_CHANNELS, SUBSETS, TARGETS, build_episode, histories
from models.hypotheses import (
    HYPOTHESES,
    HypothesisEvidence,
    HypothesisManager,
    HypothesisManagerDecision,
)
from models.monitor import (
    ActionSupportModel,
    TrainDerivedRules,
    load_c09_config,
    run_causal_episode_monitor,
)
from models.predictor import CANDIDATE_ACTION_COL, CANDIDATE_ACTIONS_K, RidgeActionPredictor
from models.quality_fixtures import (
    _synthetic_frame_for_spec,
    apply_quality_fixture,
    build_leakage_safe_episode,
    load_and_validate_quality_manifest,
)
from models.subsets import CONFIG as C08_CONFIG_PATH, QUALITY as QUALITY_MANIFEST_PATH, reload_member
from recovery.gate import Cost, Decision, load_cost, optimize as optimize_gate

CHECKPOINT = "C12"
TIER = "SYNTHETIC_ONLY"
COVERAGE_LEVEL = 0.95
LOW_K, HIGH_K = CANDIDATE_ACTIONS_K

FROZEN_CONTRACT_FILES: tuple[str, ...] = (
    "configs/plant.yaml",
    "configs/c08.yaml",
    "configs/c09.yaml",
    "configs/cost.yaml",
    "data/splits.yaml",
    "data/sensors.yaml",
    "data/quality_manifest.yaml",
    "models/features.py",
    "models/predictor.py",
    "models/subsets.py",
    "models/monitor.py",
    "models/hypotheses.py",
    "models/calibration.py",
    "recovery/agreement.py",
    "recovery/gate.py",
)

GOVERNANCE_STATUS: dict[str, Any] = {
    "checkpoint": CHECKPOINT,
    "evidence_tier": TIER,
    "gate_a_status": "BLOCKED",
    "gate_b_status": "PENDING",
    "empirical_calibration_status": "BLOCKED",
    "controller_readiness": "BLOCKED",
    "upstream_permission": "UNCONFIRMED",
    "final_evaluation": "PENDING",
    "statistical_independence_verified": False,
    "blk_017_status": "OPEN",
    "baseline_hydraulic_mode": "recorded_head",
    "c09a_m2_role": "DIAGNOSTIC_ONLY",
    "control_authorized": False,
    "calibrated_bounds_claimed": False,
    "calibrated_safety_claimed": False,
}


class ContractValidationError(ValueError):
    """Raised when a frozen model manifest or forecast-to-decision invariant fails."""


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def canonical_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
    return sha256_bytes(encoded)


def json_safe(value: Any) -> Any:
    """Convert numpy/tuple structures cleanly into strict finite JSON primitives."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContractValidationError(f"Non-finite float in JSON payload: {value!r}")
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        fval = float(value)
        if not math.isfinite(fval):
            raise ContractValidationError(f"Non-finite numpy float: {value!r}")
        return fval
    if isinstance(value, np.ndarray):
        return [json_safe(item) for item in value.tolist()]
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    return str(value)


def _serialize_group(g: Group) -> str:
    return f"{g.hypothesis}|{g.quality}|{g.support}"


def summarize_conformal_bank(bank: Bank) -> dict[str, Any]:
    """Produce deterministic JSON summary of a C10 Bank."""
    return {
        "scales_k": {t: float(s) for t, s in zip(TARGETS, bank.scales)},
        "windows_count": len(bank.windows),
        "window_ids": sorted(bank.windows),
        "pooled_count": int(bank.pooled_count),
        "pooled_quantile": float(bank.pooled) if bank.pooled is not None else None,
        "grouped_quantiles": {
            _serialize_group(g): (float(q) if q is not None else None)
            for g, q in sorted(bank.grouped.items(), key=lambda kv: _serialize_group(kv[0]))
        },
        "grouped_window_counts": {
            _serialize_group(g): int(c)
            for g, c in sorted(bank.counts.items(), key=lambda kv: _serialize_group(kv[0]))
        },
        "audit": dict(bank.audit),
        "sparse_fallback_allowed": False,
    }


def load_frozen_c08_bank(bank_dir: Path) -> tuple[dict[str, RidgeActionPredictor], dict[str, Any]]:
    """Reload all 8 C08 bank members strictly via hash-checked metadata/arrays."""
    manifest_path = bank_dir / "model_bank_manifest.json"
    if not manifest_path.is_file():
        raise ContractValidationError(f"Missing C08 manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    models_meta = manifest.get("models")
    if not isinstance(models_meta, dict) or set(models_meta.keys()) != set(HYPOTHESES):
        raise ContractValidationError(
            "C08 bank manifest must declare all 8 frozen hypotheses with zero omission."
        )
    bank = {h: reload_member(bank_dir, h, models_meta[h]) for h in HYPOTHESES}
    return bank, manifest


def build_frozen_support_models(
    frames: Mapping[str, pd.DataFrame],
    specs: Mapping[str, Mapping[str, Any]],
    bank: Mapping[str, RidgeActionPredictor],
    actions_k: Sequence[float] = CANDIDATE_ACTIONS_K,
) -> dict[str, ActionSupportModel]:
    """Construct C08/C09 ActionSupportModel objects strictly from C05 train episodes."""
    train_ids = sorted(k for k, s in specs.items() if s["split"] == "train")
    if not train_ids:
        raise ContractValidationError("No training episodes supplied for support models.")
    return {
        h: ActionSupportModel.from_training_episodes(
            [build_episode(frames[eid], eid, specs[eid], h) for eid in train_ids],
            bank[h].preprocessor,
            h,
            actions_k,
        )
        for h in HYPOTHESES
    }


def build_model_freeze_manifest(
    *,
    bank_dir: Path,
    rules_manifest_path: Path,
    synth_bank: Bank | None = None,
    blocked_bank: Bank | None = None,
    c05_contract: Mapping[str, Any] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Freeze upstream artifact hashes, schemas, and governance invariants for C12."""
    if not rules_manifest_path.is_file():
        raise ContractValidationError(f"Missing C09 rules manifest: {rules_manifest_path}")
    _, bank_manifest = load_frozen_c08_bank(bank_dir)
    rules_manifest = json.loads(rules_manifest_path.read_text(encoding="utf-8"))
    if c05_contract is None:
        c05_contract, _, _ = checked()

    cost_cfg = yaml.safe_load(Path("configs/cost.yaml").read_text(encoding="utf-8"))
    if cost_cfg.get("evidence_tier") != TIER:
        raise ContractValidationError("Cost configuration must remain SYNTHETIC_ONLY.")

    tracked_files = {rel: digest(Path(rel)) for rel in FROZEN_CONTRACT_FILES}
    body: dict[str, Any] = {
        "schema_version": "1.0",
        "checkpoint": CHECKPOINT,
        "evidence_tier": TIER,
        "recalibration_allowed": False,
        "training_and_rules_frozen": True,
        "seed": seed,
        "governance": dict(GOVERNANCE_STATUS),
        "tracked_files_sha256": tracked_files,
        "c05_split": {
            "logical_sha256": c05_contract["sha256"],
            "physical_sha256": digest(Path("data/splits.yaml")),
            "train_windows": len(c05_contract["source_window_ids"]["train"]),
            "tune_windows": len(c05_contract["source_window_ids"]["tune"]),
            "calibration_windows": len(c05_contract["source_window_ids"]["calibration"]),
            "fresh_reserved_windows": len(c05_contract.get("protected", [])),
        },
        "c08_bank": {
            "manifest_sha256": digest(bank_dir / "model_bank_manifest.json"),
            "config_sha256": bank_manifest["config_sha256"],
            "predecessor_check": bank_manifest["predecessor_check"],
            "provenance": bank_manifest["provenance"],
            "models": {
                h: {
                    "omitted": bank_manifest["models"][h]["omitted"],
                    "metadata_sha256": bank_manifest["models"][h]["metadata_sha256"],
                    "arrays_sha256": bank_manifest["models"][h]["arrays_sha256"],
                }
                for h in HYPOTHESES
            },
        },
        "c09_monitor": {
            "rules_manifest_sha256": digest(rules_manifest_path),
            "config_sha256": rules_manifest["config_sha256"],
            "rules_sha256": rules_manifest["rules_sha256"],
            "bank_manifest_sha256": rules_manifest["bank_manifest_sha256"],
            "evidence_tier": rules_manifest["evidence_tier"],
        },
        "c10_calibration_contract": {
            "target_coverage": COVERAGE_LEVEL,
            "minimum_independent_windows_per_group": MIN_WINDOWS,
            "horizon_s": HORIZON_S,
            "sparse_fallback_allowed": False,
            "real_preflight_status": "BLOCKED",
            "real_preflight_policy": "ABSTAIN",
            "synthetic_contract_bank": (
                summarize_conformal_bank(synth_bank) if synth_bank is not None else None
            ),
            "blocked_sparse_bank": (
                summarize_conformal_bank(blocked_bank) if blocked_bank is not None else None
            ),
        },
        "c11_gate_contract": {
            "cost_config_sha256": tracked_files["configs/cost.yaml"],
            "effort_weight": float(cost_cfg["effort_weight"]),
            "switch_weight": float(cost_cfg["switch_weight"]),
            "candidate_actions_k": list(CANDIDATE_ACTIONS_K),
            "synthetic_limits_k": {t: list(bounds) for t, bounds in SYNTHETIC_LIMITS_K.items()},
            "units": "K",
            "control_authorized": False,
        },
    }
    manifest = dict(body)
    manifest["freeze_manifest_sha256"] = canonical_sha256(body)
    return json_safe(manifest)


def verify_model_freeze_manifest(
    manifest: Mapping[str, Any],
    *,
    check_tracked_files: bool = True,
    bank_dir: Path | None = None,
    rules_manifest_path: Path | None = None,
) -> None:
    """Verify freeze manifest self-hash, governance locks, and upstream hashes."""
    expected_hash = manifest.get("freeze_manifest_sha256")
    if not isinstance(expected_hash, str) or len(expected_hash) != 64:
        raise ContractValidationError("Missing or malformed freeze_manifest_sha256.")
    body = {k: v for k, v in manifest.items() if k != "freeze_manifest_sha256"}
    if canonical_sha256(body) != expected_hash:
        raise ContractValidationError("Freeze manifest checksum mismatch (tampered manifest).")

    if manifest.get("evidence_tier") != TIER:
        raise ContractValidationError(f"Expected {TIER!r}, got {manifest.get('evidence_tier')!r}")
    if manifest.get("recalibration_allowed") is not False:
        raise ContractValidationError("recalibration_allowed must remain False in C12.")
    gov = manifest.get("governance", {})
    if gov.get("control_authorized") is not False or gov.get("calibrated_bounds_claimed") is not False:
        raise ContractValidationError("Governance must forbid unauthorized control or calibrated claims.")
    if gov.get("gate_a_status") != "BLOCKED" or gov.get("empirical_calibration_status") != "BLOCKED":
        raise ContractValidationError("Gate A and empirical calibration must remain BLOCKED.")

    models_meta = manifest.get("c08_bank", {}).get("models", {})
    if set(models_meta.keys()) != set(HYPOTHESES):
        raise ContractValidationError("Freeze manifest deleted or altered the 8-hypothesis set.")

    if check_tracked_files:
        tracked = manifest.get("tracked_files_sha256", {})
        if set(tracked.keys()) != set(FROZEN_CONTRACT_FILES):
            raise ContractValidationError("Tracked contract file list mismatch.")
        for rel, expected in tracked.items():
            path = Path(rel)
            if not path.is_file() or digest(path) != expected:
                raise ContractValidationError(f"Frozen tracked file hash mismatch: {rel}")

    if bank_dir is not None:
        _, actual_manifest = load_frozen_c08_bank(bank_dir)
        recorded_bank = manifest["c08_bank"]
        if digest(bank_dir / "model_bank_manifest.json") != recorded_bank["manifest_sha256"]:
            raise ContractValidationError("C08 model_bank_manifest.json SHA-256 mismatch.")
        for h in HYPOTHESES:
            for key in ("omitted", "metadata_sha256", "arrays_sha256"):
                if actual_manifest["models"][h][key] != recorded_bank["models"][h][key]:
                    raise ContractValidationError(f"C08 frozen member mismatch for {h}.{key}")

    if rules_manifest_path is not None:
        actual_rules = json.loads(rules_manifest_path.read_text(encoding="utf-8"))
        recorded_rules = manifest["c09_monitor"]
        if digest(rules_manifest_path) != recorded_rules["rules_manifest_sha256"]:
            raise ContractValidationError("C09 rules_manifest.json SHA-256 mismatch.")
        if actual_rules.get("rules_sha256") != recorded_rules["rules_sha256"]:
            raise ContractValidationError("C09 rules_sha256 mismatch.")


def _make_synthetic_calibration_spec(wid: str, idx: int) -> dict[str, Any]:
    return {
        "episode_id": f"{wid}__seeded_0",
        "source_window_id": wid,
        "schedule_mode": "seeded_bounded",
        "start_time_s": float(900_000_000 + idx * 90_000),
        "split": "calibration",
    }


def _perturb_degraded_copy(clean_df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Create a synthetic degraded copy using bounded offset without touching clean data."""
    rng = np.random.default_rng(seed)
    df = clean_df.copy(deep=True)
    sensor = SENSOR_CHANNELS[seed % len(SENSOR_CHANNELS)]
    # Small bounded shift so non-omitted predictors see nonzero error while staying finite
    step = float(rng.choice([-0.25, 0.25]))
    df[sensor] = df[sensor].to_numpy(dtype=float) + step
    return df


def build_synthetic_conformal_banks(
    *,
    train_frames: Mapping[str, pd.DataFrame],
    specs: Mapping[str, Mapping[str, Any]],
    c08_bank: Mapping[str, RidgeActionPredictor],
    c05_contract: Mapping[str, Any],
    seed: int = 42,
    n_windows: int = MIN_WINDOWS,
) -> tuple[Bank, Bank, tuple[float, float, float]]:
    """Build both a 40-window synthetic contract Bank and a 9-window blocked sparse Bank.

    Uses synthetic window IDs strictly disjoint from all C05 windows. Never claims
    empirical calibration or real-world statistical independence.
    """
    if n_windows < MIN_WINDOWS:
        raise ContractValidationError(f"Synthetic contract bank requires >= {MIN_WINDOWS} windows.")
    real_windows = set(c05_contract["source_window_ids"]["train"]) | set(
        c05_contract["source_window_ids"]["tune"]
    ) | set(c05_contract["source_window_ids"]["calibration"]) | set(
        c05_contract.get("protected", [])
    )
    train_specs = {k: specs[k] for k in sorted(specs) if specs[k]["split"] == "train"}
    scales = training_scales(train_frames, train_specs)

    syn_windows = [f"syn_cal_{i + 1:02d}" for i in range(n_windows)]
    if real_windows & set(syn_windows):
        raise ContractValidationError("Synthetic calibration windows must not overlap C05 splits.")

    obs_rows: list[Observation] = []
    for i, wid in enumerate(syn_windows):
        spec = _make_synthetic_calibration_spec(wid, i)
        clean_df = _synthetic_frame_for_spec(spec, seed=seed + 1000 + i)
        deg_df = _perturb_degraded_copy(clean_df, seed=seed + 2000 + i)

        for qual_label, frame, ep_suffix in (
            ("clean", clean_df, "clean"),
            ("degraded", deg_df, "degraded"),
        ):
            ep_id = f"{wid}__{ep_suffix}"
            ep_spec = {**spec, "episode_id": ep_id}
            # Extract clean evaluation targets cleanly from unperturbed frame
            ep_ref = build_episode(clean_df, spec["episode_id"], spec, "H0_full")
            logged = ep_ref.x[CANDIDATE_ACTION_COL].to_numpy(dtype=float)
            origins = ep_ref.x.index.to_numpy(dtype=int)
            targets = ep_ref.y.index.to_numpy(dtype=int)
            truth_arr = ep_ref.y[list(TARGETS)].to_numpy(dtype=float)

            for h in HYPOTHESES:
                ep_in = build_episode(frame, ep_id, ep_spec, h)
                preds = c08_bank[h].predict(ep_in.x)[list(TARGETS)].to_numpy(dtype=float)
                for row_i in range(len(ep_in.x)):
                    obs_rows.append(
                        Observation(
                            window=wid,
                            episode=ep_id,
                            origin_s=int(origins[row_i]),
                            target_s=int(targets[row_i]),
                            group=Group(h, qual_label, "supported"),
                            prediction=tuple(map(float, preds[row_i])),
                            truth=tuple(map(float, truth_arr[row_i])),
                            forecast_action=float(logged[row_i]),
                            applied_action=float(logged[row_i]),
                            selected_action=None,
                        )
                    )

    # Software-only contract test bank: independent=True ONLY for synthetic artifact testing.
    synth_bank = fit_conformal_bank(
        obs_rows,
        scales,
        allowed_windows=set(syn_windows),
        independent=True,
    )
    # Sparse/unverified comparator mirroring C10 real 9-window blocker.
    sparse_windows = set(syn_windows[:9])
    sparse_rows = [r for r in obs_rows if r.window in sparse_windows]
    blocked_bank = fit_conformal_bank(
        sparse_rows,
        scales,
        allowed_windows=sparse_windows,
        independent=False,
    )
    return synth_bank, blocked_bank, scales


def observable_quality_from_decision(decision: HypothesisManagerDecision) -> dict[str, str]:
    """Derive per-hypothesis observable quality ('clean'/'degraded') with zero hidden truth."""
    out: dict[str, str] = {}
    for h in decision.retained_hypotheses:
        rec = decision.per_hypothesis[h]
        is_degraded = (
            bool(rec.alarm_active)
            or rec.inconsistency_streak > 0
            or rec.evidence_availability in ("DIAGNOSTIC_ONLY", "UNAVAILABLE_MISSING")
        )
        out[h] = "degraded" if is_degraded else "clean"
    return out


def _serialize_decision(dec: Decision) -> dict[str, Any]:
    return json_safe(asdict(dec))


def _make_example_manager_decision(
    *,
    retained: Sequence[str],
    support_by_h: Mapping[str, tuple[bool, bool]],
    abstention_signal: bool = False,
) -> HypothesisManagerDecision:
    retained_set = set(retained)
    mgr = HypothesisManager()
    ev_by_h = {}
    sup_by_h = {}
    for h in HYPOTHESES:
        in_ret = h in retained_set
        low_ok, high_ok = support_by_h.get(h, (True, True))
        ev_by_h[h] = HypothesisEvidence(
            hypothesis=h,
            omitted_sensor=SUBSETS[h],
            evidence_availability="VALID" if in_ret else "VALID",
            compatible=in_ret,
            excluded_by_rule=not in_ret,
            alarm_active=False,
            inconsistency_streak=0 if in_ret else 3,
            reason_codes=("EXAMPLE",) if in_ret else ("EXCLUDED_BY_FROZEN_OOF_RULE",),
            logged_supported=low_ok,
        )
        sup_by_h[h] = {"low_supported": low_ok, "high_supported": high_ok}
    dec = mgr.evaluate_origin(
        episode_id="c12_example__seeded_0",
        source_window_id="c12_example_window",
        origin_s=900.0,
        target_s=1200.0,
        logged_action_k=LOW_K,
        evidence_by_h=ev_by_h,
        candidate_support_by_h=sup_by_h,
    )
    if abstention_signal and not dec.abstention_signal:
        from dataclasses import replace

        dec = replace(dec, abstention_signal=True, abstention_reason="EXAMPLE_ABSTENTION")
    return dec


def build_gate_input_examples(synth_bank: Bank, blocked_bank: Bank) -> dict[str, Any]:
    """Construct verified real-schema gate input/output examples without deleting hypotheses."""
    cost = load_cost()
    h0, h1 = HYPOTHESES[0], HYPOTHESES[3]  # H0_full, H_omit_Tcw_returnPipe
    all_h = HYPOTHESES
    # Distinct per-action predictions centered inside SYNTHETIC_LIMITS_K ([298,302], [293,297], [284,288] K)
    safe_low = {h: (300.05, 295.05, 285.95) for h in all_h}
    safe_high = {h: (300.0, 295.0, 286.0) for h in all_h}
    hot_low = {h: (302.5, 297.5, 288.5) for h in all_h}
    hot_high = {h: (302.4, 297.4, 288.4) for h in all_h}
    partial_low = dict(safe_low)
    partial_low[h1] = (301.8, 295.0, 286.0)

    specs = [
        {
            "example_id": "recommend_both_supported_high",
            "description": "Unanimous retention (all 8) + both candidates within conformal limits -> selects lower-cost HIGH (286.15 K, zero effort weight minus switch cost).",
            "bank_mode": "synthetic_40_window",
            "bank": synth_bank,
            "decision": _make_example_manager_decision(retained=all_h, support_by_h={}),
            "predictions": {LOW_K: dict(safe_low), HIGH_K: dict(safe_high)},
            "quality": {h: "clean" for h in all_h},
            "previous_action_k": LOW_K,
            "synthetic": True,
        },
        {
            "example_id": "recommend_single_candidate_partial_agreement",
            "description": "Two retained hypotheses (H0 clean, H_omit_Tcw_returnPipe degraded) agree on HIGH while H_omit_Tcw_returnPipe breaches upper box on LOW (agreement D=0.5, evidence_complete=True).",
            "bank_mode": "synthetic_40_window",
            "bank": synth_bank,
            "decision": _make_example_manager_decision(
                retained=(h0, h1),
                support_by_h={h0: (True, True), h1: (True, True)},
            ),
            "predictions": {LOW_K: partial_low, HIGH_K: dict(safe_high)},
            "quality": {h0: "clean", h1: "degraded"},
            "previous_action_k": LOW_K,
            "synthetic": True,
        },
        {
            "example_id": "abstain_empty_common_set_disjoint",
            "description": "Retained hypotheses have disjoint feasible sets (LOW vs HIGH) -> ABSTAIN (agreement D=0.0, EMPTY_COMMON_SET).",
            "bank_mode": "synthetic_40_window",
            "bank": synth_bank,
            "decision": _make_example_manager_decision(
                retained=(h0, h1),
                support_by_h={h0: (True, False), h1: (False, True)},
            ),
            "predictions": {LOW_K: dict(safe_low), HIGH_K: dict(safe_high)},
            "quality": {h0: "clean", h1: "clean"},
            "previous_action_k": None,
            "synthetic": True,
        },
        {
            "example_id": "abstain_constraint_violation",
            "description": "Both candidates supported geometrically, but upper conformal intervals breach LIMITS -> ABSTAIN (CONSTRAINT_VIOLATION).",
            "bank_mode": "synthetic_40_window",
            "bank": synth_bank,
            "decision": _make_example_manager_decision(retained=(h0,), support_by_h={}),
            "predictions": {LOW_K: dict(hot_low), HIGH_K: dict(hot_high)},
            "quality": {h0: "clean"},
            "previous_action_k": HIGH_K,
            "synthetic": True,
        },
        {
            "example_id": "abstain_unsupported_action",
            "description": "Retained hypothesis lacks support for both candidate actions -> ABSTAIN (UNSUPPORTED_ACTION).",
            "bank_mode": "synthetic_40_window",
            "bank": synth_bank,
            "decision": _make_example_manager_decision(
                retained=(h0,), support_by_h={h0: (False, False)}
            ),
            "predictions": {LOW_K: dict(safe_low), HIGH_K: dict(safe_high)},
            "quality": {h0: "clean"},
            "previous_action_k": None,
            "synthetic": True,
        },
        {
            "example_id": "abstain_sparse_uncalibrated_bank",
            "description": "9-window unverified bank mirrors real C10 calibration shortfall -> ABSTAIN (CALIBRATION_BLOCKED, MISSING_INTERVAL).",
            "bank_mode": "blocked_9_window_sparse",
            "bank": blocked_bank,
            "decision": _make_example_manager_decision(retained=(h0,), support_by_h={}),
            "predictions": {LOW_K: dict(safe_low), HIGH_K: dict(safe_high)},
            "quality": {h0: "clean"},
            "previous_action_k": LOW_K,
            "synthetic": True,
        },
        {
            "example_id": "partial_missing_prediction_evidence_incomplete",
            "description": "Missing HIGH prediction for H0_full keeps LOW feasible while flagging evidence_complete=False (MISSING_PREDICTION).",
            "bank_mode": "synthetic_40_window",
            "bank": synth_bank,
            "decision": _make_example_manager_decision(retained=(h0,), support_by_h={}),
            "predictions": {LOW_K: {h0: safe_low[h0]}, HIGH_K: {}},
            "quality": {h0: "clean"},
            "previous_action_k": LOW_K,
            "synthetic": True,
        },
        {
            "example_id": "abstain_no_retained_hypothesis",
            "description": "All 8 hypotheses excluded -> fail-closed ABSTAIN (NO_RETAINED_HYPOTHESIS, empty_hypotheses=True).",
            "bank_mode": "synthetic_40_window",
            "bank": synth_bank,
            "decision": _make_example_manager_decision(retained=(), support_by_h={}),
            "predictions": {LOW_K: dict(safe_low), HIGH_K: dict(safe_high)},
            "quality": {},
            "previous_action_k": None,
            "synthetic": True,
        },
        {
            "example_id": "abstain_non_synthetic_governance_block",
            "description": "Real-mode call (synthetic=False) fails closed with CALIBRATION_BLOCKED and UNAPPROVED_LIMITS.",
            "bank_mode": "synthetic_40_window",
            "bank": synth_bank,
            "decision": _make_example_manager_decision(retained=(h0,), support_by_h={}),
            "predictions": {LOW_K: dict(safe_low), HIGH_K: dict(safe_high)},
            "quality": {h0: "clean"},
            "previous_action_k": LOW_K,
            "synthetic": False,
        },
    ]

    examples: dict[str, Any] = {}
    for ex in specs:
        dec = ex["decision"]
        b = ex["bank"]
        resolved_intervals: dict[str, Any] = {}
        for act in CANDIDATE_ACTIONS_K:
            iv = candidate_intervals(b, dec, ex["predictions"][act], ex["quality"], act, mode="grouped")
            resolved_intervals[str(act)] = (
                {
                    h: {"lower_k": lo.tolist(), "upper_k": hi.tolist()}
                    for h, (lo, hi) in iv.items()
                }
                if iv is not None
                else None
            )
        gate_out = optimize_gate(
            b,
            dec,
            ex["predictions"],
            ex["quality"],
            SYNTHETIC_LIMITS_K,
            cost=cost,
            previous_action_k=ex["previous_action_k"],
            units="K",
            synthetic=ex["synthetic"],
        )
        if gate_out.control_authorized is not False:
            raise ContractValidationError("Gate output violated control_authorized=False invariant.")
        examples[ex["example_id"]] = {
            "description": ex["description"],
            "bank_mode": ex["bank_mode"],
            "input": {
                "c09_retained_hypotheses": list(dec.retained_hypotheses),
                "c09_per_hypothesis_count": len(dec.per_hypothesis),
                "c09_abstention_signal": bool(dec.abstention_signal),
                "predictions_k": {
                    str(act): {h: list(v) for h, v in pmap.items()}
                    for act, pmap in ex["predictions"].items()
                },
                "observable_quality": dict(ex["quality"]),
                "synthetic_limits_k": {t: list(v) for t, v in SYNTHETIC_LIMITS_K.items()},
                "cost": {"effort_weight": cost.effort_weight, "switch_weight": cost.switch_weight},
                "previous_action_k": ex["previous_action_k"],
                "synthetic": ex["synthetic"],
            },
            "c10_grouped_intervals_k": resolved_intervals,
            "gate_output": _serialize_decision(gate_out),
        }
    return json_safe({"evidence_tier": TIER, "control_authorized": False, "examples": examples})


def _predict_candidates_for_frame(
    obs_frame: pd.DataFrame,
    c08_bank: Mapping[str, RidgeActionPredictor],
) -> tuple[dict[str, dict[float, np.ndarray]], dict[str, np.ndarray]]:
    """Compute causal candidate predictions (LOW/HIGH) and factual logged predictions per hypothesis."""
    x_base = obs_frame.iloc[:-1]
    logged_cmd = obs_frame[COMMAND].iloc[3:].to_numpy(dtype=float)
    n_origins = len(logged_cmd)
    cand_preds: dict[str, dict[float, np.ndarray]] = {}
    factual_preds: dict[str, np.ndarray] = {}

    for h in HYPOTHESES:
        omit = SUBSETS[h]
        x_logged = histories(x_base, logged_cmd, omit=omit)
        factual_preds[h] = c08_bank[h].predict(x_logged)[list(TARGETS)].to_numpy(dtype=float)
        cand_preds[h] = {}
        for act in CANDIDATE_ACTIONS_K:
            x_act = histories(x_base, np.full(n_origins, float(act), dtype=float), omit=omit)
            cand_preds[h][float(act)] = c08_bank[h].predict(x_act)[list(TARGETS)].to_numpy(dtype=float)
    return cand_preds, factual_preds


def _replay_episode_contract(
    *,
    dataset_label: str,
    episode_id: str,
    source_window_id: str,
    split_name: str,
    obs_frame: pd.DataFrame,
    clean_ref_frame: pd.DataFrame,
    ep_spec: Mapping[str, Any],
    c08_bank: Mapping[str, RidgeActionPredictor],
    support_models: Mapping[str, ActionSupportModel],
    rules: TrainDerivedRules,
    c09_cfg: Mapping[str, Any],
    synth_bank: Bank,
    blocked_bank: Bank,
    cost: Cost,
) -> tuple[list[dict[str, Any]], list[Observation], dict[str, list[dict[str, Any]]]]:
    """Replay one episode through C08 + C09 + C10 + C11 gate without leaking evaluator truth."""
    mon = run_causal_episode_monitor(
        obs_frame,
        ep_spec,
        bank=c08_bank,
        support_models=support_models,
        rules=rules,
        cfg=c09_cfg,
    )
    decisions: list[HypothesisManagerDecision] = mon["origin_decisions"]
    cand_preds, factual_preds = _predict_candidates_for_frame(obs_frame, c08_bank)

    # Leakage-safe clean targets from unperturbed reference only
    clean_ref_ep = build_leakage_safe_episode(
        clean_ref_frame,
        obs_frame,
        ep_spec,
        subset="H0_full",
    )
    clean_truth = clean_ref_ep.y[list(TARGETS)].to_numpy(dtype=float)
    applied_actions = obs_frame["Tchws_set_CHI_applied"].iloc[3:].to_numpy(dtype=float)
    logged_cmds = obs_frame[COMMAND].iloc[3:].to_numpy(dtype=float)
    prev_applied = obs_frame["Tchws_set_CHI_applied"].iloc[2:-1].to_numpy(dtype=float)

    if len(decisions) != len(clean_truth):
        raise ContractValidationError(
            f"Decision/target alignment mismatch in {dataset_label}/{episode_id}: "
            f"{len(decisions)} vs {len(clean_truth)}"
        )

    origin_records: list[dict[str, Any]] = []
    cal_observations: list[Observation] = []
    hyp_records: dict[str, list[dict[str, Any]]] = {h: [] for h in HYPOTHESES}

    for idx, dec in enumerate(decisions):
        if int(len(dec.per_hypothesis)) != len(HYPOTHESES) or set(dec.per_hypothesis) != set(HYPOTHESES):
            raise ContractValidationError("Silent hypothesis deletion detected in C09 decision.")
        if int(dec.target_s - dec.origin_s) != HORIZON_S:
            raise ContractValidationError("Broken 300 s forecast horizon alignment.")

        qual = observable_quality_from_decision(dec)
        preds_for_gate = {
            act: {h: tuple(map(float, cand_preds[h][act][idx])) for h in dec.retained_hypotheses}
            for act in CANDIDATE_ACTIONS_K
        }
        prev_k = float(prev_applied[idx]) if float(prev_applied[idx]) in CANDIDATE_ACTIONS_K else None

        gate_dec = optimize_gate(
            synth_bank,
            dec,
            preds_for_gate,
            qual,
            SYNTHETIC_LIMITS_K,
            cost=cost,
            previous_action_k=prev_k,
            units="K",
            synthetic=True,
        )
        blocked_dec = optimize_gate(
            blocked_bank,
            dec,
            preds_for_gate,
            qual,
            SYNTHETIC_LIMITS_K,
            cost=cost,
            previous_action_k=prev_k,
            units="K",
            synthetic=True,
        )
        if gate_dec.control_authorized is not False or blocked_dec.control_authorized is not False:
            raise ContractValidationError("Unauthorized control flag observed.")
        if blocked_dec.decision_status != "ABSTAIN" or blocked_dec.selected_action_k is not None:
            raise ContractValidationError("Blocked sparse bank failed to abstain.")
        if tuple(gate_dec.retained_hypotheses) != tuple(dec.retained_hypotheses):
            raise ContractValidationError("Gate silently altered retained hypothesis list.")

        logged_k = float(logged_cmds[idx])
        applied_k = float(applied_actions[idx])
        forecast_matches_applied = bool(abs(logged_k - applied_k) <= 1e-12)
        truth_vec = tuple(map(float, clean_truth[idx]))
        y_arr = np.asarray(truth_vec, dtype=float)

        retained_covered_flags: list[bool] = []
        retained_all_intervals_present = bool(len(dec.retained_hypotheses) > 0)

        for h in HYPOTHESES:
            rec = dec.per_hypothesis[h]
            obs_q = qual[h] if rec.retained else (
                "degraded" if (rec.alarm_active or rec.inconsistency_streak > 0 or rec.evidence_availability in ("DIAGNOSTIC_ONLY", "UNAVAILABLE_MISSING")) else "clean"
            )
            sup_str = "supported" if rec.logged_supported else "unsupported"
            grp = Group(h, obs_q, sup_str)
            fact_pred = tuple(map(float, factual_preds[h][idx]))
            cal_obs = Observation(
                window=source_window_id,
                episode=f"{dataset_label}__{episode_id}",
                origin_s=int(round(dec.origin_s)),
                target_s=int(round(dec.target_s)),
                group=grp,
                prediction=fact_pred,
                truth=truth_vec,
                forecast_action=logged_k,
                applied_action=applied_k,
                selected_action=gate_dec.selected_action_k,
            )
            cal_observations.append(cal_obs)

            # Evaluate factual logged-action coverage STRICTLY when matched & supported & intervals exist
            iv = synth_bank.interval(grp, fact_pred, logged_k, mode="grouped")
            if iv is not None and forecast_matches_applied:
                lo, hi = iv
                covered = bool(((lo <= y_arr) & (y_arr <= hi)).all())
                width = (hi - lo).tolist()
            else:
                covered = None
                width = None

            if rec.retained:
                if covered is None:
                    retained_all_intervals_present = False
                else:
                    retained_covered_flags.append(covered)

            hyp_records[h].append(
                {
                    "dataset": dataset_label,
                    "source_window_id": source_window_id,
                    "episode_id": episode_id,
                    "origin_s": int(round(dec.origin_s)),
                    "target_s": int(round(dec.target_s)),
                    "hypothesis": h,
                    "retained": bool(rec.retained),
                    "quality": obs_q,
                    "logged_supported": bool(rec.logged_supported),
                    "forecast_matches_applied": forecast_matches_applied,
                    "interval_available": iv is not None and forecast_matches_applied,
                    "covered": covered,
                    "width_Tcw_returnPipe_k": float(width[0]) if width is not None else None,
                    "width_Tcw_supply_k": float(width[1]) if width is not None else None,
                    "width_Tchw_supply_k": float(width[2]) if width is not None else None,
                }
            )

        matches_logged = (
            gate_dec.selected_action_k is not None
            and abs(float(gate_dec.selected_action_k) - logged_k) <= 1e-9
        )
        factual_retained_covered = (
            all(retained_covered_flags)
            if (retained_all_intervals_present and retained_covered_flags)
            else None
        )

        origin_records.append(
            {
                "dataset": dataset_label,
                "split": split_name,
                "episode_id": episode_id,
                "source_window_id": source_window_id,
                "origin_s": int(round(dec.origin_s)),
                "target_s": int(round(dec.target_s)),
                "logged_action_k": logged_k,
                "applied_action_k": applied_k,
                "forecast_matches_applied": forecast_matches_applied,
                "retained_count": int(dec.retained_count),
                "retained_hypotheses": "|".join(dec.retained_hypotheses),
                "excluded_hypotheses": "|".join(dec.excluded_hypotheses),
                "hypothesis_set_complete": True,
                "decision_status": gate_dec.decision_status,
                "selected_action_k": gate_dec.selected_action_k,
                "matches_logged_action": bool(matches_logged),
                "agreement_index": float(gate_dec.agreement_index),
                "evidence_complete": bool(gate_dec.evidence_complete),
                "empty_union": bool(gate_dec.empty_union),
                "empty_hypotheses": bool(gate_dec.empty_hypotheses),
                "c10_low_authorized": bool(gate_dec.c10_authorized[LOW_K]),
                "c10_high_authorized": bool(gate_dec.c10_authorized[HIGH_K]),
                "abstention_reason_codes": "|".join(gate_dec.abstention_reason_codes),
                "tie_break": gate_dec.tie_break or "",
                "blocked_bank_status": blocked_dec.decision_status,
                "blocked_bank_reasons": "|".join(blocked_dec.abstention_reason_codes),
                "factual_retained_covered": factual_retained_covered,
                "control_authorized": False,
                "evidence_tier": TIER,
            }
        )

    return origin_records, cal_observations, hyp_records


def summarize_contract_slice(
    *,
    name: str,
    origin_df: pd.DataFrame,
    hyp_df: pd.DataFrame,
    synth_bank: Bank,
    blocked_bank: Bank,
    cal_observations: Sequence[Observation],
    eval_windows: set[str],
) -> dict[str, Any]:
    """Summarize counterfactual screening/agreement/matching AND factual coverage separately."""
    n = int(len(origin_df))
    if n == 0:
        raise ContractValidationError(f"Empty evaluation slice {name!r}")

    # Conformal C10 factual evaluation (window-level joint trajectory coverage)
    factual_all = evaluate_conformal_bank(
        synth_bank, cal_observations, evaluation_windows=eval_windows, mode="grouped", selected=False
    )
    factual_selected = evaluate_conformal_bank(
        synth_bank, cal_observations, evaluation_windows=eval_windows, mode="grouped", selected=True
    )
    blocked_eval = evaluate_conformal_bank(
        blocked_bank, cal_observations, evaluation_windows=eval_windows, mode="grouped", selected=False
    )

    reason_counts = Counter()
    for codes in origin_df["abstention_reason_codes"]:
        if isinstance(codes, str) and codes:
            for c in codes.split("|"):
                reason_counts[c] += 1

    rec_mask = origin_df["decision_status"] == "RECOMMEND"
    match_mask = origin_df["matches_logged_action"].astype(bool)
    agree_vals = origin_df["agreement_index"].to_numpy(dtype=float)

    per_hypothesis_factual: dict[str, Any] = {}
    for h in HYPOTHESES:
        sub = hyp_df[hyp_df["hypothesis"] == h]
        avail = sub["interval_available"].astype(bool)
        sup = sub["logged_supported"].astype(bool)
        n_h = int(len(sub))
        n_avail = int(avail.sum())
        cov_series = sub.loc[avail, "covered"].astype(bool)
        per_hypothesis_factual[h] = {
            "total_origins": n_h,
            "logged_supported": int(sup.sum()),
            "logged_unsupported_or_abstained": int(n_h - n_avail),
            "factual_matched_evaluated": n_avail,
            "factual_covered": int(cov_series.sum()) if n_avail else 0,
            "factual_coverage_rate": float(cov_series.mean()) if n_avail else None,
            "mean_width_k": (
                [
                    float(sub.loc[avail, "width_Tcw_returnPipe_k"].mean()),
                    float(sub.loc[avail, "width_Tcw_supply_k"].mean()),
                    float(sub.loc[avail, "width_Tchw_supply_k"].mean()),
                ]
                if n_avail
                else None
            ),
        }

    # Window-level breakdown preserving zero-support / abstaining / incomplete windows in full denominator
    per_window = []
    for wid in sorted(eval_windows):
        wdf = origin_df[origin_df["source_window_id"] == wid]
        w_n = int(len(wdf))
        w_rec = int((wdf["decision_status"] == "RECOMMEND").sum())
        w_abs = int((wdf["decision_status"] == "ABSTAIN").sum())
        w_fact = wdf["factual_retained_covered"].dropna()
        per_window.append(
            {
                "source_window_id": wid,
                "origins": w_n,
                "recommend": w_rec,
                "abstain": w_abs,
                "missing_evidence": int((~wdf["evidence_complete"]).sum()),
                "mean_agreement_index": float(wdf["agreement_index"].mean()) if w_n else None,
                "matched_logged": int(wdf["matches_logged_action"].sum()),
                "factual_retained_evaluated": int(len(w_fact)),
                "factual_retained_covered": int(w_fact.astype(bool).sum()) if len(w_fact) else 0,
                "factual_retained_coverage": float(w_fact.astype(bool).mean()) if len(w_fact) else None,
            }
        )

    fact_all_ret = origin_df["factual_retained_covered"].dropna()
    return json_safe(
        {
            "slice": name,
            "windows_total": len(eval_windows),
            "total_origins": n,
            "counterfactual_gate_screening": {
                "recommend": int(rec_mask.sum()),
                "abstain_null_selections": int((~rec_mask).sum()),
                "recommend_low": int((origin_df["selected_action_k"] == LOW_K).sum()),
                "recommend_high": int((origin_df["selected_action_k"] == HIGH_K).sum()),
                "evidence_complete": int(origin_df["evidence_complete"].sum()),
                "missing_evidence_origins": int((~origin_df["evidence_complete"]).sum()),
                "empty_union": int(origin_df["empty_union"].sum()),
                "empty_hypotheses": int(origin_df["empty_hypotheses"].sum()),
                "agreement_index": {
                    "mean": float(agree_vals.mean()),
                    "min": float(agree_vals.min()),
                    "max": float(agree_vals.max()),
                    "exact_0": int((agree_vals == 0.0).sum()),
                    "exact_0_5": int((agree_vals == 0.5).sum()),
                    "exact_1": int((agree_vals == 1.0).sum()),
                },
                "retained_count": {
                    "mean": float(origin_df["retained_count"].mean()),
                    "min": int(origin_df["retained_count"].min()),
                    "max": int(origin_df["retained_count"].max()),
                },
                "silent_hypothesis_deletions": int((~origin_df["hypothesis_set_complete"]).sum()),
                "abstention_reason_counts": dict(sorted(reason_counts.items())),
                "blocked_bank_abstain": int((origin_df["blocked_bank_status"] == "ABSTAIN").sum()),
                "unauthorized_control_count": int(origin_df["control_authorized"].sum()),
            },
            "logged_action_matching": {
                "forecast_matches_applied": int(origin_df["forecast_matches_applied"].sum()),
                "recommend_and_matches_logged": int((rec_mask & match_mask).sum()),
                "recommend_and_differs_from_logged": int((rec_mask & ~match_mask).sum()),
                "abstained": int((~rec_mask).sum()),
            },
            "factual_logged_action_evaluation": {
                "c10_joint_all_matched": factual_all,
                "c10_joint_selected_only": factual_selected,
                "c10_blocked_bank_check": blocked_eval,
                "retained_all_covered_origins": {
                    "evaluated_origins": int(len(fact_all_ret)),
                    "not_evaluated_origins": int(n - len(fact_all_ret)),
                    "covered_origins": int(fact_all_ret.astype(bool).sum()) if len(fact_all_ret) else 0,
                    "coverage_rate": float(fact_all_ret.astype(bool).mean()) if len(fact_all_ret) else None,
                },
                "per_hypothesis": per_hypothesis_factual,
            },
            "per_window": per_window,
        }
    )


def evaluate_forecast_to_decision_contract(
    *,
    frames: Mapping[str, pd.DataFrame],
    specs: Mapping[str, Mapping[str, Any]],
    c05_contract: Mapping[str, Any],
    c08_bank: Mapping[str, RidgeActionPredictor],
    rules: TrainDerivedRules,
    c09_cfg: Mapping[str, Any],
    synth_bank: Bank,
    blocked_bank: Bank,
    cost: Cost,
) -> dict[str, Any]:
    """Run full synthetic forecast-to-decision contract evaluation on tune + C06 fixtures."""
    support_models = build_frozen_support_models(frames, specs, c08_bank, c09_cfg["actions_k"])
    tune_ids = sorted(k for k, s in specs.items() if s["split"] == "tune")
    tune_windows = set(c05_contract["source_window_ids"]["tune"])

    tune_rows: list[dict[str, Any]] = []
    tune_obs: list[Observation] = []
    tune_hyp: dict[str, list[dict[str, Any]]] = {h: [] for h in HYPOTHESES}

    for eid in tune_ids:
        o_rows, c_obs, h_rows = _replay_episode_contract(
            dataset_label="clean_tune",
            episode_id=eid,
            source_window_id=specs[eid]["source_window_id"],
            split_name="tune",
            obs_frame=frames[eid],
            clean_ref_frame=frames[eid],
            ep_spec=specs[eid],
            c08_bank=c08_bank,
            support_models=support_models,
            rules=rules,
            c09_cfg=c09_cfg,
            synth_bank=synth_bank,
            blocked_bank=blocked_bank,
            cost=cost,
        )
        tune_rows.extend(o_rows)
        tune_obs.extend(c_obs)
        for h in HYPOTHESES:
            tune_hyp[h].extend(h_rows[h])

    tune_origin_df = pd.DataFrame(tune_rows)
    tune_hyp_df = pd.DataFrame([r for h in HYPOTHESES for r in tune_hyp[h]])
    tune_summary = summarize_contract_slice(
        name="clean_tune",
        origin_df=tune_origin_df,
        hyp_df=tune_hyp_df,
        synth_bank=synth_bank,
        blocked_bank=blocked_bank,
        cal_observations=tune_obs,
        eval_windows=tune_windows,
    )

    # C06 development fixtures (strictly leakage-safe: clean truth preserved separately)
    manifest_info = load_and_validate_quality_manifest(QUALITY_MANIFEST_PATH)
    fx_rows: list[dict[str, Any]] = []
    fx_obs: list[Observation] = []
    fx_hyp: dict[str, list[dict[str, Any]]] = {h: [] for h in HYPOTHESES}
    fx_summaries: dict[str, Any] = {}

    for fx in manifest_info["fixtures"]:
        eid = fx.source_episode_id
        clean_df = frames[eid]
        clean_copy = clean_df.copy(deep=True)
        corrupted_df, _ = apply_quality_fixture(clean_df, fx)
        pd.testing.assert_frame_equal(clean_df, clean_copy)

        o_rows, c_obs, h_rows = _replay_episode_contract(
            dataset_label=fx.fixture_id,
            episode_id=eid,
            source_window_id=fx.source_window_id,
            split_name=fx.split,
            obs_frame=corrupted_df,
            clean_ref_frame=clean_df,
            ep_spec=specs[eid],
            c08_bank=c08_bank,
            support_models=support_models,
            rules=rules,
            c09_cfg=c09_cfg,
            synth_bank=synth_bank,
            blocked_bank=blocked_bank,
            cost=cost,
        )
        for row in o_rows:
            row["fixture_id"] = fx.fixture_id
        fx_rows.extend(o_rows)
        fx_obs.extend(c_obs)
        for h in HYPOTHESES:
            for hrow in h_rows[h]:
                hrow["fixture_id"] = fx.fixture_id
            fx_hyp[h].extend(h_rows[h])

        fx_summaries[fx.fixture_id] = summarize_contract_slice(
            name=fx.fixture_id,
            origin_df=pd.DataFrame(o_rows),
            hyp_df=pd.DataFrame([r for h in HYPOTHESES for r in h_rows[h]]),
            synth_bank=synth_bank,
            blocked_bank=blocked_bank,
            cal_observations=c_obs,
            eval_windows={fx.source_window_id},
        )

    fx_origin_df = pd.DataFrame(fx_rows)
    fx_hyp_df = pd.DataFrame([r for h in HYPOTHESES for r in fx_hyp[h]])
    fx_windows = {fx.source_window_id for fx in manifest_info["fixtures"]}
    fx_aggregate = summarize_contract_slice(
        name="c06_fixtures_aggregate",
        origin_df=fx_origin_df,
        hyp_df=fx_hyp_df,
        synth_bank=synth_bank,
        blocked_bank=blocked_bank,
        cal_observations=fx_obs,
        eval_windows=fx_windows,
    )

    return {
        "tune_origin_df": tune_origin_df,
        "tune_hyp_df": tune_hyp_df,
        "fixture_origin_df": fx_origin_df,
        "fixture_hyp_df": fx_hyp_df,
        "summary": json_safe(
            {
                "checkpoint": CHECKPOINT,
                "evidence_tier": TIER,
                "governance": dict(GOVERNANCE_STATUS),
                "clean_tune": tune_summary,
                "fixtures_aggregate": fx_aggregate,
                "fixtures_by_id": fx_summaries,
            }
        ),
    }
