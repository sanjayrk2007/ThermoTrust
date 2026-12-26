"""Checkpoint C12 — Synthetic forecast-to-decision contract & verification tests."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pytest

from experiments.c05_split import checked
from experiments.c08_train import inputs as load_c08_inputs
from experiments.c12_validate import _build_c09_rules_manifest, _build_synthetic_c08_bank_in_dir, run_c12
from experiments.c12_verify import verify, verify_single_run
from models.calibration import Group, Observation, fit as fit_conformal_bank
from models.hypotheses import HYPOTHESES, HypothesisEvidence, HypothesisManager
from models.monitor import load_c09_config
from models.subsets import config as load_c08_config
from models.report import (
    ContractValidationError,
    TIER,
    build_gate_input_examples,
    build_model_freeze_manifest,
    build_synthetic_conformal_banks,
    load_frozen_c08_bank,
    observable_quality_from_decision,
    summarize_contract_slice,
    verify_model_freeze_manifest,
)
from recovery.gate import HIGH, LOW


@pytest.fixture(scope="module")
def synthetic_upstream(tmp_path_factory):
    root = tmp_path_factory.mktemp("c12_up")
    bank_dir = root / "c08_bank"
    c09_dir = root / "c09_monitor"
    c09_dir.mkdir(parents=True, exist_ok=True)
    contract, specs, _ = checked()
    frames, _ = load_c08_inputs(specs, load_c08_config(contract), synthetic=True)
    train_frames = {k: frames[k] for k, v in specs.items() if v["split"] == "train"}
    _build_synthetic_c08_bank_in_dir(bank_dir, frames=frames, specs=specs, contract=contract)
    c09_cfg, c09_cfg_sha = load_c09_config(Path("configs/c09.yaml"), contract=contract)
    rules_path = _build_c09_rules_manifest(
        c09_dir / "rules_manifest.json",
        train_frames=train_frames,
        specs=specs,
        c09_cfg=c09_cfg,
        c09_cfg_sha=c09_cfg_sha,
        bank_dir=bank_dir,
    )
    c08_bank, _ = load_frozen_c08_bank(bank_dir)
    synth_bank, blocked_bank, scales = build_synthetic_conformal_banks(
        train_frames=train_frames,
        specs=specs,
        c08_bank=c08_bank,
        c05_contract=contract,
        seed=42,
    )
    return {
        "root": root,
        "bank_dir": bank_dir,
        "c09_dir": c09_dir,
        "rules_manifest_path": rules_path,
        "contract": contract,
        "specs": specs,
        "synth_bank": synth_bank,
        "blocked_bank": blocked_bank,
        "scales": scales,
    }


def test_non_synthetic_execution_blocked(tmp_path):
    with pytest.raises(FileNotFoundError, match="BLOCKED_BY_GOVERNANCE"):
        run_c12(out_dir=tmp_path / "real_attempt", synthetic=False)


def test_model_freeze_manifest_integrity_and_tamper_rejection(synthetic_upstream):
    manifest = build_model_freeze_manifest(
        bank_dir=synthetic_upstream["bank_dir"],
        rules_manifest_path=synthetic_upstream["rules_manifest_path"],
        synth_bank=synthetic_upstream["synth_bank"],
        blocked_bank=synthetic_upstream["blocked_bank"],
        c05_contract=synthetic_upstream["contract"],
        seed=42,
    )
    verify_model_freeze_manifest(
        manifest,
        check_tracked_files=True,
        bank_dir=synthetic_upstream["bank_dir"],
        rules_manifest_path=synthetic_upstream["rules_manifest_path"],
    )
    assert manifest["evidence_tier"] == TIER
    assert manifest["recalibration_allowed"] is False
    assert manifest["governance"]["control_authorized"] is False
    assert manifest["governance"]["gate_a_status"] == "BLOCKED"
    assert set(manifest["c08_bank"]["models"]) == set(HYPOTHESES)

    # Any tamper to body breaks freeze_manifest_sha256
    tampered = json.loads(json.dumps(manifest))
    tampered["recalibration_allowed"] = True
    with pytest.raises(ContractValidationError, match="checksum mismatch"):
        verify_model_freeze_manifest(tampered, check_tracked_files=False)

    # Deleting a hypothesis violates 8-hypothesis integrity even if re-signed
    dropped = json.loads(json.dumps(manifest))
    del dropped["c08_bank"]["models"][HYPOTHESES[-1]]
    from models.report import canonical_sha256

    body = {k: v for k, v in dropped.items() if k != "freeze_manifest_sha256"}
    dropped["freeze_manifest_sha256"] = canonical_sha256(body)
    with pytest.raises(ContractValidationError, match="8-hypothesis"):
        verify_model_freeze_manifest(dropped, check_tracked_files=False)


def test_synthetic_vs_blocked_conformal_banks(synthetic_upstream):
    synth_bank = synthetic_upstream["synth_bank"]
    blocked_bank = synthetic_upstream["blocked_bank"]
    contract = synthetic_upstream["contract"]
    real_windows = set(contract["source_window_ids"]["train"]) | set(
        contract["source_window_ids"]["tune"]
    ) | set(contract["source_window_ids"]["calibration"]) | set(
        contract.get("protected", [])
    )
    assert not (synth_bank.windows & real_windows)
    assert len(synth_bank.windows) == 40
    assert len(blocked_bank.windows) == 9
    for h in HYPOTHESES:
        for qual in ("clean", "degraded"):
            g = Group(h, qual, "supported")
            assert synth_bank.counts[g] == 40
            assert synth_bank.grouped[g] is not None
            assert blocked_bank.grouped[g] is None


def test_gate_input_examples_contract_and_blocks(synthetic_upstream):
    payload = build_gate_input_examples(
        synthetic_upstream["synth_bank"],
        synthetic_upstream["blocked_bank"],
    )
    assert payload["control_authorized"] is False
    ex = payload["examples"]
    assert ex["recommend_both_supported_high"]["gate_output"]["selected_action_k"] == HIGH
    assert ex["recommend_both_supported_high"]["gate_output"]["agreement_index"] == 1.0
    assert ex["recommend_single_candidate_partial_agreement"]["gate_output"]["selected_action_k"] == HIGH
    assert ex["recommend_single_candidate_partial_agreement"]["gate_output"]["agreement_index"] == 0.5
    assert ex["abstain_empty_common_set_disjoint"]["gate_output"]["decision_status"] == "ABSTAIN"
    assert "EMPTY_COMMON_SET" in ex["abstain_empty_common_set_disjoint"]["gate_output"]["abstention_reason_codes"]
    assert "CONSTRAINT_VIOLATION" in ex["abstain_constraint_violation"]["gate_output"]["abstention_reason_codes"]
    assert "UNSUPPORTED_ACTION" in ex["abstain_unsupported_action"]["gate_output"]["abstention_reason_codes"]
    assert "CALIBRATION_BLOCKED" in ex["abstain_sparse_uncalibrated_bank"]["gate_output"]["abstention_reason_codes"]
    assert ex["partial_missing_prediction_evidence_incomplete"]["gate_output"]["evidence_complete"] is False
    assert "NO_RETAINED_HYPOTHESIS" in ex["abstain_no_retained_hypothesis"]["gate_output"]["abstention_reason_codes"]
    assert set(ex["abstain_non_synthetic_governance_block"]["gate_output"]["abstention_reason_codes"]) == {
        "CALIBRATION_BLOCKED",
        "UNAPPROVED_LIMITS",
    }
    for item in ex.values():
        assert item["gate_output"]["control_authorized"] is False


def test_observable_quality_classification_uses_no_hidden_truth():
    mgr = HypothesisManager()
    ev = {
        h: HypothesisEvidence(
            hypothesis=h,
            omitted_sensor=None if h == "H0_full" else h.replace("H_omit_", ""),
            evidence_availability="DIAGNOSTIC_ONLY" if h == "H0_full" else "VALID",
            compatible=True,
            excluded_by_rule=False,
            alarm_active=(h == "H0_full"),
            inconsistency_streak=1 if h == "H0_full" else 0,
        )
        for h in HYPOTHESES
    }
    sup = {h: {"low_supported": True, "high_supported": True} for h in HYPOTHESES}
    dec = mgr.evaluate_origin(
        episode_id="ep",
        source_window_id="w1",
        origin_s=600.0,
        target_s=900.0,
        logged_action_k=LOW,
        evidence_by_h=ev,
        candidate_support_by_h=sup,
    )
    q = observable_quality_from_decision(dec)
    assert q["H0_full"] == "degraded"
    assert all(q[h] == "clean" for h in HYPOTHESES[1:])


def test_factual_vs_counterfactual_denominator_and_miss_reporting(synthetic_upstream):
    # Construct narrow 40-window bank whose factual coverage deliberately misses on bad prediction
    scales = (1.0, 1.0, 1.0)
    cal_rows = [
        Observation(
            window=f"tight_{i}",
            episode=f"tight_ep_{i}",
            origin_s=0,
            target_s=300,
            group=Group(h, "clean", "supported"),
            prediction=(300.0, 295.0, 286.0),
            truth=(300.1, 295.0, 286.0),
            forecast_action=LOW,
            applied_action=LOW,
        )
        for i in range(40)
        for h in HYPOTHESES
    ]
    tight_bank = fit_conformal_bank(
        cal_rows, scales, allowed_windows={f"tight_{i}" for i in range(40)}, independent=True
    )
    blocked_bank = synthetic_upstream["blocked_bank"]

    # Evaluation across 2 windows: w_a has 1 factual miss + 1 unsupported origin; w_b is empty match (missing)
    eval_obs = []
    origin_rows = []
    hyp_rows = []
    for origin_s, supported_flag, truth_val, selected in [
        (0, True, (310.0, 295.0, 286.0), LOW),      # deliberate miss!
        (300, False, (300.0, 295.0, 286.0), None),  # unsupported abstain stays in denominator!
    ]:
        origin_rows.append(
            {
                "dataset": "syn_test",
                "split": "tune",
                "episode_id": "ep_a",
                "source_window_id": "w_a",
                "origin_s": origin_s,
                "target_s": origin_s + 300,
                "logged_action_k": LOW,
                "applied_action_k": LOW,
                "forecast_matches_applied": True,
                "retained_count": 8,
                "retained_hypotheses": "|".join(HYPOTHESES),
                "excluded_hypotheses": "",
                "hypothesis_set_complete": True,
                "decision_status": "RECOMMEND" if selected is not None else "ABSTAIN",
                "selected_action_k": selected,
                "matches_logged_action": selected == LOW,
                "agreement_index": 1.0 if selected is not None else 0.0,
                "evidence_complete": True,
                "empty_union": selected is None,
                "empty_hypotheses": False,
                "c10_low_authorized": selected is not None,
                "c10_high_authorized": False,
                "abstention_reason_codes": "" if selected is not None else "UNSUPPORTED_ACTION",
                "tie_break": "",
                "blocked_bank_status": "ABSTAIN",
                "blocked_bank_reasons": "CALIBRATION_BLOCKED",
                "factual_retained_covered": False if supported_flag else None,
                "control_authorized": False,
                "evidence_tier": TIER,
            }
        )
        for h in HYPOTHESES:
            grp = Group(h, "clean", "supported" if supported_flag else "unsupported")
            eval_obs.append(
                Observation(
                    window="w_a",
                    episode="ep_a",
                    origin_s=origin_s,
                    target_s=origin_s + 300,
                    group=grp,
                    prediction=(300.0, 295.0, 286.0),
                    truth=truth_val,
                    forecast_action=LOW,
                    applied_action=LOW,
                    selected_action=selected,
                )
            )
            hyp_rows.append(
                {
                    "dataset": "syn_test",
                    "source_window_id": "w_a",
                    "episode_id": "ep_a",
                    "origin_s": origin_s,
                    "target_s": origin_s + 300,
                    "hypothesis": h,
                    "retained": True,
                    "quality": "clean",
                    "logged_supported": supported_flag,
                    "forecast_matches_applied": True,
                    "interval_available": supported_flag,
                    "covered": False if supported_flag else None,
                    "width_Tcw_returnPipe_k": 0.2 if supported_flag else None,
                    "width_Tcw_supply_k": 0.2 if supported_flag else None,
                    "width_Tchw_supply_k": 0.2 if supported_flag else None,
                }
            )

    summary = summarize_contract_slice(
        name="synthetic_miss_test",
        origin_df=pd.DataFrame(origin_rows),
        hyp_df=pd.DataFrame(hyp_rows),
        synth_bank=tight_bank,
        blocked_bank=blocked_bank,
        cal_observations=eval_obs,
        eval_windows={"w_a", "w_b"},
    )
    # Must preserve incomplete window w_b and unsupported abstained origin in denominator
    assert summary["windows_total"] == 2
    assert summary["total_origins"] == 2
    assert summary["counterfactual_gate_screening"]["abstain_null_selections"] == 1
    assert summary["factual_logged_action_evaluation"]["c10_joint_all_matched"]["joint_coverage"] is None
    assert summary["factual_logged_action_evaluation"]["c10_joint_all_matched"]["incomplete_windows"] == 1
    assert summary["factual_logged_action_evaluation"]["c10_joint_all_matched"]["no_match_windows"] == 1
    assert summary["factual_logged_action_evaluation"]["per_hypothesis"]["H0_full"]["factual_coverage_rate"] == 0.0
    assert summary["factual_logged_action_evaluation"]["per_hypothesis"]["H0_full"]["logged_unsupported_or_abstained"] == 1


def test_c12_cli_determinism_and_tamper_detection(tmp_path, synthetic_upstream):
    run1 = tmp_path / "run_01"
    run2 = tmp_path / "run_02"
    summary1 = run_c12(
        out_dir=run1,
        synthetic=True,
        seed=42,
        bank_dir=synthetic_upstream["bank_dir"],
        c09_dir=synthetic_upstream["c09_dir"],
    )
    run_c12(
        out_dir=run2,
        synthetic=True,
        seed=42,
        bank_dir=synthetic_upstream["bank_dir"],
        c09_dir=synthetic_upstream["c09_dir"],
    )

    with pytest.raises(FileExistsError):
        run_c12(out_dir=run1, synthetic=True, seed=42)

    assert summary1["evidence_tier"] == TIER
    verified = verify(run1, run2)
    assert verified["mismatches"] == []
    assert verified["reproducible"] is True
    assert verified["unauthorized_control_count"] == 0
    assert verified["tune_origins"] == 4560
    assert verified["fixture_origins"] == 2850

    for f in (run1 / "figures").glob("*.svg"):
        assert "SYNTHETIC ONLY" in "".join(ElementTree.parse(f).getroot().itertext())

    # Tampering audit report or CSVs must fail independent verification
    report_path = run2 / "c12_audit_report.json"
    orig_report = report_path.read_bytes()
    bad_report = json.loads(orig_report)
    bad_report["clean_tune"]["counterfactual_gate_screening"]["recommend"] += 1
    report_path.write_text(json.dumps(bad_report))
    with pytest.raises(ValueError, match="recommend count mismatch"):
        verify_single_run(run2)
    report_path.write_bytes(orig_report)

    csv_path = run2 / "clean_tune_decisions.csv"
    orig_csv = csv_path.read_text(encoding="utf-8")
    lines = orig_csv.splitlines()
    csv_path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="total_origins mismatch"):
        verify_single_run(run2)
    csv_path.write_text(orig_csv, encoding="utf-8")
