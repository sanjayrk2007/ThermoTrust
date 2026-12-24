"""Checkpoint C09A regression & verification test suite."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.c05_split import checked, digest
from experiments.c08_train import inputs as load_c08_inputs
from experiments.c09a_diagnostics import run_c09a
from experiments.c09a_verify import compare_runs, verify_single_run
from models.features import COMMAND, TARGETS, build_episode
from models.hypotheses import HYPOTHESES
from models.monitor import (
    ActionSupportModel,
    MonitorConfigError,
    MonitorRuntimeError,
    TrainDerivedRules,
    derive_training_rules,
    load_c09_config,
)
from models.monitor_diagnostics import (
    DEFAULT_C09A_PROTOCOL,
    OMIT_ONE_CROSS_PREDICTOR,
    analyze_m2_support_breakdown,
    analyze_residual_masking_for_fixture,
    analyze_temporal_detection_for_fixture,
    analyze_threshold_decomposition,
    compute_independent_static_vs_dynamic,
    compute_oof_residual_bundle,
    derive_c09a_method_rules,
    evaluate_episode_diagnostics,
    load_c09a_protocol,
    run_cusum_channel,
    run_ewma_channel,
)
from models.predictor import PredictorConfig, RidgeActionPredictor


def test_ewma_causal_signed_and_reset():
    z = np.array([0.0, 2.0, 2.0, np.nan, -3.0, -3.0], dtype=float)
    ew = run_ewma_channel(z, lam=0.2, init_value=0.0)
    assert ew[0] == pytest.approx(0.0)
    assert ew[1] == pytest.approx(0.4)
    assert ew[2] == pytest.approx(0.4 + 0.8 * 0.4)
    assert np.isnan(ew[3])
    # Must reset cleanly to 0 before step 4 (no positive carryover)
    assert ew[4] == pytest.approx(-0.6)
    assert ew[5] == pytest.approx(-0.6 + 0.8 * (-0.6))


def test_ewma_invalid_mask_and_lambda_validation():
    z = np.array([1.0, 1.0, 1.0], dtype=float)
    mask = np.array([True, False, True], dtype=bool)
    ew = run_ewma_channel(z, valid_mask=mask, lam=0.5)
    assert ew[0] == pytest.approx(0.5)
    assert np.isnan(ew[1])
    assert ew[2] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        run_ewma_channel(z, lam=0.0)
    with pytest.raises(ValueError):
        run_ewma_channel(z, lam=1.5)


def test_cusum_two_sided_and_reset():
    z = np.array([0.0, 2.0, 2.0, np.nan, -2.5, -2.5], dtype=float)
    sp, sn, sm = run_cusum_channel(z, k_ref=0.5)
    assert sp[0] == 0.0 and sn[0] == 0.0
    assert sp[1] == pytest.approx(1.5) and sn[1] == 0.0
    assert sp[2] == pytest.approx(3.0) and sm[2] == pytest.approx(3.0)
    assert np.isnan(sp[3]) and np.isnan(sn[3]) and np.isnan(sm[3])
    # Must reset both accumulators after missing reading
    assert sp[4] == 0.0 and sn[4] == pytest.approx(2.0) and sm[4] == pytest.approx(2.0)
    assert sn[5] == pytest.approx(4.0) and sm[5] == pytest.approx(4.0)
    with pytest.raises(ValueError):
        run_cusum_channel(z, k_ref=-0.1)


def test_protocol_loads_and_blocks_control_claims():
    contract, _, _ = checked()
    cfg, sha = load_c09a_protocol(DEFAULT_C09A_PROTOCOL, contract=contract)
    assert cfg["checkpoint"] == "C09A"
    assert cfg["governance"]["control_authorized"] is False
    assert cfg["governance"]["calibrated_bounds_claimed"] is False
    assert len(sha) == 64


def test_oof_bundle_rejects_tune_or_non_train_frames():
    contract, specs, _ = checked()
    proto_cfg, _ = load_c09a_protocol(DEFAULT_C09A_PROTOCOL, contract=contract)
    tune_eid = sorted(contract["episode_ids"]["tune"])[0]
    with pytest.raises(MonitorRuntimeError):
        compute_oof_residual_bundle({tune_eid: pd.DataFrame()}, specs, proto_cfg)


def test_synthetic_end_to_end_reproducibility_and_tamper_rejection(tmp_path: Path):
    run1 = tmp_path / "syn1"
    run2 = tmp_path / "syn2"
    run_c09a(bank_dir=tmp_path / "missing_bank", baseline_dir=None, out_dir=run1, synthetic=True)
    run_c09a(bank_dir=run1 / "synthetic_c08_bank", baseline_dir=None, out_dir=run2, synthetic=True)

    comp = compare_runs(run1, run2)
    assert comp["reproducible"] is True
    assert comp["evidence_tier"] == "SYNTHETIC_ONLY"
    assert comp["mismatches"] == []
    assert comp["compared_files"] == 21  # 22 required files minus runtime.json

    # Tamper with rules hash -> verifier must reject
    rm_path = run1 / "c09a_rules_manifest.json"
    rm = json.loads(rm_path.read_text(encoding="utf-8"))
    rm["rules"]["m3_lambda"] = 0.99
    rm_path.write_text(json.dumps(rm), encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt C09A rules manifest"):
        verify_single_run(run1)


def test_future_perturbation_invariance_and_missing_target_safety(tmp_path: Path):
    contract, specs, _ = checked()
    proto_cfg, proto_sha = load_c09a_protocol(DEFAULT_C09A_PROTOCOL, contract=contract)
    c09_cfg, c09_sha = load_c09_config(contract=contract)
    import yaml

    c08_cfg = yaml.safe_load(Path("configs/c08.yaml").read_text(encoding="utf-8"))
    frames, _ = load_c08_inputs(specs, c08_cfg, synthetic=True)
    train_frames = {eid: frames[eid] for eid in sorted(specs) if specs[eid]["split"] == "train"}

    bank = {}
    sup_models = {}
    for h in HYPOTHESES:
        t_eps = [build_episode(train_frames[eid], eid, specs[eid], subset=h) for eid in sorted(train_frames)]
        t_specs = {ep.episode_id: specs[ep.episode_id] for ep in t_eps}
        m = RidgeActionPredictor(PredictorConfig(subset=h, alpha=0.1)).fit(t_eps, t_specs)
        bank[h] = m
        sup_models[h] = ActionSupportModel.from_training_episodes(t_eps, m.preprocessor, h)

    frozen_rules = derive_training_rules(train_frames, specs, c09_cfg, c09_sha)
    oof = compute_oof_residual_bundle(train_frames, specs, proto_cfg)
    c09a_rules = derive_c09a_method_rules(oof, proto_cfg, proto_sha)

    tune_eid = sorted(contract["episode_ids"]["tune"])[0]
    clean_ep = frames[tune_eid].copy(deep=True)
    future_pert = frames[tune_eid].copy(deep=True)
    # Perturb only steps >= 150
    future_pert.loc[future_pert["step_idx"] >= 150, "Tcw_returnPipe"] += 15.0

    d_clean = evaluate_episode_diagnostics(
        clean_ep, specs[tune_eid], bank=bank, support_models=sup_models,
        frozen_rules=frozen_rules, c09a_rules=c09a_rules, c09_cfg=c09_cfg,
    )
    d_pert = evaluate_episode_diagnostics(
        future_pert, specs[tune_eid], bank=bank, support_models=sup_models,
        frozen_rules=frozen_rules, c09a_rules=c09a_rules, c09_cfg=c09_cfg,
    )

    pre = d_clean["origin_step_idx"] < 150
    for col in ("m0_max_z", "m1_alarm", "m2_alarm", "m3_alarm", "m4_alarm", "res_h0_Tcw_returnPipe"):
        pd.testing.assert_series_equal(d_clean.loc[pre, col], d_pert.loc[pre, col], check_exact=False, atol=1e-12)

    # Missing target reading must never trigger H0 exclusion and must stay NaN residual
    miss_ep = frames[tune_eid].copy(deep=True)
    miss_ep.loc[miss_ep["step_idx"].between(50, 60), list(TARGETS)] = np.nan
    d_miss = evaluate_episode_diagnostics(
        miss_ep, specs[tune_eid], bank=bank, support_models=sup_models,
        frozen_rules=frozen_rules, c09a_rules=c09a_rules, c09_cfg=c09_cfg,
    )
    assert not bool(d_miss["m0_excluded"].any())
    assert d_miss.loc[d_miss["origin_step_idx"].between(50, 60), "m0_evidence_availability"].eq("UNAVAILABLE_MISSING").all()


def test_suspect_channel_cross_prediction_mapping_integrity():
    for t in TARGETS:
        h = OMIT_ONE_CROSS_PREDICTOR[t]
        assert h == f"H_omit_{t}"
        assert h in HYPOTHESES


def test_temporal_detection_censoring_and_active_vs_post():
    base = pd.DataFrame({
        "episode_id": ["e1"] * 10,
        "source_window_id": ["w1"] * 10,
        "origin_step_idx": list(range(2, 12)),
        "origin_s": [i * 300.0 for i in range(2, 12)],
        "target_s": [(i + 1) * 300.0 for i in range(2, 12)],
        "m0_alarm": [False] * 10,
        "m1_alarm": [False] * 10,
        "m2_alarm": [False] * 10,
        "m3_alarm": [False] * 10,
        "m4_alarm": [False] * 10,
        "m0_excluded": [False] * 10,
    })
    dirty = base.copy()
    # Clean already alarming at step 4 -> must NOT count as incremental detection
    base.loc[base["origin_step_idx"] == 4, "m0_alarm"] = True
    dirty.loc[dirty["origin_step_idx"] == 4, "m0_alarm"] = True
    # M1 incremental alarm at step 6 (start=4 -> delay = 600 s)
    dirty.loc[dirty["origin_step_idx"] == 6, "m1_alarm"] = True
    # M0 exclusion only after event ends (end=8)
    dirty.loc[dirty["origin_step_idx"] >= 8, "m0_excluded"] = True
    fx_meta = {
        "fixture_id": "fx_test",
        "affected_sensor": "Tcw_returnPipe",
        "transformation_type": "constant_offset",
        "start_step": 4,
        "end_step": 8,
    }
    res = analyze_temporal_detection_for_fixture(base, dirty, fx_meta)
    assert res["methods"]["M0_frozen_c09"]["active_detected"] is False
    assert res["methods"]["M0_frozen_c09"]["latency_status"] == "CENSORED_UNDETECTED"
    assert res["methods"]["M0_frozen_c09"]["time_to_first_incremental_alarm_s"] is None
    assert res["methods"]["M1_channel_specific"]["active_detected"] is True
    assert res["methods"]["M1_channel_specific"]["time_to_first_incremental_alarm_s"] == pytest.approx(600.0)
    assert res["m0_active_exclusions"] == 0
    assert res["m0_post_event_exclusions"] == 4
    assert res["m0_exclusion_only_after_event"] is True


def test_independent_static_vs_dynamic_detects_divergence_and_unavailable():
    contract, specs, _ = checked()
    tune_eid = sorted(contract["episode_ids"]["tune"])[0]
    tune_wid = specs[tune_eid]["source_window_id"]
    base_t = float(specs[tune_eid]["start_time_s"])

    # Build 2 synthetic origins; at origin 0 H0_full is excluded (retained=False) and was the only vetoer
    # -> static all-8 has common_low=False, dynamic C09 retained has common_low=True!
    reason_rows = []
    origin_rows = []
    for i in range(2):
        os_ = base_t + (i + 3) * 300.0
        ts_ = os_ + 300.0
        for h in HYPOTHESES:
            retained = not (i == 0 and h == "H0_full")
            low_sup = False if (i == 0 and h == "H0_full") else True
            high_sup = True if (i == 1) else False
            reason_rows.append({
                "episode_id": tune_eid,
                "source_window_id": tune_wid,
                "origin_s": os_,
                "target_s": ts_,
                "hypothesis": h,
                "low_supported": low_sup,
                "high_supported": high_sup,
                "retained": retained,
            })
        origin_rows.append({
            "episode_id": tune_eid,
            "source_window_id": tune_wid,
            "origin_s": os_,
            "target_s": ts_,
            "common_low_supported": True,
            "common_high_supported": (i == 1),
            "common_both_supported": (i == 1),
            "common_any_supported": True,
            "abstention_signal": False,
            "h0_excluded": (i == 0),
            "ambiguity": True,
        })
    res = compute_independent_static_vs_dynamic(
        pd.DataFrame(origin_rows), pd.DataFrame(reason_rows), specs, [tune_eid], clean_h0_alarms=0
    )
    assert res["status"] == "VERIFIED_INDEPENDENT"
    assert res["B_static_all_eight"]["common_low"] == 1
    assert res["C_frozen_dynamic_c09"]["common_low"] == 2
    assert res["delta_dynamic_minus_static"]["common_low"] == 1
    assert res["C_frozen_dynamic_c09"]["h0_exclusions"] == 1

    # Missing baseline must return UNAVAILABLE, never fabricated zeros
    unavail = compute_independent_static_vs_dynamic(None, None, specs, [tune_eid], clean_h0_alarms=0)
    assert unavail["status"] == "UNAVAILABLE"
    assert unavail["B_static_all_eight"]["status"] == "UNAVAILABLE"
    assert unavail["C_frozen_dynamic_c09"]["status"] == "UNAVAILABLE"


def test_residual_masking_reduction_fraction_amplification_and_zero_denom():
    def _mk(y_vals, p_vals):
        data = {
            "episode_id": ["e1"] * len(y_vals),
            "source_window_id": ["w1"] * len(y_vals),
            "origin_step_idx": list(range(2, 2 + len(y_vals))),
            "origin_s": [i * 300.0 for i in range(2, 2 + len(y_vals))],
            "target_s": [(i + 1) * 300.0 for i in range(2, 2 + len(y_vals))],
            "m0_dominant_target": ["Tcw_returnPipe"] * len(y_vals),
        }
        for t in TARGETS:
            data[f"yobs_{t}"] = list(y_vals)
            data[f"pred_h0_{t}"] = list(p_vals)
            data[f"res_h0_{t}"] = [y - p for y, p in zip(y_vals, p_vals)]
            data[f"res_cross_{t}"] = [y - p for y, p in zip(y_vals, p_vals)]
            data[f"z_abs_h0_{t}"] = [abs(y - p) for y, p in zip(y_vals, p_vals)]
        return pd.DataFrame(data)

    clean = _mk([300.0, 300.0, 300.0], [300.0, 300.0, 300.0])
    # Amplification: dy_obs = +1.0, dy_pred = -0.5 -> dr = +1.5 -> 1 - 1.5/1.0 = -0.5
    amp = _mk([301.0, 301.0, 301.0], [299.5, 299.5, 299.5])
    fx = {
        "fixture_id": "fx_amp",
        "affected_sensor": "Tcw_returnPipe",
        "transformation_type": "constant_offset",
        "start_step": 2,
        "end_step": 5,
    }
    res_amp = analyze_residual_masking_for_fixture(clean, amp, fx)
    pt = res_amp["per_target"]["Tcw_returnPipe"]
    assert pt["median_signed_delta_pred_over_delta_obs_ratio"] == pytest.approx(-0.5)
    assert pt["abs_residual_reduction_fraction_1_minus_mean_abs_dr_over_mean_abs_dy_obs"] == pytest.approx(-0.5)
    assert pt["abs_residual_reduction_n_paired"] == 3

    # Zero denominator guard: dy_obs == 0 -> reduction fraction must be None
    res_zero = analyze_residual_masking_for_fixture(clean, clean, fx)
    pt_z = res_zero["per_target"]["Tcw_returnPipe"]
    assert pt_z["abs_residual_reduction_fraction_1_minus_mean_abs_dr_over_mean_abs_dy_obs"] is None
    assert pt_z["abs_residual_reduction_n_paired"] == 3


def test_m2_support_breakdown_separates_raw_incremental_and_predictor_support():
    clean = pd.DataFrame({
        "episode_id": ["e1", "e1"],
        "source_window_id": ["w1", "w1"],
        "origin_step_idx": [10, 11],
        "origin_s": [3000.0, 3300.0],
        "target_s": [3300.0, 3600.0],
        "m2_alarm": [True, False],
        **{f"m2_flag_{t}": [t == "Tcw_supply", False] for t in TARGETS},
    })
    dirty = pd.DataFrame({
        "fixture_id": ["fx1", "fx1"],
        "is_active_window": [True, True],
        "episode_id": ["e1", "e1"],
        "source_window_id": ["w1", "w1"],
        "origin_step_idx": [10, 11],
        "origin_s": [3000.0, 3300.0],
        "target_s": [3300.0, 3600.0],
        "support_stratum": ["DIAGNOSTIC_ONLY_UNSUPPORTED", "DIAGNOSTIC_ONLY_UNSUPPORTED"],
        "m2_alarm": [True, True],  # origin 10 is raw-only (clean was True); origin 11 is incremental
        "m2_flag_Tcw_returnPipe": [False, True],
        "m2_flag_Tcw_supply": [True, True],
        "m2_flag_Tchw_supply": [False, False],
        "m2_cross_evidence_availability_Tcw_returnPipe": ["VALID_SUPPORTED", "VALID_SUPPORTED"],
        "m2_cross_evidence_availability_Tcw_supply": ["VALID_SUPPORTED", "DIAGNOSTIC_ONLY_UNSUPPORTED"],
        "m2_cross_evidence_availability_Tchw_supply": ["VALID_SUPPORTED", "VALID_SUPPORTED"],
    })
    bd = analyze_m2_support_breakdown(clean, dirty)
    ol = bd["aggregate"]["origin_level"]
    pl = bd["aggregate"]["predictor_level"]
    assert ol["raw_active_m2_alarm_origins"] == 2
    assert ol["incremental_m2_alarm_origins"] == 1
    assert ol["incremental_multiple_triggering_predictors_origins"] == 1
    assert ol["incremental_at_least_one_triggering_predictor_supported_origins"] == 1
    assert ol["incremental_all_triggering_predictors_supported_origins"] == 0
    assert pl["incremental_total_triggers"] == 2
    assert pl["incremental_by_predictor_support"]["VALID_SUPPORTED"] == 1
    assert pl["incremental_by_predictor_support"]["DIAGNOSTIC_ONLY_UNSUPPORTED"] == 1


def test_verifier_rejects_duplicate_missing_altered_boundary_and_bad_classification(tmp_path: Path):
    import shutil

    run_dir = tmp_path / "syn"
    run_c09a(bank_dir=tmp_path / "missing_bank", baseline_dir=None, out_dir=run_dir, synthetic=True)
    verify_single_run(run_dir)

    # 1. Duplicate origin row
    bad_dup = tmp_path / "bad_dup"
    shutil.copytree(run_dir, bad_dup)
    c_df = pd.read_csv(bad_dup / "clean_tune_diagnostics.csv")
    pd.concat([c_df, c_df.iloc[[0]]], ignore_index=True).to_csv(bad_dup / "clean_tune_diagnostics.csv", index=False)
    with pytest.raises(ValueError, match="Duplicate origin keys"):
        verify_single_run(bad_dup)

    # 2. Missing row
    bad_miss = tmp_path / "bad_miss"
    shutil.copytree(run_dir, bad_miss)
    c_df.iloc[1:].to_csv(bad_miss / "clean_tune_diagnostics.csv", index=False)
    with pytest.raises(ValueError, match="row count"):
        verify_single_run(bad_miss)

    # 3. Altered timing
    bad_time = tmp_path / "bad_time"
    shutil.copytree(run_dir, bad_time)
    t_df = c_df.copy()
    t_df.loc[0, "target_s"] = t_df.loc[0, "origin_s"] + 600.0
    t_df.to_csv(bad_time / "clean_tune_diagnostics.csv", index=False)
    with pytest.raises(ValueError, match="Altered forecast horizon"):
        verify_single_run(bad_time)

    # 4. Inconsistent fixture active-window boundary
    bad_bnd = tmp_path / "bad_bnd"
    shutil.copytree(run_dir, bad_bnd)
    f_df = pd.read_csv(bad_bnd / "fixture_diagnostics.csv")
    f_df.loc[0, "is_active_window"] = not bool(f_df.loc[0, "is_active_window"])
    f_df.to_csv(bad_bnd / "fixture_diagnostics.csv", index=False)
    with pytest.raises(ValueError, match="Inconsistent active-window boundary"):
        verify_single_run(bad_bnd)

    # 5. Incorrect detection classification
    bad_cls = tmp_path / "bad_cls"
    shutil.copytree(run_dir, bad_cls)
    td_path = bad_cls / "temporal_detection.json"
    td = json.loads(td_path.read_text(encoding="utf-8"))
    td["fixtures"][0]["methods"]["M0_frozen_c09"]["active_detected"] = not td["fixtures"][0]["methods"]["M0_frozen_c09"]["active_detected"]
    td_path.write_text(json.dumps(td), encoding="utf-8")
    with pytest.raises(ValueError, match="classification/latency mismatch|Fixture detection count mismatch"):
        verify_single_run(bad_cls)
