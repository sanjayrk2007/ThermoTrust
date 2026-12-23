"""Checkpoint C06 regression suite (all runs here are deterministic synthetic fixtures)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments import c05_split
from experiments.c01_pilot import SETPOINT_HIGH_K, SETPOINT_LOW_K
from experiments.generate import OBSERVATION_FIELDS, SyntheticPlantAdapter, _build_synthetic_inputs
from experiments.scoring import (
    EXPLORATORY_RETURN_THRESHOLDS_C,
    audit_c04_batch_accounting,
    score_batch,
    score_batch_directory,
    score_episode,
)
from models.features import SENSOR_CHANNELS, TARGETS, build_episode
from models.quality_fixtures import (
    ALLOWED_TRANSFORMATION_TYPES,
    FixtureValidationError,
    _synthetic_frame_for_spec,
    apply_quality_fixture,
    build_leakage_safe_episode,
    hash_dataframe_canonical,
    load_and_validate_quality_manifest,
    validate_fixture_spec,
)
from plant.adapter import COMMUNICATION_INTERVAL_S
from recovery.nominal import (
    InvalidNominalInputError,
    NominalBaselinePolicy,
    classify_action,
    run_nominal_episode,
    run_synthetic_nominal_demo,
)


@pytest.fixture(scope="module")
def c05_frozen():
    return c05_split.checked()


def test_b0_deterministic_replay_and_horizon(tmp_path: Path) -> None:
    summary = run_synthetic_nominal_demo(tmp_path / "b0_demo", overwrite=True)
    assert summary["policy_id"] == "B0_nominal_recorded"
    assert summary["execution_mode"] == "synthetic"
    assert summary["is_alpha_fmu_evidence"] is False
    assert summary["is_approved_safety_fallback"] is False
    assert summary["steps"] == 288
    assert summary["communication_interval_s"] == 300.0
    assert summary["horizon_seconds"] == 86400.0
    assert summary["deterministic_rows_match"] is True
    assert summary["deterministic_file_sha_match"] is True
    assert summary["first_action_time_s"] == 2743500.0
    assert summary["first_obs_time_s"] == 2743800.0
    assert summary["terminal_action_time_s"] == 2829600.0
    assert summary["terminal_obs_time_s"] == 2829900.0
    # Non-candidate nominal recorded setpoints (286.05 K, 286.35 K) must NOT be coerced.
    assert summary["non_candidate_recorded_setpoint_count"] > 0
    assert 286.05 in summary["distinct_recorded_setpoints_k"]
    assert 286.35 in summary["distinct_recorded_setpoints_k"]

    obs_a = pd.read_csv(tmp_path / "b0_demo/run_a/observations/syn_b0_win0__nominal.csv")
    assert tuple(obs_a.columns) == OBSERVATION_FIELDS
    assert len(obs_a) == 288
    assert (obs_a["setpoint_override"] == 0).all()
    assert obs_a["obs_time_s"].is_monotonic_increasing
    assert obs_a["obs_time_s"].is_unique

    # Action classification distinguishes recorded nominal vs candidate override.
    cat_nom, cand_nom = classify_action(286.05, 286.05, is_override=False)
    assert cat_nom == "nominal_recorded" and cand_nom is None
    cat_ovr, cand_ovr = classify_action(SETPOINT_LOW_K, 286.05, is_override=True)
    assert cat_ovr == "candidate_override" and cand_ovr == pytest.approx(SETPOINT_LOW_K)
    with pytest.raises(InvalidNominalInputError):
        classify_action(286.05, 286.05, is_override=True)


def test_b0_invalid_inputs_truth_isolation_and_failure_reporting() -> None:
    policy = NominalBaselinePolicy()
    clean_obs = {
        "time_s": 2743500.0,
        "Tchw_supply": 286.05,
        "Tcw_supply": 298.0,
        "Tcw_returnPipe": 304.0,
        "VolumeFlowRate_cw": 0.14,
        "Twb_outside": 290.0,
        "Mchw": 120.0,
        "Tchw_r": 291.2,
    }
    valid_rec = {"Tchws_set_CHI": 286.95, "Head_required": 15.8}
    dec = policy.select_action(clean_obs, valid_rec, step_idx=0, action_time_s=2743500.0)
    assert dec.adapter_action_arg is None  # releases overrides to recorded controls
    assert dec.recorded_setpoint_k == pytest.approx(286.95)

    # Missing, None, NaN, or non-positive setpoint/head raises without silent defaults.
    with pytest.raises(InvalidNominalInputError):
        policy.select_action(clean_obs, None, step_idx=0, action_time_s=2743500.0)
    with pytest.raises(InvalidNominalInputError):
        policy.select_action(clean_obs, {"Tchws_set_CHI": float("nan"), "Head_required": 15.8}, step_idx=0, action_time_s=2743500.0)
    with pytest.raises(InvalidNominalInputError):
        policy.select_action(clean_obs, {"Tchws_set_CHI": -5.0, "Head_required": 15.8}, step_idx=0, action_time_s=2743500.0)
    with pytest.raises(InvalidNominalInputError):
        policy.select_action(clean_obs, {"Tchws_set_CHI": 286.05}, step_idx=0, action_time_s=2743500.0)

    # Evaluator/private keys rejected if passed to policy.
    leaked_obs = dict(clean_obs, P_Chillers_sum=50000.0)
    with pytest.raises(InvalidNominalInputError):
        policy.select_action(leaked_obs, valid_rec, step_idx=0, action_time_s=2743500.0)
    leaked_rec = dict(valid_rec, fixture_id="qf_bad")
    with pytest.raises(InvalidNominalInputError):
        policy.select_action(clean_obs, leaked_rec, step_idx=0, action_time_s=2743500.0)

    # Simulator failure mid-episode returns explicit FAILED result, never completed.
    start_s = 2743500.0
    actions, dists = _build_synthetic_inputs(start_s, 10, seed=7)
    with SyntheticPlantAdapter(actions_by_time=actions, disturbances_by_time=dists, fail_at_step=4) as adapter:
        res, partial_rows = run_nominal_episode(
            adapter,
            episode_id="fail_ep",
            source_window_id="win_fail",
            start_time_s=start_s,
            actions=actions,
            steps=10,
            execution_mode="synthetic",
        )
    assert res.status == "FAILED"
    assert res.completed_steps == 4
    assert len(partial_rows) == 4
    assert res.failure_diagnostics is not None
    assert res.failure_diagnostics["last_completed_step"] == 3
    assert res.failure_diagnostics["attempted_step_idx"] == 4


def test_scoring_hand_calculated_exact_formulas() -> None:
    # 6 measured steps (30 min = 0.5 h).
    i = np.arange(6)
    t_act = 300.0 + 300.0 * i
    applied = np.array([285.95, 285.95, 286.15, 286.15, 286.05, 286.05])
    rec = np.array([286.05, 286.05, 286.05, 286.05, 286.05, 286.05])
    ovr = np.array([1, 1, 1, 1, 0, 0])
    tchw_sup = applied + np.array([0.1, -0.1, 0.2, -0.2, 0.0, 0.0])
    tcw_ret_c = np.array([29.0, 31.0, 34.0, 36.0, 38.0, 32.0])
    df = pd.DataFrame(
        {
            "step_idx": i,
            "action_time_s": t_act,
            "obs_time_s": t_act + 300.0,
            "Tchws_set_CHI_commanded": applied,
            "Tchws_set_CHI_applied": applied,
            "Tchws_set_CHI_recorded": rec,
            "Head_required": 16.0,
            "Tchw_supply": tchw_sup,
            "Tcw_supply": 298.15,
            "Tcw_returnPipe": tcw_ret_c + 273.15,
            "VolumeFlowRate_cw": 0.14,
            "Twb_outside": 290.15,
            "Mchw": 120.0,
            "Tchw_r": 291.15,
            "setpoint_override": ovr,
            "schedule_mode": "seeded_bounded",
            "source_window_id": "hand_win",
        },
        columns=OBSERVATION_FIELDS,
    )
    eval_df = pd.DataFrame(
        {
            "step_idx": i,
            "action_time_s": t_act,
            "obs_time_s": t_act + 300.0,
            "fmi_status": [0, 0, 0, 0, 0, 0],
            "fmi_status_label": ["fmi2OK"] * 6,
        }
    )

    rep = score_episode(df, episode_id="hand_ep", source_window_id="hand_win", planned_steps=6, eval_frame=eval_df)
    assert rep["completion_status"] == "COMPLETED"
    assert rep["valid_steps"] == 6
    assert rep["action_legality"]["legal_steps"] == 6
    assert rep["action_legality"]["override_steps"] == 4
    assert rep["action_legality"]["nominal_steps"] == 2

    # Action changes: step 1->2 (+0.20 K) and 3->4 (-0.10 K) => 2 changes in 0.5 h = 4.0/h, TV=0.30 K.
    sv = rep["setpoint_variation_proxy"]
    assert sv["is_energy_measurement"] is False
    assert sv["action_changes"] == 2
    assert sv["valid_transitions"] == 5
    assert sv["switching_frequency_per_hour"] == pytest.approx(4.0)
    assert sv["setpoint_total_variation_k"] == pytest.approx(0.30)
    assert sv["setpoint_mean_step_variation_k"] == pytest.approx(0.06)

    # Tracking error: [0.1, -0.1, 0.2, -0.2, 0.0, 0.0] => MAE=0.1, RMSE=sqrt(0.10/6), max=0.2, signed=0.0.
    tr = rep["temperature_tracking_error"]
    assert tr["mae_k"] == pytest.approx(0.1)
    assert tr["rmse_k"] == pytest.approx(math.sqrt(0.10 / 6.0))
    assert tr["max_abs_k"] == pytest.approx(0.2)
    assert tr["signed_mean_k"] == pytest.approx(0.0)

    # Exploratory condenser-return sensitivity at 30, 33, 35, 37 degC.
    sens = rep["exploratory_condenser_return_sensitivity"]
    assert sens["approved_safety_limit"] is False
    thr = sens["thresholds"]
    assert tuple(EXPLORATORY_RETURN_THRESHOLDS_C) == (30.0, 33.0, 35.0, 37.0)
    assert thr["30C"]["exceed_steps"] == 5
    assert thr["30C"]["exceed_minutes"] == pytest.approx(25.0)
    assert thr["30C"]["degree_minutes"] == pytest.approx(105.0)
    assert thr["30C"]["max_excess_c"] == pytest.approx(8.0)
    assert thr["30C"]["longest_consecutive_minutes"] == pytest.approx(25.0)
    assert thr["33C"]["exceed_steps"] == 3
    assert thr["33C"]["degree_minutes"] == pytest.approx(45.0)
    assert thr["35C"]["exceed_steps"] == 2
    assert thr["35C"]["degree_minutes"] == pytest.approx(20.0)
    assert thr["37C"]["exceed_steps"] == 1
    assert thr["37C"]["degree_minutes"] == pytest.approx(5.0)

    # Unapproved/unverified metrics MUST return UNAVAILABLE + None, never fabricated 0.
    for key in (
        "approved_constraint_exceedance_duration",
        "approved_constraint_exceedance_magnitude",
        "energy_consumption",
        "recovery_time",
        "availability",
    ):
        assert rep[key]["status"] == "UNAVAILABLE"
        assert rep[key]["value"] is None


def test_scoring_boundaries_failures_clean_truth_and_c04_accounting(tmp_path: Path) -> None:
    # Two 4-step partial episodes both over 30 C and with different constant setpoints (285.95 vs 286.15).
    def _make_ep(eid: str, wid: str, sp_k: float, ret_c: float) -> dict:
        i = np.arange(4)
        df = pd.DataFrame(
            {
                "step_idx": i,
                "action_time_s": 300.0 + 300.0 * i,
                "obs_time_s": 600.0 + 300.0 * i,
                "Tchws_set_CHI_commanded": sp_k,
                "Tchws_set_CHI_applied": sp_k,
                "Tchws_set_CHI_recorded": sp_k,
                "Head_required": 16.0,
                "Tchw_supply": sp_k,
                "Tcw_supply": 298.15,
                "Tcw_returnPipe": ret_c + 273.15,
                "VolumeFlowRate_cw": 0.14,
                "Twb_outside": 290.15,
                "Mchw": 120.0,
                "Tchw_r": 291.15,
                "setpoint_override": 0,
                "schedule_mode": "nominal",
                "source_window_id": wid,
            },
            columns=OBSERVATION_FIELDS,
        )
        return df

    ep1_obs = _make_ep("ep1", "win_a", 285.95, 31.0)
    ep2_obs = _make_ep("ep2", "win_a", 286.15, 31.0)
    r1 = score_episode(ep1_obs, episode_id="ep1", source_window_id="win_a", planned_steps=4)
    r2 = score_episode(ep2_obs, episode_id="ep2", source_window_id="win_a", planned_steps=4)
    r_fail = score_episode(
        None,
        episode_id="ep3_fail",
        source_window_id="win_b",
        planned_steps=288,
        execution_error={"fmi_status": 3, "exception_message": "fmi2Error"},
    )

    batch = score_batch([r1, r2, r_fail])
    assert batch["completed_episodes_count"] == 2
    assert batch["failed_or_partial_episodes_count"] == 1
    assert batch["distinct_source_windows_total"] == 2
    # Repeated episodes under win_a grouped together, zero boundary concatenation!
    assert batch["per_source_window"]["win_a"]["completed_episode_count"] == 2
    assert r1["exploratory_condenser_return_sensitivity"]["thresholds"]["30C"]["longest_consecutive_steps"] == 4
    assert r2["exploratory_condenser_return_sensitivity"]["thresholds"]["30C"]["longest_consecutive_steps"] == 4
    assert r1["setpoint_variation_proxy"]["action_changes"] == 0

    # Clean reference isolation: runtime observation corrupted by +10 K does not fabricate sensitivity exceedance.
    clean_ref = _make_ep("ep1_clean", "win_a", 285.95, 29.0)
    corrupt_obs = clean_ref.copy(deep=True)
    corrupt_obs["Tcw_returnPipe"] = corrupt_obs["Tcw_returnPipe"] + 10.0
    r_iso = score_episode(
        corrupt_obs,
        episode_id="ep_corrupt",
        source_window_id="win_a",
        planned_steps=4,
        clean_reference_frame=clean_ref,
        private_fixture_metadata={
            "fixture_id": "fx_test",
            "affected_sensor": "Tcw_returnPipe",
            "transformation_type": "constant_offset",
            "start_step": 0,
            "end_step": 4,
            "magnitude": 10.0,
            "units": "K",
        },
    )
    assert r_iso["exploratory_condenser_return_sensitivity"]["thresholds"]["30C"]["exceed_steps"] == 0
    assert r_iso["private_evaluation_only"]["fixture_summary"]["observed_vs_clean_mae"] == pytest.approx(10.0)

    # C04 partial failure preservation (89 completed, 7 failed across 5 windows, 43 pairs).
    fake_c04_rt = {
        "status": "PARTIAL",
        "planned_episodes": 96,
        "episodes": [
            {"episode_id": f"w{k}__nominal", "source_window_id": f"w{k}", "schedule_mode": "nominal"}
            for k in range(43)
        ]
        + [
            {"episode_id": f"w{k}__seeded_0", "source_window_id": f"w{k}", "schedule_mode": "seeded_bounded"}
            for k in range(43)
        ]
        + [
            {"episode_id": "f0__seeded_0", "source_window_id": "f0", "schedule_mode": "seeded_bounded"},
            {"episode_id": "f1__seeded_0", "source_window_id": "f1", "schedule_mode": "seeded_bounded"},
            {"episode_id": "f2__nominal", "source_window_id": "f2", "schedule_mode": "nominal"},
        ],
        "failed_episodes": [
            {"episode_id": "f0__nominal", "source_window_id": "f0"},
            {"episode_id": "f1__nominal", "source_window_id": "f1"},
            {"episode_id": "f2__seeded_0", "source_window_id": "f2"},
            {"episode_id": "f3__nominal", "source_window_id": "f3"},
            {"episode_id": "f3__seeded_0", "source_window_id": "f3"},
            {"episode_id": "f4__nominal", "source_window_id": "f4"},
            {"episode_id": "f4__seeded_0", "source_window_id": "f4"},
        ],
        "pending_episodes": [],
    }
    acc = audit_c04_batch_accounting(fake_c04_rt)
    assert acc["planned_episodes"] == 96
    assert acc["completed_episodes"] == 89
    assert acc["failed_episodes"] == 7
    assert acc["failed_source_window_count"] == 5
    assert acc["complete_pair_count"] == 43
    assert acc["paired_trajectories_count"] == 86
    assert acc["unpaired_successful_count"] == 3
    assert acc["failed_episodes_treated_as_zero_cost"] is False

    # Scoring the synthetic B0 demo directory created on the fly works end-to-end.
    run_synthetic_nominal_demo(tmp_path / "b0_batch", overwrite=True)
    scored_dir = score_batch_directory(tmp_path / "b0_batch/run_a")
    assert scored_dir["completed_episodes_count"] == 1
    assert scored_dir["failed_or_partial_episodes_count"] == 0


def test_quality_fixtures_all_categories_determinism_and_safeguards(c05_frozen) -> None:
    contract, specs, _ = c05_frozen
    manifest_report = load_and_validate_quality_manifest(Path("data/quality_manifest.yaml"))
    assert manifest_report["fixture_count"] >= 8
    assert set(manifest_report["categories_covered"]) == set(ALLOWED_TRANSFORMATION_TYPES)
    # Zero fresh_reserved or calibration fixtures in the manifest.
    assert manifest_report["distinct_source_windows_by_split"]["calibration"] == []
    assert not set(contract["protected"]).intersection(
        w for ws in manifest_report["distinct_source_windows_by_split"].values() for w in ws
    )

    # Test every curated manifest fixture: determinism, clean immutability, onset/duration, leakage protection.
    for spec_obj in manifest_report["fixtures"]:
        ep_spec = specs[spec_obj.source_episode_id]
        clean_df = _synthetic_frame_for_spec(ep_spec, seed=42)
        clean_snap = clean_df.copy(deep=True)
        clean_hash = hash_dataframe_canonical(clean_df)

        out_1, priv_1 = apply_quality_fixture(clean_df, spec_obj)
        out_2, priv_2 = apply_quality_fixture(clean_df, spec_obj)
        pd.testing.assert_frame_equal(clean_df, clean_snap)
        assert hash_dataframe_canonical(clean_df) == clean_hash
        pd.testing.assert_frame_equal(out_1, out_2)
        assert priv_1["generated_observation_sha256"] == priv_2["generated_observation_sha256"]

        # Verify steps before start_step and from end_step onward remain identical on affected sensor!
        if spec_obj.affected_sensor is not None:
            s = spec_obj.affected_sensor
            if spec_obj.start_step > 0:
                np.testing.assert_array_equal(
                    out_1[s].iloc[: spec_obj.start_step].to_numpy(),
                    clean_df[s].iloc[: spec_obj.start_step].to_numpy(),
                )
            if spec_obj.end_step < 288:
                np.testing.assert_array_equal(
                    out_1[s].iloc[spec_obj.end_step :].to_numpy(),
                    clean_df[s].iloc[spec_obj.end_step :].to_numpy(),
                )
            if spec_obj.transformation_type == "missing_observation":
                assert out_1[s].isna().sum() >= 1
                assert (out_1[f"{s}_valid"].to_numpy() == 0).sum() >= 1
            elif spec_obj.transformation_type == "invalid_quality_flag":
                assert (out_1[f"{s}_valid"].iloc[spec_obj.start_step : spec_obj.end_step] == 0).all()
            elif spec_obj.transformation_type == "frozen_stale":
                anchor_v = clean_df[s].iloc[max(0, spec_obj.start_step - 1)]
                assert np.allclose(out_1[s].iloc[spec_obj.start_step : spec_obj.end_step], anchor_v)
            elif spec_obj.transformation_type == "isolated_spike":
                spike_idx = priv_1["affected_steps"][0]
                assert out_1[s].iloc[spike_idx] == pytest.approx(clean_df[s].iloc[spike_idx] + spec_obj.magnitude)

        # Critical leakage test: clean targets MUST come from clean_df even when runtime target sensor is corrupted!
        ep_safe = build_leakage_safe_episode(clean_df, out_1, ep_spec, subset="H0_full")
        np.testing.assert_array_equal(ep_safe.y.to_numpy(), clean_df.iloc[3:][list(TARGETS)].to_numpy())
        for leaked_col in ("fixture_id", "affected_sensor", "transformation_type", "magnitude", "seed"):
            assert leaked_col not in ep_safe.x.columns

        if spec_obj.fixture_id == "qf_c06_offset_tune_03":
            # Verify naive build_episode() on corrupted Tcw_returnPipe WOULD corrupt targets, proving why wrapper matters.
            naive = build_episode(out_1, ep_spec["episode_id"], ep_spec, subset="H0_full")
            assert not np.allclose(naive.y["Tcw_returnPipe"].to_numpy(), ep_safe.y["Tcw_returnPipe"].to_numpy())


def test_quality_fixture_validation_rejects_invalid_and_protected(c05_frozen) -> None:
    contract, specs, _ = c05_frozen
    train_eid = contract["episode_ids"]["train"][0]
    train_spec = specs[train_eid]
    base = {
        "fixture_id": "qf_valid_test",
        "source_episode_id": train_eid,
        "source_window_id": train_spec["source_window_id"],
        "split": "train",
        "schedule_mode": train_spec["schedule_mode"],
        "affected_sensor": "Tcw_returnPipe",
        "transformation_type": "constant_offset",
        "start_step": 10,
        "end_step": 20,
        "magnitude": 1.5,
        "units": "K",
        "seed": 123,
    }
    assert validate_fixture_spec(base, c05_contract=contract, c05_specs=specs).fixture_id == "qf_valid_test"

    bad_cases = [
        {**base, "affected_sensor": "NonExistentSensor"},
        {**base, "transformation_type": "bogus_fault"},
        {**base, "start_step": 20, "end_step": 20},
        {**base, "start_step": -1, "end_step": 20},
        {**base, "start_step": 10, "end_step": 289},
        {**base, "magnitude": 0.0},
        {**base, "magnitude": float("nan")},
        {**base, "units": "degC"},
        {**base, "split": "tune"},  # forbids moving train episode into tune
        {**base, "split": "final_test"},
        {**base, "source_window_id": contract["protected"][0], "split": "train"},
        {
            **base,
            "source_episode_id": contract["excluded"]["failed_trajectories"][0],
        },
        {k: v for k, v in base.items() if k != "seed"},
    ]
    for bad in bad_cases:
        with pytest.raises(FixtureValidationError):
            validate_fixture_spec(bad, c05_contract=contract, c05_specs=specs)


# ---------------------------------------------------------------------------
# Pre-merge regression tests (Fixes 1–5)
# ---------------------------------------------------------------------------


def _make_valid_obs_frame(
    n: int = 288,
    *,
    wid: str = "win_syn",
    mode: str = "nominal",
    start_s: float = 300.0,
    sp_k: float = 286.05,
    ret_c: float = 31.0,
) -> pd.DataFrame:
    i = np.arange(n, dtype=int)
    t_act = start_s + 300.0 * i
    return pd.DataFrame(
        {
            "step_idx": i,
            "action_time_s": t_act,
            "obs_time_s": t_act + 300.0,
            "Tchws_set_CHI_commanded": sp_k,
            "Tchws_set_CHI_applied": sp_k,
            "Tchws_set_CHI_recorded": sp_k,
            "Head_required": 16.0,
            "Tchw_supply": sp_k,
            "Tcw_supply": 298.15,
            "Tcw_returnPipe": ret_c + 273.15,
            "VolumeFlowRate_cw": 0.14,
            "Twb_outside": 290.15,
            "Mchw": 120.0,
            "Tchw_r": 291.15,
            "setpoint_override": 0,
            "schedule_mode": mode,
            "source_window_id": wid,
        },
        columns=OBSERVATION_FIELDS,
    )


def test_fix1_execution_mode_and_adapter_integrity(tmp_path: Path) -> None:
    from plant.adapter import AlphaFMUAdapter

    start_s = 2743500.0
    actions, dists = _build_synthetic_inputs(start_s, 4, seed=11)
    out_dir = tmp_path / "blocked_out"

    # SyntheticPlantAdapter MUST NOT claim execution_mode="alpha_fmu" or publish artifacts.
    with SyntheticPlantAdapter(actions_by_time=actions, disturbances_by_time=dists) as syn_adapter:
        with pytest.raises(InvalidNominalInputError, match="synthetic adapter"):
            run_nominal_episode(
                syn_adapter,
                episode_id="bad_syn_as_alpha",
                source_window_id="win_syn",
                start_time_s=start_s,
                actions=actions,
                steps=4,
                execution_mode="alpha_fmu",
                out_dir=out_dir,
            )
    assert not out_dir.exists()

    # AlphaFMUAdapter instance MUST NOT be mislabeled as synthetic.
    alpha_stub = object.__new__(AlphaFMUAdapter)
    with pytest.raises(InvalidNominalInputError, match="cannot be mislabeled"):
        run_nominal_episode(
            alpha_stub,
            episode_id="bad_alpha_as_syn",
            source_window_id="win_alpha",
            start_time_s=start_s,
            actions=actions,
            steps=4,
            execution_mode="synthetic",
            out_dir=out_dir,
        )
    assert not out_dir.exists()

    # Subclass spoofing AlphaFMUAdapter MUST NOT claim alpha_fmu evidence.
    class SpoofAlpha(AlphaFMUAdapter):
        pass

    with pytest.raises(InvalidNominalInputError, match="not a verified AlphaFMUAdapter"):
        run_nominal_episode(
            object.__new__(SpoofAlpha),
            episode_id="spoof_alpha",
            source_window_id="win_alpha",
            start_time_s=start_s,
            actions=actions,
            steps=4,
            execution_mode="alpha_fmu",
        )

    # Unknown adapter without explicit synthetic contract rejected in both modes.
    class UnknownAdapter:
        def reset(self, **kwargs):
            return {"time_s": start_s}

    with pytest.raises(InvalidNominalInputError):
        run_nominal_episode(
            UnknownAdapter(),
            episode_id="unk_alpha",
            source_window_id="win_u",
            start_time_s=start_s,
            actions=actions,
            steps=4,
            execution_mode="alpha_fmu",
        )
    with pytest.raises(InvalidNominalInputError):
        run_nominal_episode(
            UnknownAdapter(),
            episode_id="unk_syn",
            source_window_id="win_u",
            start_time_s=start_s,
            actions=actions,
            steps=4,
            execution_mode="synthetic",
        )

    # Explicit synthetic test double works and is marked non-Alpha.
    class ExplicitSyntheticDouble(SyntheticPlantAdapter):
        is_synthetic = True

    with ExplicitSyntheticDouble(actions_by_time=actions, disturbances_by_time=dists) as dbl:
        res, rows = run_nominal_episode(
            dbl,
            episode_id="valid_syn_double",
            source_window_id="win_syn",
            start_time_s=start_s,
            actions=actions,
            steps=4,
            execution_mode="synthetic",
        )
    assert res.status == "COMPLETED"
    assert res.is_alpha_fmu_evidence is False
    assert res.execution_mode == "synthetic"
    assert len(rows) == 4


def test_fix2_protect_calibration_and_excluded_sources(c05_frozen) -> None:
    from models.quality_fixtures import QualityFixtureSpec

    contract, specs, windows = c05_frozen
    cal_eid = contract["episode_ids"]["calibration"][0]
    cal_spec = specs[cal_eid]
    cal_win = cal_spec["source_window_id"]
    train_eid = contract["episode_ids"]["train"][0]
    train_spec = specs[train_eid]

    # Calibration episode rejected in validate_fixture_spec (explicit or spoofed split).
    cal_fx_raw = {
        "fixture_id": "qf_bad_cal",
        "source_episode_id": cal_eid,
        "source_window_id": cal_win,
        "split": "calibration",
        "schedule_mode": cal_spec["schedule_mode"],
        "affected_sensor": "Tcw_returnPipe",
        "transformation_type": "increased_noise",
        "start_step": 10,
        "end_step": 50,
        "magnitude": 0.5,
        "units": "K",
        "seed": 99,
    }
    with pytest.raises(FixtureValidationError):
        validate_fixture_spec(cal_fx_raw)
    with pytest.raises(FixtureValidationError):
        validate_fixture_spec({**cal_fx_raw, "split": "train"})
    with pytest.raises(FixtureValidationError):
        validate_fixture_spec(cal_fx_raw, c05_contract=contract, c05_specs=specs, c05_windows=windows)

    # Fresh_reserved, historical_reference, failed, unpaired rejected.
    for bad_split in ("calibration", "fresh_reserved", "historical_reference", "failed", "excluded", "unpaired"):
        with pytest.raises(FixtureValidationError):
            validate_fixture_spec({**cal_fx_raw, "split": bad_split})

    unpaired_eid = contract["excluded"]["unpaired_successful_trajectories"][0]
    with pytest.raises(FixtureValidationError):
        validate_fixture_spec(
            {
                **cal_fx_raw,
                "source_episode_id": unpaired_eid,
                "source_window_id": unpaired_eid.split("__")[0],
                "split": "train",
            }
        )

    # Float/boolean step indices and non-positive steps_total rejected.
    valid_train_raw = {
        "fixture_id": "qf_ok_train",
        "source_episode_id": train_eid,
        "source_window_id": train_spec["source_window_id"],
        "split": "train",
        "schedule_mode": train_spec["schedule_mode"],
        "affected_sensor": "Tcw_returnPipe",
        "transformation_type": "constant_offset",
        "start_step": 10,
        "end_step": 20,
        "magnitude": 1.0,
        "units": "K",
        "seed": 7,
    }
    with pytest.raises(FixtureValidationError):
        validate_fixture_spec({**valid_train_raw, "start_step": 10.5})
    with pytest.raises(FixtureValidationError):
        validate_fixture_spec({**valid_train_raw, "start_step": True})
    with pytest.raises(FixtureValidationError):
        validate_fixture_spec(valid_train_raw, steps_total=0)

    # apply_quality_fixture rejects forged QualityFixtureSpec targeting calibration.
    forged_cal = QualityFixtureSpec(
        fixture_id="qf_forged_cal",
        fixture_version="1.0",
        source_episode_id=cal_eid,
        source_window_id=cal_win,
        split="calibration",
        schedule_mode=cal_spec["schedule_mode"],
        reliability_role="unreliable_single_sensor",
        affected_sensor="Tcw_returnPipe",
        transformation_type="increased_noise",
        start_step=10,
        end_step=20,
        magnitude=0.5,
        units="K",
        seed=1,
    )
    cal_syn_df = _make_valid_obs_frame(
        288, wid=cal_win, mode=cal_spec["schedule_mode"], start_s=float(cal_spec["start_time_s"])
    )
    with pytest.raises(FixtureValidationError):
        apply_quality_fixture(cal_syn_df, forged_cal)

    # build_leakage_safe_episode rejects calibration (explicit or spoofed) but C05 build_episode still works.
    with pytest.raises(FixtureValidationError):
        build_leakage_safe_episode(cal_syn_df, cal_syn_df, cal_spec, subset="H0_full")
    with pytest.raises(FixtureValidationError):
        build_leakage_safe_episode(
            cal_syn_df, cal_syn_df, {**cal_spec, "split": "train"}, subset="H0_full"
        )
    # Preserved original C05 clean calibration functionality.
    clean_c05_cal_ep = build_episode(cal_syn_df, cal_eid, cal_spec, subset="H0_full")
    assert len(clean_c05_cal_ep.y) == 285

    # Private metadata column leaked into runtime frame rejected by build_leakage_safe_episode.
    train_syn_df = _make_valid_obs_frame(
        288, wid=train_spec["source_window_id"], mode=train_spec["schedule_mode"], start_s=float(train_spec["start_time_s"])
    )
    leaked_df = train_syn_df.copy(deep=True)
    leaked_df["private_label_location"] = "leak"
    with pytest.raises(FixtureValidationError):
        build_leakage_safe_episode(train_syn_df, leaked_df, train_spec, subset="H0_full")


def test_fix3_evaluator_completion_and_clock_integrity(tmp_path: Path) -> None:
    base = _make_valid_obs_frame(288, wid="win_clk")

    # 1) Duplicated terminal step -> INVALID (never COMPLETED, ratio not clipped).
    dup_term = pd.concat([base, base.iloc[[-1]]], ignore_index=True)
    rep_term = score_episode(dup_term, episode_id="dup_term", source_window_id="win_clk", planned_steps=288)
    assert rep_term["completed_steps"] == 289
    assert rep_term["completion_ratio"] == pytest.approx(289.0 / 288.0)
    assert rep_term["clock_check"]["valid"] is False
    assert rep_term["clock_check"]["duplicated_terminal_step"] is True
    assert rep_term["completion_status"] == "INVALID"
    assert rep_term["is_complete_without_error"] is False
    assert rep_term["data_validity_diagnostics"]["is_fmu_execution_failure"] is False

    # 2) Duplicated intermediate step -> INVALID.
    dup_mid = pd.concat([base.iloc[:100], base.iloc[[99]], base.iloc[100:]], ignore_index=True)
    rep_mid = score_episode(dup_mid, episode_id="dup_mid", source_window_id="win_clk", planned_steps=288)
    assert rep_mid["completion_status"] == "INVALID"
    assert rep_mid["clock_check"]["duplicated_intermediate_step"] is True
    assert rep_mid["is_complete_without_error"] is False

    # 3) Reversed / non-monotonic timestamps -> INVALID.
    rev_ts = base.copy(deep=True)
    rev_ts.loc[50, "action_time_s"], rev_ts.loc[51, "action_time_s"] = (
        rev_ts.loc[51, "action_time_s"],
        rev_ts.loc[50, "action_time_s"],
    )
    rev_ts.loc[50, "obs_time_s"], rev_ts.loc[51, "obs_time_s"] = (
        rev_ts.loc[51, "obs_time_s"],
        rev_ts.loc[50, "obs_time_s"],
    )
    rep_rev = score_episode(rev_ts, episode_id="rev_ts", source_window_id="win_clk", planned_steps=288)
    assert rep_rev["completion_status"] == "INVALID"
    assert rep_rev["clock_check"]["non_monotonic_timestamps"] is True

    # 4) Unexpected gap -> INVALID.
    gap_df = base.copy(deep=True)
    gap_df.loc[100:, "action_time_s"] += 300.0
    gap_df.loc[100:, "obs_time_s"] += 300.0
    rep_gap = score_episode(gap_df, episode_id="gap_ep", source_window_id="win_clk", planned_steps=288)
    assert rep_gap["completion_status"] == "INVALID"
    assert rep_gap["clock_check"]["unexpected_gaps"] is True

    # 5) Invalid step indices -> INVALID.
    bad_idx = base.copy(deep=True)
    bad_idx.loc[10, "step_idx"] = 999
    rep_idx = score_episode(bad_idx, episode_id="bad_idx", source_window_id="win_clk", planned_steps=288)
    assert rep_idx["completion_status"] == "INVALID"
    assert rep_idx["clock_check"]["contiguous_step_idx"] is False

    # 6) Excess measured rows with otherwise valid clock -> INVALID.
    excess_df = _make_valid_obs_frame(289, wid="win_clk")
    rep_exc = score_episode(excess_df, episode_id="excess_ep", source_window_id="win_clk", planned_steps=288)
    assert rep_exc["completion_status"] == "INVALID"
    assert rep_exc["clock_check"]["excess_measured_rows"] is True
    assert rep_exc["completion_ratio"] == pytest.approx(289.0 / 288.0)

    # 7) Non-positive planned_steps rejected.
    for bad_p in (0, -5, True):
        with pytest.raises(ValueError):
            score_episode(base, episode_id="bad_p", source_window_id="win_clk", planned_steps=bad_p)  # type: ignore[arg-type]

    # 8) Valid partial episode preserved as PARTIAL (not INVALID, not FAILED).
    partial_df = _make_valid_obs_frame(100, wid="win_clk")
    rep_part = score_episode(partial_df, episode_id="part_ep", source_window_id="win_clk", planned_steps=288)
    assert rep_part["completion_status"] == "PARTIAL"
    assert rep_part["clock_check"]["valid"] is True
    assert rep_part["completion_ratio"] == pytest.approx(100.0 / 288.0)
    assert rep_part["is_complete_without_error"] is False

    # 9) score_batch() excludes INVALID from completed metrics & tracks invalid_episodes_count.
    ok_df = _make_valid_obs_frame(288, wid="win_ok")
    rep_ok = score_episode(ok_df, episode_id="ok_ep", source_window_id="win_ok", planned_steps=288)
    batch = score_batch([rep_ok, rep_term, rep_part])
    assert batch["completed_episodes_count"] == 1
    assert batch["failed_or_partial_episodes_count"] == 2
    assert batch["invalid_episodes_count"] == 1
    assert batch["invalid_episode_ids"] == ["dup_term"]
    assert batch["per_source_window"]["win_clk"]["completed_episode_count"] == 0
    assert batch["per_source_window"]["win_ok"]["completed_episode_count"] == 1

    # 10) score_batch_directory() propagates INVALID and refuses missing planned_steps/steps.
    bdir = tmp_path / "batch_inv"
    (bdir / "observations").mkdir(parents=True)
    dup_term.to_csv(bdir / "observations" / "dup_term.csv", index=False)
    (bdir / "runtime.json").write_text(
        json.dumps(
            {
                "status": "COMPLETED",
                "planned_episodes": 1,
                "episodes": [
                    {
                        "episode_id": "dup_term",
                        "source_window_id": "win_clk",
                        "schedule_mode": "nominal",
                        "steps": 288,
                        "observation_file": "observations/dup_term.csv",
                    }
                ],
                "failed_episodes": [],
                "pending_episodes": [],
            }
        )
    )
    scored_dir = score_batch_directory(bdir)
    assert scored_dir["completed_episodes_count"] == 0
    assert scored_dir["invalid_episodes_count"] == 1

    (bdir / "runtime.json").write_text(
        json.dumps(
            {
                "status": "COMPLETED",
                "planned_episodes": 1,
                "episodes": [
                    {
                        "episode_id": "dup_term",
                        "source_window_id": "win_clk",
                        "observation_file": "observations/dup_term.csv",
                    }
                ],
                "failed_episodes": [],
                "pending_episodes": [],
            }
        )
    )
    with pytest.raises(ValueError, match="missing explicit planned_steps/steps"):
        score_batch_directory(bdir)


def test_fix4_clean_reference_alignment_checks() -> None:
    from experiments.scoring import ReferenceAlignmentError

    clean = _make_valid_obs_frame(12, wid="win_align", mode="nominal", start_s=300.0, sp_k=286.05, ret_c=29.0)
    corrupt = clean.copy(deep=True)
    corrupt["Tcw_returnPipe"] = corrupt["Tcw_returnPipe"] + 5.0

    # Correctly aligned corrupted observation succeeds and uses clean reference.
    ok_cor = score_episode(
        corrupt,
        episode_id="ep_align",
        source_window_id="win_align",
        planned_steps=12,
        schedule_mode="nominal",
        clean_reference_frame=clean,
        clean_reference_metadata={"episode_id": "ep_align", "source_window_id": "win_align"},
    )
    assert ok_cor["completion_status"] == "COMPLETED"
    assert ok_cor["exploratory_condenser_return_sensitivity"]["thresholds"]["30C"]["exceed_steps"] == 0

    # Correctly aligned clean reference succeeds.
    ok_cln = score_episode(
        clean,
        episode_id="ep_align",
        source_window_id="win_align",
        planned_steps=12,
        schedule_mode="nominal",
        clean_reference_frame=clean,
    )
    assert ok_cln["completion_status"] == "COMPLETED"

    # Reversed clean reference rejected.
    with pytest.raises(ReferenceAlignmentError):
        score_episode(
            corrupt,
            episode_id="ep_align",
            source_window_id="win_align",
            planned_steps=12,
            clean_reference_frame=clean.iloc[::-1].reset_index(drop=True),
        )

    # Different source window rejected.
    diff_win = clean.copy(deep=True)
    diff_win["source_window_id"] = "win_other"
    with pytest.raises(ReferenceAlignmentError):
        score_episode(
            corrupt,
            episode_id="ep_align",
            source_window_id="win_align",
            planned_steps=12,
            clean_reference_frame=diff_win,
        )

    # Different schedule mode rejected.
    diff_mode = clean.copy(deep=True)
    diff_mode["schedule_mode"] = "seeded_bounded"
    with pytest.raises(ReferenceAlignmentError):
        score_episode(
            corrupt,
            episode_id="ep_align",
            source_window_id="win_align",
            planned_steps=12,
            clean_reference_frame=diff_mode,
        )

    # One-step timestamp shift rejected.
    shifted = clean.copy(deep=True)
    shifted["action_time_s"] += 300.0
    shifted["obs_time_s"] += 300.0
    with pytest.raises(ReferenceAlignmentError):
        score_episode(
            corrupt,
            episode_id="ep_align",
            source_window_id="win_align",
            planned_steps=12,
            clean_reference_frame=shifted,
        )

    # Altered immutable control rejected.
    for col, val in (
        ("Tchws_set_CHI_commanded", 286.15),
        ("Tchws_set_CHI_recorded", 286.15),
        ("Tchws_set_CHI_applied", 286.15),
        ("setpoint_override", 1),
    ):
        alt = clean.copy(deep=True)
        alt.loc[3, col] = val
        with pytest.raises(ReferenceAlignmentError):
            score_episode(
                corrupt,
                episode_id="ep_align",
                source_window_id="win_align",
                planned_steps=12,
                clean_reference_frame=alt,
            )

    # Truncated reference rejected.
    with pytest.raises(ReferenceAlignmentError):
        score_episode(
            corrupt,
            episode_id="ep_align",
            source_window_id="win_align",
            planned_steps=12,
            clean_reference_frame=clean.iloc[:-1].reset_index(drop=True),
        )

    # Mismatched provenance episode identity rejected.
    with pytest.raises(ReferenceAlignmentError):
        score_episode(
            corrupt,
            episode_id="ep_align",
            source_window_id="win_align",
            planned_steps=12,
            clean_reference_frame=clean,
            clean_reference_metadata={"episode_id": "ep_wrong"},
        )


def test_fix5_c06_persistence_diagnostics(c05_frozen) -> None:
    from experiments.c06_diagnostics import (
        EXPECTED_ROWS_PER_COMPLETE_EPISODE,
        build_persistence_predictions,
        run_synthetic_diagnostics,
    )

    contract, specs, _ = c05_frozen
    train_eid = contract["episode_ids"]["train"][0]
    train_spec = specs[train_eid]
    cal_eid = contract["episode_ids"]["calibration"][0]
    cal_spec = specs[cal_eid]

    clean_df = _make_valid_obs_frame(
        288,
        wid=train_spec["source_window_id"],
        mode=train_spec["schedule_mode"],
        start_s=float(train_spec["start_time_s"]),
    )
    preds = build_persistence_predictions(clean_df, clean_df, train_spec)
    assert len(preds) == EXPECTED_ROWS_PER_COMPLETE_EPISODE * len(TARGETS)
    assert (preds["horizon_s"] == 300.0).all()
    assert preds["available"].all()

    # Missing/invalid runtime target row stays unavailable (no clean-reference substitution).
    rt_bad = clean_df.copy(deep=True)
    rt_bad.loc[10, "Tcw_returnPipe"] = float("nan")
    rt_bad["Tcw_returnPipe_valid"] = 1
    rt_bad.loc[11, "Tcw_returnPipe_valid"] = 0
    preds_bad = build_persistence_predictions(rt_bad, clean_df, train_spec)
    ret_bad = preds_bad[preds_bad["target"] == "Tcw_returnPipe"]
    assert int((~ret_bad["available"]).sum()) == 2
    assert ret_bad.loc[~ret_bad["available"], "y_pred"].isna().all()
    assert ret_bad.loc[~ret_bad["available"], "y_true"].notna().all()

    # Omit-one subset marks omitted target channel unavailable.
    preds_omit = build_persistence_predictions(
        clean_df, clean_df, train_spec, subset="H_omit_Tcw_returnPipe"
    )
    ret_omit = preds_omit[preds_omit["target"] == "Tcw_returnPipe"]
    assert (~ret_omit["available"]).all()
    assert ret_omit["omitted_target_channel"].all()

    # Calibration episode explicitly refused.
    cal_df = _make_valid_obs_frame(
        288,
        wid=cal_spec["source_window_id"],
        mode=cal_spec["schedule_mode"],
        start_s=float(cal_spec["start_time_s"]),
    )
    with pytest.raises(ValueError, match="protected/disallowed split"):
        build_persistence_predictions(cal_df, cal_df, cal_spec)

    # Full synthetic diagnostic pipeline produces all required summaries without model selection.
    diag = run_synthetic_diagnostics()
    assert diag["evidence_tier"] == "synthetic_software_validation"
    assert diag["is_alpha_fmu_evidence"] is False
    assert diag["preferred_model_selected"] is False
    assert diag["preferred_subset_selected"] is False
    assert diag["horizon_seconds"] == 300.0
    assert diag["expected_rows_per_complete_episode"] == 285
    assert "clean_vs_degraded_overall" in diag
    assert "temporal_distribution_shift_train_vs_tune" in diag
    assert diag["provenance"]["calibration_files_opened"] == 0
    assert diag["provenance"]["fresh_reserved_files_opened"] == 0
    for tgt in TARGETS:
        entry = diag["clean_overall"]["by_target"][tgt]
        assert "row_weighted" in entry
        assert "source_window_balanced" in entry
        assert "per_action" in entry
