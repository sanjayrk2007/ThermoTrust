"""Regression tests for supplementary checkpoint C07A (physics features & M2a/M2b)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments import c05_split
from models.features import SENSOR_CHANNELS, TARGETS, build_episode
from models.physics_features import (
    CANDIDATE_ACTION_COL,
    CP_WATER_J_PER_KG_K,
    RHO_WATER_KG_PER_M3,
    build_dependency_registry,
    compute_interaction_features,
    compute_physics_features,
    permitted_interaction_features,
    permitted_physics_features,
    resolve_transitive_sensor_deps,
)
from models.physics_predictor import (
    PhysicsPredictorConfig,
    PhysicsPredictorError,
    PhysicsRidgeActionPredictor,
    build_physics_episode_predictions,
)
from models.quality_fixtures import (
    _synthetic_frame_for_spec,
    apply_quality_fixture,
    load_and_validate_quality_manifest,
)


@pytest.fixture(scope="module")
def c05_syn():
    contract, specs, _ = c05_split.checked()
    train_frames = {
        eid: _synthetic_frame_for_spec(sp, seed=100 + i)
        for i, (eid, sp) in enumerate(sorted(specs.items()))
        if sp["split"] == "train"
    }
    tune_frames = {
        eid: _synthetic_frame_for_spec(sp, seed=500 + i)
        for i, (eid, sp) in enumerate(sorted(specs.items()))
        if sp["split"] == "tune"
    }
    train_eps = [build_episode(train_frames[eid], eid, specs[eid], "H0_full") for eid in sorted(train_frames)]
    tune_eps = [build_episode(tune_frames[eid], eid, specs[eid], "H0_full") for eid in sorted(tune_frames)]
    return contract, specs, train_frames, tune_frames, train_eps, tune_eps


# ---------------------------------------------------------------------------
# A. Physical formulas & invalid-value handling
# ---------------------------------------------------------------------------

def test_physics_formulas_hand_calculated():
    df = pd.DataFrame(
        {
            "Tchw_supply_lag0": [286.0],
            "Tchw_supply_lag1": [286.5],
            "Tchw_r_lag0": [291.0],
            "Tchw_r_lag1": [291.5],
            "Mchw_lag0": [100.0],
            "Mchw_lag1": [100.0],
            "Tcw_supply_lag0": [296.0],
            "Tcw_supply_lag1": [296.2],
            "Tcw_returnPipe_lag0": [301.0],
            "Tcw_returnPipe_lag1": [301.2],
            "VolumeFlowRate_cw_lag0": [0.15],
            "VolumeFlowRate_cw_lag1": [0.15],
            "Twb_outside_lag0": [290.0],
            "Twb_outside_lag1": [290.5],
            "previous_applied_k": [285.95],
            "candidate_k": [286.15],
        }
    )
    phys, valid = compute_physics_features(df, subset="H0_full")
    expected_q_chw = 100.0 * CP_WATER_J_PER_KG_K * 5.0 / 1e6
    expected_q_cw = RHO_WATER_KG_PER_M3 * 0.15 * CP_WATER_J_PER_KG_K * 5.0 / 1e6

    assert np.isclose(phys.loc[0, "phys_dT_chw_k"], 5.0)
    assert np.isclose(phys.loc[0, "phys_dT_cw_k"], 5.0)
    assert np.isclose(phys.loc[0, "phys_approach_cw_wb_k"], 6.0)
    assert np.isclose(phys.loc[0, "phys_track_err_prev_k"], 0.05)
    assert np.isclose(phys.loc[0, "phys_Q_chw_mw"], expected_q_chw)
    assert np.isclose(phys.loc[0, "phys_Q_cw_mw"], expected_q_cw)
    assert np.isclose(phys.loc[0, "phys_Q_diff_mw"], expected_q_cw - expected_q_chw)
    assert np.isclose(phys.loc[0, "phys_Q_ratio"], expected_q_cw / expected_q_chw)
    assert bool(valid.loc[0].all())

    # Observable invalid flag forces derived quantity to NaN / invalid (no silent imputation)
    df_inv = df.copy()
    df_inv["Mchw_lag0_valid"] = [False]
    phys_inv, valid_inv = compute_physics_features(df_inv, subset="H0_full")
    assert pd.isna(phys_inv.loc[0, "phys_Q_chw_mw"])
    assert pd.isna(phys_inv.loc[0, "phys_Q_diff_mw"])
    assert pd.isna(phys_inv.loc[0, "phys_Q_ratio"])
    assert not bool(valid_inv.loc[0, "phys_Q_chw_mw"])
    # Independent condenser feature remains valid
    assert bool(valid_inv.loc[0, "phys_Q_cw_mw"])


# ---------------------------------------------------------------------------
# B. Transitive dependency registry across ALL 7 omission configurations
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("omitted", SENSOR_CHANNELS)
def test_omission_excludes_all_transitive_derivatives_and_interactions(omitted):
    subset = f"H_omit_{omitted}"
    for fspec in permitted_physics_features(subset):
        assert omitted not in resolve_transitive_sensor_deps(fspec.name), (
            f"Omitted sensor {omitted} leaked into physics feature {fspec.name}"
        )
    for ispec in permitted_interaction_features(subset):
        assert omitted not in resolve_transitive_sensor_deps(ispec.name), (
            f"Omitted sensor {omitted} leaked into interaction {ispec.name}"
        )


def test_dependency_registry_excludes_head_required_and_evaluator():
    reg = build_dependency_registry()
    assert reg["n_physics_features"] == 14
    assert reg["n_interaction_features"] == 4
    for entry in reg["entries"]:
        assert "Head_required" not in entry["control_deps"]
        assert "P_Chillers_sum" not in entry["transitive_sensor_deps"]


# ---------------------------------------------------------------------------
# C & D. Action interactions, numerical vs analytical, and ablation invariance
# ---------------------------------------------------------------------------

def test_m2b_candidate_swap_matches_analytical_and_ablation_invariant(c05_syn):
    contract, specs, _, _, train_eps, tune_eps = c05_syn
    m2b = PhysicsRidgeActionPredictor(
        PhysicsPredictorConfig(subset="H0_full", alpha=0.1, include_physics=True, include_interactions=True, include_candidate_action=True)
    ).fit(train_eps, specs, split_sha256=contract["sha256"])

    preds = m2b.predict_candidates(tune_eps[0].x, (285.95, 286.15))
    num_delta = preds[286.15] - preds[285.95]
    ana_delta = m2b.analytical_candidate_response(tune_eps[0].x, 285.95, 286.15)
    assert np.allclose(num_delta.to_numpy(), ana_delta.to_numpy(), rtol=0.0, atol=1e-10)
    # Verify context dependence (non-constant across origins)
    assert np.std(num_delta["Tcw_returnPipe"].to_numpy()) > 0.0

    # No-candidate-action ablation drops candidate_k and ALL interactions
    abl = PhysicsRidgeActionPredictor(
        PhysicsPredictorConfig(subset="H0_full", alpha=0.1, include_physics=True, include_interactions=False, include_candidate_action=False)
    ).fit(train_eps, specs, split_sha256=contract["sha256"])
    assert CANDIDATE_ACTION_COL not in abl.model_feature_names
    assert not any(c.startswith("int_u_x_") for c in abl.model_feature_names)
    p_abl = abl.predict_candidates(tune_eps[0].x, (285.95, 286.15))
    assert np.allclose((p_abl[286.15] - p_abl[285.95]).to_numpy(), 0.0, atol=1e-15)


# ---------------------------------------------------------------------------
# E. Dataset integrity & leakage guards
# ---------------------------------------------------------------------------

def test_physics_predictor_rejects_tune_and_calibration(c05_syn):
    _, specs, _, _, train_eps, tune_eps = c05_syn
    m = PhysicsRidgeActionPredictor(PhysicsPredictorConfig(alpha=0.1))
    with pytest.raises(PhysicsPredictorError, match="Forbidden split"):
        m.fit(train_eps[:-1] + [tune_eps[0]], specs)

    m.fit(train_eps, specs)
    cal_eid = next(eid for eid, sp in specs.items() if sp["split"] == "calibration")
    cal_frame = _synthetic_frame_for_spec(specs[cal_eid], seed=777)
    with pytest.raises(PhysicsPredictorError, match="Protected/disallowed split"):
        build_physics_episode_predictions(m, cal_frame, cal_frame, specs[cal_eid], model_name="M2a")


# ---------------------------------------------------------------------------
# F. Corruption propagation into derived physics features
# ---------------------------------------------------------------------------

def test_corruption_propagates_to_derived_features_with_clean_targets(c05_syn):
    _, specs, train_frames, tune_frames, train_eps, _ = c05_syn
    all_frames = {**train_frames, **tune_frames}
    m2a = PhysicsRidgeActionPredictor(
        PhysicsPredictorConfig(alpha=0.1, include_physics=True, include_interactions=False)
    ).fit(train_eps, specs)
    fix_report = load_and_validate_quality_manifest(Path("data/quality_manifest.yaml"))
    drop_spec = next(f for f in fix_report["fixtures"] if f.transformation_type == "missing_observation" and f.split == "tune")
    clean_df = all_frames[drop_spec.source_episode_id]
    corr_df, _ = apply_quality_fixture(clean_df, drop_spec)

    pc = build_physics_episode_predictions(m2a, clean_df, clean_df, specs[drop_spec.source_episode_id], model_name="M2a")
    pdg = build_physics_episode_predictions(m2a, corr_df, clean_df, specs[drop_spec.source_episode_id], model_name="M2a")
    pd.testing.assert_series_equal(pc["y_true"], pdg["y_true"], check_names=True)
    assert (~pdg["derived_all_valid"]).any()
    assert pc["derived_all_valid"].all()


# ---------------------------------------------------------------------------
# G. Serialization round-trip & tamper rejection
# ---------------------------------------------------------------------------

def test_physics_predictor_save_load_roundtrip_and_tamper(c05_syn, tmp_path):
    contract, specs, _, _, train_eps, tune_eps = c05_syn
    m2b = PhysicsRidgeActionPredictor(
        PhysicsPredictorConfig(alpha=0.1, include_physics=True, include_interactions=True)
    ).fit(train_eps, specs, split_sha256=contract["sha256"])
    mdir = tmp_path / "m2b"
    m2b.save(mdir)
    reloaded = PhysicsRidgeActionPredictor.load(mdir, verify_integrity=True)
    diff = np.max(np.abs(m2b.predict(tune_eps[0].x).to_numpy() - reloaded.predict(tune_eps[0].x).to_numpy()))
    assert diff < 1e-12

    (mdir / "arrays.npz").write_bytes((mdir / "arrays.npz").read_bytes() + b"\x00")
    with pytest.raises(PhysicsPredictorError, match="integrity check failed"):
        PhysicsRidgeActionPredictor.load(mdir, verify_integrity=True)
