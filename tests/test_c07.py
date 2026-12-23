"""Regression tests for checkpoint C07 (full-channel Ridge/ARX predictor & pipeline)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments import c05_split
from experiments.c06_diagnostics import build_persistence_predictions
from experiments.c07_train import (
    _paired_comparison_vs_persistence,
    _select_best_alpha,
    _summarize_model_df,
    compute_row_level_support,
)
from models.features import TARGETS, build_episode
from models.predictor import (
    CANDIDATE_ACTION_COL,
    HYPOTHESIS_FULL,
    PredictorConfig,
    PredictorError,
    RidgeActionPredictor,
    build_predictor_episode_predictions,
)
from models.quality_fixtures import (
    _synthetic_frame_for_spec,
    apply_quality_fixture,
    load_and_validate_quality_manifest,
)


@pytest.fixture(scope="module")
def c05_data():
    contract, specs, windows = c05_split.checked()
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
    train_eps = [build_episode(train_frames[eid], eid, specs[eid], HYPOTHESIS_FULL) for eid in sorted(train_frames)]
    tune_eps = [build_episode(tune_frames[eid], eid, specs[eid], HYPOTHESIS_FULL) for eid in sorted(tune_frames)]
    return contract, specs, windows, train_frames, tune_frames, train_eps, tune_eps


# ---------------------------------------------------------------------------
# A. Predictor correctness & B. Temporal integrity
# ---------------------------------------------------------------------------

def test_predictor_deterministic_fit_and_schema(c05_data):
    contract, specs, _, _, _, train_eps, tune_eps = c05_data
    cfg = PredictorConfig(subset=HYPOTHESIS_FULL, alpha=10.0, include_candidate_action=True)
    m1 = RidgeActionPredictor(cfg).fit(train_eps, specs, split_sha256=contract["sha256"])
    m2 = RidgeActionPredictor(cfg).fit(train_eps, specs, split_sha256=contract["sha256"])

    assert m1.coef_ is not None and m2.coef_ is not None
    assert np.array_equal(m1.coef_, m2.coef_)
    assert np.array_equal(m1.intercept_, m2.intercept_)
    assert m1.config.targets == TARGETS
    assert m1.coef_.shape == (len(TARGETS), len(m1.feature_names))
    assert len(m1.feature_names) == 65  # 7 sensors * 3 lags * 3 cols + previous_applied_k + candidate_k

    preds = m1.predict(tune_eps[0].x)
    assert list(preds.columns) == list(TARGETS)
    assert len(preds) == 285
    assert np.array_equal(preds.index.to_numpy(), tune_eps[0].x.index.to_numpy())

    # Reject reordered columns or missing column
    with pytest.raises(PredictorError, match="schema mismatch"):
        m1.predict(tune_eps[0].x[list(reversed(tune_eps[0].x.columns))])
    with pytest.raises(PredictorError, match="schema mismatch"):
        m1.predict(tune_eps[0].x.drop(columns=[CANDIDATE_ACTION_COL]))


def test_temporal_alignment_and_residual_convention(c05_data):
    _, specs, _, _, tune_frames, train_eps, tune_eps = c05_data
    model = RidgeActionPredictor(PredictorConfig(alpha=10.0)).fit(train_eps, specs)
    ep = tune_eps[0]
    frame = tune_frames[ep.episode_id]
    df = build_predictor_episode_predictions(model, frame, frame, specs[ep.episode_id])

    assert len(df) == 285 * len(TARGETS)
    assert np.allclose(df["target_s"] - df["origin_s"], 300.0)
    assert np.allclose(df["horizon_s"], 300.0)
    assert np.allclose(df["residual_k"], df["y_true"] - df["y_pred"])
    assert np.allclose(df["error_k"], df["y_pred"] - df["y_true"])
    assert np.allclose(df["abs_error_k"], np.abs(df["error_k"]))


# ---------------------------------------------------------------------------
# C. Dataset integrity & leakage guards
# ---------------------------------------------------------------------------

def test_fit_rejects_tune_calibration_duplicate_and_missing(c05_data):
    _, specs, _, _, _, train_eps, tune_eps = c05_data
    model = RidgeActionPredictor(PredictorConfig(alpha=10.0))

    # Missing episode
    with pytest.raises(PredictorError, match="membership mismatch"):
        model.fit(train_eps[:-1], specs)

    # Duplicate episode
    with pytest.raises(PredictorError, match="Duplicate"):
        model.fit(train_eps + [train_eps[0]], specs)

    # Tune episode leaked into fit()
    with pytest.raises(PredictorError, match="Forbidden split"):
        model.fit(train_eps[:-1] + [tune_eps[0]], specs)

    # Calibration episode rejected by eval helper
    cal_eid = next(eid for eid, sp in specs.items() if sp["split"] == "calibration")
    cal_frame = _synthetic_frame_for_spec(specs[cal_eid], seed=999)
    model.fit(train_eps, specs)
    with pytest.raises(PredictorError, match="protected/disallowed split"):
        build_predictor_episode_predictions(model, cal_frame, cal_frame, specs[cal_eid])


def test_alpha_selection_is_deterministic_with_tie_breaker():
    rows = [
        {"alpha": 1.0, "tune_window_balanced": {"Tcw_returnPipe": {"mae_k": 0.25}}},
        {"alpha": 100.0, "tune_window_balanced": {"Tcw_returnPipe": {"mae_k": 0.25}}},
        {"alpha": 10.0, "tune_window_balanced": {"Tcw_returnPipe": {"mae_k": 0.25}}},
    ]
    assert _select_best_alpha(rows)["alpha"] == 10.0

    rows_tie = [
        {"alpha": 1.0, "tune_window_balanced": {"Tcw_returnPipe": {"mae_k": 0.20}}},
        {"alpha": 100.0, "tune_window_balanced": {"Tcw_returnPipe": {"mae_k": 0.20}}},
    ]
    # Both have abs(log10(alpha) - 1.0) == 1.0; larger alpha wins deterministically
    assert _select_best_alpha(rows_tie)["alpha"] == 100.0


# ---------------------------------------------------------------------------
# D. Action dependence & ablation
# ---------------------------------------------------------------------------

def test_candidate_action_swap_matches_analytical_and_ablation_is_invariant(c05_data):
    _, specs, _, _, _, train_eps, tune_eps = c05_data
    full = RidgeActionPredictor(PredictorConfig(alpha=10.0, include_candidate_action=True)).fit(train_eps, specs)
    ablation = RidgeActionPredictor(PredictorConfig(alpha=10.0, include_candidate_action=False)).fit(train_eps, specs)

    assert CANDIDATE_ACTION_COL in full.feature_names
    assert CANDIDATE_ACTION_COL not in ablation.feature_names
    assert len(ablation.feature_names) == len(full.feature_names) - 1

    analytical = full.candidate_action_effect(285.95, 286.15)
    preds_full = full.predict_candidates(tune_eps[0].x, (285.95, 286.15))
    diff_full = preds_full[286.15] - preds_full[285.95]
    for target in TARGETS:
        expected = analytical[target]["delta_y_for_step_k"]
        assert np.allclose(diff_full[target].to_numpy(), expected, rtol=0.0, atol=1e-10)

    preds_abl = ablation.predict_candidates(tune_eps[0].x, (285.95, 286.15))
    diff_abl = preds_abl[286.15] - preds_abl[285.95]
    assert np.allclose(diff_abl.to_numpy(), 0.0, atol=1e-15)


# ---------------------------------------------------------------------------
# E. Forecast evaluation & support
# ---------------------------------------------------------------------------

def test_paired_comparison_and_zero_persistence_guard(c05_data):
    _, specs, _, _, tune_frames, train_eps, tune_eps = c05_data
    model = RidgeActionPredictor(PredictorConfig(alpha=10.0)).fit(train_eps, specs)
    ep = tune_eps[0]
    frame = tune_frames[ep.episode_id]

    m_df = build_predictor_episode_predictions(model, frame, frame, specs[ep.episode_id])
    p_df = build_persistence_predictions(frame, frame, specs[ep.episode_id], subset=HYPOTHESIS_FULL)

    comp = _paired_comparison_vs_persistence(m_df, p_df)
    for t in TARGETS:
        assert comp[t]["paired_available_rows"] == 285
        assert comp[t]["relative_mae_reduction_status"] == "AVAILABLE"

    # Zero persistence MAE guard
    p_zero = p_df.copy()
    p_zero["error_k"] = 0.0
    comp_zero = _paired_comparison_vs_persistence(m_df, p_zero)
    for t in TARGETS:
        assert comp_zero[t]["relative_mae_reduction_status"] == "UNAVAILABLE"
        assert comp_zero[t]["relative_mae_reduction"] is None

    summary = _summarize_model_df(m_df)
    assert summary["total_rows_per_target"] == 285
    assert summary["episode_count"] == 1


def test_row_level_support_uses_train_only_without_calibration(c05_data):
    _, specs, _, _, _, train_eps, tune_eps = c05_data
    model = RidgeActionPredictor(PredictorConfig(alpha=10.0)).fit(train_eps, specs)
    sup_df, summary = compute_row_level_support(train_eps, tune_eps, model.preprocessor)
    assert len(sup_df) == len(tune_eps) * 285
    assert summary["reference_split"] == "train_only"
    assert summary["calibration_files_opened"] == 0


# ---------------------------------------------------------------------------
# F. Observation robustness (clean target isolation & immutability)
# ---------------------------------------------------------------------------

def test_quality_fixture_keeps_clean_targets_and_originals_immutable(c05_data):
    _, specs, _, train_frames, tune_frames, train_eps, _ = c05_data
    all_frames = {**train_frames, **tune_frames}
    model = RidgeActionPredictor(PredictorConfig(alpha=10.0)).fit(train_eps, specs)
    fix_report = load_and_validate_quality_manifest(Path("data/quality_manifest.yaml"))

    dropout_spec = next(f for f in fix_report["fixtures"] if f.transformation_type == "missing_observation" and f.split == "tune")
    clean_df = all_frames[dropout_spec.source_episode_id]
    clean_copy = clean_df.copy(deep=True)
    corrupted_df, _ = apply_quality_fixture(clean_df, dropout_spec)
    pd.testing.assert_frame_equal(clean_df, clean_copy)

    pred_clean = build_predictor_episode_predictions(model, clean_df, clean_df, specs[dropout_spec.source_episode_id])
    pred_deg = build_predictor_episode_predictions(model, corrupted_df, clean_df, specs[dropout_spec.source_episode_id])

    # Clean reference targets identical across clean and degraded evaluations
    pd.testing.assert_series_equal(pred_clean["y_true"], pred_deg["y_true"], check_names=True)
    # Missing observations flagged in history_all_valid
    assert (~pred_deg["history_all_valid"]).any()
    assert pred_clean["history_all_valid"].all()


# ---------------------------------------------------------------------------
# G. Artifact serialization, round-trip, and corruption detection
# ---------------------------------------------------------------------------

def test_save_load_roundtrip_and_integrity_rejection(c05_data, tmp_path):
    contract, specs, _, _, _, train_eps, tune_eps = c05_data
    model = RidgeActionPredictor(PredictorConfig(alpha=10.0)).fit(train_eps, specs, split_sha256=contract["sha256"])
    model_dir = tmp_path / "model"
    info = model.save(model_dir)
    assert Path(info["metadata_file"]).is_file()
    assert Path(info["arrays_file"]).is_file()

    # Prevent accidental overwrite
    with pytest.raises(PredictorError, match="already exists"):
        model.save(model_dir, overwrite=False)

    reloaded = RidgeActionPredictor.load(model_dir, verify_integrity=True)
    p_orig = model.predict(tune_eps[0].x).to_numpy()
    p_load = reloaded.predict(tune_eps[0].x).to_numpy()
    assert np.max(np.abs(p_orig - p_load)) < 1e-12

    # Tamper with arrays.npz -> rejected by SHA-256 check
    arrays_path = model_dir / "arrays.npz"
    arrays_path.write_bytes(arrays_path.read_bytes() + b"\x00")
    with pytest.raises(PredictorError, match="integrity check failed"):
        RidgeActionPredictor.load(model_dir, verify_integrity=True)

    # Tamper with metadata format_version -> rejected
    meta_path = model_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["format_version"] = "99.0"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(PredictorError, match="Unsupported artifact format_version"):
        RidgeActionPredictor.load(model_dir, verify_integrity=False)
