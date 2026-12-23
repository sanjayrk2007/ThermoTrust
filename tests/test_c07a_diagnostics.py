"""Regression tests for C07A pre-merge audit fixes and controlled diagnostics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
import yaml

from experiments import c05_split
from experiments.c07a_diagnostics import DeltaRidgePredictor
from experiments.c07a_physics import (
    _evaluate_robustness,
    _paired_clean_degraded_target_stats,
    load_and_validate_c07a_config,
)
from models.features import build_episode
from models.quality_fixtures import _synthetic_frame_for_spec


# ---------------------------------------------------------------------------
# Fix 1: Config validation & negative tests
# ---------------------------------------------------------------------------

def test_valid_c07a_config_loads_and_matches_contract():
    cfg = load_and_validate_c07a_config(Path("configs/c07a_physics.yaml"))
    assert cfg["primary_target"] == "Tcw_returnPipe"
    assert cfg["fixed_comparison_alpha"] == 0.1
    assert cfg["horizon_s"] == 300.0


def test_tampered_c07a_config_rejected(tmp_path):
    raw = yaml.safe_load(Path("configs/c07a_physics.yaml").read_text(encoding="utf-8"))

    # Tampered physical constant
    bad_cp = yaml.safe_load(yaml.safe_dump(raw))
    bad_cp["physical_constants_uncalibrated_water_approx"]["cp_water_j_per_kg_k"] = 9999.0
    p1 = tmp_path / "bad_cp.yaml"
    p1.write_text(yaml.safe_dump(bad_cp), encoding="utf-8")
    with pytest.raises(ValueError, match="cp_water_j_per_kg_k"):
        load_and_validate_c07a_config(p1)

    # Tampered refit_on_train_plus_tune
    bad_refit = yaml.safe_load(yaml.safe_dump(raw))
    bad_refit["hyperparameter_protocol"]["refit_on_train_plus_tune"] = True
    p2 = tmp_path / "bad_refit.yaml"
    p2.write_text(yaml.safe_dump(bad_refit), encoding="utf-8")
    with pytest.raises(ValueError, match="refit_on_train_plus_tune"):
        load_and_validate_c07a_config(p2)

    # Tampered feature ordering
    bad_feats = yaml.safe_load(yaml.safe_dump(raw))
    bad_feats["physics_features"] = list(reversed(bad_feats["physics_features"]))
    p3 = tmp_path / "bad_feats.yaml"
    p3.write_text(yaml.safe_dump(bad_feats), encoding="utf-8")
    with pytest.raises(ValueError, match="physics_features"):
        load_and_validate_c07a_config(p3)

    # Fixed alpha not in grid
    bad_alpha = yaml.safe_load(yaml.safe_dump(raw))
    bad_alpha["hyperparameter_protocol"]["fixed_comparison_alpha"] = 0.5
    p4 = tmp_path / "bad_alpha.yaml"
    p4.write_text(yaml.safe_dump(bad_alpha), encoding="utf-8")
    with pytest.raises(ValueError, match="fixed_comparison_alpha"):
        load_and_validate_c07a_config(p4)


# ---------------------------------------------------------------------------
# Fix 2: Dynamic source-window accounting with repeated windows
# ---------------------------------------------------------------------------

def test_dynamic_source_window_accounting_with_repeated_window(tmp_path):
    contract, specs, _ = c05_split.checked()
    orig_manifest = yaml.safe_load(Path("data/quality_manifest.yaml").read_text(encoding="utf-8"))
    # Create a manifest with 3 fixtures spanning only 2 distinct source windows
    f0 = dict(orig_manifest["fixtures"][0])
    f1 = dict(orig_manifest["fixtures"][0])
    f1["fixture_id"] = "qf_repeat_same_win_02"
    f2 = dict(orig_manifest["fixtures"][3])  # tune window
    custom_manifest = {
        "c05_split_sha256": contract["sha256"],
        "designated_splits": ["train", "tune"],
        "fixtures": [f0, f1, f2],
    }
    mpath = tmp_path / "repeat_manifest.yaml"
    mpath.write_text(yaml.safe_dump(custom_manifest), encoding="utf-8")

    frames = {
        f0["source_episode_id"]: _synthetic_frame_for_spec(specs[f0["source_episode_id"]], seed=1),
        f2["source_episode_id"]: _synthetic_frame_for_spec(specs[f2["source_episode_id"]], seed=2),
    }
    res = _evaluate_robustness({"M0_persistence": ("persistence", None)}, frames, specs, mpath)
    assert res["fixture_count"] == 3
    assert res["unique_fixture_ids"] == 3
    assert res["unique_source_episodes"] == 2
    assert res["distinct_source_windows"] == 2
    assert res["train_source_windows"] == 1
    assert res["tune_source_windows"] == 1
    assert res["repeated_source_window_fixtures"] == 1


# ---------------------------------------------------------------------------
# Fix 3: Asymmetric availability, zero paired rows, duplicates, y_true check
# ---------------------------------------------------------------------------

def test_paired_clean_degraded_asymmetric_zero_and_integrity():
    base = pd.DataFrame(
        {
            "episode_id": ["e1"] * 4,
            "source_window_id": ["w1"] * 4,
            "origin_s": [0.0, 300.0, 600.0, 900.0],
            "target_s": [300.0, 600.0, 900.0, 1200.0],
            "target": ["Tcw_returnPipe"] * 4,
            "y_true": [300.0, 301.0, 302.0, 303.0],
            "error_k": [0.1, 0.2, 0.3, 0.4],
            "available": [True, True, False, False],
        }
    )
    deg = base.copy()
    deg["error_k"] = [0.5, 0.6, 0.7, 0.8]
    deg["available"] = [True, False, True, False]

    st = _paired_clean_degraded_target_stats(base, deg, "Tcw_returnPipe")
    assert st["status"] == "AVAILABLE"
    assert st["total_rows"] == 4
    assert st["clean_available_rows"] == 2
    assert st["degraded_available_rows"] == 2
    assert st["paired_available_rows"] == 1
    assert st["clean_only_available_rows"] == 1
    assert st["degraded_only_available_rows"] == 1
    assert st["neither_available_rows"] == 1
    assert np.isclose(st["clean_mae_k"], 0.1)
    assert np.isclose(st["degraded_mae_k"], 0.5)
    assert np.isclose(st["delta_mae_k"], 0.4)

    # Zero paired available rows -> explicit UNAVAILABLE
    deg_zero = base.copy()
    deg_zero["available"] = [False, False, True, True]
    st_zero = _paired_clean_degraded_target_stats(base, deg_zero, "Tcw_returnPipe")
    assert st_zero["status"] == "UNAVAILABLE"
    assert st_zero["paired_available_rows"] == 0
    assert st_zero["delta_mae_k"] is None

    # Mismatched ground truth -> ValueError
    deg_bad_y = base.copy()
    deg_bad_y.loc[0, "y_true"] = 999.0
    with pytest.raises(ValueError, match="y_true mismatch"):
        _paired_clean_degraded_target_stats(base, deg_bad_y, "Tcw_returnPipe")

    # Duplicate keys -> ValueError
    dup = pd.concat([base, base.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate prediction keys"):
        _paired_clean_degraded_target_stats(dup, dup, "Tcw_returnPipe")


# ---------------------------------------------------------------------------
# Diagnostic B: Unregularized equivalence & missing anchor handling
# ---------------------------------------------------------------------------

def test_unregularized_abs_vs_delta_equivalence():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(200, 5))
    y_next = 2.0 + 0.8 * X[:, 0] + X[:, 1:] @ np.array([0.3, -0.2, 0.5, 0.1]) + rng.normal(scale=0.05, size=200)
    delta_y = y_next - X[:, 0]
    m_abs = LinearRegression().fit(X, y_next)
    m_del = LinearRegression().fit(X, delta_y)
    pred_abs = m_abs.predict(X)
    pred_del = X[:, 0] + m_del.predict(X)
    assert np.allclose(pred_abs, pred_del, atol=1e-12)


def test_delta_ridge_unavailable_anchor_marks_row_unavailable():
    _, specs, _ = c05_split.checked()
    train_frames = {
        eid: _synthetic_frame_for_spec(sp, seed=200 + i)
        for i, (eid, sp) in enumerate(sorted(specs.items()))
        if sp["split"] == "train"
    }
    train_eps = [build_episode(train_frames[eid], eid, specs[eid], "H0_full") for eid in sorted(train_frames)]
    mdl = DeltaRidgePredictor(alpha=0.1).fit(train_eps, specs)

    tune_eid = next(eid for eid, sp in sorted(specs.items()) if sp["split"] == "tune")
    clean_df = _synthetic_frame_for_spec(specs[tune_eid], seed=900)
    corr_df = clean_df.copy(deep=True)
    corr_df.loc[10, "Tcw_returnPipe"] = np.nan

    out = mdl.predict_frame(corr_df, clean_df, specs[tune_eid])
    sub = out[out["target"] == "Tcw_returnPipe"]
    assert (~sub["anchor_valid"]).any()
    assert (~sub["available"]).any()
    assert sub.loc[~sub["anchor_valid"], "y_pred"].isna().all()
