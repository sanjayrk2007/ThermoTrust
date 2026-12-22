"""Unit tests for C02 sensor inventory, leakage boundaries, and omit-one Ridge forecasts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from models.c02_pilot import (
    SENSOR_CHANNELS,
    action_bucket,
    build_lagged_features,
    evaluate_subset_forecasts,
)
from plant.adapter import CLEAN_OUTPUT_VARS, DISTURBANCE_VARS


def _synthetic_episode(n: int = 40, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t_idx = np.arange(n)
    sp = np.where((t_idx >= 10) & (t_idx < 20), 285.95, 286.15)
    tchw_sup = sp + 5e-5
    flow = 0.14 + 0.005 * np.sin(t_idx / 5.0)
    head = 16.0 + 100.0 * (flow - 0.14)
    tcw_sup = 298.0 + 0.5 * np.sin(t_idx / 4.0) + rng.normal(0.0, 0.02, n)
    tcw_ret = tcw_sup + 4.5 + 10.0 * (flow - 0.14) + 0.2 * (sp - 286.0)
    twb = 290.0 + 0.4 * np.cos(t_idx / 6.0)
    mchw = 120.0 + 2.0 * np.sin(t_idx / 3.0)
    tchw_r = 291.2 + 0.1 * np.sin(t_idx / 5.0)
    return pd.DataFrame(
        {
            "step_idx": t_idx,
            "action_time_s": 300.0 * t_idx,
            "obs_time_s": 300.0 * (t_idx + 1),
            "Tchws_set_CHI_applied": sp,
            "Tchws_set_CHI_recorded": sp,
            "Head_required": head,
            "Tchw_supply": tchw_sup,
            "Tcw_supply": tcw_sup,
            "Tcw_returnPipe": tcw_ret,
            "VolumeFlowRate_cw": flow,
            "Twb_outside": twb,
            "Mchw": mchw,
            "Tchw_r": tchw_r,
        }
    )


def test_sensors_yaml_contains_all_runtime_channels() -> None:
    meta = yaml.safe_load(Path("data/sensors.yaml").read_text(encoding="utf-8"))
    listed = {c["name"] for c in meta["channels"]}
    for ch in (*CLEAN_OUTPUT_VARS, *DISTURBANCE_VARS):
        assert ch in listed


def test_omit_one_excludes_suspect_history_and_proxy_head() -> None:
    df = _synthetic_episode()
    for ch in SENSOR_CHANNELS:
        X, y, y_pers, acts = build_lagged_features(
            df,
            target="Tcw_returnPipe",
            omitted_channel=ch,
            lags=2,
            exclude_correlated_head_when_flow_omitted=True,
        )
        assert len(X) == len(y) == len(y_pers) == len(acts)
        assert not any(col.startswith(f"{ch}_") for col in X.columns)
        if ch == "VolumeFlowRate_cw":
            assert not any(col.startswith("Head_required") for col in X.columns)


def test_evaluate_subset_forecasts_per_action_and_weak_flag() -> None:
    ep_tr = _synthetic_episode(n=50, seed=1)
    ep_te = _synthetic_episode(n=50, seed=2)
    subsets, actions = evaluate_subset_forecasts(
        train_dfs=[ep_tr],
        test_dfs=[ep_te],
        target="Tcw_returnPipe",
        lags=2,
        ridge_alpha=1.0,
        weak_ratio_threshold=0.90,
        weak_degradation_vs_full_threshold=0.05,
    )
    assert len(subsets) == 1 + len(SENSOR_CHANNELS)
    assert any(r["action_regime"] == "285.95K_low" for r in actions)
    assert any(r["action_regime"] == "286.15K_high" for r in actions)
    assert action_bucket(286.05) == "286.05K_mid"


def test_no_evaluator_leakage_in_c02_modules() -> None:
    for path in (Path("models/c02_pilot.py"), Path("experiments/c02_pilot.py")):
        text = path.read_text(encoding="utf-8")
        assert "evaluator_snapshot" not in text
        assert "evaluator/" not in text
