"""Regression tests for Gate A computational feasibility audit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from experiments import c05_split
from experiments.gate_a_feasibility import (
    calibration_rank,
    compute_calibration_feasibility,
    compute_common_action_intersection,
    compute_failure_accounting,
    compute_threshold_sensitivity,
    load_and_validate_protocol,
)


def test_protocol_loads_and_rejects_tampered_split(tmp_path):
    proto = load_and_validate_protocol(Path("configs/gate_a_protocol.yaml"))
    assert len(proto["hypotheses"]) == 8
    assert proto["candidate_actions_k"] == (285.95, 286.15)

    raw = yaml.safe_load(Path("configs/gate_a_protocol.yaml").read_text(encoding="utf-8"))
    raw["dataset_contract"]["allowed_dev_splits"] = ["train", "tune", "calibration"]
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="allowed_dev_splits"):
        load_and_validate_protocol(bad)


def test_intersection_monotonicity_and_veto_accounting():
    base = pd.DataFrame(
        {
            "episode_id": ["e1"] * 4,
            "source_window_id": ["w1"] * 4,
            "origin_s": [0.0, 300.0, 600.0, 900.0],
            "target_s": [300.0, 600.0, 900.0, 1200.0],
            "logged_action_k": [285.95] * 4,
        }
    )
    h0 = base.assign(low_supported=[True, True, True, False], high_supported=[True, True, False, False])
    h1 = base.assign(low_supported=[True, False, True, False], high_supported=[True, True, False, False])
    h2 = base.assign(low_supported=[True, True, True, False], high_supported=[False, True, False, False])
    specs = {"e1": {"schedule_mode": "nominal"}}
    windows = {"w1": {"chiller_pattern": "001000"}}

    _, hyp_df, s_all = compute_common_action_intersection({"h0": h0, "h1": h1, "h2": h2}, ["h0", "h1", "h2"], specs, windows)
    _, _, s_sub = compute_common_action_intersection({"h0": h0, "h1": h1}, ["h0", "h1"], specs, windows)

    # Per-hypothesis export schema & independent intersection check
    assert list(hyp_df.columns[:7]) == [
        "episode_id",
        "source_window_id",
        "origin_s",
        "target_s",
        "logged_action_k",
        "schedule_mode",
        "chiller_pattern",
    ]
    low_cols = [c for c in hyp_df.columns if c.endswith("_low_supported")]
    high_cols = [c for c in hyp_df.columns if c.endswith("_high_supported")]
    assert len(low_cols) == 3 and len(high_cols) == 3
    assert all(hyp_df[c].dtype == bool for c in low_cols + high_cols)
    assert not hyp_df.isna().any().any()
    assert int(hyp_df[low_cols].all(axis=1).sum()) == s_all["common_low"]
    assert int(hyp_df[high_cols].all(axis=1).sum()) == s_all["common_high"]

    # Monotonicity: adding h2 cannot enlarge common supported sets
    assert s_all["common_both"] <= s_sub["common_both"]
    assert s_all["common_at_least_one"] <= s_sub["common_at_least_one"]
    assert s_all["common_both"] <= s_all["common_at_least_one"]
    assert s_all["common_both"] == 0
    assert s_all["common_low_only"] == 2  # rows 0 and 2
    assert s_all["common_high_only"] == 1  # row 1
    assert s_all["common_neither"] == 1  # row 3
    # Unique vetoes: h1 uniquely vetoes low at row 1; h2 uniquely vetoes high at row 0
    assert s_all["veto_analysis"]["h1"]["unique_vetoes_low"] == 1
    assert s_all["veto_analysis"]["h2"]["unique_vetoes_high"] == 1


@pytest.mark.parametrize(
    "n,expected_k,expected_feasible",
    [
        (9, 10, False),
        (15, 16, False),
        (18, 19, False),
        (19, 19, True),
        (20, 20, True),
        (30, 30, True),
        (40, 39, True),
        (50, 49, True),
        (80, 77, True),
    ],
)
def test_calibration_rank_exact_integers(n, expected_k, expected_feasible):
    r = calibration_rank(n, 0.95)
    assert r["rank_k"] == expected_k
    assert r["feasible_finite_order_stat"] is expected_feasible


def test_threshold_duration_degree_minutes_and_episode_boundary():
    e1 = pd.DataFrame({"Tcw_returnPipe": [302.15, 304.15, 304.15, 300.15]})  # 29, 31, 31, 27 C
    e2 = pd.DataFrame({"Tcw_returnPipe": [305.15, 300.15, 300.15, 300.15]})  # 32, 27, 27, 27 C
    specs = {
        "e1": {"source_window_id": "w1", "split": "train", "schedule_mode": "nominal"},
        "e2": {"source_window_id": "w2", "split": "tune", "schedule_mode": "seeded_bounded"},
    }
    res = compute_threshold_sensitivity({"e1": e1, "e2": e2}, specs, thresholds_c=(30.0,), interval_s=300.0)
    r = res["30C"]
    # e1 has 2 steps above 30C (+1K, +1K -> 10 degC*min, run=10 min)
    # e2 has 1 step above 30C (+2K -> 10 degC*min, run=5 min)
    assert r["overall_dev_only"]["above_steps"] == 3
    assert np.isclose(r["overall_dev_only"]["max_excess_k"], 2.0)
    assert np.isclose(r["overall_dev_only"]["mean_degree_minutes_per_ep"], 10.0)
    # Longest run does NOT merge across episode boundary (e1=10m, e2=5m -> max=10m, NOT 15m)
    assert np.isclose(r["overall_dev_only"]["max_longest_run_minutes"], 10.0)


def test_failure_accounting_and_calibration_metadata_only():
    contract, _, windows = c05_split.checked()
    fa = compute_failure_accounting(contract)
    assert fa["planned_trajectories"] == 96
    assert fa["completed_trajectories"] == 89
    assert fa["failed_trajectories"] == 7
    assert fa["unpaired_successful_excluded"] == 3
    assert fa["eligible_paired_trajectories"] == 86
    assert fa["complete_source_window_pairs"] == 43
    assert fa["affected_source_windows"] == 5
    assert fa["excluded_csvs_opened"] == 0

    cal = compute_calibration_feasibility(contract, windows)
    assert cal["shortfall"]["clean_shortfall_windows"] == 31
    assert cal["shortfall"]["degraded_shortfall_windows"] == 40
    assert cal["calibration_files_opened"] == 0
