"""Unit tests for C04 deterministic trajectory generation and support diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from experiments.c01_pilot import SETPOINT_HIGH_K, SETPOINT_LOW_K, WINDOW_A, WINDOW_B
from experiments.generate import (
    DEFAULT_EPISODE_MANIFEST,
    OBSERVATION_FIELDS,
    SyntheticPlantAdapter,
    _build_synthetic_inputs,
    compute_support_diagnostics,
    detect_overlapping_windows,
    generate_action_schedule,
    load_episode_manifest,
    main as generate_main,
    run_episode,
    validate_candidate_action,
    validate_episode_manifest,
)
from plant.adapter import COMMUNICATION_INTERVAL_S, sha256_file


def _mini_manifest(tmp_path: Path, **overrides) -> Path:
    base = {
        "schema_version": "1.0",
        "checkpoint": "C04",
        "gate_a_status": "BLOCKED",
        "upstream_permission": "UNCONFIRMED",
        "simulation": {
            "communication_interval_s": 300.0,
            "default_steps": 288,
            "candidate_setpoints_k": [SETPOINT_LOW_K, SETPOINT_HIGH_K],
            "seeded_schedule": {"warmup_guard_steps": 3},
        },
        "split_policy": {"assign_final_splits": False},
        "source_windows": [
            {
                "source_window_id": "win_a",
                "start_time_s": 3693900.0,
                "steps": 288,
                "chiller_pattern": "000010",
                "head_required_range_m": [15.7, 15.85],
            },
            {
                "source_window_id": "win_b",
                "start_time_s": 4298700.0,
                "steps": 288,
                "chiller_pattern": "000001",
                "head_required_range_m": [15.68, 15.9],
            },
        ],
        "episodes": [
            {"episode_id": "win_a__nom", "source_window_id": "win_a", "schedule_mode": "nominal", "seed_offset": 0},
            {"episode_id": "win_a__pair_lh", "source_window_id": "win_a", "schedule_mode": "paired_low_high", "seed_offset": 1},
            {"episode_id": "win_a__seed_0", "source_window_id": "win_a", "schedule_mode": "seeded_bounded", "seed_offset": 10},
            {"episode_id": "win_b__seed_0", "source_window_id": "win_b", "schedule_mode": "seeded_bounded", "seed_offset": 20},
        ],
    }
    base.update(overrides)
    import yaml

    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
    return path


def test_real_manifest_valid_and_no_final_splits() -> None:
    manifest = load_episode_manifest(DEFAULT_EPISODE_MANIFEST)
    validated = validate_episode_manifest(manifest)
    assert validated["step_s"] == COMMUNICATION_INTERVAL_S
    assert len(validated["episodes"]) >= 8
    assert manifest["gate_a_status"] == "BLOCKED"
    assert manifest["upstream_permission"] == "UNCONFIRMED"
    assert manifest["split_policy"]["assign_final_splits"] is False


def test_deterministic_repeated_schedules() -> None:
    spec = {
        "schedule_mode": "seeded_bounded",
        "steps": 288,
        "seed_offset": 7,
        "block_length_steps": 12,
        "override_fraction": 0.4,
    }
    s1 = generate_action_schedule(spec, base_seed=42)
    s2 = generate_action_schedule(spec, base_seed=42)
    s3 = generate_action_schedule(spec, base_seed=99)
    assert s1 == s2
    assert s1 != s3
    assert all(v is None or v in (SETPOINT_LOW_K, SETPOINT_HIGH_K) for v in s1)
    assert all(v is None for v in s1[:3])  # warmup guard preserved

    pair_lh = generate_action_schedule({"schedule_mode": "paired_low_high", "steps": 288}, base_seed=0)
    assert all(pair_lh[i] == SETPOINT_LOW_K for i in range(WINDOW_A[0], WINDOW_A[1] + 1))
    assert all(pair_lh[i] == SETPOINT_HIGH_K for i in range(WINDOW_B[0], WINDOW_B[1] + 1))


def test_valid_and_invalid_actions() -> None:
    assert validate_candidate_action(SETPOINT_LOW_K) == SETPOINT_LOW_K
    assert validate_candidate_action(SETPOINT_HIGH_K) == SETPOINT_HIGH_K
    with pytest.raises(ValueError):
        validate_candidate_action(284.0)
    with pytest.raises(ValueError):
        validate_candidate_action(float("nan"))
    with pytest.raises(ValueError):
        validate_candidate_action(float("inf"))


def test_duplicate_episode_ids_rejected(tmp_path: Path) -> None:
    m_path = _mini_manifest(
        tmp_path,
        episodes=[
            {"episode_id": "dup", "source_window_id": "win_a", "schedule_mode": "nominal"},
            {"episode_id": "dup", "source_window_id": "win_b", "schedule_mode": "nominal"},
        ],
    )
    with pytest.raises(ValueError, match="Duplicate episode_id"):
        validate_episode_manifest(load_episode_manifest(m_path))


def test_overlapping_source_windows_detected(tmp_path: Path) -> None:
    overlaps = detect_overlapping_windows(
        [("w1", 0.0, 86400.0), ("w2", 43200.0, 129600.0), ("w3", 86400.0, 172800.0)]
    )
    assert len(overlaps) == 2
    assert overlaps[0]["window_a"] == "w1"
    assert overlaps[0]["window_b"] == "w2"
    assert overlaps[0]["overlap_seconds"] == 43200.0
    assert overlaps[1]["window_a"] == "w2"
    assert overlaps[1]["window_b"] == "w3"
    assert overlaps[1]["overlap_seconds"] == 43200.0

    m_path = _mini_manifest(
        tmp_path,
        source_windows=[
            {"source_window_id": "w1", "start_time_s": 3693900.0, "steps": 288},
            {"source_window_id": "w2", "start_time_s": 3693900.0 + 300.0 * 10, "steps": 288},
        ],
    )
    with pytest.raises(ValueError, match="Overlapping source windows"):
        validate_episode_manifest(load_episode_manifest(m_path))


def test_timestamps_fresh_reset_and_evaluator_isolation(tmp_path: Path) -> None:
    start_s = 3693900.0
    steps = 20
    actions, dists = _build_synthetic_inputs(start_s, steps, seed=1)
    adapter = SyntheticPlantAdapter(actions_by_time=actions, disturbances_by_time=dists)
    win = {"source_window_id": "win_a", "start_time_s": start_s, "steps": steps}
    ep1 = {"episode_id": "ep1", "source_window_id": "win_a", "schedule_mode": "nominal", "steps": steps}
    ep2 = {"episode_id": "ep2", "source_window_id": "win_a", "schedule_mode": "nominal", "steps": steps}

    meta1, obs1 = run_episode(adapter, ep1, win, actions, [None] * steps, 42, tmp_path)
    meta2, _ = run_episode(adapter, ep2, win, actions, [None] * steps, 42, tmp_path)
    assert adapter.reset_count == 2  # fresh reset per episode
    assert meta1["observation_sha256"] == meta2["observation_sha256"]
    assert meta1["evaluator_sha256"] == meta2["evaluator_sha256"]

    obs_df = pd.read_csv(tmp_path / meta1["observation_file"])
    eval_df = pd.read_csv(tmp_path / meta1["evaluator_file"])
    assert list(obs_df.columns) == list(OBSERVATION_FIELDS)
    assert "evaluator_only_synthetic" not in obs_df.columns
    assert "P_Chillers_sum" not in obs_df.columns
    assert "evaluator_only_synthetic" in eval_df.columns
    assert (obs_df["obs_time_s"] - obs_df["action_time_s"] == 300.0).all()
    assert (obs_df["action_time_s"].diff().dropna() == 300.0).all()
    assert len(obs1) == steps

    # Overwrite protection
    with pytest.raises(FileExistsError):
        run_episode(adapter, ep1, win, actions, [None] * steps, 42, tmp_path, overwrite=False)


def test_missing_channel_invalid_value_and_failed_fmi_step(tmp_path: Path) -> None:
    start_s = 3693900.0
    steps = 10
    actions, dists = _build_synthetic_inputs(start_s, steps, seed=2)
    win = {"source_window_id": "win_a", "start_time_s": start_s, "steps": steps}
    ep = {"episode_id": "bad", "source_window_id": "win_a", "schedule_mode": "nominal", "steps": steps}

    with pytest.raises(RuntimeError, match="Missing required runtime observation channels"):
        run_episode(
            SyntheticPlantAdapter(actions, dists, missing_channel="Mchw"),
            ep, win, actions, [None] * steps, 42, tmp_path / "m",
        )
    with pytest.raises(RuntimeError, match="non-finite observation value"):
        run_episode(
            SyntheticPlantAdapter(actions, dists, nan_at_step=3),
            ep, win, actions, [None] * steps, 42, tmp_path / "n",
        )
    with pytest.raises(RuntimeError, match="FMU doStep failed"):
        run_episode(
            SyntheticPlantAdapter(actions, dists, fail_at_step=2),
            ep, win, actions, [None] * steps, 42, tmp_path / "f",
        )
    # Failed episode must not leave partial CSVs behind
    assert not (tmp_path / "f" / "observations" / "bad.csv").exists()


def test_reproducible_output_hashes_and_grouping_diagnostics(tmp_path: Path) -> None:
    m_path = _mini_manifest(tmp_path)
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    rc1 = generate_main(["--manifest", str(m_path), "--out", str(out1), "--synthetic", "--seed", "42"])
    rc2 = generate_main(["--manifest", str(m_path), "--out", str(out2), "--synthetic", "--seed", "42"])
    assert rc1 == 0 and rc2 == 0

    r1 = json.loads((out1 / "runtime.json").read_text(encoding="utf-8"))
    r2 = json.loads((out2 / "runtime.json").read_text(encoding="utf-8"))
    assert r1["status"] == "COMPLETED"
    for e1, e2 in zip(r1["episodes"], r2["episodes"]):
        assert e1["observation_sha256"] == e2["observation_sha256"]
        assert e1["evaluator_sha256"] == e2["evaluator_sha256"]
        assert sha256_file(out1 / e1["observation_file"]) == e1["observation_sha256"]

    diag = json.loads((out1 / "support_diagnostics.json").read_text(encoding="utf-8"))
    # 4 episodes over 2 source windows -> repeated seeds must NOT inflate independent count
    assert diag["total_episodes"] == 4
    assert diag["independent_source_window_count"] == 2
    assert diag["repeated_seed_episodes"] == 2
    assert diag["calibration_feasibility"]["clean_group_shortfall"] == 38
    assert diag["calibration_feasibility"]["achievable_from_current_run"] is False
    assert diag["final_splits_assigned"] is False


def test_flow_support_mismatch_detection() -> None:
    rows_lo = [
        {
            "action_time_s": 0.0,
            "obs_time_s": 300.0,
            "VolumeFlowRate_cw": 0.163 + 0.001 * i,
            "Tchws_set_CHI_applied": SETPOINT_LOW_K,
            "Tchw_supply": 285.95,
            "Tcw_supply": 298.0,
            "Tcw_returnPipe": 303.0,
            "Twb_outside": 290.0,
            "Mchw": 120.0,
            "Tchw_r": 291.0,
        }
        for i in range(5)
    ]
    rows_hi = [dict(r, action_time_s=86400.0, obs_time_s=86700.0, VolumeFlowRate_cw=0.173 + 0.0005 * i) for i, r in enumerate(rows_lo)]
    meta = [
        {"episode_id": "e1", "source_window_id": "day7"},
        {"episode_id": "e2", "source_window_id": "day9"},
    ]
    sw = {
        "day7": {"chiller_pattern": "000100"},
        "day9": {"chiller_pattern": "000100"},
    }
    diag = compute_support_diagnostics({"e1": rows_lo, "e2": rows_hi}, meta, sw)
    assert diag["disjoint_flow_window_pairs"] == 1
    assert diag["pairwise_flow_overlap"][0]["is_disjoint"] is True
    assert diag["pairwise_flow_overlap"][0]["overlap_width"] == 0.0


def test_incomplete_execution_and_alpha_auth_guard(tmp_path: Path) -> None:
    m_path = _mini_manifest(tmp_path)
    out = tmp_path / "partial"
    # First run creates win_a__nom only
    assert generate_main(["--manifest", str(m_path), "--out", str(out), "--synthetic", "--max-episodes", "1"]) == 0
    prev_runtime = json.loads((out / "runtime.json").read_text(encoding="utf-8"))
    assert prev_runtime["status"] == "COMPLETED"
    # Second run without --overwrite fails on existing win_a__nom WITHOUT overwriting runtime.json
    rc = generate_main(["--manifest", str(m_path), "--out", str(out), "--synthetic"])
    assert rc == 1
    assert json.loads((out / "runtime.json").read_text(encoding="utf-8")) == prev_runtime
    failed = json.loads((out / "last_failed_retry.json").read_text(encoding="utf-8"))
    assert failed["status"] == "FAILED"
    assert failed["failure"]["type"] == "FileExistsError"

    # Real Alpha execution refused without explicit acknowledgement flag
    rc_alpha = generate_main(["--manifest", str(m_path), "--alpha", "upstream/alpha", "--out", str(tmp_path / "alpha_out")])
    assert rc_alpha == 2


def test_protected_windows_blocked_from_dev_generation(tmp_path: Path) -> None:
    for tag in ("historical_reference", "fresh_reserved"):
        m_path = _mini_manifest(
            tmp_path,
            source_windows=[
                {
                    "source_window_id": "protected_win",
                    "start_time_s": 3521100.0,
                    "steps": 288,
                    "provenance_tag": tag,
                }
            ],
            episodes=[
                {
                    "episode_id": "should_fail",
                    "source_window_id": "protected_win",
                    "schedule_mode": "nominal",
                }
            ],
        )
        with pytest.raises(ValueError, match="protected window"):
            validate_episode_manifest(load_episode_manifest(m_path))


def test_active_c04_episodes_have_zero_warmup_overlap_and_non_multivariate_flag() -> None:
    from experiments.generate import detect_overlapping_windows

    manifest = load_episode_manifest(DEFAULT_EPISODE_MANIFEST)
    validated = validate_episode_manifest(manifest)
    active_wids = sorted({e["source_window_id"] for e in validated["episodes"]})
    assert len(active_wids) == 4
    sw = validated["source_windows"]
    warmup_ivs = [
        (wid, sw[wid]["start_time_s"] - COMMUNICATION_INTERVAL_S, sw[wid]["end_time_s"])
        for wid in active_wids
    ]
    assert detect_overlapping_windows(warmup_ivs) == []
    # Confirm none of the historical/reserved windows are referenced by episodes
    for wid in active_wids:
        assert sw[wid]["provenance_tag"] == "development_pool"


def test_synthetic_cannot_be_mislabeled_as_alpha_fmu(tmp_path: Path) -> None:
    m_path = _mini_manifest(tmp_path)
    out = tmp_path / "syn"
    assert generate_main(["--manifest", str(m_path), "--out", str(out), "--synthetic"]) == 0
    rt = json.loads((out / "runtime.json").read_text(encoding="utf-8"))
    diag = json.loads((out / "support_diagnostics.json").read_text(encoding="utf-8"))
    assert rt["execution_mode"] == "synthetic"
    assert rt["evidence_tier"] == "synthetic_software_validation"
    assert diag["range_overlap_implies_multivariate_support"] is False
    assert diag["head_required_is_correlated_proxy"] is True


def test_scanner_single_vs_multi_and_warmup_exclusions(tmp_path: Path) -> None:
    import csv
    from experiments.generate import scan_candidate_source_windows

    res_dir = tmp_path / "Resources"
    res_dir.mkdir()
    csv_path = res_dir / "Initialization_actions.csv"
    steps = 4
    day_s = 86400.0
    # Build 6 tiny 4-step windows aligned to 65100 mod 86400:
    # day 0: single (001000), historical_reference
    # day 1: all-off (000000), spacer so day 2 warm-up does NOT overlap day 0
    # day 2: single (000100), eligible dev in band [15.35, 16.15]
    # day 3: multi  (010010), eligible dev (NOT single!)
    # day 4: single (000001), fresh_reserved
    # day 5: single (100000), starts immediately after day 4 -> warm-up overlaps day 4 end!
    step_s = 300.0
    fields = ["time", "Tchws_set_CHI", "Head_required", "CHI01", "CHI02", "CHI03", "CHI04", "CHI05", "CHI06"]
    day_specs = [
        (0, "001000", 15.7),  # hist0
        (1, "000000", 15.7),  # spacer
        (2, "000100", 15.7),  # eligible single in band
        (3, "010010", 15.7),  # eligible multi (NOT single!)
        (4, "000000", 15.7),  # spacer before res0 warm-up
        (5, "000001", 15.7),  # res0 (fresh_reserved)
        (6, "100000", 15.7),  # adjacent after res0 -> warm-up overlaps res0
    ]
    rows = []
    # Add 1 extra step before day 0 for warm-up
    rows.append({"time": 65100.0 - step_s, "Tchws_set_CHI": 286.05, "Head_required": 15.7,
                 "CHI01": 0, "CHI02": 0, "CHI03": 1, "CHI04": 0, "CHI05": 0, "CHI06": 0})
    for idx, pat, head in day_specs:
        base_t = 65100.0 + idx * steps * step_s
        for k in range(steps):
            row = {
                "time": base_t + k * step_s,
                "Tchws_set_CHI": SETPOINT_LOW_K if k % 2 == 0 else SETPOINT_HIGH_K,
                "Head_required": head,
            }
            for bi, ch in enumerate(["CHI01", "CHI02", "CHI03", "CHI04", "CHI05", "CHI06"]):
                row[ch] = int(pat[bi])
            rows.append(row)
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    protected = {
        "hist0": {"start_time_s": 65100.0, "steps": steps, "provenance_tag": "historical_reference"},
        "res0": {"start_time_s": 65100.0 + 5 * steps * step_s, "steps": steps, "provenance_tag": "fresh_reserved"},
    }
    res = scan_candidate_source_windows(
        tmp_path,
        steps=steps,
        min_each_candidate=2,
        head_band_m=(15.35, 16.15),
        protected_windows=protected,
        minimum_independent_per_group=40,
    )
    s = res["constant_single_active_chiller"]
    m = res["constant_multi_active_chiller"]
    a = res["all_constant_nonzero_patterns"]
    assert s["total"] == 4
    assert s["excluded_historical_warmup"] == 1
    assert s["excluded_reserved_warmup"] == 2  # day 3 itself + day 4 warm-up overlap
    assert s["eligible_dev"] == 1
    assert s["chiller_pattern_counts_eligible"] == {"000100": 1}
    assert m["total"] == 1
    assert m["eligible_dev"] == 1
    assert m["chiller_pattern_counts_eligible"] == {"010010": 1}
    assert a["eligible_dev"] == 2
    assert res["candidate_count_assessment"]["natural_single_chiller_min_each_meets_minimum"] is False


def test_fmi_warning_status_not_reported_as_all_ok(tmp_path: Path) -> None:
    start_s = 3693900.0
    steps = 5
    actions, dists = _build_synthetic_inputs(start_s, steps, seed=3)

    class WarningAdapter(SyntheticPlantAdapter):
        def step(self, action=None, disturbance=None, head_required=None):
            obs = super().step(action=action, disturbance=disturbance, head_required=head_required)
            if self._step_counter == 2:
                self.last_status = 1  # fmi2Warning
            return obs

    win = {"source_window_id": "win_a", "start_time_s": start_s, "steps": steps}
    ep = {"episode_id": "warn_ep", "source_window_id": "win_a", "schedule_mode": "nominal", "steps": steps}
    meta, _ = run_episode(WarningAdapter(actions, dists), ep, win, actions, [None] * steps, 42, tmp_path)
    assert meta["all_fmi_ok"] is False
    assert meta["has_fmi_warnings"] is True
    assert meta["fmi2_ok_steps"] == 4
    assert meta["fmi2_warning_steps"] == 1
    assert meta["fmi2_error_or_other_steps"] == 0


def test_interrupted_paired_publication_rolls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    from experiments import generate as gen_mod

    start_s = 3693900.0
    steps = 4
    actions, dists = _build_synthetic_inputs(start_s, steps, seed=4)
    win = {"source_window_id": "win_a", "start_time_s": start_s, "steps": steps}
    ep = {"episode_id": "rollback_ep", "source_window_id": "win_a", "schedule_mode": "nominal", "steps": steps}

    real_replace = os.replace
    calls = {"n": 0}

    def flaky_replace(src, dst):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("simulated disk failure on evaluator rename")
        return real_replace(src, dst)

    monkeypatch.setattr(gen_mod.os, "replace", flaky_replace)
    with pytest.raises(OSError, match="simulated disk failure"):
        run_episode(SyntheticPlantAdapter(actions, dists), ep, win, actions, [None] * steps, 42, tmp_path)
    # Neither observation nor evaluator CSV should exist after rollback
    assert not (tmp_path / "observations" / "rollback_ep.csv").exists()
    assert not (tmp_path / "evaluator" / "rollback_ep.csv").exists()


def test_invalid_max_episodes_rejected(tmp_path: Path) -> None:
    m_path = _mini_manifest(tmp_path)
    for bad in ("0", "-3"):
        rc = generate_main(["--manifest", str(m_path), "--out", str(tmp_path / f"bad_{bad}"), "--synthetic", "--max-episodes", bad])
        assert rc == 2


def test_verifier_fails_on_mismatched_repeat_hashes(tmp_path: Path) -> None:
    from experiments.c04_verify import main as verify_main

    m_path = _mini_manifest(tmp_path)
    out1 = tmp_path / "b1"
    out2 = tmp_path / "b2"
    assert generate_main(["--manifest", str(m_path), "--out", str(out1), "--synthetic", "--seed", "42"]) == 0
    assert generate_main(["--manifest", str(m_path), "--out", str(out2), "--synthetic", "--seed", "99"]) == 0
    # Both batches individually valid, but different seeds -> MUST fail repeat comparison
    rc = verify_main([
        "--manifest", str(m_path),
        "--run-dir", str(out1),
        "--compare-dir", str(out2),
        "--out", str(tmp_path / "rep_fail.json"),
    ])
    assert rc == 1
    rep = json.loads((tmp_path / "rep_fail.json").read_text(encoding="utf-8"))
    assert rep["batches"]["run_dir"]["passed"] is True
    assert rep["batches"]["compare_dir"]["passed"] is True
    assert rep["reproducibility"]["exact_reproducibility"] is False
    assert rep["all_checks_passed"] is False


def test_verifier_single_batch_vs_repeat_and_manifest_digest(tmp_path: Path) -> None:
    from experiments.c04_verify import main as verify_main

    m_path = _mini_manifest(tmp_path)
    out1 = tmp_path / "s1"
    assert generate_main(["--manifest", str(m_path), "--out", str(out1), "--synthetic", "--seed", "42"]) == 0
    # Single-batch succeeds and MUST NOT claim repeatability
    rc = verify_main(["--manifest", str(m_path), "--run-dir", str(out1), "--out", str(tmp_path / "single.json")])
    assert rc == 0
    rep = json.loads((tmp_path / "single.json").read_text(encoding="utf-8"))
    assert rep["mode"] == "single_batch"
    assert rep["reproducibility"]["compared"] is False
    assert rep["reproducibility"]["exact_reproducibility"] is None

    # Tampered manifest digest must fail
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    m_bad = _mini_manifest(other_dir, description="different digest")
    rc_bad = verify_main(["--manifest", str(m_bad), "--run-dir", str(out1), "--out", str(tmp_path / "bad_digest.json")])
    assert rc_bad == 1
    rep_bad = json.loads((tmp_path / "bad_digest.json").read_text(encoding="utf-8"))
    assert any("episode_manifest_sha256 mismatch" in e for e in rep_bad["batches"]["run_dir"]["errors"])


def test_verifier_detects_duplicate_and_missing_episode_ids(tmp_path: Path) -> None:
    from experiments.c04_verify import verify_batch_artifacts

    m_path = _mini_manifest(tmp_path)
    out1 = tmp_path / "d1"
    assert generate_main(["--manifest", str(m_path), "--out", str(out1), "--synthetic", "--seed", "42"]) == 0
    rt_path = out1 / "runtime.json"
    rt = json.loads(rt_path.read_text(encoding="utf-8"))
    # Duplicate first episode and drop last
    rt["episodes"][-1] = dict(rt["episodes"][0])
    rt_path.write_text(json.dumps(rt), encoding="utf-8")

    manifest = load_episode_manifest(m_path)
    validated = validate_episode_manifest(manifest)
    ep_map = {e["episode_id"]: e for e in validated["episodes"]}
    res = verify_batch_artifacts(out1, len(ep_map), set(), expected_episode_map=ep_map)
    assert res["passed"] is False
    assert any("Duplicate episode_id" in e for e in res["errors"])
    assert any("Missing expected episode_ids" in e for e in res["errors"])


def test_expanded_manifest_previously_explored_detection() -> None:
    from experiments.c04_verify import find_previously_explored_windows

    exp_path = Path("data/episode_manifest_expanded.yaml")
    manifest = load_episode_manifest(exp_path)
    validated = validate_episode_manifest(manifest)
    sw = validated["source_windows"]
    dev_windows = [w for w in sw.values() if w.get("provenance_tag") == "development_pool"]
    assert len(dev_windows) == 48
    assert len(validated["episodes"]) == 96

    hits = find_previously_explored_windows(sw)
    hit_ids = {h["source_window_id"] for h in hits}
    assert hit_ids == {"exp_chi3_5594700", "exp_chi4_6545100", "exp_chi5_3693900"}
    assert sum(1 for w in dev_windows if w.get("previously_explored_in_c04_pilot")) == 3
    assert sum(1 for w in dev_windows if not w.get("previously_explored_in_c04_pilot")) == 45
    assert manifest["sampling_strategy"]["statistical_independence_verified"] is False
    assert manifest["split_policy"]["assign_final_splits"] is False


def test_isolated_episode_selection_preserves_schedule_and_seed(tmp_path: Path) -> None:
    m_path = _mini_manifest(tmp_path)
    out = tmp_path / "iso"
    assert generate_main([
        "--manifest", str(m_path),
        "--out", str(out),
        "--synthetic",
        "--seed", "42",
        "--episode-id", "win_a__seed_0",
        "--progress-every-steps", "0",
    ]) == 0
    rt = json.loads((out / "runtime.json").read_text(encoding="utf-8"))
    assert rt["status"] == "COMPLETED"
    assert rt["completed_episodes"] == 1
    assert rt["planned_episodes"] == 1
    ep = rt["episodes"][0]
    assert ep["episode_id"] == "win_a__seed_0"
    assert ep["seed"] == 52  # 42 + seed_offset 10
    assert ep["source_window_id"] == "win_a"

    # Unknown episode ID rejected cleanly
    assert generate_main([
        "--manifest", str(m_path),
        "--out", str(tmp_path / "bad_iso"),
        "--synthetic",
        "--episode-id", "does_not_exist",
    ]) == 2


def test_checkpoint_resume_reuses_verified_and_preserves_original(tmp_path: Path) -> None:
    from experiments.c04_verify import main as verify_main

    m_path = _mini_manifest(tmp_path)
    ckpt = tmp_path / "ckpt"
    resumed = tmp_path / "resumed"
    assert generate_main([
        "--manifest", str(m_path), "--out", str(ckpt), "--synthetic", "--seed", "42", "--max-episodes", "2",
        "--progress-every-steps", "0",
    ]) == 0
    orig_rt_bytes = (ckpt / "runtime.json").read_bytes()

    assert generate_main([
        "--manifest", str(m_path), "--out", str(resumed), "--synthetic", "--seed", "42",
        "--resume-from", str(ckpt), "--progress-every-steps", "0",
    ]) == 0
    # Original checkpoint must be completely untouched
    assert (ckpt / "runtime.json").read_bytes() == orig_rt_bytes

    rt = json.loads((resumed / "runtime.json").read_text(encoding="utf-8"))
    assert rt["status"] == "COMPLETED"
    assert rt["completed_episodes"] == 4
    assert rt["reused_episodes"] == 2
    assert rt["failed_episode_count"] == 0
    assert all(ep.get("reused") for ep in rt["episodes"][:2])
    assert all(not ep.get("reused") for ep in rt["episodes"][2:])

    # Verifier reports provenance cleanly
    assert verify_main([
        "--manifest", str(m_path), "--run-dir", str(resumed), "--out", str(tmp_path / "v_res.json"),
    ]) == 0
    vrep = json.loads((tmp_path / "v_res.json").read_text(encoding="utf-8"))
    assert vrep["batches"]["run_dir"]["reused_episode_count"] == 2


def test_corrupted_checkpoint_and_manifest_mismatch_rejected(tmp_path: Path) -> None:
    m_path = _mini_manifest(tmp_path)
    ckpt = tmp_path / "ckpt"
    assert generate_main([
        "--manifest", str(m_path), "--out", str(ckpt), "--synthetic", "--seed", "42", "--max-episodes", "1",
        "--progress-every-steps", "0",
    ]) == 0

    # Manifest mismatch rejected
    other = tmp_path / "other"
    other.mkdir()
    m_other = _mini_manifest(other, description="tampered")
    assert generate_main([
        "--manifest", str(m_other), "--out", str(tmp_path / "r1"), "--synthetic", "--seed", "42",
        "--resume-from", str(ckpt),
    ]) == 1

    # Corrupted CSV hash rejected
    obs_file = ckpt / "observations" / "win_a__nom.csv"
    obs_file.write_text(obs_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert generate_main([
        "--manifest", str(m_path), "--out", str(tmp_path / "r2"), "--synthetic", "--seed", "42",
        "--resume-from", str(ckpt),
    ]) == 1


def test_continue_on_episode_error_and_nominal_window_flagging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from experiments import generate as gen_mod

    m_path = _mini_manifest(tmp_path)
    out = tmp_path / "cont"
    created_instances = {"count": 0}
    real_cls = gen_mod.SyntheticPlantAdapter

    class FlakyNominalAdapter(real_cls):
        def __init__(self, *args, **kwargs):
            created_instances["count"] += 1
            if created_instances["count"] == 1:
                kwargs["fail_at_step"] = 2
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(gen_mod, "SyntheticPlantAdapter", FlakyNominalAdapter)
    rc = generate_main([
        "--manifest", str(m_path), "--out", str(out), "--synthetic", "--seed", "42",
        "--continue-on-episode-error", "--progress-every-steps", "0",
    ])
    # Must return nonzero and PARTIAL (never falsely COMPLETED!)
    assert rc == 1
    assert created_instances["count"] == 4  # fresh instance per episode
    rt = json.loads((out / "runtime.json").read_text(encoding="utf-8"))
    assert rt["status"] == "PARTIAL"
    assert rt["completed_episodes"] == 3
    assert rt["failed_episode_count"] == 1
    assert rt["batch_all_fmi_ok"] is False
    fail_entry = rt["failed_episodes"][0]
    assert fail_entry["episode_id"] == "win_a__nom"
    assert fail_entry["last_completed_step"] == 1
    assert len(fail_entry["recent_valid_observations"]) == 2
    assert "win_a" in rt["scientific_failure_summary"]["flagged_source_windows"]
    assert "win_a__nom" in rt["scientific_failure_summary"]["nominal_failures"]


def test_resume_same_dir_refused(tmp_path: Path) -> None:
    m_path = _mini_manifest(tmp_path)
    d = tmp_path / "same"
    assert generate_main([
        "--manifest", str(m_path), "--out", str(d), "--synthetic", "--seed", "42",
        "--resume-from", str(d),
    ]) == 2


def test_failure_summary_distinguishes_seeded_only_nominal_only_and_both() -> None:
    from experiments.generate import _compute_scientific_failure_summary

    sw = {
        "w_nom_only": {"chiller_pattern": "001000"},
        "w_seed_only": {"chiller_pattern": "000010"},
        "w_both": {"chiller_pattern": "000010"},
        "w_ok": {"chiller_pattern": "000001"},
    }
    completed = [
        {"episode_id": "w_nom_only__seeded_0", "source_window_id": "w_nom_only", "schedule_mode": "seeded_bounded"},
        {"episode_id": "w_seed_only__nominal", "source_window_id": "w_seed_only", "schedule_mode": "nominal"},
        {"episode_id": "w_ok__nominal", "source_window_id": "w_ok", "schedule_mode": "nominal"},
        {"episode_id": "w_ok__seeded_0", "source_window_id": "w_ok", "schedule_mode": "seeded_bounded"},
    ]
    failed = [
        {"episode_id": "w_nom_only__nominal", "source_window_id": "w_nom_only", "schedule_mode": "nominal"},
        {"episode_id": "w_seed_only__seeded_0", "source_window_id": "w_seed_only", "schedule_mode": "seeded_bounded"},
        {"episode_id": "w_both__nominal", "source_window_id": "w_both", "schedule_mode": "nominal"},
        {"episode_id": "w_both__seeded_0", "source_window_id": "w_both", "schedule_mode": "seeded_bounded"},
    ]
    summary = _compute_scientific_failure_summary(completed, failed, sw)
    assert summary["flagged_source_windows"] == ["w_both", "w_nom_only"]
    assert summary["all_failed_source_windows"] == ["w_both", "w_nom_only", "w_seed_only"]
    assert summary["nominal_only_failure_windows"] == ["w_nom_only"]
    assert summary["seeded_only_failure_windows"] == ["w_seed_only"]
    assert summary["both_failed_windows"] == ["w_both"]
    assert summary["complete_pair_windows"] == ["w_ok"]
    assert summary["complete_pair_count"] == 1


def test_cross_mode_checkpoint_reuse_rejected(tmp_path: Path) -> None:
    from experiments.generate import _validate_and_load_checkpoint
    from plant.adapter import sha256_file

    m_path = _mini_manifest(tmp_path)
    syn_ckpt = tmp_path / "syn_ckpt"
    assert generate_main([
        "--manifest", str(m_path), "--out", str(syn_ckpt), "--synthetic", "--seed", "42", "--max-episodes", "1",
        "--progress-every-steps", "0",
    ]) == 0
    manifest_sha = sha256_file(m_path)
    # synthetic -> alpha_fmu must be rejected
    with pytest.raises(ValueError, match="execution_mode mismatch"):
        _validate_and_load_checkpoint(
            syn_ckpt, manifest_sha256=manifest_sha, seed=42, expected_execution_mode="alpha_fmu"
        )
    # alpha_fmu -> synthetic must also be rejected
    rt_path = syn_ckpt / "runtime.json"
    rt = json.loads(rt_path.read_text(encoding="utf-8"))
    rt["execution_mode"] = "alpha_fmu"
    rt_path.write_text(json.dumps(rt), encoding="utf-8")
    with pytest.raises(ValueError, match="execution_mode mismatch"):
        _validate_and_load_checkpoint(
            syn_ckpt, manifest_sha256=manifest_sha, seed=42, expected_execution_mode="synthetic"
        )


def test_strict_partial_batch_accounting_negative_cases(tmp_path: Path) -> None:
    from experiments.c04_verify import verify_batch_artifacts

    m_path = _mini_manifest(tmp_path)
    manifest = load_episode_manifest(m_path)
    validated = validate_episode_manifest(manifest)
    ep_map = {e["episode_id"]: e for e in validated["episodes"]}
    out = tmp_path / "p1"
    assert generate_main([
        "--manifest", str(m_path), "--out", str(out), "--synthetic", "--seed", "42", "--max-episodes", "2",
        "--progress-every-steps", "0",
    ]) == 0
    rt_path = out / "runtime.json"
    base_rt = json.loads(rt_path.read_text(encoding="utf-8"))
    base_rt["status"] = "PARTIAL"
    base_rt["planned_episodes"] = 4
    base_rt["failed_episodes"] = [{"episode_id": "win_a__seed_0"}]
    base_rt["failed_episode_count"] = 1
    base_rt["pending_episodes"] = ["win_b__seed_0"]
    base_rt["pending_episode_count"] = 1
    rt_path.write_text(json.dumps(base_rt), encoding="utf-8")

    # Valid partial accounting: 2 + 1 + 1 == 4
    ok = verify_batch_artifacts(out, 4, set(), expected_episode_map=ep_map, allow_partial=True)
    assert ok["passed"] is True
    assert ok["partial_accounting_verified"] is True

    # 1. Overlap between completed and failed
    bad1 = dict(base_rt, failed_episodes=[{"episode_id": "win_a__nom"}])
    rt_path.write_text(json.dumps(bad1), encoding="utf-8")
    r1 = verify_batch_artifacts(out, 4, set(), expected_episode_map=ep_map, allow_partial=True)
    assert r1["passed"] is False and r1["partial_accounting_verified"] is False
    assert any("overlap" in e for e in r1["errors"])

    # 2. Missing manifest episode ID
    bad2 = dict(base_rt, pending_episodes=[], pending_episode_count=0)
    rt_path.write_text(json.dumps(bad2), encoding="utf-8")
    r2 = verify_batch_artifacts(out, 4, set(), expected_episode_map=ep_map, allow_partial=True)
    assert r2["passed"] is False and any("missing manifest episode IDs" in e for e in r2["errors"])

    # 3. Duplicate ID in failed_episodes
    bad3 = dict(base_rt, failed_episodes=[{"episode_id": "win_a__seed_0"}, {"episode_id": "win_a__seed_0"}], failed_episode_count=2)
    rt_path.write_text(json.dumps(bad3), encoding="utf-8")
    r3 = verify_batch_artifacts(out, 4, set(), expected_episode_map=ep_map, allow_partial=True)
    assert r3["passed"] is False and any("duplicate IDs in failed_episodes" in e for e in r3["errors"])

    # 4. Unexpected ID in pending_episodes
    bad4 = dict(base_rt, pending_episodes=["win_b__seed_0", "bogus_ep"], pending_episode_count=2)
    rt_path.write_text(json.dumps(bad4), encoding="utf-8")
    r4 = verify_batch_artifacts(out, 4, set(), expected_episode_map=ep_map, allow_partial=True)
    assert r4["passed"] is False and any("unexpected episode IDs" in e for e in r4["errors"])

    # 5. Historical format lacking explicit failed/pending lists
    old_rt = {k: v for k, v in base_rt.items() if k not in ("failed_episodes", "pending_episodes")}
    rt_path.write_text(json.dumps(old_rt), encoding="utf-8")
    r5 = verify_batch_artifacts(out, 4, set(), expected_episode_map=ep_map, allow_partial=True)
    assert r5["partial_accounting_verified"] is False
    assert r5["partial_accounting_note"] is not None

