"""C05 software checks. All trajectories below are deterministic fixtures."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from experiments import c05_split as split
from experiments.c05_support import totals, verified_frames, joint_reference, summarize
from experiments.generate import OBSERVATION_FIELDS
from models.features import (
    CANDIDATE_ACTION_COL,
    COMMAND,
    SENSOR_CHANNELS,
    SUBSETS,
    TARGETS,
    Preprocessor,
    build_episode,
    histories,
)


@pytest.fixture(scope="module")
def frozen():
    return split.checked()


def synthetic(spec, shift=0):
    i = np.arange(288)
    a = np.where(i % 2, 285.95, 286.15)
    clock = spec["start_time_s"] + 300 * i
    data = {s: i.astype(float) + j + shift for j, s in enumerate(SENSOR_CHANNELS)}
    data.update(
        step_idx=i,
        action_time_s=clock,
        obs_time_s=clock + 300,
        source_window_id=spec["source_window_id"],
        schedule_mode=spec["schedule_mode"],
        Head_required=17.0,
        Tchws_set_CHI_applied=a,
        Tchws_set_CHI_commanded=a,
        Tchws_set_CHI_recorded=a,
        setpoint_override=0,
    )
    return pd.DataFrame(data, columns=OBSERVATION_FIELDS)


def make_batch(spec, frame=None, subset="H0_full"):
    return build_episode(
        synthetic(spec) if frame is None else frame, spec["episode_id"], spec, subset
    )


def test_reproduction_and_source_grouping(frozen):
    c, specs, wins = frozen
    assert yaml.safe_dump(split.freeze()[0], sort_keys=False) == split.SPLITS.read_text()
    assert [len(c["episode_ids"][p]) for p in split.PARTS] == [52, 16, 18]
    assert set(c["train_only"]) <= set(c["source_window_ids"]["train"])
    assert len(c["protected"]) == 4 and c["final_evaluation"] == "PENDING"
    assert c["minimum_independent_per_group"] == 40 and c["coverage"] == 0.95
    ids = sum(c["source_window_ids"].values(), [])
    assert len(set(ids)) == len(ids) == 43
    assert all(wins[a]["end_time_s"] <= wins[b]["start_time_s"] - 300 for a, b in zip(ids, ids[1:]))
    for w in ids:
        pair = [e for e in specs.values() if e["source_window_id"] == w]
        assert len(pair) == 2 and len({e["split"] for e in pair}) == 1
        assert wins[w]["provenance_tag"] == "development_pool"
    assert not set(specs).intersection(sum(c["excluded"].values(), []))
    assert len(specs) == 86


def test_tampered_split_rejected(tmp_path, monkeypatch, frozen):
    path = tmp_path / "bad.yaml"
    path.write_text(split.SPLITS.read_text().replace("PENDING", "OPEN"))
    monkeypatch.setattr(split, "SPLITS", path)
    with pytest.raises(ValueError, match="split mismatch"):
        split.checked()


def test_one_step_and_no_future_input(frozen):
    spec = next(iter(frozen[1].values()))
    df = synthetic(spec)
    batch = make_batch(spec, df)
    assert len(batch.x) == 285
    assert (batch.y.index - batch.x.index == 300).all()
    assert list(batch.y) == list(TARGETS)
    x = batch.x.iloc[0]
    assert [x[f"Tchw_supply_lag{i}"] for i in range(3)] == [2, 1, 0]
    assert x.previous_applied_k == 286.15 and x.candidate_k == 285.95
    assert batch.y.iloc[0].Tchw_supply == 3
    df.loc[3:, list(SENSOR_CHANNELS)] = 999.0
    df["raw_outputs"] = np.arange(288)
    df["fmi_status"] = 42
    df["Tchws_set_CHI_recorded"] = 10.0
    df["Head_required"] = 0.0
    other = make_batch(spec, df)
    pd.testing.assert_series_equal(batch.x.iloc[0], other.x.iloc[0])
    assert other.y.iloc[0].Tchw_supply == 999
    live = histories(df.iloc[:3], [285.95])
    pd.testing.assert_frame_equal(live, batch.x.iloc[:1])


@pytest.mark.parametrize("omit", SENSOR_CHANNELS)
def test_whole_lineage_removed(omit, frozen):
    spec = next(iter(frozen[1].values()))
    df = synthetic(spec)
    x = make_batch(spec, df, "H_omit_" + omit).x
    df[omit] = np.nan
    df[omit + "_valid"] = 0
    df["Head_required"] = 1000.0
    df["Q_cw"] = df[omit]
    pd.testing.assert_frame_equal(x, make_batch(spec, df, "H_omit_" + omit).x)
    assert not any(col.startswith((omit + "_", "Head_required", "Q_")) for col in x)


@pytest.mark.parametrize(
    "column",
    ["step_idx", "obs_time_s", "action_time_s", COMMAND, "source_window_id", "schedule_mode"],
)
def test_gap_reset_or_mixed_episode_rejected(frozen, column):
    spec = next(iter(frozen[1].values()))
    df = synthetic(spec)
    df.loc[100, column] = -1 if pd.api.types.is_numeric_dtype(df[column]) else "other"
    with pytest.raises(ValueError):
        make_batch(spec, df)


def test_masks_and_scaling(frozen):
    c, specs, _ = frozen
    a, b = c["episode_ids"]["train"][:2]
    t = c["episode_ids"]["tune"][0]
    small = {k: specs[k] for k in (a, b, t)}
    df = synthetic(specs[a])
    df.loc[2, "Mchw"] = np.nan
    df["Tcw_supply_valid"] = 1
    df.loc[2, "Tcw_supply_valid"] = 0
    first = make_batch(specs[a], df)
    x = first.x.iloc[0]
    assert x.Mchw_lag0_missing and not x.Mchw_lag0_valid
    assert not x.Tcw_supply_lag0_missing and not x.Tcw_supply_lag0_valid
    assert np.isnan(x.Tcw_supply_lag0)
    second = make_batch(specs[b])
    held = make_batch(specs[t], synthetic(specs[t], 1e6))
    with pytest.raises(ValueError, match="training"):
        Preprocessor.fit([first, second, held], small)
    with pytest.raises(ValueError, match="training"):
        Preprocessor.fit([first, first], small)
    scaler = Preprocessor.fit([first, second], small)
    before = scaler.center.copy()
    assert scaler.transform(first.x).iloc[0].Mchw_lag0 == 0
    assert scaler.transform(held.x).iloc[0].Mchw_lag0 > 100
    pd.testing.assert_series_equal(before, scaler.center)
    pd.testing.assert_series_equal(before, Preprocessor.fit([second, first], small).center)
    with pytest.raises(ValueError, match="schema"):
        scaler.transform(first.x.iloc[:, ::-1])


def test_joint_disagrees_with_box_and_requires_another_window():
    x = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 0.0], [1.0, 1.0]])
    assert joint_reference(x, np.array(["a"] * 4)) == (None, None)
    tree, radius = joint_reference(x, np.array(["a", "a", "b", "b"]))
    assert radius == 0 and tree.query([1.0, 0.0])[0] > radius


def test_synthetic_support_includes_unsupported_cases(frozen):
    c, specs, wins = frozen
    keys = c["episode_ids"]["train"][:4] + c["episode_ids"]["calibration"][:2]
    small = {k: specs[k] for k in keys}
    frames = {k: synthetic(small[k]) for k in keys}
    frames[keys[-1]]["VolumeFlowRate_cw"] += 1e4
    frames[keys[-1]].loc[3, [COMMAND, CANDIDATE_ACTION_COL]] = 290.0
    results = summarize(frames, small, wins, ["H0_full", "H_omit_VolumeFlowRate_cw"])
    rows = [r for r in results if r["split"] == "calibration" and r["schedule"] == "seeded_bounded"]
    assert sum(r["logged"] for r in rows) == 2 * 285
    for r in rows:
        if r["action_k"] == 290.0:
            assert r["training_windows"] == r["supported"] == 0
        elif r["subset"] == "H0_full":
            assert r["outside_range"] == r["logged"] and r["training_windows"] == 2
        else:
            assert r["supported"] > 0


def test_verified_observation_allowlist_and_hashes(frozen, tmp_path):
    c, specs, _ = frozen
    root = tmp_path / "batch"
    (root / "observations").mkdir(parents=True)
    report = tmp_path / "report.json"
    info = dict(
        alpha_resources_manifest_sha256=split.digest(Path("data/alpha_resources.json")),
        status="PARTIAL",
        execution_mode="alpha_fmu",
        episode_manifest_sha256=split.digest(split.MANIFEST),
        alpha_revision="1f4a704cd8ff8c3f2679fd88b1d30bdec04275d2",
        total_wall_clock_seconds=1,
    )
    batch = dict(
        info,
        passed=True,
        errors=[],
        partial_accounting_verified=True,
        episode_count=89,
        failed_episode_count=7,
        pending_episode_count=0,
        total_measured_steps=25632,
    )
    report.write_text(
        json.dumps(
            dict(
                all_checks_passed=True,
                manifest_sha256=info["episode_manifest_sha256"],
                batches=dict(run_dir=batch),
            )
        )
    )
    entries = []
    for eid, spec in specs.items():
        rel = f"observations/{eid}.csv"
        raw = synthetic(spec).to_csv(index=False).encode()
        (root / rel).write_bytes(raw)
        entries.append(
            dict(
                spec,
                observation_file=rel,
                observation_bytes=len(raw),
                observation_sha256=hashlib.sha256(raw).hexdigest(),
                steps=288,
                all_fmi_ok=True,
            )
        )
    entries.extend(dict(episode_id=k) for k in c["excluded"]["unpaired_successful_trajectories"])
    runtime = dict(
        info,
        episodes=entries,
        pending_episodes=[],
        failed_episodes=[dict(episode_id=k) for k in c["excluded"]["failed_trajectories"]],
    )
    path = root / "runtime.json"
    path.write_text(json.dumps(runtime))
    assert len(verified_frames(root, report)) == 86
    first = entries[0]
    original = first["observation_file"]
    first["observation_file"] = "observations/" + c["protected"][0] + ".csv"
    path.write_text(json.dumps(runtime))
    with pytest.raises(ValueError, match="metadata"):
        verified_frames(root, report)
    first["observation_file"] = original
    path.write_text(json.dumps(runtime))
    (root / original).write_bytes(b"truncated")
    with pytest.raises(ValueError, match="corrupt"):
        verified_frames(root, report)


def test_full_synthetic_inventory(frozen):
    _, specs, wins = frozen
    frames = {k: synthetic(spec) for k, spec in specs.items()}
    rows = summarize(frames, specs, wins)
    result = totals(rows)
    json.dumps(dict(rows=rows, totals=result), allow_nan=False)
    for subset in SUBSETS:
        for part, n in zip(split.PARTS, (26, 8, 9)):
            group = [r for r in result if r["subset"] == subset and r["split"] == part]
            assert sum(r["logged"] for r in group) == n * 2 * 285
            assert all(r["valid_windows"] == n for r in group)
            if part != "train":
                assert all(r["supported"] + r["unsupported"] == r["logged"] for r in group)
