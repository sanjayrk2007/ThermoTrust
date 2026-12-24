import json
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from models.calibration import (Group, Observation, SUBSETS, TARGETS, candidate_intervals,
                                evaluate, fit, quantile, rank, training_scales)
from experiments.c10_calibrate import preflight, run

G = Group("H0_full", "clean", "supported")
S = (2., 1., 0.5)
P = (300., 295., 286.)


def row(i):
    return Observation(str(i), f"episode{i}", 0, 300, G, P,
                       (300., 295., 286.+i/2), 285.95, 285.95, 285.95)


def fitted():
    return fit(map(row, range(1, 41)), S, allowed_windows=set(map(str, range(1, 41))), independent=True)


def test_episode_maximum_grouped_and_pooled():
    rows = list(map(row, range(1, 41)))
    rows += [replace(rows[0], origin_s=300, target_s=600, truth=(380., 295., 286.)),
             replace(rows[0], episode="repeat", truth=(300., 295., 286.)),
             replace(rows[0], group=Group("H_omit_Mchw", "clean", "supported"))]
    b = fit(rows, S, allowed_windows={r.window for r in rows}, independent=True)
    assert b.pooled_count == b.counts[G] == 40
    assert b.grouped[G] == b.pooled == 40
    assert b.grouped[rows[-1].group] is None
    assert b.interval(rows[-1].group, P, 285.95) is None
    assert b.interval(rows[-1].group, P, 285.95, mode="pooled") is not None
    assert b.interval(G._replace(support="unknown"), P, 285.95, mode="pooled") is None


def test_sparse_and_unverified_never_get_bounds():
    assert [rank(i) for i in (0, 9, 19, 40)] == [1, 10, 19, 39]
    assert quantile(range(1,41), independent=True) == 39
    assert quantile(range(39), independent=True) is None
    assert quantile(range(100), independent=False) is None
    assert quantile([], independent=True) is None
    with pytest.raises(ValueError):
        quantile([float("nan")], independent=True)


def test_no_pseudoreplication():
    rows = [replace(row(1), episode=str(i)) for i in range(90)]
    b = fit(rows, S, allowed_windows={"1"}, independent=True)
    assert b.counts[G] == 1 and b.grouped[G] is None and b.pooled is None


def test_no_counterfactual_labels():
    r = row(1)
    b = fit([replace(r, applied_action=286.15)], S, allowed_windows={"1"})
    assert b.audit["unmatched"] == 1 and b.pooled_count == 0
    b = fitted()
    test = replace(row(41), selected_action=286.15)
    assert evaluate(b, [test], evaluation_windows={"41"})["joint_coverage"] == 0
    assert evaluate(b, [test], evaluation_windows={"41"}, selected=True)["joint_coverage"] is None


def test_joint_trajectory_coverage():
    b = fitted()
    r = replace(row(41), truth=P)
    assert evaluate(b, [r, replace(row(41), origin_s=300, target_s=600)],
                    evaluation_windows={"41"})["joint_coverage"] == 0
    sparse = replace(r, group=G._replace(hypothesis="H_omit_Mchw"))
    stats = evaluate(b, [r, sparse], evaluation_windows={"41"})
    assert stats["abstained"] == stats["incomplete_windows"] == 1
    assert stats["joint_coverage"] is None
    with pytest.raises(ValueError):
        evaluate(b, [row(1)], evaluation_windows={"1"})


def test_invalid_calibration_inputs():
    r = row(1)
    for rows in ([r,r], [replace(r, target_s=299)], [row(2)],
                 [replace(r, prediction=(float("nan"),0.,0.))]):
        with pytest.raises(ValueError):
            fit(rows, S, allowed_windows={"1"})
    with pytest.raises(ValueError):
        fit([r], (0, 1, 2), allowed_windows={"1"})


def test_candidate_api_requires_c09_unanimity():
    b = fitted()
    members = {h: SimpleNamespace(retained=h=="H0_full", low_supported=True,
                                  high_supported=False) for h in SUBSETS}
    d = SimpleNamespace(retained_hypotheses=["H0_full"], per_hypothesis=members, abstention_signal=False)
    def query(action):
        return candidate_intervals(b, d, {"H0_full":P}, {"H0_full":"clean"}, action)
    assert query(285.95)["H0_full"][0].tolist() == [222., 256., 266.5]
    assert query(286.15) is None
    members["H_omit_Mchw"].retained = True
    d.retained_hypotheses.append("H_omit_Mchw")
    assert query(285.95) is None
    d.retained_hypotheses.clear()
    assert query(285.95) is None


def test_train_only_scaling():
    specs = {"a":{"split":"train"}, "b":{"split":"tune"}}
    df = pd.DataFrame({k:[0,0,0,1,3] for k in TARGETS})
    assert training_scales({"a":df}, specs) == (1.,1.,1.)
    with pytest.raises(ValueError):
        training_scales({"a":df,"b":df}, specs)


def test_blocked_preflight_and_synthetic_isolation(tmp_path):
    r = preflight()
    assert r["groups"]["H0_full/clean/supported"]["max_windows"] == 9
    assert r["groups"]["H0_full/degraded/supported"]["minimum_shortfall"] == 40
    assert all(v["quantile"] is None for v in r["groups"].values())
    for path in (tmp_path/"one", tmp_path/"two"):
        result = run(path, synthetic=True)
        assert result["production_intervals"] is False
        assert result["policy"] == "ABSTAIN" and result["empirical_coverage"] is None
        assert result["software_demo"]["pooled"] is not None
    assert (tmp_path/"one/calibration_manifest.json").read_bytes() == (tmp_path/"two/calibration_manifest.json").read_bytes()


def test_candidate_no_pooled_bypass():
    with pytest.raises(ValueError, match="offline only"):
        candidate_intervals(fitted(), None, {}, {}, 285.95, mode="pooled")


def test_invalid_action_labels():
    for r in [replace(row(1), forecast_action=float("nan")), replace(row(1), selected_action=280.)]:
        with pytest.raises(ValueError):
            fit([r], S, allowed_windows={"1"})


def test_tune_diagnostic_matches_by_key_and_rejects_corruption():
    from experiments.c10_calibrate import development_scores
    keys = dict(episode_id="e", source_window_id="w", origin_s=0, target_s=300)
    pred = pd.DataFrame([dict(**keys, subset=h, logged_action_k=285.95,
                               history_all_valid=True, low_supported=True, high_supported=False,
                               **dict.fromkeys(TARGETS, 300.),
                               **{t+"_truth":301. for t in TARGETS}) for h in SUBSETS])
    reasons = pd.DataFrame([dict(**keys, hypothesis=h, retained=True,
                                 low_supported=True, high_supported=False) for h in SUBSETS])
    result = development_scores(pred, reasons.iloc[::-1], S)
    assert result["all_eight_matched"] == 1 and result["calibration_contribution"] == 0
    assert result["per_member"]["H0_full"]["window_maxima"] == {"w":2.}
    for bad in [reasons.iloc[:-1], pd.concat([reasons,reasons]), reasons.assign(low_supported=False),
                reasons.assign(retained="False"), reasons.assign(origin_s=1)]:
        with pytest.raises(ValueError):
            development_scores(pred, bad, S)
    reasons.loc[0,"retained"] = False
    assert development_scores(pred, reasons, S)["all_eight_matched"] == 0


def test_c10_manifest_checksums():
    import hashlib
    import yaml
    from pathlib import Path
    for file, expected in yaml.safe_load(Path("handoffs/C10.yaml").read_text())["tracked_sha256"].items():
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest() == expected
