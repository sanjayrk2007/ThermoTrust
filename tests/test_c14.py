"""Numerical and governance checks for synthetic B1-B4."""

from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest

from experiments.c11_optimize import BASE, fixture_bank
from experiments.c14_validate import episode_inputs, run
from recovery.baselines import Baseline, Inputs, POLICIES, load_rules
from recovery.gate import ACTIONS, LOW, HIGH, Cost, load_cost

RULES = load_rules()
COST = load_cost()
BANK = fixture_bank()
GOOD = Inputs({LOW: BASE, HIGH: BASE}, (True, True), LOW, 1., True)


def step(name, x=GOOD, bank=BANK, **kw):
    return Baseline(name, RULES, COST, bank).step(x, **kw)


def test_residual_alarm_boundary_and_hold():
    assert step("B1", replace(GOOD, residual_z=3.999))[1].shadow_candidate_k == LOW
    assert step("B1", replace(GOOD, residual_z=4))[1].alert
    assert step("B1", replace(GOOD, previous_k=None))[1].shadow_candidate_k == HIGH


def test_point_and_pooled_disagree_on_boundary():
    x = replace(GOOD, predictions={LOW: BASE, HIGH: (302, 295, 286)})
    assert step("B2", x)[0].candidate_k == HIGH
    assert step("B4", x)[0].candidate_k == LOW
    assert step("B4", x)[0].margins_k == (1., -1.)
    assert step("B4", replace(x, supported=(False, True)))[1].backup
    assert step("B2", replace(GOOD, residual_z=None))[0].candidate_k == HIGH


def test_three_tier_boundary_and_margin():
    x = replace(GOOD, previous_k=HIGH, predictions={LOW: BASE, HIGH: (301, 295, 286)})
    assert step("B3", x)[1].shadow_candidate_k == HIGH
    for z in (4., 7.999):
        screen, result = step("B3", replace(x, residual_z=z))
        assert screen.reason == "WARNING"
        assert result.mode == "CONSERVATIVE" and result.shadow_candidate_k == LOW
    assert step("B3", replace(x, residual_z=8.))[1].backup


@pytest.mark.parametrize("name", POLICIES)
def test_shared_reentry_and_timeout(name):
    actor = Baseline(name, RULES, COST, BANK)
    assert actor.step(GOOD, timed_out=True)[1].reason == "TIMEOUT"
    for _ in range(3):
        assert actor.step(GOOD)[1].backup
    assert actor.step(None)[1].alert
    rows = [actor.step(GOOD)[1] for _ in range(6)]
    assert [r.mode for r in rows] == ["ESCALATED"]*3 + ["CONSERVATIVE"]*2 + ["NORMAL"]
    assert all(r.control_authorized is False for r in rows)
    assert step(name)[1].mode == "NORMAL"


@pytest.mark.parametrize("name", POLICIES)
def test_support_and_fail_closed(name):
    assert step(name, replace(GOOD, supported=(False, True)))[1].shadow_candidate_k == HIGH
    for x in (None, replace(GOOD, valid=False), replace(GOOD, supported=(False, False)),
              replace(GOOD, supported=(True, None)), replace(GOOD, previous_k=300),
              replace(GOOD, predictions={HIGH: BASE}),
              replace(GOOD, predictions={LOW: BASE, HIGH: (300, float("nan"), 286)})):
        screen, result = step(name, x)
        assert result.backup and result.alert and screen.candidate_k is None
    assert step(name, timed_out=1)[1].backup


@pytest.mark.parametrize("name", ("B1", "B3"))
def test_bad_alarm_inputs(name):
    for residual in (None, -1, float("inf"), True):
        assert step(name, replace(GOOD, residual_z=residual))[1].alert


def test_pooled_only_and_sparse():
    for bank in (None, fixture_bank(True), replace(BANK, pooled_count=39),
                 replace(BANK, pooled=-1.), replace(BANK, scales=(0., 1., 1.))):
        assert step("B4", bank=bank)[0].reason == "CALIBRATION_BLOCKED"
    assert step("B4", bank=replace(BANK, grouped={}))[1].shadow_candidate_k == HIGH


def test_numerical_grid():
    # Direct interval arithmetic independent of C10 and C11 helper functions.
    for name, low, high, support in product(("B2", "B4"), range(297, 304), range(297, 304),
                                            product((False, True), repeat=2)):
        x = replace(GOOD, predictions={LOW: (low, 295, 286), HIGH: (high, 295, 286)},
                    supported=support)
        radius = 2 if name == "B2" else 1
        feasible = tuple(a for a, y, ok in zip(ACTIONS, (low, high), support)
                         if ok and abs(y - 300) <= radius)
        screen, result = step(name, x)
        assert screen.feasible == feasible
        assert result.shadow_candidate_k == (max(feasible) if feasible else None)


def test_tie_and_no_private_inputs():
    actor = Baseline("B2", RULES, Cost(0, 0))
    assert actor.step(replace(GOOD, previous_k=HIGH))[1].shadow_candidate_k == HIGH
    assert actor.step(replace(GOOD, previous_k=None))[1].shadow_candidate_k == LOW
    with pytest.raises(TypeError):
        actor.step(GOOD, evaluator_snapshot={})
    with pytest.raises(ValueError):
        Baseline("B5", RULES, COST)


def test_split_and_execution_guards(tmp_path):
    with pytest.raises(ValueError):
        run(tmp_path, tmp_path / "real")
    with pytest.raises(FileExistsError):
        run(tmp_path, tmp_path, synthetic=True)
    for split in ("train", "calibration", "fresh_reserved"):
        with pytest.raises(ValueError):
            list(episode_inputs(None, dict(split=split), None, None, None, None))
    cfg = tmp_path / "invalid.yaml"
    cfg.write_text(Path("configs/c14.yaml").read_text().replace("false", "true"))
    with pytest.raises(ValueError):
        load_rules(cfg)


def test_independent_verifier_rejects_tampering():
    from experiments.c14_verify import check_episode
    rows = []
    for i in range(3, 288):
        rows.append(dict(step=i, origin_s=i*300, target_s=(i+1)*300, policy="B2",
                         valid=True, supported=[True, True], predictions=[BASE, BASE],
                         previous_k=None, residual_z=None, override_k=None,
                         control_authorized=False, mode="NORMAL", backup=False, alert=False,
                         delay_remaining=0, shadow_candidate_k=HIGH,
                         proposed=dict(reason="ACCEPT", conservative=False,
                                       feasible=list(ACTIONS), candidate_k=HIGH)))
    check_episode(rows, {"start_time_s": 0}, (1, 1, 1))
    for key, value in (("override_k", HIGH), ("delay_remaining", 1), ("mode", "ESCALATED"),
                       ("shadow_candidate_k", LOW), ("step", 4), ("control_authorized", True)):
        with pytest.raises(ValueError):
            check_episode([dict(rows[0], **{key: value})] + rows[1:], {"start_time_s": 0}, (1, 1, 1))


def test_residual_policies_separate_under_warning():
    # Same point predictions and previous action for all policies.
    warning = replace(GOOD, residual_z=5., predictions={LOW: (301, 295, 286), HIGH: BASE})
    results = {p: step(p, warning)[1] for p in POLICIES}
    assert results["B1"].backup and results["B1"].alert
    assert results["B3"].mode == "CONSERVATIVE" and results["B3"].shadow_candidate_k == HIGH
    assert results["B2"].mode == results["B4"].mode == "NORMAL"


def test_candidate_causality(monkeypatch):
    from types import SimpleNamespace
    import pandas as pd
    from experiments import c14_validate as audit
    from models.quality_fixtures import _synthetic_frame_for_spec
    from models.features import TARGETS

    spec = dict(split="tune", start_time_s=0, schedule_mode="nominal", source_window_id="toy")
    frame = _synthetic_frame_for_spec(spec)

    class Model:
        def predict(self, x):
            return pd.DataFrame({t: x[t+"_lag0"] + x["candidate_k"] for t in TARGETS})

    def monitor(*args, **kwargs):
        records = [SimpleNamespace(origin_s=i*300, target_s=(i+1)*300, retained=True,
                                   low_supported=True, high_supported=True, support_unknown=False,
                                   max_normalized_residual=1., evidence_availability="VALID")
                   for i in range(3, 288)]
        return dict(origin_decisions=[SimpleNamespace(per_hypothesis={"H0_full": r})
                                     for r in records])

    monkeypatch.setattr(audit, "run_causal_episode_monitor", monitor)
    def collect(df):
        return list(episode_inputs(df, spec, {"H0_full": Model()}, None, None, None))
    before = collect(frame)
    frame.loc[3:, "Tcw_returnPipe"] += 1
    frame.loc[3:, "Tchws_set_CHI_applied"] = HIGH
    after = collect(frame)
    assert before[0] == after[0] and before[1] != after[1]
