"""Synthetic recovery contract. No FMU or private evaluation files required."""

from dataclasses import replace
from itertools import product
import json

import pytest

from experiments.c11_optimize import case, fixture_bank, solve
from experiments import c13_validate as audit
from recovery.fallback import RecordedSchedule
from recovery.gate import ACTIONS, Decision
from recovery.state_machine import Recovery, Timing


@pytest.fixture(scope="module")
def gates():
    bank = fixture_bank()
    return {key: Decision(**solve(case(key, masks), bank)) for key, masks in (
        (audit.FULL, [3, 3]), (audit.PARTIAL, [1, 3]), ("empty", [1, 2]))}


def test_interrupted_two_stage_reentry(gates):
    machine = Recovery()
    good = gates[audit.FULL]
    bad = gates["empty"]
    events = [bad, good, good, good, bad] + [good] * 5 + [gates[audit.PARTIAL], good, good]
    rows = [machine.step(d) for d in events]
    assert [r.delay_remaining for r in rows[:6]] == [2, 1, 0, 0, 2, 1]
    assert [r.streak for r in rows] == [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0]
    assert [r.mode for r in rows] == ["ESCALATED"] * 8 + ["CONSERVATIVE"] * 4 + ["NORMAL"]
    assert all(r.alert == (i in (0, 4)) for i, r in enumerate(rows))


def test_zero_delay_still_requires_two_stages(gates):
    sm = Recovery(Timing(0, 1, 1))
    assert sm.step(None).backup
    assert sm.step(gates[audit.FULL]).mode == "CONSERVATIVE"
    assert sm.step(gates[audit.FULL]).mode == "NORMAL"


@pytest.mark.parametrize("change", [
    dict(plausibility={}), dict(agreement_index=float("nan")), dict(union_admissible_actions=()),
    dict(control_authorized=True), dict(evidence_tier="REAL"), dict(evidence_complete=False),
    dict(retained_hypotheses=()), dict(retained_hypotheses=["unknown"]),
    dict(common_admissible_actions=()), dict(interval_availability={}),
    dict(c10_authorized={}), dict(selected_action_k=float("nan")),
    dict(supported_actions_by_hypothesis={}), dict(feasible_actions_by_hypothesis=None),
    dict(envelope_equivalence_verified=False), dict(abstention_reason_codes=["BLOCKED"]),
])
def test_corrupt_recommendation_escalates(gates, change):
    row = Recovery().step(replace(gates[audit.FULL], **change))
    assert row.backup and row.alert and row.shadow_candidate_k is None
    assert not row.control_authorized


def test_no_oracle_and_timeout_precedence(gates):
    class Poison:
        def __getattribute__(self, name):
            raise AssertionError("Private evaluation accessed")

    machine = Recovery()
    assert machine.step(Poison(), timed_out=True).reason == "TIMEOUT"
    with pytest.raises(TypeError):
        machine.step(gates[audit.FULL], truth=Poison())
    assert machine.step(gates[audit.FULL], timed_out=1).reason == "INVALID"
    assert Recovery().step(gates[audit.FULL]).mode == "NORMAL"


@pytest.mark.parametrize("values", [(-1, 1, 1), (0, 0, 1), (1, 1, 0), (True, 1, 1), (1, 2.5, 1)])
def test_timing_contract(values):
    with pytest.raises(ValueError):
        Timing(*values)


def test_all_short_histories(gates):
    for events in product((audit.FULL, audit.PARTIAL, "empty", "missing", "timeout"), repeat=5):
        rows = audit.replay(gates, events, RecordedSchedule((286.05,) * 5))
        for i, row in enumerate(rows):
            assert row["recorded_k"] == 286.05 and row["end_s"] == 300 * (i + 1)
            assert row["override_k"] is None and row["control_authorized"] is False
            assert row["backup"] == (row["shadow_candidate_k"] is None)
            assert row["alert"] == (events[i] in ("empty", "missing", "timeout"))
            if any(x in ("empty", "missing", "timeout") for x in events[max(0, i-3):i+1]):
                assert row["backup"]


def test_schedule_independent_and_bounded(gates):
    schedule = RecordedSchedule(ACTIONS)
    for key in (audit.FULL, "timeout", "missing", "empty"):
        rows = audit.replay(gates, [key, key], schedule)
        assert tuple(r["recorded_k"] for r in rows) == ACTIONS
    for i in (-1, 2):
        with pytest.raises(IndexError):
            schedule.at(i)
    with pytest.raises(ValueError):
        RecordedSchedule((float("nan"),))
    with pytest.raises(ValueError):
        audit.replay(gates, ["missing"], schedule)


def test_full_shadow_log(gates, tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "read_examples", lambda _: (gates, {}))
    a, b = tmp_path / "one", tmp_path / "two"
    summary = audit.run_shadow(None, a)
    assert summary == audit.run_shadow(None, b)
    for name in ("trace.json", "alerts.json", "summary.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes()
    trace = json.loads((a / "trace.json").read_text())
    assert len(trace) == 288 and trace[-1]["end_s"] == 86400
    assert trace[-1]["backup"] and summary["ended_escalated"]
    assert json.loads((a / "alerts.json").read_text()) == [r for r in trace if r["alert"]]
    with pytest.raises(FileExistsError):
        audit.run_shadow(None, a)


def test_adapter_no_oracle_or_override(gates, monkeypatch):
    def forbidden(*args):
        pytest.fail("Private evaluator read")

    monkeypatch.setattr(audit.SyntheticPlantAdapter, "evaluator_snapshot", forbidden)
    schedule = RecordedSchedule((286.05, 286.95, 285.95))
    rows = audit.replay(gates, [audit.FULL, "timeout", "missing"], schedule)
    for row in rows:
        assert row["supply_k"] == pytest.approx(row["recorded_k"] + 5e-5, abs=1e-9)


def test_adapter_failure_is_not_counted_as_recovery(gates, monkeypatch):
    original = audit.SyntheticPlantAdapter
    monkeypatch.setattr(audit, "SyntheticPlantAdapter", lambda **kw: original(fail_at_step=1, **kw))
    with pytest.raises(RuntimeError, match="doStep failed"):
        audit.replay(gates, ["missing", "timeout"], RecordedSchedule(ACTIONS))


def test_support_loss_cannot_drop_retained_hypothesis(gates):
    gate = gates[audit.FULL]
    kept, other = gate.retained_hypotheses
    broken = replace(gate, supported_actions_by_hypothesis={kept: ACTIONS, other: []})
    assert Recovery().step(broken).reason == "UNSUPPORTED"
    assert Recovery().step(replace(gate, retained_hypotheses=(kept,))).backup


def test_replay_rejects_source_drift(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "handoffs").mkdir()
    (tmp_path / "handoffs/C12.yaml").write_text("tracked_sha256: {sample: bad}\n")
    (tmp_path / "sample").write_text("changed")
    with pytest.raises(ValueError, match="source drift"):
        audit.read_examples(tmp_path)


def test_scripted_day_against_hand_counted_modes(tmp_path, gates, monkeypatch):
    examples = {f"abstain_{i}": gates["empty"] for i in range(6)}
    examples[audit.INCOMPLETE] = replace(gates[audit.FULL], evidence_complete=False)
    examples.update({name: gates[name] for name in (audit.FULL, audit.PARTIAL)})
    monkeypatch.setattr(audit, "read_examples", lambda _: (examples, {}))
    audit.run_shadow(None, tmp_path / "day")
    rows = json.loads((tmp_path / "day/trace.json").read_text())
    assert [r["step"] for r in rows if r["alert"]] == [4, 8, *range(17, 24), 287]
    assert [r["step"] for r in rows if r["backup"]] == [*range(4, 12), *range(17, 27), 287]
    assert [r["step"] for r in rows if r["mode"] == "CONSERVATIVE"] == [
        1, 2, 12, 13, 14, 15, 27, 28]
    assert sum(r["mode"] == "NORMAL" for r in rows) == 261
