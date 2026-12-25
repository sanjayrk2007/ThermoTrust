"""C11 software checks, exclusively artificial inputs."""

from dataclasses import replace
import json
from xml.etree import ElementTree
import pytest
from experiments.c11_optimize import case, fixtures, manager, fixture_bank, solve, run, LIMITS
from experiments.c11_verify import oracle, verify
from recovery.agreement import agreement
from recovery.gate import HYPOTHESES, ACTIONS, LOW, HIGH, Cost, c10, optimize, load_cost

H = HYPOTHESES[0]


@pytest.fixture(scope="module")
def bank():
    return fixture_bank()


def screen(bank, c=None, **overrides):
    c = c or case("one", [3])
    args = dict(
        bank=bank,
        decision=manager(c),
        predictions=c["predictions"],
        quality=c["quality"],
        limits=LIMITS,
        cost=load_cost(),
        previous_action_k=None,
        synthetic=True,
    )
    args.update(overrides)
    return optimize(**args)


def test_hand_agreement_and_missing_evidence():
    for sets, index, empty in [
        ([ACTIONS, ACTIONS], 1, False),
        ([[LOW], ACTIONS], 0.5, False),
        ([[LOW], [HIGH]], 0, False),
        ([[], []], 0, True),
        ([[HIGH], [HIGH]], 1, False),
    ]:
        a = agreement(sets, evidence_complete=True)
        assert (a.index, a.empty_union, a.evidence_complete) == (index, empty, True)
    assert agreement([], evidence_complete=True).empty_hypotheses
    assert not agreement([[LOW], [HIGH]], evidence_complete=False).evidence_complete
    with pytest.raises(ValueError):
        agreement([[300]], evidence_complete=True)


def test_named_and_randomized_against_independent_oracle(bank):
    sparse = fixture_bank(True)
    sizes = set()
    count = 0
    for c in fixtures(42):
        actual = solve(c, sparse if c["sparse"] else bank)
        assert json.dumps(actual, sort_keys=True, allow_nan=False) == json.dumps(
            oracle(c), sort_keys=True
        )
        if c["id"].startswith("random_"):
            sizes.add(len(c["names"]))
            count += 1
    assert count >= 1000 and sizes == set(range(1, 9))


def test_boundary_and_multitarget_conflict(bank):
    c = case("equality", [3])
    c["predictions"][LOW][H] = (299.0, 296.0, 285.0)
    c["predictions"][HIGH][H] = (298.0, 297.0, 284.0)
    d = screen(bank, c)
    assert d.selected_action_k == LOW and d.evidence_complete
    assert d.constraint_violations[HIGH][H] == list(LIMITS)
    assert d.outer_envelopes[LOW] == ((298.0, 295.0, 284.0), (300.0, 297.0, 286.0))


def test_order_and_repeatability(bank):
    c = case("all", [3] * 8)
    m = manager(c)
    rev = replace(
        m,
        retained_hypotheses=tuple(reversed(m.retained_hypotheses)),
        per_hypothesis=dict(reversed(list(m.per_hypothesis.items()))),
    )
    assert screen(bank, c) == screen(bank, c, decision=rev) == screen(bank, c)
    assert screen(bank, c).selected_action_k == HIGH


def test_ranking_and_ties(bank):
    assert screen(bank, cost=Cost(1.0, 2.0), previous_action_k=LOW).selected_action_k == LOW
    assert screen(bank, cost=Cost(0.0, 0.0), previous_action_k=HIGH).tie_break == "PREVIOUS"
    assert screen(bank, cost=Cost(1.0, 1.0), previous_action_k=LOW).selected_action_k == LOW
    d = screen(bank, cost=Cost(0.0, 0.0))
    assert d.tie_break == "ORDER" and d.selected_action_k == LOW
    assert screen(bank).cost_breakdown[HIGH]["switch"] == 0.0


def test_cost_and_previous_action_errors(bank):
    for value in (-1, float("nan"), float("inf"), True, "1"):
        for cost in (Cost(1, value), Cost(value, 1)):
            assert screen(bank, cost=cost).abstention_reason_codes == ("INVALID_COST",)
    assert screen(bank, cost=Cost(1e308, 1e308), previous_action_k=HIGH).selected_action_k is None
    assert screen(bank, previous_action_k=286.0).selected_action_k is None


def test_invalid_membership_support_and_clock(bank):
    m = manager(case("bad", [3]))
    for d in [
        replace(m, retained_hypotheses=(H, H)),
        replace(m, retained_hypotheses=("unknown",)),
        replace(m, per_hypothesis={}),
        replace(m, target_s=600),
        replace(m, abstention_signal=0),
        *[
            replace(
                m,
                per_hypothesis={
                    **m.per_hypothesis,
                    H: replace(m.per_hypothesis[H], low_supported=x),
                },
            )
            for x in (1, "True", None)
        ],
    ]:
        assert screen(bank, decision=d).abstention_reason_codes == ("INVALID_INPUT",)


def test_missing_prediction_or_support_is_not_a_violation(bank):
    c = case("one", [3])
    del c["predictions"][HIGH][H]
    d = screen(bank, c)
    assert d.selected_action_k == LOW and not d.evidence_complete
    assert not d.constraint_violations[HIGH] and "MISSING_PREDICTION" in d.candidate_reasons[HIGH]
    c["support"][H][0] = False
    d = screen(bank, c)
    assert "UNSUPPORTED_ACTION" in d.abstention_reason_codes and d.empty_union


def test_malformed_vectors_quality_and_constraints(bank):
    for v in ((1, 2), (1, 2, 3, 4), (1, 2, float("inf")), (float("nan"), 2, 3), (True, 2, 3)):
        assert screen(bank, predictions={HIGH: {H: v}}).decision_status == "ABSTAIN"
    for limits in (
        {},
        None,
        {**LIMITS, "Tcw_supply": (297, 295)},
        {**LIMITS, "Tchw_supply": (0, float("inf"))},
    ):
        assert screen(bank, limits=limits).abstention_reason_codes == ("INVALID_CONSTRAINT",)
    for kw in (dict(units="C"), dict(quality={}), dict(quality={H: "unknown"})):
        assert screen(bank, **kw).decision_status == "ABSTAIN"


def test_unanimous_api_required_and_action_specific(bank, monkeypatch):
    calls = []
    original = c10.candidate_intervals

    def checked(b, d, p, q, a, *, mode):
        assert mode == "grouped"
        calls.append((a, p[H][0]))
        return None if a == HIGH else original(b, d, p, q, a, mode=mode)

    monkeypatch.setattr(c10, "candidate_intervals", checked)
    d = screen(bank)
    assert calls == [(LOW, 300.0), (HIGH, 300.5)]
    assert d.selected_action_k == LOW and not d.c10_authorized[HIGH] and not d.evidence_complete
    p = {H: (300.0, 295.0, 286.0)}
    assert screen(bank, predictions={LOW: p, HIGH: p}).selected_action_k is None


def test_interval_failure_and_reversal(bank, monkeypatch):
    def broken(*args, **kwargs):
        return (301.0, 296.0, 287.0), (299.0, 294.0, 285.0)

    monkeypatch.setattr(c10.Bank, "interval", broken)
    assert screen(bank).abstention_reason_codes == ("INVALID_INTERVAL",)
    monkeypatch.setattr(c10.Bank, "interval", lambda *a, **k: None)
    d = screen(bank)
    assert "MISSING_INTERVAL" in d.abstention_reason_codes and not d.evidence_complete


def test_sparse_never_pools(bank):
    sparse = replace(fixture_bank(True), pooled=1.0)
    d = screen(sparse)
    assert "CALIBRATION_BLOCKED" in d.abstention_reason_codes and d.selected_action_k is None
    assert screen(bank, quality={H: "degraded"}).selected_action_k == HIGH
    with pytest.raises(ValueError):
        c10.candidate_intervals(bank, manager(case("test", [3])), {}, {}, LOW, mode="pooled")


def test_governance_and_no_oracle_inputs(bank):
    d = screen(bank, synthetic=False)
    assert set(d.abstention_reason_codes) == {"UNAPPROVED_LIMITS", "CALIBRATION_BLOCKED"}
    m = manager(case("one", [3]))
    assert screen(bank, decision=replace(m, abstention_signal=True)).decision_status == "ABSTAIN"
    assert not screen(bank).control_authorized
    with pytest.raises(TypeError):
        screen(bank, evaluator_energy=100)
    assert screen(bank, predictions={LOW: {"Pchi1": 100}}).selected_action_k is None


def test_independent_replay_tamper_detection_and_no_overwrite(tmp_path):
    a, b = tmp_path / "first", tmp_path / "second"
    run(a, 7)
    run(b, 7)
    with pytest.raises(FileExistsError):
        run(a, 8)
    assert verify(a, b)["mismatches"] == []
    for f in a.glob("figures/*.svg"):
        assert "SYNTHETIC ONLY" in "".join(ElementTree.parse(f).getroot().itertext())
    for file, field, val in [
        ("decision_manifest", "evidence_tier", "REAL"),
        ("decision_manifest", "source_hashes", {}),
        ("decisions", "agreement_index", 0.125),
        ("decisions", "selected_action_k", LOW),
        ("decisions", "candidate_costs", {}),
    ]:
        path = b / (file + ".json")
        original = path.read_bytes()
        obj = json.loads(original)
        (obj["full"] if file == "decisions" else obj)[field] = val
        path.write_text(json.dumps(obj))
        with pytest.raises(ValueError, match="artifact mismatch"):
            verify(a, b)
        path.write_bytes(original)
    path = b / "decisions.csv"
    rows = path.read_text().splitlines()
    for altered in (rows[:-1], rows[:-1] + [rows[1]]):
        path.write_text("\n".join(altered) + "\n")
        with pytest.raises(ValueError, match="duplicate or missing"):
            verify(a, b)
