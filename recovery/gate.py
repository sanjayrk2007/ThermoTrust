"""Synthetic-only common-action screening. No actuator, simulator or fallback."""

from dataclasses import asdict, dataclass, field
from math import isfinite
from numbers import Real
from pathlib import Path
from typing import Mapping, Sequence

import yaml
from models import calibration as c10
from models.features import TARGETS, SUBSETS
from models.hypotheses import HYPOTHESES, HypothesisManagerDecision
from models.predictor import CANDIDATE_ACTIONS_K as ACTIONS
from recovery.agreement import agreement

TIER = "SYNTHETIC_ONLY"
LOW, HIGH = ACTIONS
COST = Path("configs/cost.yaml")


@dataclass(frozen=True)
class Cost:
    effort_weight: float
    switch_weight: float


def load_cost() -> Cost:
    data = yaml.safe_load(COST.read_text())
    if data.pop("evidence_tier") != TIER:
        raise ValueError("Wrong evidence tier")
    result = Cost(**data)
    prices(result, LOW)
    return result


def number(x):
    return isinstance(x, Real) and not isinstance(x, bool) and isfinite(x)


def prices(cost, previous):
    if previous is not None and (not number(previous) or previous not in ACTIONS):
        raise ValueError("Invalid previous action")
    if not all(number(w) and w >= 0 for w in (cost.effort_weight, cost.switch_weight)):
        raise ValueError("Invalid cost weight")
    result = {}
    for a in ACTIONS:
        effort = float(cost.effort_weight) * ((HIGH - a) / (HIGH - LOW))
        switch = float(cost.switch_weight) if previous is not None and previous != a else 0.0
        if not isfinite(effort + switch):
            raise ValueError("Nonfinite cost")
        result[a] = dict(effort=effort, switch=switch, total=effort + switch)
    return result


@dataclass
class Decision:
    decision_status: str = "ABSTAIN"
    selected_action_k: float | None = None
    candidate_actions_k: tuple = ACTIONS
    retained_hypotheses: tuple = ()
    plausibility: dict = field(default_factory=dict)
    feasible_actions_by_hypothesis: dict = field(default_factory=dict)
    supported_actions_by_hypothesis: dict = field(default_factory=dict)
    common_admissible_actions: tuple = ()
    union_admissible_actions: tuple = ()
    agreement_index: float = 0.0
    empty_union: bool = True
    empty_hypotheses: bool = True
    evidence_complete: bool = False
    candidate_costs: dict = field(default_factory=dict)
    cost_breakdown: dict = field(default_factory=dict)
    outer_envelopes: dict = field(default_factory=dict)
    envelope_equivalence_verified: bool = False
    interval_availability: dict = field(default_factory=dict)
    constraint_violations: dict = field(default_factory=dict)
    candidate_reasons: dict = field(default_factory=dict)
    c10_authorized: dict = field(default_factory=dict)
    abstention_reason_codes: tuple = ()
    tie_break: str = "NONE"
    evidence_tier: str = TIER
    control_authorized: bool = False

    def to_dict(self):
        return asdict(self)


def abstain(out, *reasons):
    out.abstention_reason_codes = tuple(sorted(set(reasons)))
    return out


def vector(v):
    if (
        isinstance(v, (str, bytes, Mapping))
        or len(v) != len(TARGETS)
        or not all(number(x) and x > 0 for x in v)
    ):
        raise ValueError("Invalid temperature vector")
    return tuple(map(float, v))


def bounds(value):
    lo, hi = map(vector, value)
    if any(l > u for l, u in zip(lo, hi)):
        raise ValueError("Reversed interval")
    return lo, hi


def choose(feasible, costs, previous):
    if not feasible:
        return None, "NONE"
    best = min(costs[a] for a in feasible)
    tied = [a for a in ACTIONS if a in feasible and costs[a] == best]
    if len(tied) == 1:
        return tied[0], "UNIQUE"
    return (previous, "PREVIOUS") if previous in tied else (tied[0], "ORDER")


def optimize(
    bank: c10.Bank,
    decision: HypothesisManagerDecision,
    predictions: Mapping[float, Mapping[str, Sequence[float]]],
    quality: Mapping[str, str],
    limits: Mapping[str, Sequence[float]],
    *,
    cost: Cost,
    previous_action_k: float | None = None,
    units: str = "K",
    synthetic: bool = False
) -> Decision:
    """Only explicit synthetic fixtures can yield an offline recommendation."""
    if synthetic is not True:
        return abstain(Decision(), "UNAPPROVED_LIMITS", "CALIBRATION_BLOCKED")
    try:
        return _screen(bank, decision, predictions, quality, limits, cost, previous_action_k, units)
    except (TypeError, ValueError, KeyError, IndexError, AttributeError, ArithmeticError):
        return abstain(Decision(), "INVALID_INPUT")


def _screen(bank, d, predictions, quality, limits, cost, previous, units):
    out = Decision()
    records = d.per_hypothesis
    if set(records) != set(HYPOTHESES) or type(d.abstention_signal) != bool or units != "K":
        return abstain(out, "INVALID_INPUT")
    names = tuple(h for h in HYPOTHESES if records[h].retained)
    if (
        len(d.retained_hypotheses) != len(names)
        or set(d.retained_hypotheses) != set(names)
        or d.retained_count != len(names)
        or set(d.excluded_hypotheses) != set(HYPOTHESES) - set(names)
        or not number(d.origin_s)
        or not number(d.target_s)
        or d.target_s - d.origin_s != c10.HORIZON_S
    ):
        return abstain(out, "INVALID_INPUT")
    for h, r in records.items():
        if (
            r.hypothesis != h
            or r.omitted_sensor != SUBSETS[h]
            or type(r.retained) != bool
            or (
                r.retained
                and r.plausibility_status
                not in ("PLAUSIBLE_SUPPORTED", "PLAUSIBLE_UNSUPPORTED", "UNCERTAIN")
            )
            or (not r.retained and r.plausibility_status != "INCOMPATIBLE")
            or any(type(x) != bool for x in (r.low_supported, r.high_supported, r.support_unknown))
            or (r.episode_id, r.source_window_id, r.origin_s, r.target_s)
            != (d.episode_id, d.source_window_id, d.origin_s, d.target_s)
        ):
            return abstain(out, "INVALID_INPUT")
    out.retained_hypotheses = names
    out.plausibility = {h: records[h].plausibility_status for h in HYPOTHESES}
    out.empty_hypotheses = not names
    if not names:
        return abstain(out, "NO_RETAINED_HYPOTHESIS")
    try:
        if (
            not isinstance(limits, Mapping)
            or set(limits) != set(TARGETS)
            or any(isinstance(limits[t], Mapping) or len(limits[t]) != 2 for t in TARGETS)
        ):
            raise ValueError
        lower, upper = bounds(zip(*(limits[t] for t in TARGETS)))
    except (ValueError, TypeError, KeyError, OverflowError):
        return abstain(out, "INVALID_CONSTRAINT")
    try:
        out.cost_breakdown = prices(cost, previous)
    except (ValueError, AttributeError, TypeError, OverflowError):
        return abstain(out, "INVALID_COST")
    out.candidate_costs = {a: item["total"] for a, item in out.cost_breakdown.items()}
    if (
        not isinstance(predictions, Mapping)
        or not set(predictions) <= set(ACTIONS)
        or any(quality.get(h) not in ("clean", "degraded") for h in names)
        or not isinstance(bank, c10.Bank)
    ):
        return abstain(out, "INVALID_INPUT")
    if LOW in predictions and predictions[LOW] is predictions.get(HIGH):
        return abstain(out, "INVALID_INPUT")
    vector(bank.scales)
    feasible = {h: [] for h in names}
    supported = {h: [] for h in names}
    complete = True
    outer_ok = []
    for a, flag in zip(ACTIONS, ("low_supported", "high_supported")):
        inputs = predictions.get(a, {})
        if not isinstance(inputs, Mapping) or not set(inputs) <= set(HYPOTHESES):
            return abstain(out, "INVALID_INPUT")
        intervals = {}
        available = out.interval_availability[a] = {}
        violations = out.constraint_violations[a] = {}
        reasons = set()
        for h in names:
            available[h] = False
            if getattr(records[h], flag) is not True:
                reasons.add("UNSUPPORTED_ACTION")
                continue
            supported[h].append(a)
            if h not in inputs or inputs[h] is None:
                reasons.add("MISSING_PREDICTION")
                continue
            center = vector(inputs[h])
            group = c10.Group(h, quality[h], "supported")
            q = bank.grouped.get(group)
            count = bank.counts.get(group, 0)
            if type(count) != int or not 0 <= count <= len(bank.windows):
                return abstain(out, "INVALID_INPUT")
            if q is None or count < c10.MIN_WINDOWS:
                reasons.update(("UNCALIBRATED_GROUP", "CALIBRATION_BLOCKED", "MISSING_INTERVAL"))
                continue
            if not number(q) or q < 0:
                return abstain(out, "INVALID_INTERVAL")
            try:
                pair = bank.interval(group, center, a, mode="grouped")
                if pair is None:
                    reasons.add("MISSING_INTERVAL")
                    continue
                lo, hi = intervals[h] = bounds(pair)
            except (ValueError, TypeError, ArithmeticError):
                return abstain(out, "INVALID_INTERVAL")
            available[h] = True
            bad = [t for i, t in enumerate(TARGETS) if lo[i] < lower[i] or hi[i] > upper[i]]
            if bad:
                violations[h] = bad
                reasons.add("CONSTRAINT_VIOLATION")
            else:
                feasible[h].append(a)
        unanimous = len(intervals) == len(names)
        authorized = False
        if unanimous:
            final = c10.candidate_intervals(bank, d, inputs, quality, a, mode="grouped")
            if final is not None:
                if set(final) != set(names) or any(bounds(final[h]) != intervals[h] for h in names):
                    return abstain(out, "INVALID_INTERVAL")
                authorized = True
            elif not d.abstention_signal:
                reasons.add("MISSING_INTERVAL")
            low = tuple(map(min, zip(*(v[0] for v in intervals.values()))))
            high = tuple(map(max, zip(*(v[1] for v in intervals.values()))))
            out.outer_envelopes[a] = (low, high)
            if (
                authorized
                and all(x >= y for x, y in zip(low, lower))
                and all(x <= y for x, y in zip(high, upper))
            ):
                outer_ok.append(a)
        complete &= unanimous and authorized
        out.c10_authorized[a] = authorized
        out.candidate_reasons[a] = sorted(reasons)
    out.feasible_actions_by_hypothesis = feasible
    out.supported_actions_by_hypothesis = supported
    ag = agreement(feasible.values(), evidence_complete=complete)
    out.agreement_index = ag.index
    out.evidence_complete = ag.evidence_complete
    out.empty_union = ag.empty_union
    out.union_admissible_actions = ag.union
    common = out.common_admissible_actions = tuple(
        a for a in ag.intersection if out.c10_authorized[a]
    )
    pick = choose(common, out.candidate_costs, previous)
    if tuple(outer_ok) != common or choose(outer_ok, out.candidate_costs, previous) != pick:
        return abstain(out, "INVALID_INPUT")
    out.envelope_equivalence_verified = True
    if d.abstention_signal or not common:
        reasons = {r for codes in out.candidate_reasons.values() for r in codes}
        if d.abstention_signal:
            reasons.add("UPSTREAM_ABSTENTION")
        if not common:
            reasons.add("EMPTY_COMMON_SET")
        return abstain(out, *reasons)
    out.selected_action_k, out.tie_break = pick
    out.decision_status = "RECOMMEND"
    return out
