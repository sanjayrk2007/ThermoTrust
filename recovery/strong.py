"""Synthetic B5-B7 strong/equivalence comparators and Proposed wrapper.

Reuses the exact C11 action menu, costs, box limits, C10 Bank, C09 causal
decisions, and C13 two-stage Recovery persistence state machine. Strictly
SYNTHETIC_ONLY with zero oracle truth and zero control authorization.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

import yaml

from models.calibration import Bank, Group, MIN_WINDOWS, candidate_intervals
from models.features import SUBSETS, TARGETS
from models.hypotheses import HYPOTHESES, HypothesisManagerDecision
from recovery.baselines import FULL
from recovery.gate import (
    ACTIONS,
    TIER,
    Cost,
    Decision,
    choose,
    number,
    optimize as optimize_gate,
    prices,
    vector,
)
from recovery.state_machine import Outcome, Recovery, Timing

POLICIES: dict[str, str] = {
    "B5": "selected_hypothesis_adaptation",
    "B6": "outer_envelope_equivalent",
    "B7": "pooled_subset_gate",
    "Proposed": "unanimous_grouped_gate",
}

SYNTHETIC_LIMITS_K: dict[str, tuple[float, float]] = {
    "Tcw_returnPipe": (298.0, 302.0),
    "Tcw_supply": (293.0, 297.0),
    "Tchw_supply": (284.0, 288.0),
}


@dataclass(frozen=True)
class StrongRules:
    limits: tuple[tuple[float, float], ...]
    limits_dict: dict[str, tuple[float, float]]
    timing: Timing
    residual_tie_atol: float


def load_rules(path: Path = Path("configs/c15.yaml")) -> StrongRules:
    """Load and validate frozen C15 comparator contract."""
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    timing = Timing(**cfg["timing"])
    limits_dict = {t: (float(cfg["limits_k"][t][0]), float(cfg["limits_k"][t][1])) for t in TARGETS}
    limits = tuple(limits_dict[t] for t in TARGETS)
    b5 = cfg.get("b5_selection_rule", {})
    if (
        cfg.get("checkpoint") != "C15"
        or cfg.get("evidence_tier") != TIER
        or cfg.get("control_authorized") is not False
        or cfg.get("policies") != POLICIES
        or tuple(cfg.get("actions_k", ())) != ACTIONS
        or set(cfg.get("limits_k", {})) != set(TARGETS)
        or limits != ((298.0, 302.0), (293.0, 297.0), (284.0, 288.0))
        or cfg.get("seed") != 42
        or cfg.get("tuning_trials") != 0
        or timing != Timing()
        or any(not (number(lo) and number(hi) and 0 < lo < hi) for lo, hi in limits)
        or not number(b5.get("residual_tie_atol"))
        or b5.get("residual_tie_atol") < 0
    ):
        raise ValueError("Invalid C15 contract")
    return StrongRules(limits, limits_dict, timing, float(b5["residual_tie_atol"]))


@dataclass(frozen=True)
class StrongInputs:
    """Observable causal runtime inputs at a single 300 s origin."""

    decision: HypothesisManagerDecision
    predictions: Mapping[float, Mapping[str, Sequence[float]]]
    quality: Mapping[str, str]
    previous_k: float | None
    valid: bool = True


@dataclass(frozen=True)
class StrongScreen:
    """Per-origin screening outcome prior to shared C13 persistence."""

    reason: str
    selected_hypothesis: str | None = None
    feasible: tuple[float, ...] = ()
    candidate_k: float | None = None
    margins_k: tuple[float | None, ...] = ()
    conservative: bool = False
    envelope_actions: tuple[float, ...] = ()


def _validate_decision(d: HypothesisManagerDecision) -> bool:
    if not isinstance(d, HypothesisManagerDecision):
        return False
    records = d.per_hypothesis
    if (
        set(records) != set(HYPOTHESES)
        or type(d.abstention_signal) is not bool
        or d.control_authorized is not False
        or not number(d.origin_s)
        or not number(d.target_s)
        or d.target_s - d.origin_s != 300
    ):
        return False
    names = tuple(h for h in HYPOTHESES if records[h].retained)
    if (
        len(d.retained_hypotheses) != len(names)
        or set(d.retained_hypotheses) != set(names)
        or d.retained_count != len(names)
        or set(d.excluded_hypotheses) != set(HYPOTHESES) - set(names)
    ):
        return False
    for h, rec in records.items():
        if (
            rec.hypothesis != h
            or rec.omitted_sensor != SUBSETS[h]
            or type(rec.retained) is not bool
            or (
                rec.retained
                and rec.plausibility_status
                not in ("PLAUSIBLE_SUPPORTED", "PLAUSIBLE_UNSUPPORTED", "UNCERTAIN")
            )
            or (not rec.retained and rec.plausibility_status != "INCOMPATIBLE")
            or any(
                type(flag) is not bool
                for flag in (rec.low_supported, rec.high_supported, rec.support_unknown)
            )
            or (rec.episode_id, rec.source_window_id, rec.origin_s, rec.target_s)
            != (d.episode_id, d.source_window_id, d.origin_s, d.target_s)
        ):
            return False
    return True


def _validate_common_inputs(x: StrongInputs, cost: Cost, bank: Bank | None) -> tuple[bool, dict[float, float] | None]:
    if (
        not isinstance(x, StrongInputs)
        or x.valid is not True
        or not _validate_decision(x.decision)
        or not isinstance(x.predictions, Mapping)
        or not set(x.predictions) <= set(ACTIONS)
        or (ACTIONS[0] in x.predictions and x.predictions[ACTIONS[0]] is x.predictions.get(ACTIONS[1]))
        or not isinstance(x.quality, Mapping)
        or any(x.quality.get(h) not in ("clean", "degraded") for h in x.decision.retained_hypotheses)
        or not isinstance(bank, Bank)
    ):
        return False, None
    try:
        if len(bank.scales) != len(TARGETS):
            return False, None
        cost_map = {a: item["total"] for a, item in prices(cost, x.previous_k).items()}
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return False, None
    return True, cost_map


def select_b5_hypothesis(
    decision: HypothesisManagerDecision,
    *,
    residual_tie_atol: float = 1e-12,
) -> str | None:
    """Causally pick one retained hypothesis by observable availability, lowest residual, then canonical order."""
    retained = tuple(decision.retained_hypotheses)
    if not retained:
        return None
    avail_rank = {"VALID": 0, "DIAGNOSTIC_ONLY": 1, "PENDING_STARTUP": 2}
    h_idx = {h: i for i, h in enumerate(HYPOTHESES)}

    def _key(h: str) -> tuple[int, float, int, int]:
        rec = decision.per_hypothesis[h]
        av = avail_rank.get(rec.evidence_availability, 3)
        z = rec.max_normalized_residual
        z_clean = float(z) if (z is not None and number(z) and z >= 0.0) else float("inf")
        # Round near-zero noise differences within tolerance to preserve canonical tie-break
        z_bucket = (
            round(z_clean / residual_tie_atol) * residual_tie_atol
            if (residual_tie_atol > 0 and isfinite(z_clean))
            else z_clean
        )
        return (av, z_bucket, 0 if h == FULL else 1, h_idx[h])

    return min(retained, key=_key)


def _box_margin(lo: Sequence[float], hi: Sequence[float], limits: tuple[tuple[float, float], ...]) -> float:
    return float(
        min(
            min(float(l_val) - b_lo, b_hi - float(u_val))
            for l_val, u_val, (b_lo, b_hi) in zip(lo, hi, limits, strict=True)
        )
    )


def _screen_b5(x: StrongInputs, rules: StrongRules, cost_map: dict[float, float], bank: Bank) -> StrongScreen:
    if not x.decision.retained_hypotheses:
        return StrongScreen("NO_RETAINED_HYPOTHESIS")
    if any(not number(s) or s <= 0 for s in bank.scales):
        return StrongScreen("CALIBRATION_BLOCKED")
    h_star = select_b5_hypothesis(x.decision, residual_tie_atol=rules.residual_tie_atol)
    assert h_star is not None
    rec = x.decision.per_hypothesis[h_star]
    supported_flags = (rec.low_supported, rec.high_supported)
    if not any(supported_flags):
        return StrongScreen("UNSUPPORTED", selected_hypothesis=h_star)

    margins: dict[float, float] = {}
    blocked = False
    missing_pred = False
    for action, sup_ok in zip(ACTIONS, supported_flags, strict=True):
        if not sup_ok:
            continue
        act_preds = x.predictions.get(action, {})
        if not isinstance(act_preds, Mapping) or h_star not in act_preds or act_preds[h_star] is None:
            missing_pred = True
            continue
        center = vector(act_preds[h_star])
        group = Group(h_star, x.quality[h_star], "supported")
        q = bank.grouped.get(group)
        cnt = bank.counts.get(group, 0)
        if type(cnt) is not int or not 0 <= cnt <= len(bank.windows) or q is None or cnt < MIN_WINDOWS:
            blocked = True
            continue
        if not number(q) or q < 0:
            return StrongScreen("INVALID_INTERVAL", selected_hypothesis=h_star)
        pair = bank.interval(group, center, action, mode="grouped")
        if pair is None:
            blocked = True
            continue
        lo, hi = pair
        margins[action] = _box_margin(lo, hi, rules.limits)

    if blocked and not margins:
        return StrongScreen("CALIBRATION_BLOCKED", selected_hypothesis=h_star)
    if missing_pred and not margins:
        return StrongScreen("MISSING_PREDICTION", selected_hypothesis=h_star)

    feasible = tuple(a for a in ACTIONS if a in margins and margins[a] >= 0.0)
    slacks = tuple(margins.get(a) for a in ACTIONS)
    if not feasible:
        return StrongScreen("LIMIT", selected_hypothesis=h_star, margins_k=slacks)
    pick, _ = choose(feasible, cost_map, x.previous_k)
    conservative = (
        len(feasible) == 1
        or rec.evidence_availability != "VALID"
        or bool(rec.alarm_active)
    )
    return StrongScreen(
        "CONSERVATIVE" if conservative else "ACCEPT",
        selected_hypothesis=h_star,
        feasible=feasible,
        candidate_k=pick,
        margins_k=slacks,
        conservative=conservative,
    )


def _screen_unanimous(
    x: StrongInputs,
    rules: StrongRules,
    cost_map: dict[float, float],
    bank: Bank,
    *,
    mode: str,
) -> StrongScreen:
    """Shared strict screening for B6 (outer envelope grouped) and B7 (unanimous pooled)."""
    names = tuple(x.decision.retained_hypotheses)
    if not names:
        return StrongScreen("NO_RETAINED_HYPOTHESIS")
    if any(not number(s) or s <= 0 for s in bank.scales):
        return StrongScreen("CALIBRATION_BLOCKED")
    if mode == "pooled" and (
        type(bank.pooled_count) is not int
        or not MIN_WINDOWS <= bank.pooled_count <= len(bank.windows)
        or not number(bank.pooled)
        or bank.pooled < 0
    ):
        return StrongScreen("CALIBRATION_BLOCKED")

    records = x.decision.per_hypothesis
    outer_margins: dict[float, float] = {}
    complete_all = True
    saw_blocked = False
    saw_unsupported = False
    saw_missing_pred = False

    for action, flag in zip(ACTIONS, ("low_supported", "high_supported"), strict=True):
        inputs = x.predictions.get(action, {})
        if not isinstance(inputs, Mapping) or not set(inputs) <= set(HYPOTHESES):
            return StrongScreen("INVALID_INPUT")
        action_los: list[list[float]] = []
        action_his: list[list[float]] = []
        action_ready = True
        for h in names:
            if getattr(records[h], flag) is not True:
                saw_unsupported = True
                action_ready = False
                continue
            if h not in inputs or inputs[h] is None:
                saw_missing_pred = True
                action_ready = False
                continue
            center = vector(inputs[h])
            group = Group(h, x.quality[h], "supported")
            if mode == "grouped":
                q = bank.grouped.get(group)
                cnt = bank.counts.get(group, 0)
                if type(cnt) is not int or not 0 <= cnt <= len(bank.windows):
                    return StrongScreen("INVALID_INPUT")
                if q is None or cnt < MIN_WINDOWS:
                    saw_blocked = True
                    action_ready = False
                    continue
                if not number(q) or q < 0:
                    return StrongScreen("INVALID_INTERVAL")
            pair = bank.interval(group, center, action, mode=mode)
            if pair is None:
                saw_blocked = True
                action_ready = False
                continue
            lo, hi = pair
            if (lo > hi).any():
                return StrongScreen("INVALID_INTERVAL")
            action_los.append(lo.tolist())
            action_his.append(hi.tolist())

        # B6 and B7 enforce C13 complete-evidence semantics when grouped: if one candidate lacks full unanimous interval authorization, escalate cleanly.
        if mode == "grouped" and action_ready and len(action_los) == len(names):
            authorized = candidate_intervals(bank, x.decision, inputs, x.quality, action, mode="grouped")
            if authorized is None:
                action_ready = False

        if not action_ready:
            complete_all = False
        else:
            env_lo = [min(col) for col in zip(*action_los)]
            env_hi = [max(col) for col in zip(*action_his)]
            outer_margins[action] = _box_margin(env_lo, env_hi, rules.limits)

    if not complete_all:
        if x.decision.abstention_signal or saw_unsupported:
            return StrongScreen("UNSUPPORTED" if saw_unsupported else "ABSTAIN")
        if saw_blocked:
            return StrongScreen("CALIBRATION_BLOCKED")
        if saw_missing_pred:
            return StrongScreen("INCOMPLETE")
        return StrongScreen("INCOMPLETE")

    if x.decision.abstention_signal:
        return StrongScreen("ABSTAIN")

    feasible = tuple(a for a in ACTIONS if outer_margins[a] >= 0.0)
    slacks = tuple(outer_margins.get(a) for a in ACTIONS)
    if not feasible:
        return StrongScreen("LIMIT", margins_k=slacks, envelope_actions=())

    pick, _ = choose(feasible, cost_map, x.previous_k)
    conservative = len(feasible) == 1
    return StrongScreen(
        "CONSERVATIVE" if conservative else "ACCEPT",
        feasible=feasible,
        candidate_k=pick,
        margins_k=slacks,
        conservative=conservative,
        envelope_actions=feasible,
    )


def _screen_proposed(x: StrongInputs, rules: StrongRules, cost: Cost, bank: Bank) -> tuple[StrongScreen, Decision | None]:
    gate_dec = optimize_gate(
        bank,
        x.decision,
        x.predictions,
        x.quality,
        rules.limits_dict,
        cost=cost,
        previous_action_k=x.previous_k,
        units="K",
        synthetic=True,
    )
    if gate_dec.decision_status == "ABSTAIN":
        codes = set(gate_dec.abstention_reason_codes)
        if "NO_RETAINED_HYPOTHESIS" in codes:
            reason = "NO_RETAINED_HYPOTHESIS"
        elif "CALIBRATION_BLOCKED" in codes or "UNCALIBRATED_GROUP" in codes:
            reason = "CALIBRATION_BLOCKED"
        elif "UNSUPPORTED_ACTION" in codes:
            reason = "UNSUPPORTED"
        elif "CONSTRAINT_VIOLATION" in codes:
            reason = "LIMIT"
        else:
            reason = "ABSTAIN"
        return StrongScreen(reason, envelope_actions=tuple(gate_dec.common_admissible_actions)), gate_dec

    if gate_dec.evidence_complete is not True:
        return StrongScreen("INCOMPLETE", envelope_actions=tuple(gate_dec.common_admissible_actions)), gate_dec

    slacks = []
    for action in ACTIONS:
        env = gate_dec.outer_envelopes.get(action)
        slacks.append(_box_margin(env[0], env[1], rules.limits) if env is not None else None)
    feasible = tuple(gate_dec.common_admissible_actions)
    conservative = len(feasible) == 1
    return (
        StrongScreen(
            "CONSERVATIVE" if conservative else "ACCEPT",
            feasible=feasible,
            candidate_k=gate_dec.selected_action_k,
            margins_k=tuple(slacks),
            conservative=conservative,
            envelope_actions=feasible,
        ),
        gate_dec,
    )


class StrongPolicy(Recovery):
    """One instance per comparator policy per episode, sharing C13 persistence."""

    def __init__(self, policy: str, rules: StrongRules, cost: Cost, bank: Bank | None = None):
        if policy not in POLICIES:
            raise ValueError(f"Unknown C15 comparator: {policy!r}")
        super().__init__(rules.timing)
        self.policy = policy
        self.rules = rules
        self.cost = cost
        self.bank = bank
        self.last_gate_decision: Decision | None = None

    def step(self, inputs: StrongInputs | None, *, timed_out: bool = False) -> tuple[StrongScreen, Outcome]:
        self.last_gate_decision = None
        if type(timed_out) is not bool:
            screen = StrongScreen("INVALID_TIMEOUT")
        elif timed_out:
            screen = StrongScreen("TIMEOUT")
        elif inputs is None:
            screen = StrongScreen("MISSING")
        else:
            ok, cost_map = _validate_common_inputs(inputs, self.cost, self.bank)
            if not ok or cost_map is None or self.bank is None:
                screen = StrongScreen(
                    "CALIBRATION_BLOCKED" if not isinstance(self.bank, Bank) else "INVALID_EVIDENCE"
                )
            else:
                try:
                    if self.policy == "B5":
                        screen = _screen_b5(inputs, self.rules, cost_map, self.bank)
                    elif self.policy == "B6":
                        screen = _screen_unanimous(inputs, self.rules, cost_map, self.bank, mode="grouped")
                    elif self.policy == "B7":
                        screen = _screen_unanimous(inputs, self.rules, cost_map, self.bank, mode="pooled")
                    else:
                        screen, self.last_gate_decision = _screen_proposed(inputs, self.rules, self.cost, self.bank)
                except (KeyError, TypeError, ValueError, AttributeError, ArithmeticError):
                    screen = StrongScreen("INVALID_INPUT")

        if self.policy == "Proposed" and self.last_gate_decision is not None:
            return screen, super().step(self.last_gate_decision, timed_out=timed_out)

        reason = screen.reason
        if screen.candidate_k is not None:
            reason = "PARTIAL" if screen.conservative else "FULL"
        return screen, self._advance(reason, screen.candidate_k)
