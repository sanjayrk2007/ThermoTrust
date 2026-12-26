"""Synthetic single-predictor comparators. No actuator or private evaluator API."""

from dataclasses import dataclass
from pathlib import Path

import yaml

from models.calibration import Bank, Group, MIN_WINDOWS
from models.features import TARGETS
from recovery.gate import ACTIONS, TIER, choose, number, prices, vector
from recovery.state_machine import Outcome, Recovery, Timing

FULL = "H0_full"
POLICIES = {"B1": "residual_alarm", "B2": "point_cost",
            "B3": "three_tier", "B4": "pooled_interval"}


@dataclass(frozen=True)
class Rules:
    limits: tuple
    alarm: float
    critical: float
    timing: Timing


def load_rules(path=Path("configs/c14.yaml")):
    cfg = yaml.safe_load(path.read_text())
    timing = Timing(**cfg["timing"])
    limits = tuple(tuple(cfg["limits_k"][t]) for t in TARGETS)
    if (limits != ((298, 302), (293, 297), (284, 288))
            or cfg["checkpoint"] != "C14" or cfg["evidence_tier"] != TIER
            or cfg["control_authorized"] is not False or cfg["policies"] != POLICIES
            or cfg["hypothesis"] != FULL or tuple(cfg["actions_k"]) != ACTIONS
            or cfg["seed"] != 42 or cfg["tuning_trials"] != 0 or timing != Timing()
            or set(cfg["limits_k"]) != set(TARGETS)
            or any(not (number(l) and number(u) and 0 < l < u) for l, u in limits)
            or (cfg["alarm_z"], cfg["critical_z"]) != (4., 8.)):
        raise ValueError("Invalid C14 contract")
    return Rules(limits, cfg["alarm_z"], cfg["critical_z"], timing)


@dataclass(frozen=True)
class Inputs:
    """Only observable H0 evidence resolved by the decision timestamp."""
    predictions: dict
    supported: tuple
    previous_k: float | None
    residual_z: float | None
    valid: bool


@dataclass(frozen=True)
class Screen:
    reason: str
    feasible: tuple = ()
    candidate_k: float | None = None
    margins_k: tuple = ()
    conservative: bool = False


def _screen(policy, x, rules, cost, bank):
    if (not isinstance(x, Inputs) or x.valid is not True
            or len(x.supported) != len(ACTIONS)
            or any(type(v) is not bool for v in x.supported)
            or set(x.predictions) != set(ACTIONS)):
        return Screen("INVALID_EVIDENCE")
    if not any(x.supported):
        return Screen("UNSUPPORTED")
    if policy in ("B1", "B3"):
        if not number(x.residual_z) or x.residual_z < 0:
            return Screen("MISSING_RESIDUAL")
        if x.residual_z >= (rules.alarm if policy == "B1" else rules.critical):
            return Screen("RESIDUAL_ALARM")
    warning = policy == "B3" and x.residual_z >= rules.alarm
    if policy == "B4" and (
        not isinstance(bank, Bank) or type(bank.pooled_count) is not int
        or not MIN_WINDOWS <= bank.pooled_count <= len(bank.windows)
        or not number(bank.pooled) or bank.pooled < 0
        or any(not number(v) or v <= 0 for v in bank.scales)
    ):
        return Screen("CALIBRATION_BLOCKED")

    costs = {a: p["total"] for a, p in prices(cost, x.previous_k).items()}
    margins = {}
    for action, supported in zip(ACTIONS, x.supported):
        if not supported:
            continue
        lo = hi = vector(x.predictions[action])
        if policy == "B4":
            # Pooling deliberately ignores group membership, never action support.
            interval = bank.interval(Group(FULL, "clean", "supported"), lo, action, mode="pooled")
            if interval is None:
                return Screen("CALIBRATION_BLOCKED")
            lo, hi = interval
        margins[action] = float(min(min(l - lower, upper - u)
                                    for l, u, (lower, upper) in zip(lo, hi, rules.limits)))
    feasible = tuple(a for a in margins if margins[a] >= 0)
    slacks = tuple(margins.get(a) for a in ACTIONS)
    if not feasible:
        return Screen("LIMIT", margins_k=slacks)
    choices = feasible
    if warning:
        best = max(margins[a] for a in choices)
        choices = tuple(a for a in choices if margins[a] == best)
    elif policy in ("B1", "B3") and x.previous_k in choices:
        choices = (x.previous_k,)
    pick, _ = choose(choices, costs, x.previous_k)
    return Screen("WARNING" if warning else "ACCEPT", feasible, pick, slacks,
                  warning or len(feasible) == 1)


class Baseline(Recovery):
    """One instance per policy per episode. Only the persistence logic is shared."""

    def __init__(self, policy, rules, cost, bank=None):
        if policy not in POLICIES:
            raise ValueError("Unknown comparator")
        super().__init__(rules.timing)
        self.policy, self.rules, self.cost, self.bank = policy, rules, cost, bank

    def step(self, inputs, *, timed_out=False) -> tuple[Screen, Outcome]:
        if type(timed_out) is not bool:
            screen = Screen("INVALID_TIMEOUT")
        elif timed_out:
            screen = Screen("TIMEOUT")
        elif inputs is None:
            screen = Screen("MISSING")
        else:
            try:
                screen = _screen(self.policy, inputs, self.rules, self.cost, self.bank)
            except (KeyError, TypeError, ValueError, AttributeError, ArithmeticError):
                screen = Screen("INVALID_INPUT")
        reason = screen.reason
        if screen.candidate_k is not None:
            reason = "PARTIAL" if screen.conservative else "FULL"
        return screen, self._advance(reason, screen.candidate_k)
