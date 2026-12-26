"""Episode-local shadow recovery over C11 decisions. Never emits control commands."""

from dataclasses import dataclass
from recovery.gate import ACTIONS, HYPOTHESES, TIER, Decision


@dataclass(frozen=True)
class Timing:
    # Synthetic test conditions only. No mentor-approved timing exists.
    operator_delay_steps: int = 2
    recovery_steps: int = 2
    normal_steps: int = 2

    def __post_init__(self):
        for value, minimum in ((self.operator_delay_steps, 0),
                               (self.recovery_steps, 1), (self.normal_steps, 1)):
            if type(value) is not int or value < minimum:
                raise ValueError("Invalid recovery timing")


@dataclass(frozen=True)
class Outcome:
    mode: str
    reason: str
    alert: bool
    backup: bool
    shadow_candidate_k: float | None
    delay_remaining: int
    streak: int
    control_authorized: bool = False


def _lookup(mapping, key):
    # C12 JSON encodes numeric action keys as strings.
    return mapping[key] if key in mapping else mapping[str(key)]


def _screen(d):
    if d is None:
        return "MISSING"
    if not isinstance(d, Decision) or d.control_authorized is not False or d.evidence_tier != TIER:
        return "INVALID"
    if d.decision_status == "ABSTAIN":
        return "ABSTAIN"
    a = d.selected_action_k
    names = d.retained_hypotheses
    if (d.decision_status != "RECOMMEND" or d.abstention_reason_codes
            or not names or d.empty_hypotheses is not False or d.empty_union is not False
            or tuple(d.candidate_actions_k) != ACTIONS or a not in ACTIONS
            or d.envelope_equivalence_verified is not True
            or len(set(names)) != len(names) or not set(names).issubset(HYPOTHESES)
            or set(names) != set(d.supported_actions_by_hypothesis)
            or set(names) != set(d.feasible_actions_by_hypothesis)):
        return "INVALID"
    if (set(d.plausibility) != set(HYPOTHESES)
            or any(d.plausibility[h] not in ("PLAUSIBLE_SUPPORTED", "PLAUSIBLE_UNSUPPORTED",
                                            "UNCERTAIN") for h in names)
            or any(d.plausibility[h] != "INCOMPATIBLE" for h in set(HYPOTHESES) - set(names))):
        return "INVALID"
    if d.evidence_complete is not True:
        return "INCOMPLETE"
    common = []
    for action in ACTIONS:
        available = _lookup(d.interval_availability, action)
        if (_lookup(d.c10_authorized, action) is not True
                or set(available) != set(names)
                or any(available[h] is not True or action not in d.supported_actions_by_hypothesis[h]
                       for h in names)):
            return "UNSUPPORTED"
        if all(action in d.feasible_actions_by_hypothesis[h] for h in names):
            common.append(action)
    union = tuple(x for x in ACTIONS if any(
        x in d.feasible_actions_by_hypothesis[h] for h in names))
    if (tuple(common) != tuple(d.common_admissible_actions) or a not in common
            or union != tuple(d.union_admissible_actions)
            or d.agreement_index != len(common) / len(union)
            or _lookup(d.candidate_reasons, a) != []):
        return "INVALID"
    return "FULL" if len(common) == len(ACTIONS) else "PARTIAL"


class Recovery:
    """Construct once per episode. Timeout is an explicit signal from the caller."""

    def __init__(self, timing=Timing()):
        self.timing = timing
        self.mode = "NORMAL"
        self.delay = self.streak = 0

    def step(self, decision: Decision | None, *, timed_out=False) -> Outcome:
        try:
            if type(timed_out) is not bool:
                reason = "INVALID"
            else:
                reason = "TIMEOUT" if timed_out else _screen(decision)
        except (KeyError, TypeError, ValueError, AttributeError):
            reason = "INVALID"

        candidate = decision.selected_action_k if reason in ("FULL", "PARTIAL") else None
        return self._advance(reason, candidate)

    def _advance(self, reason: str, candidate: float | None) -> Outcome:
        """Shared persistence after each policy has screened its own evidence."""
        alert = reason not in ("FULL", "PARTIAL")
        if not alert and candidate not in ACTIONS:
            reason, alert = "INVALID", True
        if alert:
            self.mode = "ESCALATED"
            self.delay = self.timing.operator_delay_steps
            self.streak = 0
        elif self.mode == "ESCALATED":
            if self.delay:
                self.delay -= 1
            else:
                self.streak += 1
                if self.streak >= self.timing.recovery_steps:
                    self.mode = "CONSERVATIVE"
                    self.streak = 0
        elif reason == "PARTIAL":
            self.mode = "CONSERVATIVE"
            self.streak = 0
        elif self.mode == "CONSERVATIVE":
            self.streak += 1
            if self.streak >= self.timing.normal_steps:
                self.mode = "NORMAL"
                self.streak = 0

        backup = self.mode == "ESCALATED"
        return Outcome(self.mode, reason, alert, backup,
                       None if backup else candidate, self.delay, self.streak)
