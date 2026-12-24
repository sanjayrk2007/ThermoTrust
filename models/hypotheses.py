"""Checkpoint C09 — Hypothesis manager separating plausibility from candidate support.

Maintains the frozen C08 eight-hypothesis space (H0_full plus all seven fixed
single-sensor omissions) within each episode, tracks explicit plausibility states,
separates uncertainty from per-candidate support, and requires unanimous support
across retained hypotheses with fail-closed behavior and explicit abstention.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from models.features import SUBSETS, TARGETS
from models.predictor import CANDIDATE_ACTIONS_K

HYPOTHESES: tuple[str, ...] = tuple(SUBSETS.keys())

PLAUSIBILITY_STATUSES: tuple[str, ...] = (
    "PLAUSIBLE_SUPPORTED",
    "PLAUSIBLE_UNSUPPORTED",
    "UNCERTAIN",
    "INCOMPATIBLE",
)

EVIDENCE_AVAILABILITIES: tuple[str, ...] = (
    "VALID",
    "PENDING_STARTUP",
    "UNAVAILABLE_MISSING",
    "UNAVAILABLE_GAP",
    "UNAVAILABLE_MISMATCH",
    "DIAGNOSTIC_ONLY",
)

MANAGER_OUTCOMES: tuple[str, ...] = (
    "BOTH_CANDIDATES_SUPPORTED",
    "SINGLE_CANDIDATE_LOW_SUPPORTED",
    "SINGLE_CANDIDATE_HIGH_SUPPORTED",
    "NO_COMMON_SUPPORTED_ACTION",
    "NO_RETAINED_HYPOTHESIS",
)


class HypothesisManagerError(ValueError):
    """Raised on invalid hypothesis configuration or contract violation."""


@dataclass(frozen=True)
class HypothesisEvidence:
    """Single-origin monitor output fed into the hypothesis manager for one hypothesis."""

    hypothesis: str
    omitted_sensor: str | None
    evidence_availability: str
    compatible: bool
    excluded_by_rule: bool
    alarm_active: bool
    inconsistency_streak: int
    reason_codes: tuple[str, ...] = ()
    residuals_k: dict[str, float | None] = field(default_factory=lambda: {t: None for t in TARGETS})
    normalized_residuals: dict[str, float | None] = field(default_factory=lambda: {t: None for t in TARGETS})
    max_normalized_residual: float | None = None
    logged_supported: bool = False
    physics_flags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.hypothesis not in SUBSETS:
            raise HypothesisManagerError(f"Unknown hypothesis {self.hypothesis!r}")
        if self.evidence_availability not in EVIDENCE_AVAILABILITIES:
            raise HypothesisManagerError(f"Invalid evidence_availability {self.evidence_availability!r}")


@dataclass(frozen=True)
class HypothesisOriginRecord:
    """Complete C09 per-(origin, hypothesis) decision state."""

    episode_id: str
    source_window_id: str
    origin_s: float
    target_s: float
    hypothesis: str
    omitted_sensor: str | None
    plausibility_status: str
    evidence_availability: str
    retained: bool
    alarm_active: bool
    inconsistency_streak: int
    reason_codes: tuple[str, ...]
    residuals_k: dict[str, float | None]
    normalized_residuals: dict[str, float | None]
    max_normalized_residual: float | None
    low_supported: bool
    high_supported: bool
    logged_supported: bool
    support_unknown: bool
    physics_flags: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "source_window_id": self.source_window_id,
            "origin_s": float(self.origin_s),
            "target_s": float(self.target_s),
            "hypothesis": self.hypothesis,
            "omitted_sensor": self.omitted_sensor,
            "plausibility_status": self.plausibility_status,
            "evidence_availability": self.evidence_availability,
            "retained": bool(self.retained),
            "alarm_active": bool(self.alarm_active),
            "inconsistency_streak": int(self.inconsistency_streak),
            "reason_codes": list(self.reason_codes),
            "residuals_k": dict(self.residuals_k),
            "normalized_residuals": dict(self.normalized_residuals),
            "max_normalized_residual": self.max_normalized_residual,
            "low_supported": bool(self.low_supported),
            "high_supported": bool(self.high_supported),
            "logged_supported": bool(self.logged_supported),
            "support_unknown": bool(self.support_unknown),
            "physics_flags": list(self.physics_flags),
        }


@dataclass(frozen=True)
class HypothesisManagerDecision:
    """Origin-level diagnostic support mask combining all retained hypotheses."""

    episode_id: str
    source_window_id: str
    origin_s: float
    target_s: float
    logged_action_k: float | None
    per_hypothesis: dict[str, HypothesisOriginRecord]
    retained_hypotheses: tuple[str, ...]
    excluded_hypotheses: tuple[str, ...]
    retained_count: int
    ambiguity: bool
    common_low_supported: bool
    common_high_supported: bool
    common_both_supported: bool
    common_any_supported: bool
    manager_outcome: str
    abstention_signal: bool
    abstention_reason: str | None
    decision_mode: str = "DIAGNOSTIC_SUPPORT_MASK_ONLY"
    control_authorized: bool = False
    calibrated_bounds_claimed: bool = False
    fallback_invoked: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "source_window_id": self.source_window_id,
            "origin_s": float(self.origin_s),
            "target_s": float(self.target_s),
            "logged_action_k": float(self.logged_action_k) if self.logged_action_k is not None else None,
            "retained_hypotheses": list(self.retained_hypotheses),
            "excluded_hypotheses": list(self.excluded_hypotheses),
            "retained_count": int(self.retained_count),
            "ambiguity": bool(self.ambiguity),
            "common_low_supported": bool(self.common_low_supported),
            "common_high_supported": bool(self.common_high_supported),
            "common_both_supported": bool(self.common_both_supported),
            "common_any_supported": bool(self.common_any_supported),
            "manager_outcome": self.manager_outcome,
            "abstention_signal": bool(self.abstention_signal),
            "abstention_reason": self.abstention_reason,
            "decision_mode": self.decision_mode,
            "control_authorized": self.control_authorized,
            "calibrated_bounds_claimed": self.calibrated_bounds_claimed,
            "fallback_invoked": self.fallback_invoked,
            "per_hypothesis": {h: rec.to_dict() for h, rec in self.per_hypothesis.items()},
        }


def _coerce_support_fail_closed(val: Any) -> tuple[bool, bool]:
    """Return `(is_supported, support_unknown)`. Unknown or non-bool fails closed to False."""
    if isinstance(val, (bool,)):
        return bool(val), False
    # Handle numpy bool cleanly without allowing integers/strings/NaNs silently
    if type(val).__name__ == "bool_":
        return bool(val), False
    return False, True


class HypothesisManager:
    """Tracks hypothesis plausibility and computes conservative common-action support."""

    def __init__(
        self,
        initial_hypotheses: Sequence[str] = HYPOTHESES,
        *,
        unknown_support_fails_closed: bool = True,
        actions_k: Sequence[float] = CANDIDATE_ACTIONS_K,
    ) -> None:
        hyps = tuple(str(h) for h in initial_hypotheses)
        if len(hyps) != len(SUBSETS) or set(hyps) != set(SUBSETS):
            raise HypothesisManagerError(
                f"HypothesisManager must preserve all 8 C08 hypotheses {HYPOTHESES}, got {hyps}"
            )
        if not unknown_support_fails_closed:
            raise HypothesisManagerError("unknown_support_fails_closed must remain True.")
        self.hypotheses: tuple[str, ...] = hyps
        self.actions_k: tuple[float, float] = (float(actions_k[0]), float(actions_k[1]))

    def evaluate_origin(
        self,
        *,
        episode_id: str,
        source_window_id: str,
        origin_s: float,
        target_s: float,
        logged_action_k: float | None,
        evidence_by_h: Mapping[str, HypothesisEvidence],
        candidate_support_by_h: Mapping[str, Mapping[str, Any]],
    ) -> HypothesisManagerDecision:
        """Resolve plausibility states and conservative common-action intersection at one origin."""
        if set(evidence_by_h.keys()) != set(self.hypotheses):
            raise HypothesisManagerError("evidence_by_h must cover all 8 initial hypotheses.")
        if set(candidate_support_by_h.keys()) != set(self.hypotheses):
            raise HypothesisManagerError("candidate_support_by_h must cover all 8 initial hypotheses.")

        records: dict[str, HypothesisOriginRecord] = {}
        retained_names: list[str] = []
        excluded_names: list[str] = []

        for h in self.hypotheses:
            ev = evidence_by_h[h]
            sup = candidate_support_by_h[h]
            low_ok, low_unk = _coerce_support_fail_closed(sup.get("low_supported"))
            high_ok, high_unk = _coerce_support_fail_closed(sup.get("high_supported"))
            support_unknown = low_unk or high_unk
            reasons = list(ev.reason_codes)
            if support_unknown:
                reasons.append("SUPPORT_UNKNOWN_FAIL_CLOSED")

            if ev.excluded_by_rule:
                status = "INCOMPATIBLE"
                retained = False
                excluded_names.append(h)
            else:
                retained = True
                retained_names.append(h)
                if ev.evidence_availability != "VALID":
                    status = "UNCERTAIN"
                elif low_ok or high_ok:
                    status = "PLAUSIBLE_SUPPORTED"
                else:
                    status = "PLAUSIBLE_UNSUPPORTED"

            records[h] = HypothesisOriginRecord(
                episode_id=str(episode_id),
                source_window_id=str(source_window_id),
                origin_s=float(origin_s),
                target_s=float(target_s),
                hypothesis=h,
                omitted_sensor=ev.omitted_sensor,
                plausibility_status=status,
                evidence_availability=ev.evidence_availability,
                retained=retained,
                alarm_active=bool(ev.alarm_active),
                inconsistency_streak=int(ev.inconsistency_streak),
                reason_codes=tuple(dict.fromkeys(reasons)),
                residuals_k=dict(ev.residuals_k),
                normalized_residuals=dict(ev.normalized_residuals),
                max_normalized_residual=ev.max_normalized_residual,
                low_supported=low_ok,
                high_supported=high_ok,
                logged_supported=bool(ev.logged_supported),
                support_unknown=support_unknown,
                physics_flags=tuple(ev.physics_flags),
            )

        # Empty retained intersection MUST NEVER vacuously authorize candidates!
        if not retained_names:
            common_low = False
            common_high = False
            common_both = False
            common_any = False
            outcome = "NO_RETAINED_HYPOTHESIS"
            abstention = True
            abstention_reason = "ALL_EIGHT_HYPOTHESES_INCOMPATIBLE"
        else:
            common_low = all(records[h].low_supported for h in retained_names)
            common_high = all(records[h].high_supported for h in retained_names)
            common_both = common_low and common_high
            common_any = common_low or common_high
            if common_both:
                outcome = "BOTH_CANDIDATES_SUPPORTED"
                abstention = False
                abstention_reason = None
            elif common_low:
                outcome = "SINGLE_CANDIDATE_LOW_SUPPORTED"
                abstention = False
                abstention_reason = None
            elif common_high:
                outcome = "SINGLE_CANDIDATE_HIGH_SUPPORTED"
                abstention = False
                abstention_reason = None
            else:
                outcome = "NO_COMMON_SUPPORTED_ACTION"
                abstention = True
                abstention_reason = "INTERSECTION_OF_RETAINED_HYPOTHESES_EMPTY"

        return HypothesisManagerDecision(
            episode_id=str(episode_id),
            source_window_id=str(source_window_id),
            origin_s=float(origin_s),
            target_s=float(target_s),
            logged_action_k=float(logged_action_k) if logged_action_k is not None else None,
            per_hypothesis=records,
            retained_hypotheses=tuple(retained_names),
            excluded_hypotheses=tuple(excluded_names),
            retained_count=len(retained_names),
            ambiguity=(len(retained_names) > 1),
            common_low_supported=common_low,
            common_high_supported=common_high,
            common_both_supported=common_both,
            common_any_supported=common_any,
            manager_outcome=outcome,
            abstention_signal=abstention,
            abstention_reason=abstention_reason,
        )
