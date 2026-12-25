"""C11 set agreement is descriptive, never a probability."""

from dataclasses import dataclass
from models.predictor import CANDIDATE_ACTIONS_K as ACTIONS


@dataclass(frozen=True)
class Agreement:
    intersection: tuple[float, ...]
    union: tuple[float, ...]
    index: float
    empty_union: bool
    empty_hypotheses: bool
    evidence_complete: bool


def agreement(sets, *, evidence_complete: bool) -> Agreement:
    groups = [set(s) for s in sets]
    union = set().union(*groups)
    if not union.issubset(ACTIONS) or type(evidence_complete) is not bool:
        raise ValueError("Invalid agreement inputs")
    common = set.intersection(*groups) if groups else set()
    return Agreement(
        tuple(a for a in ACTIONS if a in common),
        tuple(a for a in ACTIONS if a in union),
        len(common) / len(union) if union else 0.0,
        not union,
        not groups,
        bool(groups) and evidence_complete,
    )
