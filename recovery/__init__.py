"""Nominal baseline policy package (Checkpoint C06).

Contains only non-adaptive nominal recorded-control playback (B0).
Does NOT contain autonomous ambiguity-aware recovery controllers (C07+).
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "ActionCategory",
    "FORBIDDEN_RUNTIME_KEYS",
    "InvalidNominalInputError",
    "NominalBaselinePolicy",
    "NominalEpisodeResult",
    "NominalPolicyDecision",
    "POLICY_ID",
    "POLICY_METADATA",
    "classify_action",
    "run_nominal_episode",
    "run_synthetic_nominal_demo",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from recovery import nominal

        return getattr(nominal, name)
    raise AttributeError(f"module 'recovery' has no attribute {name!r}")
