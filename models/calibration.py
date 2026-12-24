"""C10 offline one-step calibration. No plant access or action selection."""
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from typing import NamedTuple

import numpy as np

from models.features import SUBSETS, TARGETS
from models.predictor import CANDIDATE_ACTIONS_K

MIN_WINDOWS = 40
HORIZON_S = 300


class Group(NamedTuple):
    hypothesis: str
    quality: str
    support: str


def supported(group):
    return (group.hypothesis in SUBSETS and group.quality in ("clean", "degraded")
            and group.support == "supported")


def vector(values):
    result = np.asarray(values, dtype=float)
    if result.shape != (len(TARGETS),) or not np.isfinite(result).all():
        raise ValueError("Expected three finite temperatures in C08 target order")
    return result


def training_scales(frames, specs):
    """Freeze population SD of clean training labels. Never fit on tune or calibration."""
    ids = {k for k, v in specs.items() if v["split"] == "train"}
    if not ids or set(frames) != ids:
        raise ValueError("Exact training membership required")
    y = np.concatenate([frames[k].iloc[3:][list(TARGETS)].to_numpy(float) for k in sorted(ids)])
    scales = vector(y.std(axis=0))
    if (scales <= 0).any():
        raise ValueError("Degenerate training scale")
    return tuple(map(float, scales))


@dataclass(frozen=True)
class Observation:
    window: str
    episode: str
    origin_s: int
    target_s: int
    group: Group
    prediction: tuple
    truth: tuple
    forecast_action: float
    applied_action: float
    selected_action: float | None = None  # offline label only


def rank(n):
    if type(n) is not int or n < 0:
        raise ValueError("Invalid window count")
    return (95 * (n + 1) + 99) // 100


def quantile(scores, *, independent):
    values = sorted(scores)
    if any(not isfinite(x) or x < 0 for x in values):
        raise ValueError("Invalid episode score")
    k = rank(len(values))
    if independent is not True or len(values) < MIN_WINDOWS or k > len(values):
        return None
    return float(values[k - 1])


def _checked(rows, allowed):
    seen, episodes, logged = set(), {}, {}
    for r in rows:
        if not r.episode or not r.window or r.window not in allowed:
            raise ValueError("Outside authorized source windows")
        if episodes.setdefault(r.episode, r.window) != r.window:
            raise ValueError("Episode crosses source windows")
        if not isfinite(r.origin_s) or r.target_s - r.origin_s != HORIZON_S:
            raise ValueError("Invalid forecast timestamps")
        key = (r.episode, r.origin_s)
        if (key, r.group.hypothesis) in seen:
            raise ValueError("Duplicate hypothesis at origin")
        seen.add((key, r.group.hypothesis))
        if not isfinite(r.applied_action) or r.applied_action <= 0:
            raise ValueError("Invalid logged action")
        if r.group.hypothesis not in SUBSETS:
            raise ValueError("Unknown hypothesis")
        if not isfinite(r.forecast_action) or r.forecast_action <= 0:
            raise ValueError("Invalid forecast action")
        if r.selected_action is not None and r.selected_action not in CANDIDATE_ACTIONS_K:
            raise ValueError("Invalid selected action")
        obs = (tuple(vector(r.truth)), r.applied_action, r.selected_action)
        if logged.setdefault(key, obs) != obs:
            raise ValueError("Inconsistent truth or action at shared origin")
        yield r


def matched(row):
    return (row.applied_action in CANDIDATE_ACTIONS_K
            and row.forecast_action == row.applied_action)


@dataclass(frozen=True)
class Bank:
    scales: tuple
    windows: frozenset
    grouped: dict
    pooled: float | None
    counts: dict
    pooled_count: int
    audit: dict

    def interval(self, group, prediction, action, *, mode="grouped"):
        if mode not in ("grouped", "pooled"):
            raise ValueError("Unknown calibration mode")
        if not supported(group) or action not in CANDIDATE_ACTIONS_K:
            return None
        # Pooled is a separate comparator, never automatic sparse fallback.
        q = self.grouped.get(group) if mode == "grouped" else self.pooled
        if q is None:
            return None
        center = vector(prediction)
        width = q * vector(self.scales)
        lower, upper = center - width, center + width
        if not (np.isfinite(lower).all() and np.isfinite(upper).all()):
            raise ValueError("Interval overflow")
        return lower, upper


def fit(rows, scales, *, allowed_windows, independent=False):
    """Caller supplies externally verified independence. Window IDs alone cannot prove it."""
    scale = vector(scales)
    if (scale <= 0).any():
        raise ValueError("Scales must be positive")
    windows = frozenset(allowed_windows)
    groups, pooled = defaultdict(dict), {}
    audit = dict(total=0, unsupported=0, unmatched=0, used=0)
    for r in _checked(rows, windows):
        audit["total"] += 1
        if not supported(r.group):
            audit["unsupported"] += 1
            continue
        if not matched(r):
            audit["unmatched"] += 1
            continue
        score = float(np.max(np.abs(vector(r.truth) - vector(r.prediction)) / scale))
        for dest in (groups[r.group], pooled):
            dest[r.window] = max(dest.get(r.window, 0.), score)
        audit["used"] += 1
    labels = [Group(h, quality, "supported") for h in SUBSETS for quality in ("clean", "degraded")]
    bounds = {g: quantile(groups[g].values(), independent=independent) for g in labels}
    return Bank(tuple(map(float, scale)), windows, bounds,
                quantile(pooled.values(), independent=independent),
                {g: len(groups[g]) for g in labels}, len(pooled), audit)


def evaluate(bank, rows, *, evaluation_windows, mode="grouped", selected=False):
    """Joint coverage over supplied matched records. Incomplete windows counted separately."""
    windows = frozenset(evaluation_windows)
    if bank.windows & windows:
        raise ValueError("Calibration/evaluation window overlap")
    incomplete, hits, widths, used = set(), {}, [], set()
    counts = dict(total=0, unmatched=0, abstained=0, evaluated=0)
    for r in _checked(rows, windows):
        counts["total"] += 1
        if not matched(r) or (selected and r.selected_action != r.applied_action):
            counts["unmatched"] += 1
            continue
        bounds = bank.interval(r.group, r.prediction, r.forecast_action, mode=mode)
        used.add(r.window)
        if bounds is None:
            counts["abstained"] += 1
            incomplete.add(r.window)
            continue
        lo, hi = bounds
        y = vector(r.truth)
        hits[r.window] = hits.get(r.window, True) and bool(((lo <= y) & (y <= hi)).all())
        widths.append(hi-lo)
        counts["evaluated"] += 1
    eligible = used - incomplete
    count = sum(hits[w] for w in eligible)
    return dict(**counts, matched_windows=len(used), incomplete_windows=len(incomplete),
                no_match_windows=len(windows-used), scored_windows=len(eligible),
                covered_windows=count, joint_coverage=count/len(eligible) if eligible else None,
                mean_width_k=np.mean(widths, axis=0).tolist() if widths else None)


def candidate_intervals(bank, decision, predictions, quality, action, *, mode="grouped"):
    """Require C09 unanimity. quality maps retained members to observable classes."""
    if mode != "grouped":
        raise ValueError("Pooled comparator is offline only")
    if decision.abstention_signal is not False or any(
            type(rec.retained) is not bool for rec in decision.per_hypothesis.values()):
        return None
    names = tuple(decision.retained_hypotheses)
    if (not names or len(set(names)) != len(names) or set(decision.per_hypothesis) != set(SUBSETS)
            or set(names) != {h for h, rec in decision.per_hypothesis.items() if rec.retained}
            or action not in CANDIDATE_ACTIONS_K or decision.abstention_signal):
        return None
    flag = "low_supported" if action == CANDIDATE_ACTIONS_K[0] else "high_supported"
    intervals = {}
    for h in names:
        member = decision.per_hypothesis[h]
        if getattr(member, flag) is not True or h not in predictions:
            return None
        group = Group(h, quality.get(h), "supported")
        result = bank.interval(group, predictions[h], action, mode=mode)
        if result is None:
            return None
        intervals[h] = result
    return intervals
