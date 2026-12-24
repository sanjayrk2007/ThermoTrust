"""Tracked, reproducible C10A exhaustive 300-second grid calibration feasibility audit.

Reads metadata and upstream Initialization_actions.csv only.
Never opens calibration, fresh_reserved, or excluded observation/evaluator CSVs.
Computes all counts dynamically — nothing is hardcoded.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

STEP_S = 300.0
DAY_S = 86400.0
WINDOW_STEPS = 288
WINDOW_DUR_S = WINDOW_STEPS * STEP_S
CHILLER_COLS = ["CHI01", "CHI02", "CHI03", "CHI04", "CHI05", "CHI06"]


def _warmup_interval(start_s: float, steps: int = WINDOW_STEPS) -> tuple[float, float]:
    return (float(start_s) - STEP_S, float(start_s) + float(steps) * STEP_S)


def _overlaps(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _max_non_overlapping(intervals: list[tuple[float, float]], min_gap_s: float = 0.0) -> int:
    if not intervals:
        return 0
    ordered = sorted(intervals, key=lambda x: (x[1], x[0]))
    count = 0
    last_end = -math.inf
    for s, e in ordered:
        if s >= last_end + min_gap_s:
            count += 1
            last_end = e
    return count


def compute_exhaustive_grid_audit(
    actions_csv: Path = Path("upstream/alpha/Resources/Initialization_actions.csv"),
) -> dict[str, Any]:
    ep_man = yaml.safe_load(Path("data/episode_manifest.yaml").read_text(encoding="utf-8"))
    ep_exp = yaml.safe_load(Path("data/episode_manifest_expanded.yaml").read_text(encoding="utf-8"))
    elig = yaml.safe_load(Path("data/episode_eligibility_expanded_01.yaml").read_text(encoding="utf-8"))
    splits = yaml.safe_load(Path("data/splits.yaml").read_text(encoding="utf-8"))

    win_meta: dict[str, tuple[float, int]] = {}
    for src in (ep_man["source_windows"], ep_exp["source_windows"]):
        for w in src:
            win_meta[str(w["source_window_id"])] = (float(w["start_time_s"]), int(w.get("steps", WINDOW_STEPS)))

    hist_ids = {str(w["source_window_id"]) for w in ep_man["source_windows"] if w.get("provenance_tag") == "historical_reference"}
    pilot_ids = {str(e["source_window_id"]) for e in ep_man["episodes"]}
    train_ids = set(splits["source_window_ids"]["train"])
    tune_ids = set(splits["source_window_ids"]["tune"])
    cal_ids = set(splits["source_window_ids"]["calibration"])
    fresh_ids = set(splits["protected"])
    failed_ids = set(elig["window_groups"]["all_failed_source_windows"])

    consumed_ids = hist_ids | pilot_ids | train_ids | tune_ids | cal_ids | fresh_ids | failed_ids
    consumed_ivs = [_warmup_interval(*win_meta[w]) for w in sorted(consumed_ids)]
    max_tune_end_s = max(win_meta[w][0] + win_meta[w][1] * STEP_S for w in tune_ids)

    df = pd.read_csv(actions_csv, usecols=["time"] + CHILLER_COLS).sort_values("time").reset_index(drop=True)
    times = df["time"].to_numpy(dtype=float)
    n_rows = len(times)
    chi = np.rint(df[CHILLER_COLS].to_numpy(dtype=float)).astype(np.int8)
    # Encode chiller pattern as single integer bitmask for fast vectorized scanning
    bits = (chi * (1 << np.arange(6, dtype=np.int8))).sum(axis=1)
    n_active = chi.sum(axis=1)
    is_single_row = n_active == 1

    # Sliding window of length WINDOW_STEPS: all rows single-active AND identical bitmask
    # Valid start indices i satisfy i >= 1 (for 300s warm-up at i-1) and i + WINDOW_STEPS <= n_rows
    same_as_prev = np.zeros(n_rows, dtype=np.int32)
    same_as_prev[1:] = (bits[1:] == bits[:-1]).astype(np.int32)
    # Window [i, i + 288) has constant pattern iff sum(same_as_prev[i+1 : i+288]) == 287
    cs_same = np.concatenate(([0], np.cumsum(same_as_prev)))
    cs_single = np.concatenate(([0], np.cumsum(is_single_row.astype(np.int32))))

    starts_idx = np.arange(1, n_rows - WINDOW_STEPS + 1)
    const_ok = (cs_same[starts_idx + WINDOW_STEPS] - cs_same[starts_idx + 1]) == (WINDOW_STEPS - 1)
    single_ok = (cs_single[starts_idx + WINDOW_STEPS] - cs_single[starts_idx]) == WINDOW_STEPS
    eligible_idx = starts_idx[const_ok & single_ok]
    eligible_starts_s = times[eligible_idx]

    # Mark consumed overlap using warm-up-inclusive intervals [start - 300, start + 288*300)
    ov_consumed = np.zeros(len(eligible_starts_s), dtype=bool)
    for cs, ce in consumed_ivs:
        s_iv = eligible_starts_s - STEP_S
        e_iv = eligible_starts_s + WINDOW_DUR_S
        ov_consumed |= (s_iv < ce) & (cs < e_iv)

    unused_starts_s = eligible_starts_s[~ov_consumed]
    unused_ivs = [_warmup_interval(float(s)) for s in unused_starts_s]

    # Best fixed offset modulo 86400 s (all 288 five-minute offsets)
    best_offset_s = -1
    best_offset_count = -1
    offset_counts: dict[int, int] = {}
    for off_idx in range(WINDOW_STEPS):
        off_s = off_idx * int(STEP_S)
        sel = unused_starts_s[(unused_starts_s.astype(np.int64) % int(DAY_S)) == off_s]
        c = _max_non_overlapping([_warmup_interval(float(s)) for s in sel])
        offset_counts[off_s] = c
        if c > best_offset_count:
            best_offset_count = c
            best_offset_s = off_s

    # Chronological unused windows strictly after tune end (warm-up inclusive)
    after_tune_starts_s = unused_starts_s[(unused_starts_s - STEP_S) >= max_tune_end_s]
    after_tune_count = _max_non_overlapping([_warmup_interval(float(s)) for s in after_tune_starts_s])
    cal_count = len(cal_ids)

    return {
        "checkpoint": "C10A_exhaustive_grid_audit",
        "evidence_tier": "METADATA_AND_UPSTREAM_ACTIONS_ONLY",
        "protected_csvs_opened": 0,
        "fmu_executions": 0,
        "total_eligible_single_chiller_starts": int(len(eligible_starts_s)),
        "unused_single_chiller_starts": int(len(unused_starts_s)),
        "max_unused_non_overlapping_variable_offset": int(_max_non_overlapping(unused_ivs)),
        "best_fixed_offset_s": int(best_offset_s),
        "best_fixed_offset_max_unused": int(best_offset_count),
        "max_tune_end_s": float(max_tune_end_s),
        "unused_chronological_after_tune": int(after_tune_count),
        "existing_calibration_windows": int(cal_count),
        "chronological_candidates_incl_existing_cal": int(after_tune_count + cal_count),
        "minimum_required_per_group": 40,
        "coverage_target": 0.95,
        "chronological_shortfall_clean_only": max(0, 40 - (after_tune_count + cal_count)),
        "observable_only_quality_rule_note": (
            "A valid runtime quality partition must use ONLY observable features "
            "(missing flags, <sensor>_valid flags, causal physics/residual checks) "
            "and NEVER hidden fault labels. Under C06, 6/10 fixtures carry valid=1."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actions-csv", type=Path, default=Path("upstream/alpha/Resources/Initialization_actions.csv"))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    report = compute_exhaustive_grid_audit(args.actions_csv)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
