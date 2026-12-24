"""Offline comparison of intentional corruptions to the same clean tuning origins."""
import argparse
import json
from pathlib import Path

import pandas as pd

from experiments.c09_verify import compare_runs


def audit(first, second):
    compare_runs(first, second)
    report = json.loads((first / "aggregate_metrics.json").read_text())
    clean = pd.read_csv(first / "origin_decisions_tune.csv")
    dirty = pd.read_csv(first / "fixture_replay_log.csv")
    reasons = pd.read_csv(first / "fixture_reason_log.csv")
    baseline = pd.read_csv(first / "per_origin_reason_log.csv")
    keys = ["episode_id", "source_window_id", "origin_s", "target_s"]
    h0 = baseline.loc[baseline.hypothesis == "H0_full", keys + ["alarm_active"]]
    clean = clean.merge(h0, on=keys, validate="1:1")
    print(report["evidence_tier"], "paired, active corruption only")
    print("fixture | origins | H0 alarms clean→dirty | new alarms | H0 excluded | "
          "any exclusion | correct excluded | any support clean→dirty")
    import numpy as np
    rules = json.loads((first / "rules_manifest.json").read_text())["rules"]
    print("H0 alarm and exclusion cutoffs (normalized):",
          rules["alarm_threshold_z"]["H0_full"], rules["exclusion_threshold_z"]["H0_full"])
    totals = []
    for fx in report["fixture_summaries"]:
        if fx["group"] != "intentional" or fx["split"] != "tune":
            continue
        fid = fx["fixture_id"]
        d = dirty.loc[dirty.fixture_id.eq(fid)].copy()
        if not d.origin_step_idx.between(2, 286).all() or d.origin_step_idx.nunique() != 285:
            raise ValueError("Bad origin steps")
        active = d.origin_step_idx.between(fx["start_step"], fx["end_step"], inclusive="left")
        if not active.equals(d.is_in_corruption_window):
            raise ValueError("Fixture interval mismatch")
        after = d.loc[d.origin_step_idx.ge(fx["end_step"])]
        d = d.loc[active]
        r = reasons[reasons.fixture_id.eq(fid)]
        for h, col, name in (("H0_full", "alarm_active", "alarm_active"),
                             (fx["true_hypothesis"], "retained", "correct_retained")):
            part = r.loc[r.hypothesis.eq(h), keys + [col]].rename(columns={col: name})
            d = d.merge(part, on=keys, validate="1:1")
        paired = d.merge(clean, on=keys, suffixes=("", "_clean"), validate="1:1")
        if len(paired) != active.sum() or paired.empty:
            raise ValueError("Incomplete fixture pairing")
        new = paired.alarm_active & ~paired.alarm_active_clean
        dropped = paired.retained_count.lt(8)
        print(f"{fid} | {len(paired)} | {paired.alarm_active_clean.sum()}→{paired.alarm_active.sum()} | "
              f"{new.sum()} | {paired.h0_excluded.sum()} | {dropped.sum()} | "
              f"{(~paired.correct_retained).sum()} | "
              f"{paired.common_any_supported_clean.sum()}→{paired.common_any_supported.sum()}")
        # Compare all members at the same origins. Do not count a different
        # member firing at an already-alarming origin as a new bank alarm.
        pairs = r.merge(d[keys], on=keys, validate="m:1").merge(
            baseline, on=keys + ["hypothesis"], suffixes=("", "_clean"), validate="1:1")
        if len(pairs) != 8 * len(paired):
            raise ValueError("Incomplete bank pairing")
        extra = pairs.alarm_active & ~pairs.alarm_active_clean
        bank_new = paired.any_alarm_active & ~paired.any_alarm_active_clean
        counts = pairs.loc[extra, "hypothesis"].value_counts().to_dict()
        z = pairs.loc[pairs.hypothesis.eq("H0_full")]
        if not np.array_equal(z.max_normalized_residual.ge(rules["alarm_threshold_z"]["H0_full"]),
                              z.alarm_active):
            raise ValueError("Logged H0 alarm differs from threshold comparison")
        changed = ~np.isclose(z.max_normalized_residual, z.max_normalized_residual_clean,
                              atol=1e-10, rtol=0, equal_nan=True)
        print(f"  New bank alarm origins: {bank_new.sum()} | new member alarms: {counts}")
        print(f"  H0 valid: {z.evidence_availability.eq('VALID').sum()}/{len(z)} | "
              f"changed residual scores: {changed.sum()} | peak normalized score "
              f"{z.max_normalized_residual_clean.max():.5g}→{z.max_normalized_residual.max():.5g}")
        print(f"  Support lost: {(paired.common_any_supported_clean & ~paired.common_any_supported).sum()}"
              f" | gained: {(~paired.common_any_supported_clean & paired.common_any_supported).sum()}")
        if after.h0_excluded.any():
            print(f"  After event ended: H0 excluded at {after.h0_excluded.sum()}/{len(after)} origins")
        totals.append([new.any(), paired.h0_excluded.any(), dropped.any()])
    if len(totals) != 7:
        raise ValueError("Expected seven intentional tuning fixtures")
    for key, values in zip(("new H0 alarm", "H0 exclusion", "any exclusion"), zip(*totals)):
        print(f"Fixtures with at least one {key}: {sum(values)}/7")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    audit(args.first, args.second)
