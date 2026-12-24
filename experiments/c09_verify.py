"""Independent verification & determinism audit for C09 monitor outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from experiments.c05_split import digest
from models.hypotheses import HYPOTHESES, PLAUSIBILITY_STATUSES
from models.monitor import DEFAULT_C09_CONFIG

REQUIRED_FILES: tuple[str, ...] = (
    "rules_manifest.json",
    "static_reference.json",
    "origin_decisions_tune.csv",
    "per_origin_reason_log.csv",
    "fixture_replay_log.csv",
    "fixture_reason_log.csv",
    "per_window_metrics.csv",
    "aggregate_metrics.json",
    "blocker_investigation.json",
    "runtime.json",
    "figures/support_comparison.svg",
    "figures/fixture_rates.svg",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_single_run(out_dir: Path, *, config_path: Path = DEFAULT_C09_CONFIG) -> dict[str, Any]:
    """Independently reconstruct C09 statuses, counts, and invariants from saved CSV/JSON logs."""
    missing = [f for f in REQUIRED_FILES if not (out_dir / f).is_file()]
    if missing:
        raise ValueError(f"Incomplete C09 output directory {out_dir}; missing: {missing}")

    rules_manifest = json.loads((out_dir / "rules_manifest.json").read_text(encoding="utf-8"))
    static_ref = json.loads((out_dir / "static_reference.json").read_text(encoding="utf-8"))
    agg = json.loads((out_dir / "aggregate_metrics.json").read_text(encoding="utf-8"))
    origin_df = pd.read_csv(out_dir / "origin_decisions_tune.csv")
    reason_df = pd.read_csv(out_dir / "per_origin_reason_log.csv")
    fixture_df = pd.read_csv(out_dir / "fixture_replay_log.csv")
    win_df = pd.read_csv(out_dir / "per_window_metrics.csv")

    if rules_manifest["config_sha256"] != digest(config_path) or agg["config_sha256"] != digest(config_path):
        raise ValueError("Frozen configs/c09.yaml SHA-256 mismatch in saved outputs.")
    if rules_manifest["rules_sha256"] != agg["rules_sha256"]:
        raise ValueError("Frozen rules_sha256 mismatch between rules_manifest and aggregate_metrics.")

    # Reconstruct manager outcomes and intersection invariants directly from per_origin_reason_log.csv
    if len(reason_df) != len(origin_df) * len(HYPOTHESES):
        raise ValueError(
            f"Row count mismatch between reason_log ({len(reason_df)}) and 8 * origin_decisions ({len(origin_df) * 8})"
        )

    for (eid, origin_s), grp in reason_df.groupby(["episode_id", "origin_s"], sort=False):
        if len(grp) != 8 or set(grp["hypothesis"]) != set(HYPOTHESES):
            raise ValueError(f"Origin ({eid}, {origin_s}) missing all 8 hypotheses.")
        retained = grp[grp["retained"].astype(bool)]
        if len(retained) == 0:
            exp_low = False
            exp_high = False
            exp_outcome = "NO_RETAINED_HYPOTHESIS"
        else:
            exp_low = bool(retained["low_supported"].astype(bool).all())
            exp_high = bool(retained["high_supported"].astype(bool).all())
            if exp_low and exp_high:
                exp_outcome = "BOTH_CANDIDATES_SUPPORTED"
            elif exp_low:
                exp_outcome = "SINGLE_CANDIDATE_LOW_SUPPORTED"
            elif exp_high:
                exp_outcome = "SINGLE_CANDIDATE_HIGH_SUPPORTED"
            else:
                exp_outcome = "NO_COMMON_SUPPORTED_ACTION"

        orig_row = origin_df[(origin_df["episode_id"] == eid) & (origin_df["origin_s"] == origin_s)].iloc[0]
        if (
            bool(orig_row["common_low_supported"]) != exp_low
            or bool(orig_row["common_high_supported"]) != exp_high
            or str(orig_row["manager_outcome"]) != exp_outcome
            or int(orig_row["retained_count"]) != int(len(retained))
        ):
            raise ValueError(f"Independent reconstruction mismatch at ({eid}, {origin_s}).")

    # Reconstruct aggregate counts
    ct = agg["clean_tune"]
    if (
        int(origin_df["common_low_supported"].sum()) != ct["support_and_abstention"]["common_low"]["num"]
        or int(origin_df["common_high_supported"].sum()) != ct["support_and_abstention"]["common_high"]["num"]
        or int(origin_df["common_both_supported"].sum()) != ct["support_and_abstention"]["common_both"]["num"]
        or int(origin_df["common_any_supported"].sum()) != ct["support_and_abstention"]["common_any"]["num"]
        or int(origin_df["abstention_signal"].sum()) != ct["support_and_abstention"]["abstention"]["num"]
        or int(origin_df["any_alarm_active"].sum()) != ct["alarms"]["any_hypothesis_alarm_origins"]["num"]
    ):
        raise ValueError("Reconstructed aggregate tune counts do not match aggregate_metrics.json.")

    for st in PLAUSIBILITY_STATUSES:
        reconstructed = int((reason_df["plausibility_status"] == st).sum())
        if reconstructed != ct["ambiguity_and_retention"]["plausibility_status_counts"][st]:
            raise ValueError(f"Status count mismatch for {st}.")

    if len(win_df) != 8 or int(win_df["origins"].sum()) != int(static_ref["total_origins"]):
        raise ValueError("Zero-support windows missing from per_window_metrics.csv denominator.")

    if fixture_df["fixture_id"].nunique() != 10:
        raise ValueError("Expected all 10 C06 fixtures in fixture_replay_log.csv.")

    # Check deterministic file hashes
    hashes = {
        rel: _sha256_file(out_dir / rel)
        for rel in REQUIRED_FILES
        if rel != "runtime.json"
    }
    return {
        "verified": True,
        "tune_origins": int(len(origin_df)),
        "fixture_rows": int(len(fixture_df)),
        "deterministic_file_hashes": hashes,
    }


def compare_runs(dir_a: Path, dir_b: Path, *, config_path: Path = DEFAULT_C09_CONFIG) -> dict[str, Any]:
    """Compare two independent C09 executions for exact deterministic reproducibility."""
    if dir_a.resolve() == dir_b.resolve():
        raise ValueError("Two distinct directories are required for comparison.")
    res_a = verify_single_run(dir_a, config_path=config_path)
    res_b = verify_single_run(dir_b, config_path=config_path)
    mismatches = [
        rel
        for rel in res_a["deterministic_file_hashes"]
        if res_a["deterministic_file_hashes"][rel] != res_b["deterministic_file_hashes"][rel]
    ]
    if mismatches:
        raise ValueError(f"Non-deterministic outputs across {dir_a} and {dir_b}: {mismatches}")
    return {
        "reproducible": True,
        "compared_files": len(res_a["deterministic_file_hashes"]),
        "mismatches": [],
        "tune_origins": res_a["tune_origins"],
        "fixture_rows": res_a["fixture_rows"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dirs", nargs="+", type=Path, help="One directory to verify or two directories to compare.")
    parser.add_argument("--config", type=Path, default=DEFAULT_C09_CONFIG)
    args = parser.parse_args(argv)

    if len(args.dirs) == 1:
        out = verify_single_run(args.dirs[0], config_path=args.config)
        print(json.dumps({"verified": out["verified"], "tune_origins": out["tune_origins"], "fixture_rows": out["fixture_rows"]}, indent=2))
        return 0
    if len(args.dirs) == 2:
        out = compare_runs(args.dirs[0], args.dirs[1], config_path=args.config)
        print(json.dumps(out, indent=2))
        return 0
    raise SystemExit("Pass either 1 directory (verify) or 2 directories (verify & compare).")


if __name__ == "__main__":
    raise SystemExit(main())
