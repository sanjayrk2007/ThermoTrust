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
from models.monitor import DEFAULT_C09_CONFIG, TrainDerivedRules, load_c09_config
from experiments.c05_split import checked
from models.quality_fixtures import load_and_validate_quality_manifest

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


def _reconstruct(orig, reasons, fixtures=False):
    keys = (["fixture_id"] if fixtures else []) + [
        "split", "episode_id", "source_window_id", "origin_s", "target_s"]
    for df, flags in (
        (orig, ["common_low_supported", "common_high_supported", "common_any_supported",
                "common_both_supported", "abstention_signal", "h0_excluded", "any_alarm_active", "ambiguity"]),
        (reasons, ["low_supported", "high_supported", "alarm_active", "retained",
                   "logged_supported", "support_unknown"]),
    ):
        if df[keys + flags].isna().any().any() or any(df[c].dtype != bool for c in flags):
            raise ValueError("Null key or non-boolean monitor flags")
        if not (df.target_s - df.origin_s).eq(300).all():
            raise ValueError("Bad forecast horizon")
    if orig.duplicated(keys).any() or reasons.duplicated(keys + ["hypothesis"]).any():
        raise ValueError("Duplicate monitor records")
    if len(reasons) != len(orig)*8 or not reasons.hypothesis.isin(HYPOTHESES).all():
        raise ValueError("Incomplete hypothesis set")
    o = orig.set_index(keys).sort_index()
    group = reasons.groupby(keys)
    if not group.size().eq(8).all() or not group.size().index.equals(o.index):
        raise ValueError("Origin and reason keys disagree")
    active = reasons.retained
    available = reasons.low_supported | reasons.high_supported
    status = pd.Series("INCOMPATIBLE", index=reasons.index)
    status[active] = "UNCERTAIN"
    valid = active & reasons.evidence_availability.eq("VALID")
    status[valid & available] = "PLAUSIBLE_SUPPORTED"
    status[valid & ~available] = "PLAUSIBLE_UNSUPPORTED"
    if not status.eq(reasons.plausibility_status).all():
        raise ValueError("Invalid hypothesis status")
    n = group.retained.sum()
    def common(column):
        return n.gt(0) & reasons.assign(ok=~active | reasons[column]).groupby(keys).ok.all()
    low, high = common("low_supported"), common("high_supported")
    outcome = pd.Series("NO_COMMON_SUPPORTED_ACTION", index=o.index)
    outcome[n.eq(0)] = "NO_RETAINED_HYPOTHESIS"
    outcome[low] = "SINGLE_CANDIDATE_LOW_SUPPORTED"
    outcome[high] = "SINGLE_CANDIDATE_HIGH_SUPPORTED"
    outcome[low & high] = "BOTH_CANDIDATES_SUPPORTED"
    expected = dict(retained_count=n, common_low_supported=low, common_high_supported=high,
                    common_both_supported=low & high, common_any_supported=low | high,
                    manager_outcome=outcome, abstention_signal=~(low | high),
                    any_alarm_active=group.alarm_active.any(), ambiguity=n.gt(1),
                    h0_excluded=~reasons[reasons.hypothesis.eq("H0_full")].set_index(keys).retained)
    for col, values in expected.items():
        if not o[col].eq(values.reindex(o.index)).all():
            raise ValueError(f"Reconstruction mismatch for {col}")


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

    contract, specs, _ = checked()
    load_c09_config(config_path, contract=contract)
    rules = TrainDerivedRules(**rules_manifest["rules"])
    if (rules.with_hash().rules_sha256 != rules_manifest["rules_sha256"]
            or rules.rules_sha256 != rules_manifest["rules_sha256"]
            or rules.config_sha256 != digest(config_path)):
        raise ValueError("Corrupt frozen rules")
    runtime = json.loads((out_dir / "runtime.json").read_text())
    tier = "SYNTHETIC_ONLY" if runtime["synthetic"] else "EXPLORATORY_REAL_DEV"
    if rules_manifest["evidence_tier"] != tier or agg["evidence_tier"] != tier:
        raise ValueError("Evidence tier mismatch")
    _reconstruct(origin_df, reason_df)
    fixture_reasons = pd.read_csv(out_dir / "fixture_reason_log.csv")
    _reconstruct(fixture_df, fixture_reasons, fixtures=True)
    expected = set(contract["episode_ids"]["tune"])
    if (set(origin_df.episode_id) != expected or not origin_df.split.eq("tune").all()
            or not origin_df.groupby("episode_id").size().eq(285).all()
            or not origin_df.episode_id.map(lambda eid: specs[eid]["source_window_id"]).eq(origin_df.source_window_id).all()):
        raise ValueError("Unexpected tune membership")
    fixtures = load_and_validate_quality_manifest(Path("data/quality_manifest.yaml"))["fixtures"]
    for fx in fixtures:
        part = fixture_df[fixture_df.fixture_id.eq(fx.fixture_id)]
        if len(part) != 285 or not part.episode_id.eq(fx.source_episode_id).all() or not part.split.eq(fx.split).all():
            raise ValueError("Unexpected fixture membership")
    if sorted(win_df.source_window_id) != sorted(contract["source_window_ids"]["tune"]):
        raise ValueError("Incorrect tune windows")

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
